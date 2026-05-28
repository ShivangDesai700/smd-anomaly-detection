"""
train.py
========
Training loops for:
  - LSTM Autoencoder
  - GRU  Autoencoder
  - USAD

All models are trained ONLY on training windows (unsupervised).
Labels are never used during training.

Saves trained model checkpoints to disk.

Changes vs previous version
────────────────────────────
USAD train_usad():
  • opt2 now covers encoder + decoder2  (previous version only had decoder2,
    which means the encoder gradients were never updated for the AE2 path —
    causing loss2 to diverge or stall)
  • x_flat is NOT detached before Phase 1 — detaching cuts the autograd graph
    and prevents encoder gradients from flowing; premature .detach() removed
  • Phase 1 and Phase 2 each get a fresh independent forward pass so that
    retain_graph=True on Phase 1 correctly keeps the graph alive for Phase 2
  • retain_graph=True added to loss1.backward() so the shared encoder graph
    is still available when loss2.backward() runs
"""

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.lstm_autoencoder import LSTMAutoencoder
from models.gru_autoencoder  import GRUAutoencoder
from models.usad             import USAD


# ─────────────────────────────────────────────────────────────────────────────
# Generic autoencoder trainer  (LSTM / GRU)
# ─────────────────────────────────────────────────────────────────────────────

def train_autoencoder(model: nn.Module,
                      train_loader: DataLoader,
                      epochs: int,
                      lr: float,
                      device: torch.device,
                      save_path: str,
                      model_name: str = "Autoencoder") -> list:
    """
    Train an LSTM or GRU Autoencoder using MSE reconstruction loss.

    Args:
        model       : LSTMAutoencoder or GRUAutoencoder instance.
        train_loader: DataLoader yielding (batch,) tuples of shape
                      (B, window_size, num_features).
        epochs      : Number of training epochs.
        lr          : Adam learning rate.
        device      : torch.device (cpu or cuda).
        save_path   : Path to save the trained model (.pt file).
        model_name  : Display name for logging.

    Returns:
        epoch_losses: List[float] — average MSE loss per epoch.
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    import mlflow
    run_created = False
    if mlflow.active_run() is None:
        try:
            mlflow.start_run(run_name=model_name)
            run_created = True
        except Exception as e:
            print(f"Failed to start MLflow run: {e}")

    try:
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("lr", lr)
        mlflow.log_param("device", str(device))
        if hasattr(train_loader, "batch_size") and train_loader.batch_size is not None:
            mlflow.log_param("batch_size", train_loader.batch_size)
    except Exception as e:
        print(f"MLflow param logging failed: {e}")

    epoch_losses = []
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"  Epochs={epochs}  LR={lr}  Device={device}")
    print(f"{'='*60}")

    model.train()
    for epoch in range(1, epochs + 1):
        t0         = time.time()
        total_loss = 0.0

        for (batch,) in train_loader:
            batch = batch.to(device)          # (B, W, F)

            optimizer.zero_grad()
            x_hat = model(batch)              # (B, W, F)
            loss  = criterion(x_hat, batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        epoch_losses.append(avg_loss)
        elapsed = time.time() - t0

        try:
            mlflow.log_metric("train_loss", avg_loss, step=epoch)
        except Exception as e:
            pass

        if epoch % max(1, epochs // 10) == 0 or epoch == 1:
            print(f"  Epoch [{epoch:>4}/{epochs}]  Loss: {avg_loss:.6f}  "
                  f"Time: {elapsed:.1f}s")

    # ── Save checkpoint ───────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"\n  ✓ Model saved → {save_path}")

    try:
        mlflow.log_artifact(save_path)
    except Exception as e:
        print(f"MLflow artifact logging failed: {e}")

    if run_created:
        try:
            mlflow.end_run()
        except Exception as e:
            pass

    return epoch_losses


# ─────────────────────────────────────────────────────────────────────────────
# USAD trainer
# ─────────────────────────────────────────────────────────────────────────────

def train_usad(model: USAD,
               train_loader: DataLoader,
               epochs: int,
               lr: float,
               device: torch.device,
               save_path: str) -> tuple:
    """
    Train USAD with its two-phase adversarial objective.

    Two separate Adam optimizers are used per the paper:
      - opt1 : encoder + decoder1 params  (minimises loss1)
      - opt2 : encoder + decoder2 params  (minimises loss2)

    NOTE — why encoder is included in opt2:
      Phase 2 requires the encoder to adjust its representation so that
      AE2 can better distinguish normal from anomalous reconstructions.
      Excluding the encoder from opt2 cuts that gradient path and causes
      loss2 to stall or diverge.

    Training loop per batch:
      Step A — forward pass for Phase 1 → backward (retain_graph=True) → opt1.step()
      Step B — fresh forward pass for Phase 2 → backward → opt2.step()

    Args:
        model       : USAD instance.
        train_loader: DataLoader yielding (batch,) of shape (B, W, F).
                      Windows are flattened to (B, W*F) inside this function.
        epochs      : Number of training epochs.
        lr          : Adam learning rate for both optimizers.
        device      : torch.device.
        save_path   : File path for the saved model checkpoint.

    Returns:
        losses1 : List[float] — average AE1 loss per epoch.
        losses2 : List[float] — average AE2 loss per epoch.
    """
    model = model.to(device)

    # ── Optimizers ────────────────────────────────────────────────────────────
    # opt1 — AE1 path: encoder + decoder1
    opt1 = torch.optim.Adam(
        list(model.encoder.parameters()) + list(model.decoder1.parameters()),
        lr=lr
    )
    # opt2 — AE2 path: encoder + decoder2
    # FIX: encoder MUST be in opt2 so Phase-2 gradients reach the encoder
    opt2 = torch.optim.Adam(
        list(model.encoder.parameters()) + list(model.decoder2.parameters()),
        lr=lr
    )

    import mlflow
    run_created = False
    if mlflow.active_run() is None:
        try:
            mlflow.start_run(run_name="USAD")
            run_created = True
        except Exception as e:
            print(f"Failed to start MLflow run: {e}")

    try:
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("lr", lr)
        mlflow.log_param("device", str(device))
        if hasattr(train_loader, "batch_size") and train_loader.batch_size is not None:
            mlflow.log_param("batch_size", train_loader.batch_size)
    except Exception as e:
        print(f"MLflow param logging failed: {e}")

    losses1, losses2 = [], []

    print(f"\n{'='*60}")
    print(f"Training USAD")
    print(f"  Epochs={epochs}  LR={lr}  Device={device}")
    print(f"{'='*60}")

    model.train()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        total_l1, total_l2 = 0.0, 0.0

        for (batch,) in train_loader:
            batch   = batch.to(device)             # (B, W, F)
            B, W, F = batch.shape

            # ── Phase 1: train AE1 (encoder + decoder1) ──────────────────────
            # FIX: do NOT detach x_flat — detaching cuts the encoder gradient
            # path and prevents the encoder from learning in the AE1 pass.
            x_flat = batch.view(B, W * F)          # (B, W*F)  fresh graph node
            loss1, _ = model.training_step(x_flat, epoch, epochs)

            opt1.zero_grad()
            # retain_graph=True: the shared encoder graph must survive so that
            # the Phase 2 backward pass can still walk through it.
            loss1.backward(retain_graph=True)
            opt1.step()

            # ── Phase 2: train AE2 (encoder + decoder2) ──────────────────────
            # FIX: create a completely fresh view/graph from the same batch
            # rather than reusing the partially-freed Phase-1 graph.
            x_flat_2 = batch.view(B, W * F)        # new graph node for Phase 2
            _, loss2  = model.training_step(x_flat_2, epoch, epochs)

            opt2.zero_grad()
            loss2.backward()
            opt2.step()

            total_l1 += loss1.item()
            total_l2 += loss2.item()

        avg_l1 = total_l1 / len(train_loader)
        avg_l2 = total_l2 / len(train_loader)
        losses1.append(avg_l1)
        losses2.append(avg_l2)
        elapsed = time.time() - t0

        try:
            mlflow.log_metric("loss1", avg_l1, step=epoch)
            mlflow.log_metric("loss2", avg_l2, step=epoch)
        except Exception as e:
            pass

        if epoch % max(1, epochs // 10) == 0 or epoch == 1:
            print(f"  Epoch [{epoch:>4}/{epochs}]  "
                  f"Loss1: {avg_l1:.6f}  Loss2: {avg_l2:.6f}  "
                  f"Time: {elapsed:.1f}s")

    # ── Save checkpoint ───────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"\n  ✓ USAD model saved → {save_path}")

    try:
        mlflow.log_artifact(save_path)
    except Exception as e:
        print(f"MLflow artifact logging failed: {e}")

    if run_created:
        try:
            mlflow.end_run()
        except Exception as e:
            pass

    return losses1, losses2


# ─────────────────────────────────────────────────────────────────────────────
# Convenience wrappers  — build + train + return (model, losses)
# ─────────────────────────────────────────────────────────────────────────────

def build_and_train_lstm(train_loader: DataLoader,
                         input_size: int,
                         window_size: int,
                         hidden_size: int,
                         num_layers: int,
                         epochs: int,
                         lr: float,
                         device: torch.device,
                         save_dir: str) -> tuple:
    """
    Build, train, and return a trained LSTMAutoencoder + loss history.

    Returns:
        (LSTMAutoencoder, List[float])
    """
    import mlflow
    try:
        mlflow.start_run(run_name="LSTM Autoencoder")
        mlflow.log_param("model_type", "LSTM Autoencoder")
        mlflow.log_param("input_size", input_size)
        mlflow.log_param("window_size", window_size)
        mlflow.log_param("hidden_size", hidden_size)
        mlflow.log_param("num_layers", num_layers)
    except Exception as e:
        print(f"MLflow start failed: {e}")

    model = LSTMAutoencoder(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        window_size=window_size,
        dropout=0.0
    )
    save_path    = os.path.join(save_dir, "lstm_autoencoder.pt")
    epoch_losses = train_autoencoder(
        model, train_loader, epochs, lr, device, save_path, "LSTM Autoencoder"
    )

    try:
        mlflow.pytorch.log_model(model, "model")
    except Exception as e:
        pass

    try:
        mlflow.end_run()
    except Exception as e:
        pass

    return model, epoch_losses


def build_and_train_gru(train_loader: DataLoader,
                        input_size: int,
                        window_size: int,
                        hidden_size: int,
                        num_layers: int,
                        epochs: int,
                        lr: float,
                        device: torch.device,
                        save_dir: str) -> tuple:
    """
    Build, train, and return a trained GRUAutoencoder + loss history.

    Returns:
        (GRUAutoencoder, List[float])
    """
    import mlflow
    try:
        mlflow.start_run(run_name="GRU Autoencoder")
        mlflow.log_param("model_type", "GRU Autoencoder")
        mlflow.log_param("input_size", input_size)
        mlflow.log_param("window_size", window_size)
        mlflow.log_param("hidden_size", hidden_size)
        mlflow.log_param("num_layers", num_layers)
    except Exception as e:
        print(f"MLflow start failed: {e}")

    model = GRUAutoencoder(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        window_size=window_size,
        dropout=0.0
    )
    save_path    = os.path.join(save_dir, "gru_autoencoder.pt")
    epoch_losses = train_autoencoder(
        model, train_loader, epochs, lr, device, save_path, "GRU Autoencoder"
    )

    try:
        mlflow.pytorch.log_model(model, "model")
    except Exception as e:
        pass

    try:
        mlflow.end_run()
    except Exception as e:
        pass

    return model, epoch_losses


def build_and_train_usad(train_loader: DataLoader,
                         input_size: int,
                         window_size: int,
                         latent_dim: int,
                         epochs: int,
                         lr: float,
                         device: torch.device,
                         save_dir: str) -> tuple:
    """
    Build, train, and return a trained USAD model + both loss histories.

    Returns:
        (USAD, List[float] losses1, List[float] losses2)
    """
    import mlflow
    try:
        mlflow.start_run(run_name="USAD")
        mlflow.log_param("model_type", "USAD")
        mlflow.log_param("input_size", input_size)
        mlflow.log_param("window_size", window_size)
        mlflow.log_param("latent_dim", latent_dim)
    except Exception as e:
        print(f"MLflow start failed: {e}")

    input_dim        = window_size * input_size
    model            = USAD(input_dim=input_dim, latent_dim=latent_dim)
    save_path        = os.path.join(save_dir, "usad.pt")
    losses1, losses2 = train_usad(model, train_loader, epochs, lr,
                                   device, save_path)

    try:
        mlflow.pytorch.log_model(model, "model")
    except Exception as e:
        pass

    try:
        mlflow.end_run()
    except Exception as e:
        pass

    return model, losses1, losses2
