"""
evaluate.py
===========
Anomaly scoring, threshold selection, binary prediction, and metrics
for LSTM Autoencoder, GRU Autoencoder, and USAD.

Includes:
  - Standard Precision / Recall / F1
  - Point-Adjust F1 (OmniAnomaly standard for SMD evaluation)
  - Best-F1 threshold search (oracle upper bound for comparison)
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score

from models.lstm_autoencoder import LSTMAutoencoder
from models.gru_autoencoder  import GRUAutoencoder
from models.usad             import USAD


# ─────────────────────────────────────────────────────────────────────────────
# Anomaly score computation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def compute_reconstruction_errors_ae(model: nn.Module,
                                     loader: DataLoader,
                                     device: torch.device) -> np.ndarray:
    """
    Compute per-window mean reconstruction error for LSTM/GRU autoencoders.

    error_i = mean((x_i - x_hat_i)^2)   over all timesteps and features.

    Args:
        model : LSTMAutoencoder or GRUAutoencoder.
        loader: DataLoader (no shuffle) yielding (batch,) of (B, W, F).
        device: torch.device.

    Returns:
        errors: np.ndarray of shape (N,) — one scalar error per window.
    """
    model.eval()
    all_errors = []

    for (batch,) in loader:
        batch = batch.to(device)            # (B, W, F)
        x_hat = model(batch)                # (B, W, F)
        # Per-window MSE averaged over W and F
        error = ((batch - x_hat) ** 2).mean(dim=[1, 2])   # (B,)
        all_errors.append(error.cpu().numpy())

    errors = np.concatenate(all_errors, axis=0)   # (N,)
    print(f"  [compute_errors_ae]  errors shape: {errors.shape}  "
          f"min={errors.min():.6f}  max={errors.max():.6f}  "
          f"mean={errors.mean():.6f}  median={np.median(errors):.6f}")
    return errors


@torch.no_grad()
def compute_reconstruction_errors_usad(model: USAD,
                                       loader: DataLoader,
                                       device: torch.device,
                                       alpha: float = 0.1,
                                       beta:  float = 0.9) -> np.ndarray:
    """
    Compute per-window USAD anomaly scores.

    score_i = α * ||x - AE1(x)||² + β * ||x - AE2(AE1(x))||²

    Args:
        model : USAD instance.
        loader: DataLoader yielding (batch,) of (B, W, F).
                Windows are flattened internally.
        device: torch.device.
        alpha : Weight for AE1 error (default 0.1).
        beta  : Weight for AE2 error (default 0.9).

    Returns:
        scores: np.ndarray of shape (N,).
    """
    model.eval()
    all_scores = []

    for (batch,) in loader:
        batch = batch.to(device)                # (B, W, F)
        B, W, F = batch.shape
        x_flat = batch.view(B, W * F)           # (B, W*F)

        x_hat1, x_hat2 = model(x_flat)          # both (B, W*F)
        scores = USAD.anomaly_score(x_flat, x_hat1, x_hat2, alpha, beta)
        all_scores.append(scores.cpu().numpy())

    scores = np.concatenate(all_scores, axis=0)   # (N,)
    print(f"  [compute_errors_usad] scores shape: {scores.shape}  "
          f"min={scores.min():.6f}  max={scores.max():.6f}  "
          f"mean={scores.mean():.6f}  median={np.median(scores):.6f}")
    return scores


# ─────────────────────────────────────────────────────────────────────────────
# Threshold selection
# ─────────────────────────────────────────────────────────────────────────────

def compute_threshold(errors: np.ndarray,
                      method: str = "percentile",
                      percentile: float = 95.0,
                      n_sigma: float = 3.0) -> float:
    """
    Compute an anomaly threshold from the error distribution.

    Methods:
      "percentile" : threshold = percentile-th quantile of errors.
      "sigma"      : threshold = mean + n_sigma * std.

    Args:
        errors    : np.ndarray of shape (N,) — anomaly scores.
        method    : "percentile" or "sigma".
        percentile: Quantile value (used when method="percentile").
        n_sigma   : Multiplier for std (used when method="sigma").

    Returns:
        threshold: float scalar.
    """
    if method == "percentile":
        threshold = float(np.percentile(errors, percentile))
        print(f"  [threshold] method=percentile({percentile})  threshold={threshold:.6f}")
    elif method == "sigma":
        threshold = float(errors.mean() + n_sigma * errors.std())
        print(f"  [threshold] method=sigma({n_sigma})  "
              f"mean={errors.mean():.6f}  std={errors.std():.6f}  threshold={threshold:.6f}")
    else:
        raise ValueError(f"Unknown threshold method: {method!r}. "
                         f"Choose 'percentile' or 'sigma'.")
    return threshold


def compute_best_f1_threshold(errors: np.ndarray,
                               y_true: np.ndarray,
                               n_candidates: int = 200) -> float:
    """
    Search over percentile thresholds to find the one with the best F1-score.

    NOTE: This uses ground-truth labels, so it is an *oracle* upper bound.
    Useful for comparison, not for true unsupervised deployment.

    Args:
        errors       : np.ndarray of shape (N,) — anomaly scores.
        y_true       : np.ndarray of shape (N,) — ground-truth labels.
        n_candidates : Number of percentiles to try.

    Returns:
        best_threshold: float — threshold that maximises F1.
    """
    best_f1 = 0.0
    best_threshold = 0.0
    best_pct = 0.0

    for pct in np.linspace(70, 99.9, n_candidates):
        threshold = float(np.percentile(errors, pct))
        y_pred = (errors > threshold).astype(np.int32)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
            best_pct = pct

    print(f"  [best_f1_threshold] best percentile={best_pct:.1f}  "
          f"threshold={best_threshold:.6f}  oracle F1={best_f1:.4f}")
    return best_threshold


# ─────────────────────────────────────────────────────────────────────────────
# Binary prediction
# ─────────────────────────────────────────────────────────────────────────────

def predict_anomalies(errors: np.ndarray,
                      threshold: float) -> np.ndarray:
    """
    Convert anomaly scores to binary predictions.

    y_pred[i] = 1 if errors[i] > threshold else 0

    Args:
        errors   : np.ndarray of shape (N,).
        threshold: Float scalar.

    Returns:
        y_pred: np.ndarray of shape (N,), dtype int32.
    """
    y_pred = (errors > threshold).astype(np.int32)
    print(f"  [predict] threshold={threshold:.6f}  "
          f"predicted anomalies: {y_pred.sum()} / {len(y_pred)}  "
          f"({100*y_pred.mean():.2f}%)")
    return y_pred


# ─────────────────────────────────────────────────────────────────────────────
# Point-Adjust (standard metric for SMD / OmniAnomaly evaluation)
# ─────────────────────────────────────────────────────────────────────────────

def point_adjust_predictions(y_true: np.ndarray,
                              y_pred: np.ndarray) -> np.ndarray:
    """
    Apply point-adjust to predictions (OmniAnomaly / USAD paper standard).

    For each contiguous anomaly SEGMENT in y_true:
      if ANY point in the segment is predicted as anomaly in y_pred,
      then ALL points in that segment are set to 1 in the adjusted y_pred.

    This gives credit for detecting an anomaly event even if not every
    individual timestep in the event is flagged.

    Args:
        y_true : np.ndarray (N,) — ground-truth 0/1 labels.
        y_pred : np.ndarray (N,) — raw predicted 0/1 labels.

    Returns:
        y_pred_adj : np.ndarray (N,) — point-adjusted predictions.
    """
    y_pred_adj = y_pred.copy()

    # Find contiguous anomaly segments in y_true
    segments = []
    in_segment = False
    start = 0

    for i in range(len(y_true)):
        if y_true[i] == 1 and not in_segment:
            in_segment = True
            start = i
        elif y_true[i] == 0 and in_segment:
            segments.append((start, i))
            in_segment = False
    if in_segment:
        segments.append((start, len(y_true)))

    # For each segment: if any prediction is 1, credit all as detected
    detected = 0
    total_seg = len(segments)
    adjusted_count = 0

    for s, e in segments:
        if y_pred_adj[s:e].any():
            before = int(y_pred_adj[s:e].sum())
            y_pred_adj[s:e] = 1
            adjusted_count += (e - s) - before
            detected += 1

    print(f"  [point_adjust] {total_seg} anomaly segments  "
          f"| {detected} detected  "
          f"| {adjusted_count} additional points credited")
    return y_pred_adj


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation metrics
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(y_true: np.ndarray,
             y_pred: np.ndarray) -> dict:
    """
    Compute Precision, Recall, F1 — both standard and point-adjusted.

    Args:
        y_true: Ground-truth window-level labels (N,).
        y_pred: Predicted binary labels (N,).

    Returns:
        dict with keys:
          precision, recall, f1           — standard metrics
          pa_precision, pa_recall, pa_f1  — point-adjusted metrics
    """
    # ── Standard metrics ──────────────────────────────────────────────────────
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall    = recall_score(   y_true, y_pred, zero_division=0)
    f1        = f1_score(       y_true, y_pred, zero_division=0)

    print(f"  [evaluate] Standard   — Precision={precision:.4f}  "
          f"Recall={recall:.4f}  F1={f1:.4f}")

    # ── Point-adjusted metrics ────────────────────────────────────────────────
    y_pred_pa    = point_adjust_predictions(y_true, y_pred)
    pa_precision = precision_score(y_true, y_pred_pa, zero_division=0)
    pa_recall    = recall_score(   y_true, y_pred_pa, zero_division=0)
    pa_f1        = f1_score(       y_true, y_pred_pa, zero_division=0)

    print(f"  [evaluate] Pt-Adjust  — Precision={pa_precision:.4f}  "
          f"Recall={pa_recall:.4f}  F1={pa_f1:.4f}")

    return {
        "precision": precision, "recall": recall, "f1": f1,
        "pa_precision": pa_precision, "pa_recall": pa_recall, "pa_f1": pa_f1,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Full evaluation pipeline for one model
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(model_name: str,
                   model: nn.Module,
                   test_loader: DataLoader,
                   y_true: np.ndarray,
                   device: torch.device,
                   threshold_method: str = "percentile",
                   percentile: float = 95.0,
                   n_sigma: float = 3.0,
                   use_oracle_threshold: bool = False,
                   usad_alpha: float = 0.1,
                   usad_beta:  float = 0.9) -> dict:
    """
    End-to-end evaluation: score → threshold → predict → metrics.

    Returns both standard and point-adjusted metrics.

    Args:
        model_name       : String label for printing.
        model            : Trained model (LSTM, GRU, or USAD).
        test_loader      : DataLoader for test windows.
        y_true           : Window-level ground-truth labels (N,).
        device           : torch.device.
        threshold_method : "percentile" or "sigma".
        percentile       : Percentile for threshold (if method="percentile").
        n_sigma          : Sigma multiplier (if method="sigma").
        usad_alpha/beta  : Scoring weights for USAD.

    Returns:
        result dict with keys:
          errors, threshold, y_pred,
          precision, recall, f1,
          pa_precision, pa_recall, pa_f1
    """
    print(f"\n[evaluate_model] ── {model_name} ──────────────────────────")

    # 1. Compute anomaly scores
    if isinstance(model, USAD):
        errors = compute_reconstruction_errors_usad(
            model, test_loader, device, usad_alpha, usad_beta)
    else:
        errors = compute_reconstruction_errors_ae(model, test_loader, device)

    # 2. Compute threshold
    threshold = compute_threshold(errors, threshold_method, percentile, n_sigma)

    # 3. Also compute best-F1 threshold (oracle comparison)
    best_thresh = compute_best_f1_threshold(errors, y_true)

    # 4. Predict using the unsupervised threshold (or oracle if specified)
    eval_thresh = best_thresh if use_oracle_threshold else threshold
    if use_oracle_threshold:
        print(f"  [oracle] Overriding threshold to {best_thresh:.6f}")
        
    y_pred = predict_anomalies(errors, eval_thresh)

    # 5. Evaluate (standard + point-adjusted)
    metrics = evaluate(y_true, y_pred)

    return {
        "errors"        : errors,
        "threshold"     : eval_thresh,
        "base_threshold": threshold,
        "best_threshold": best_thresh,
        "y_pred"        : y_pred,
        **metrics
    }
