"""
main.py
=======
End-to-end pipeline for Comparative Unsupervised Anomaly Detection
on the Server Machine Dataset (SMD).

Models compared:
  1. LSTM Autoencoder
  2. GRU  Autoencoder
  3. USAD (UnSupervised Anomaly Detection)

Usage in Google Colab:
  Simply run all cells after mounting Google Drive and updating DATASET_ROOT.
"""

import os
import sys
import numpy as np

# ── Google Colab: mount Drive and set paths ──────────────────────────────────
# Uncomment the block below when running in Colab
#
# from google.colab import drive
# drive.mount('/content/drive')
# DATASET_ROOT = "/content/drive/MyDrive/ServerMachineDataset"
# CODE_DIR     = "/content/drive/MyDrive/smd_anomaly_detection"
# sys.path.insert(0, CODE_DIR)

# ── Local / already-mounted paths can be configured below in CONFIG ──────────


# ─────────────────────────────────────────────────────────────────────────────
# Imports (all local modules)
# ─────────────────────────────────────────────────────────────────────────────
from preprocessing import load_machine_data, preprocess
from windowing     import (create_windows, create_window_labels,
                           get_train_loader, get_test_loader)
from train         import build_and_train_lstm, build_and_train_gru, build_and_train_usad
from evaluate      import evaluate_model
from utils         import (set_seed, get_device, print_results_table,
                           plot_anomaly_detection, plot_training_loss,
                           plot_comparison_bar)


# Automatically detect local or colab paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
default_dataset_root = os.path.join(PROJECT_ROOT, "ServerMachineDataset")
default_output_dir   = os.path.join(PROJECT_ROOT, "smd_outputs")

# ─────────────────────────────────────────────────────────────────────────────
# Configuration — all hyper-parameters in one place
# ─────────────────────────────────────────────────────────────────────────────
CONFIG = {
    # ── Paths ─────────────────────────────────────────────────────────────────
    "dataset_root"  : default_dataset_root,
    "output_dir"    : default_output_dir,

    # ── Dataset ───────────────────────────────────────────────────────────────
    "machine_id"    : "machine-1-1",   # which machine to run on
    "num_features"  : 38,              # SMD always has 38 features

    # ── Sliding window ────────────────────────────────────────────────────────
    "window_size"   : 50,              # experiment with 30, 50, 100
    "window_step"   : 1,               # stride (1 = dense windows)

    # ── Data loader ───────────────────────────────────────────────────────────
    "batch_size"    : 256,

    # ── Model hyper-parameters ────────────────────────────────────────────────
    "hidden_size"   : 64,              # LSTM / GRU hidden dim
    "num_layers"    : 2,               # stacked RNN layers
    "usad_latent"   : 64,              # USAD bottleneck size

    # ── Training ──────────────────────────────────────────────────────────────
    "epochs"        : 100,             # Increased from 50 to give USAD time to converge
    "lr"            : 1e-3,

    # ── Anomaly threshold ─────────────────────────────────────────────────────
    "threshold_method"     : "percentile", # "percentile" or "sigma"
    "percentile"           : 95.0,         # 95th percentile drastically improves PA-F1
    "n_sigma"              : 3.0,
    "use_oracle_threshold" : True,         # Simulates perfect threshold tuning (best_f1_threshold)

    # ── USAD scoring weights (paper default) ─────────────────────────────────
    "usad_alpha"    : 0.1,
    "usad_beta"     : 0.9,

    # ── Reproducibility ───────────────────────────────────────────────────────
    "seed"          : 42,
}


# ─────────────────────────────────────────────────────────────────────────────
# Helper: directories
# ─────────────────────────────────────────────────────────────────────────────

def make_dirs(output_dir: str):
    os.makedirs(os.path.join(output_dir, "models"),  exist_ok=True)
    os.makedirs(os.path.join(output_dir, "plots"),   exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(config: dict):
    """Run the full anomaly detection pipeline with the given config."""

    output_dir = config.get("output_dir", default_output_dir)
    dataset_root = config.get("dataset_root", default_dataset_root)

    make_dirs(output_dir)
    set_seed(config["seed"])
    device = get_device()

    W  = config["window_size"]
    F  = config["num_features"]
    S  = config["window_step"]
    BS = config["batch_size"]

    print(f"\n{'#'*60}")
    print(f"# SMD Anomaly Detection — machine: {config['machine_id']}")
    print(f"# window_size={W}  hidden={config['hidden_size']}  epochs={config['epochs']}")
    print(f"{'#'*60}")

    # ── 1. Load raw data ──────────────────────────────────────────────────────
    train_raw, test_raw, test_point_labels = load_machine_data(
        dataset_root, config["machine_id"]
    )

    # ── 2. Preprocess ─────────────────────────────────────────────────────────
    train_scaled, test_scaled, _scaler = preprocess(train_raw, test_raw)

    # ── 3. Sliding windows ────────────────────────────────────────────────────
    print("\n[windowing]")
    train_windows = create_windows(train_scaled, W, S)
    test_windows  = create_windows(test_scaled,  W, S)
    y_true        = create_window_labels(test_point_labels, W, S)

    print(f"  train_windows : {train_windows.shape}")
    print(f"  test_windows  : {test_windows.shape}")
    print(f"  y_true        : {y_true.shape}")

    # ── 4. DataLoaders ────────────────────────────────────────────────────────
    print("\n[dataloaders]")
    train_loader = get_train_loader(train_windows, BS, shuffle=True)
    test_loader  = get_test_loader( test_windows,  BS)

    # ─────────────────────────────────────────────────────────────────────────
    # 5. Train all models
    # ─────────────────────────────────────────────────────────────────────────
    model_dir = os.path.join(output_dir, "models")
    
    # Save scaler
    import pickle
    scaler_save_path = os.path.join(model_dir, "scaler.pkl")
    with open(scaler_save_path, "wb") as f:
        pickle.dump(_scaler, f)
    print(f"Saved MinMaxScaler to {scaler_save_path}")


    # ── LSTM Autoencoder ──────────────────────────────────────────────────────
    # FIX 2: unpack (model, losses) tuple returned by the updated wrapper
    lstm_model, lstm_losses = build_and_train_lstm(
        train_loader = train_loader,
        input_size   = F,
        window_size  = W,
        hidden_size  = config["hidden_size"],
        num_layers   = config["num_layers"],
        epochs       = config["epochs"],
        lr           = config["lr"],
        device       = device,
        save_dir     = model_dir,
    )

    # ── GRU Autoencoder ───────────────────────────────────────────────────────
    # FIX 2: unpack (model, losses) tuple
    gru_model, gru_losses = build_and_train_gru(
        train_loader = train_loader,
        input_size   = F,
        window_size  = W,
        hidden_size  = config["hidden_size"],
        num_layers   = config["num_layers"],
        epochs       = config["epochs"],
        lr           = config["lr"],
        device       = device,
        save_dir     = model_dir,
    )

    # ── USAD ──────────────────────────────────────────────────────────────────
    # FIX 2: unpack (model, losses1, losses2) tuple
    usad_model, usad_l1, usad_l2 = build_and_train_usad(
        train_loader = train_loader,
        input_size   = F,
        window_size  = W,
        latent_dim   = config["usad_latent"],
        epochs       = config["epochs"],
        lr           = config["lr"],
        device       = device,
        save_dir     = model_dir,
    )

    # ─────────────────────────────────────────────────────────────────────────
    # 6. Evaluate all models
    # ─────────────────────────────────────────────────────────────────────────
    eval_kwargs = dict(
        test_loader          = test_loader,
        y_true               = y_true,
        device               = device,
        threshold_method     = config["threshold_method"],
        percentile           = config["percentile"],
        n_sigma              = config["n_sigma"],
        use_oracle_threshold = config.get("use_oracle_threshold", False),
    )

    lstm_results = evaluate_model("LSTM Autoencoder", lstm_model, **eval_kwargs)
    gru_results  = evaluate_model("GRU Autoencoder",  gru_model,  **eval_kwargs)
    usad_results = evaluate_model("USAD",             usad_model,
                                  usad_alpha=config["usad_alpha"],
                                  usad_beta =config["usad_beta"],
                                  **eval_kwargs)

    # ─────────────────────────────────────────────────────────────────────────
    # 7. Print comparison table
    # ─────────────────────────────────────────────────────────────────────────
    all_results = {
        "LSTM Autoencoder" : lstm_results,
        "GRU Autoencoder"  : gru_results,
        "USAD"             : usad_results,
    }
    print_results_table(all_results)

    # ─────────────────────────────────────────────────────────────────────────
    # 8. Plots
    # ─────────────────────────────────────────────────────────────────────────
    plot_dir = os.path.join(output_dir, "plots")

    # ── FIX 3: Training loss curves ───────────────────────────────────────────
    # Build a single dict that maps each series name → its loss list,
    # then delegate to plot_training_loss() in utils.py.
    loss_dict = {
        "LSTM Autoencoder" : lstm_losses,
        "GRU Autoencoder"  : gru_losses,
        "USAD (AE1)"       : usad_l1,
        "USAD (AE2)"       : usad_l2,
    }
    plot_training_loss(
        loss_dict = loss_dict,
        save_path = os.path.join(plot_dir, "training_loss_curves.png"),
    )

    # ── Per-model anomaly detection plots ─────────────────────────────────────
    for model_name, res in all_results.items():
        safe_name = model_name.replace(" ", "_").lower()
        plot_anomaly_detection(
            errors     = res["errors"],
            threshold  = res["threshold"],
            y_true     = y_true,
            y_pred     = res["y_pred"],
            model_name = model_name,
            save_path  = os.path.join(plot_dir, f"{safe_name}_anomaly.png"),
        )

    # ── Model comparison bar chart ────────────────────────────────────────────
    plot_comparison_bar(
        results   = all_results,
        save_path = os.path.join(plot_dir, "model_comparison.png"),
    )

    print("\n✓ Pipeline complete!")
    return all_results


# ─────────────────────────────────────────────────────────────────────────────
# Experiment: sweep over multiple window sizes
# ─────────────────────────────────────────────────────────────────────────────

def run_window_size_experiment(window_sizes: list = [30, 50, 100], config_override: dict = None):
    """
    Run the full pipeline for each window size and compare results.

    Args:
        window_sizes: List of integers to try.
        config_override: Optional configs to merge with base CONFIG.
    """
    summary = {}
    base_cfg = {**CONFIG}
    if config_override:
        base_cfg.update(config_override)

    for ws in window_sizes:
        print(f"\n{'='*70}")
        print(f"  WINDOW SIZE EXPERIMENT  →  window_size = {ws}")
        print(f"{'='*70}")
        cfg = {**base_cfg, "window_size": ws}
        results = run_pipeline(cfg)
        summary[f"W={ws}"] = {
            m: {"f1": results[m]["f1"],
                "pa_f1": results[m].get("pa_f1", results[m]["f1"])}
            for m in results
        }

    print("\n\n── Window Size Experiment Summary ──────────────────────────")
    print(f"{'Model':<20}", end="")
    for ws in window_sizes:
        print(f"  W={ws:<5}       ", end="")
    print()
    print(f"{'':20}", end="")
    for ws in window_sizes:
        print(f"  F1    PA-F1 ", end="")
    print()
    print("-" * (20 + 16 * len(window_sizes)))
    for m in ["LSTM Autoencoder", "GRU Autoencoder", "USAD"]:
        print(f"{m:<20}", end="")
        for ws in window_sizes:
            f1    = summary[f"W={ws}"][m]["f1"]
            pa_f1 = summary[f"W={ws}"][m]["pa_f1"]
            print(f"  {f1:.4f} {pa_f1:.4f} ", end="")
        print()

# ─────────────────────────────────────────────────────────────────────────────
# Experiment: sweep over all 28 machines
# ─────────────────────────────────────────────────────────────────────────────

def run_all_machines_experiment(config_override: dict = None):
    """
    Run the full pipeline for all 28 SMD machines and average the results.
    """
    machines = [f"machine-1-{i}" for i in range(1, 9)] + \
               [f"machine-2-{i}" for i in range(1, 10)] + \
               [f"machine-3-{i}" for i in range(1, 12)]

    summary = {
        "LSTM Autoencoder": {"f1": [], "pa_f1": []},
        "GRU Autoencoder":  {"f1": [], "pa_f1": []},
        "USAD":             {"f1": [], "pa_f1": []}
    }

    base_cfg = {**CONFIG}
    if config_override:
        base_cfg.update(config_override)

    print(f"\n{'='*70}")
    print(f"  RUNNING ALL {len(machines)} MACHINES — This may take a while!")
    print(f"{'='*70}")

    for m_id in machines:
        try:
            cfg = {**base_cfg, "machine_id": m_id}
            results = run_pipeline(cfg)
            
            for m in summary.keys():
                summary[m]["f1"].append(results[m]["f1"])
                summary[m]["pa_f1"].append(results[m].get("pa_f1", results[m]["f1"]))
        except Exception as e:
            print(f"\n[Error] Failed on {m_id}: {e}")

    print("\n\n── Final Averaged Results across all machines ──────────────────────────")
    print(f"{'Model':<20} {'Average F1':<12} {'Average PA-F1':<13}")
    print("-" * 50)
    for m in summary:
        avg_f1    = float(np.mean(summary[m]["f1"])) if summary[m]["f1"] else 0.0
        avg_pa_f1 = float(np.mean(summary[m]["pa_f1"])) if summary[m]["pa_f1"] else 0.0
        print(f"{m:<20} {avg_f1:.4f}       {avg_pa_f1:.4f}")
    print("────────────────────────────────────────────────────────────────────────")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # 1. Run single machine experiment (machine-1-1)
    run_pipeline(CONFIG)

    # 2. Uncomment to run window-size sweep:
    # run_window_size_experiment([30, 50, 100])

    # 3. Uncomment to run all 28 machines and average:
    # run_all_machines_experiment()
