"""
utils.py
========
Shared utilities:
  - Random seed setup
  - Device selection (GPU / CPU)
  - Results table printing (standard + point-adjusted)
  - Visualization (error curve + anomaly overlay, with outlier clipping)
  - Training loss curves
  - Model comparison bar chart
"""

import os
import random
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")           # headless backend — works in Colab & SSH
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility & device
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"[set_seed] Seed set to {seed}.")


def get_device() -> torch.device:
    """Return GPU device if available, else CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[get_device] Using device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}  "
              f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    return device


# ─────────────────────────────────────────────────────────────────────────────
# Pretty-print results tables
# ─────────────────────────────────────────────────────────────────────────────

def print_results_table(results: dict):
    """
    Print TWO formatted comparison tables:
      1. Standard metrics (Precision, Recall, F1)
      2. Point-Adjusted metrics (PA-Precision, PA-Recall, PA-F1)

    Args:
        results: dict mapping model_name (str) → metrics dict
                 Each metrics dict must have keys:
                   precision, recall, f1, pa_precision, pa_recall, pa_f1
    """
    # ── Table 1: Standard Metrics ─────────────────────────────────────────────
    col_w = [22, 11, 8, 10]
    sep_top = ("┌" + "┬".join("─" * w for w in col_w) + "┐")
    sep_mid = ("├" + "┼".join("─" * w for w in col_w) + "┤")
    sep_bot = ("└" + "┴".join("─" * w for w in col_w) + "┘")

    def row(cells, widths):
        return "│" + "│".join(
            f" {str(c):<{widths[i]-2}} " for i, c in enumerate(cells)
        ) + "│"

    print(f"\n  ── Standard Metrics ──")
    print(sep_top)
    print(row(["Model", "Precision", "Recall", "F1-Score"], col_w))
    print(sep_mid)
    for name, m in results.items():
        print(row([
            name,
            f"{m['precision']:.4f}",
            f"{m['recall']:.4f}",
            f"{m['f1']:.4f}",
        ], col_w))
    print(sep_bot)

    # ── Table 2: Point-Adjusted Metrics ───────────────────────────────────────
    has_pa = all("pa_f1" in m for m in results.values())
    if has_pa:
        print(f"\n  ── Point-Adjusted Metrics (PA) ──")
        print(sep_top)
        print(row(["Model", "PA-Prec", "PA-Rec", "PA-F1"], col_w))
        print(sep_mid)
        for name, m in results.items():
            print(row([
                name,
                f"{m['pa_precision']:.4f}",
                f"{m['pa_recall']:.4f}",
                f"{m['pa_f1']:.4f}",
            ], col_w))
        print(sep_bot)

    # ── Side-by-side comparison ───────────────────────────────────────────────
    if has_pa:
        print(f"\n  ── F1 Comparison (Standard vs Point-Adjusted) ──")
        col_w2 = [22, 10, 10, 10]
        sep_top2 = ("┌" + "┬".join("─" * w for w in col_w2) + "┐")
        sep_mid2 = ("├" + "┼".join("─" * w for w in col_w2) + "┤")
        sep_bot2 = ("└" + "┴".join("─" * w for w in col_w2) + "┘")

        print(sep_top2)
        print(row(["Model", "F1", "PA-F1", "Δ F1"], col_w2))
        print(sep_mid2)
        for name, m in results.items():
            delta = m["pa_f1"] - m["f1"]
            print(row([
                name,
                f"{m['f1']:.4f}",
                f"{m['pa_f1']:.4f}",
                f"+{delta:.4f}",
            ], col_w2))
        print(sep_bot2 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Visualization helpers
# ─────────────────────────────────────────────────────────────────────────────

def plot_anomaly_detection(errors: np.ndarray,
                           threshold: float,
                           y_true: np.ndarray,
                           y_pred: np.ndarray,
                           model_name: str,
                           save_path: str,
                           max_points: int = 3000):
    """
    Plot reconstruction error, threshold, true anomaly regions, and
    predicted anomaly regions for visual inspection.

    IMPROVED: Clips extreme outliers so the threshold line and error
    distribution are clearly visible. Shows both a zoomed view and
    annotates outlier statistics.

    Args:
        errors    : np.ndarray (N,) — per-window anomaly scores.
        threshold : Float — decision threshold.
        y_true    : np.ndarray (N,) — ground-truth window labels.
        y_pred    : np.ndarray (N,) — predicted window labels.
        model_name: Title prefix.
        save_path : Where to save the .png file.
        max_points: Downsample to this many points for readability.
    """
    N = len(errors)
    step = max(1, N // max_points)

    idx    = np.arange(N)[::step]
    e_plot = errors[::step]
    yt_plt = y_true[::step]
    yp_plt = y_pred[::step]

    # ── Compute a clip limit for better visualization ─────────────────────────
    # Use the 99.5th percentile or 5x the threshold (whichever is larger)
    clip_pct = float(np.percentile(errors, 99.5))
    clip_val = max(clip_pct, threshold * 5)
    n_outliers = int((errors > clip_val).sum())
    e_clipped = np.clip(e_plot, 0, clip_val)

    fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1.2, 1]})
    fig.suptitle(f"{model_name} — Anomaly Detection", fontsize=14, fontweight="bold")

    # ── Top panel: CLIPPED reconstruction error + threshold ───────────────────
    ax = axes[0]
    ax.plot(idx, e_clipped, color="steelblue", linewidth=0.8,
            label="Reconstruction Error")
    ax.axhline(threshold, color="crimson", linewidth=2,
               linestyle="--", label=f"Threshold ({threshold:.5f})")

    # Shade true anomaly regions in semi-transparent orange
    _shade_regions(ax, idx, yt_plt, color="orange", alpha=0.3, label="True Anomaly")

    ax.set_ylabel("Anomaly Score (MSE)")
    ax.set_ylim(bottom=0, top=clip_val * 1.05)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title(f"Reconstruction Error (clipped at {clip_val:.4f}, "
                 f"{n_outliers} outliers above)")
    ax.grid(True, alpha=0.3)

    # ── Middle panel: ZOOMED-IN near threshold ────────────────────────────────
    ax1 = axes[1]
    zoom_top = threshold * 3  # zoom to 3x the threshold
    e_zoomed = np.clip(e_plot, 0, zoom_top)

    ax1.plot(idx, e_zoomed, color="steelblue", linewidth=0.8,
             label="Reconstruction Error (zoomed)")
    ax1.axhline(threshold, color="crimson", linewidth=2,
                linestyle="--", label=f"Threshold ({threshold:.5f})")
    _shade_regions(ax1, idx, yt_plt, color="orange", alpha=0.2, label="True Anomaly")

    ax1.set_ylabel("Anomaly Score")
    ax1.set_ylim(bottom=0, top=zoom_top * 1.05)
    ax1.legend(loc="upper right", fontsize=9)
    ax1.set_title(f"Zoomed View (up to {zoom_top:.4f})")
    ax1.grid(True, alpha=0.3)

    # ── Bottom panel: true vs predicted labels ────────────────────────────────
    ax2 = axes[2]
    ax2.fill_between(idx, 0, yt_plt, alpha=0.6, color="orange",  label="True Anomaly")
    ax2.fill_between(idx, 0, yp_plt, alpha=0.5, color="crimson", label="Predicted Anomaly")
    ax2.set_xlabel("Window Index")
    ax2.set_ylabel("Anomaly (0/1)")
    ax2.set_yticks([0, 1])
    ax2.legend(loc="upper right", fontsize=9)
    ax2.set_title("True vs. Predicted Anomalies")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [plot] Saved anomaly detection plot → {save_path}")


def _shade_regions(ax, idx, binary, color, alpha, label):
    """Helper to shade contiguous anomaly regions on an axes."""
    in_region = False
    start = None
    added_label = False
    for i, val in zip(idx, binary):
        if val == 1 and not in_region:
            in_region = True
            start = i
        elif val == 0 and in_region:
            lbl = label if not added_label else None
            ax.axvspan(start, i, alpha=alpha, color=color, label=lbl)
            added_label = True
            in_region = False
    if in_region:
        lbl = label if not added_label else None
        ax.axvspan(start, idx[-1], alpha=alpha, color=color, label=lbl)


def plot_training_loss(loss_dict: dict,
                       save_path: str):
    """
    Plot training loss curves for all models.

    Args:
        loss_dict : dict mapping model_name → list_of_losses
                    For USAD, pass {"USAD (AE1)": [...], "USAD (AE2)": [...]}.
        save_path : Where to save the .png.
    """
    plt.figure(figsize=(10, 5))
    for name, losses in loss_dict.items():
        plt.plot(range(1, len(losses) + 1), losses, label=name, linewidth=1.5)
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.title("Training Loss Curves")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [plot] Saved training loss curve → {save_path}")


def plot_comparison_bar(results: dict, save_path: str):
    """
    Bar chart comparing F1 and PA-F1 across all models.

    Args:
        results  : dict mapping model_name → {precision, recall, f1,
                                                pa_precision, pa_recall, pa_f1}.
        save_path: Where to save the .png.
    """
    models     = list(results.keys())
    has_pa     = all("pa_f1" in results[m] for m in models)

    precisions = [results[m]["precision"] for m in models]
    recalls    = [results[m]["recall"]    for m in models]
    f1s        = [results[m]["f1"]        for m in models]

    x = np.arange(len(models))

    if has_pa:
        pa_f1s = [results[m]["pa_f1"] for m in models]
        n_bars = 4
        w = 0.18
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(x - 1.5*w, precisions, w, label="Precision",  color="steelblue")
        ax.bar(x - 0.5*w, recalls,    w, label="Recall",     color="darkorange")
        ax.bar(x + 0.5*w, f1s,        w, label="F1-Score",   color="seagreen")
        ax.bar(x + 1.5*w, pa_f1s,     w, label="PA-F1",      color="mediumpurple")
    else:
        w = 0.25
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(x - w, precisions, w, label="Precision", color="steelblue")
        ax.bar(x,     recalls,    w, label="Recall",    color="darkorange")
        ax.bar(x + w, f1s,        w, label="F1-Score",  color="seagreen")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison — Precision / Recall / F1 / PA-F1")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    # Add value labels on bars
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7, padding=2)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  [plot] Saved comparison bar chart → {save_path}")
