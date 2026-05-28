"""
windowing.py
============
Creates fixed-length sliding windows from multivariate time-series data
and converts point-wise labels to window-level labels.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


# ─────────────────────────────────────────────────────────────────────────────
# Sliding window creation
# ─────────────────────────────────────────────────────────────────────────────

def create_windows(data: np.ndarray,
                   window_size: int,
                   step: int = 1) -> np.ndarray:
    """
    Convert a time-series array into overlapping fixed-length windows.

    Args:
        data       : np.ndarray of shape (T, F)  — T timesteps, F features.
        window_size: Number of timesteps per window.
        step       : Stride between consecutive windows (default=1 for dense).

    Returns:
        windows : np.ndarray of shape (N, window_size, F)
                  where N = (T - window_size) // step + 1
    """
    T, F = data.shape
    indices = range(0, T - window_size + 1, step)
    windows = np.stack([data[i : i + window_size] for i in indices], axis=0)

    print(f"  [create_windows] input shape: ({T}, {F})  "
          f"window_size={window_size}  step={step}  "
          f"→ output shape: {windows.shape}")
    return windows.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Window-level label creation
# ─────────────────────────────────────────────────────────────────────────────

def create_window_labels(labels: np.ndarray,
                         window_size: int,
                         step: int = 1) -> np.ndarray:
    """
    Convert point-wise binary labels to window-level labels.

    Rule: a window is labelled ANOMALY (1) if ANY timestep inside it is anomalous.

    Args:
        labels     : np.ndarray of shape (T,) — point-wise 0/1 labels.
        window_size: Number of timesteps per window.
        step       : Same stride used for create_windows.

    Returns:
        window_labels : np.ndarray of shape (N,) — 0 or 1.
    """
    T = len(labels)
    indices = range(0, T - window_size + 1, step)
    window_labels = np.array(
        [int(labels[i : i + window_size].max()) for i in indices],
        dtype=np.int32
    )

    anomaly_ratio = window_labels.mean()
    print(f"  [create_window_labels] point labels: {T}  "
          f"window_size={window_size}  step={step}  "
          f"→ window labels: {window_labels.shape}  "
          f"anomaly ratio: {anomaly_ratio:.4f}")
    return window_labels


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factories
# ─────────────────────────────────────────────────────────────────────────────

def get_train_loader(train_windows: np.ndarray,
                     batch_size: int,
                     shuffle: bool = True) -> DataLoader:
    """
    Create a PyTorch DataLoader for the training windows.

    NOTE: Labels are NOT included — training is fully unsupervised.

    Args:
        train_windows: np.ndarray of shape (N, window_size, F).
        batch_size   : Mini-batch size.
        shuffle      : Whether to shuffle each epoch.

    Returns:
        DataLoader that yields batches of shape (batch_size, window_size, F).
    """
    tensor = torch.tensor(train_windows, dtype=torch.float32)
    dataset = TensorDataset(tensor)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    print(f"  [get_train_loader] {len(dataset)} windows  "
          f"batch_size={batch_size}  batches/epoch={len(loader)}")
    return loader


def get_test_loader(test_windows: np.ndarray,
                    batch_size: int) -> DataLoader:
    """
    Create a PyTorch DataLoader for the test windows (no shuffle).

    Args:
        test_windows: np.ndarray of shape (N, window_size, F).
        batch_size  : Mini-batch size.

    Returns:
        DataLoader that yields batches of shape (batch_size, window_size, F).
    """
    tensor = torch.tensor(test_windows, dtype=torch.float32)
    dataset = TensorDataset(tensor)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    print(f"  [get_test_loader]  {len(dataset)} windows  "
          f"batch_size={batch_size}  batches={len(loader)}")
    return loader
