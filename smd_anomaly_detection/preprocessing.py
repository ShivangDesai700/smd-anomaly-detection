"""
preprocessing.py
================
Handles all data loading and preprocessing for the SMD (Server Machine Dataset).

Dataset structure expected on Google Drive:
  ServerMachineDataset/
    train/            -> machine-X-Y.txt  (normal data, comma-separated, shape: T x 38)
    test/             -> machine-X-Y.txt  (data with anomalies, same format)
    test_label/       -> machine-X-Y.txt  (binary labels, one value per line: 0 or 1)
    interpretation_label/ -> machine-X-Y.txt  (range:feature annotations, NOT used in training)
"""

import os
import numpy as np
from sklearn.preprocessing import MinMaxScaler


# ─────────────────────────────────────────────────────────────────────────────
# Low-level file loaders
# ─────────────────────────────────────────────────────────────────────────────

def load_data_file(filepath: str) -> np.ndarray:
    """
    Load a comma-separated multivariate time-series file.

    Each row is one timestep; each column is one feature (38 features for SMD).

    Args:
        filepath: Absolute path to the .txt file.

    Returns:
        numpy array of shape (T, num_features), dtype float32.
    """
    data = np.loadtxt(filepath, delimiter=",", dtype=np.float32)
    print(f"  Loaded data   : {os.path.basename(filepath)}  ->  shape {data.shape}")
    return data


def load_label_file(filepath: str) -> np.ndarray:
    """
    Load a point-wise binary label file (one integer per line: 0 or 1).

    Args:
        filepath: Absolute path to the label .txt file.

    Returns:
        numpy array of shape (T,), dtype int32.
    """
    labels = np.loadtxt(filepath, dtype=np.int32)
    print(f"  Loaded labels : {os.path.basename(filepath)}  →  shape {labels.shape}  "
          f"| anomaly ratio: {labels.mean():.4f}")
    return labels


# ─────────────────────────────────────────────────────────────────────────────
# High-level dataset loader
# ─────────────────────────────────────────────────────────────────────────────

def load_machine_data(dataset_root: str, machine_id: str):
    """
    Load train data, test data, and test labels for one SMD machine.

    Args:
        dataset_root: Path to the 'ServerMachineDataset' folder.
        machine_id  : Machine name string, e.g. 'machine-1-1'.

    Returns:
        train_raw : np.ndarray  shape (T_train, 38)
        test_raw  : np.ndarray  shape (T_test,  38)
        test_labels: np.ndarray shape (T_test,)
    """
    train_path = os.path.join(dataset_root, "train",      f"{machine_id}.txt")
    test_path  = os.path.join(dataset_root, "test",       f"{machine_id}.txt")
    label_path = os.path.join(dataset_root, "test_label", f"{machine_id}.txt")

    print(f"\n[load_machine_data] Machine: {machine_id}")
    train_raw   = load_data_file(train_path)
    test_raw    = load_data_file(test_path)
    test_labels = load_label_file(label_path)

    # Sanity check: test data and labels must have the same number of timesteps
    assert len(test_raw) == len(test_labels), (
        f"Mismatch: test data has {len(test_raw)} rows but labels have {len(test_labels)} rows."
    )

    return train_raw, test_raw, test_labels


def load_multiple_machines(dataset_root: str, machine_ids: list):
    """
    Load and concatenate data from multiple machines.

    NOTE: Scaler is still fitted only on the combined training data.

    Args:
        dataset_root: Path to 'ServerMachineDataset'.
        machine_ids : List of machine id strings.

    Returns:
        train_raw, test_raw, test_labels  (concatenated along time axis)
    """
    all_train, all_test, all_labels = [], [], []

    for mid in machine_ids:
        tr, te, lb = load_machine_data(dataset_root, mid)
        all_train.append(tr)
        all_test.append(te)
        all_labels.append(lb)

    train_raw   = np.concatenate(all_train,  axis=0)
    test_raw    = np.concatenate(all_test,   axis=0)
    test_labels = np.concatenate(all_labels, axis=0)

    print(f"\n[load_multiple_machines] Combined shapes:")
    print(f"  train : {train_raw.shape}")
    print(f"  test  : {test_raw.shape}")
    print(f"  labels: {test_labels.shape}")

    return train_raw, test_raw, test_labels


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing (missing values + normalization)
# ─────────────────────────────────────────────────────────────────────────────

def handle_missing_values(data: np.ndarray) -> np.ndarray:
    """
    Replace NaN values with the column mean.

    Args:
        data: np.ndarray of shape (T, F).

    Returns:
        Cleaned np.ndarray of same shape.
    """
    nan_count = np.isnan(data).sum()
    if nan_count > 0:
        print(f"  [handle_missing_values] Found {nan_count} NaN values — filling with column mean.")
        col_means = np.nanmean(data, axis=0)
        inds = np.where(np.isnan(data))
        data[inds] = np.take(col_means, inds[1])
    else:
        print("  [handle_missing_values] No NaN values found.")
    return data


def fit_scaler(train_data: np.ndarray) -> MinMaxScaler:
    """
    Fit a MinMaxScaler on training data only.

    Args:
        train_data: shape (T_train, F)

    Returns:
        Fitted MinMaxScaler instance.
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train_data)
    print(f"  [fit_scaler] Scaler fitted on training data of shape {train_data.shape}.")
    return scaler


def apply_scaler(scaler: MinMaxScaler, data: np.ndarray) -> np.ndarray:
    """
    Apply a pre-fitted scaler to data (no data leakage).

    Args:
        scaler: A fitted MinMaxScaler.
        data  : shape (T, F)

    Returns:
        Scaled np.ndarray of same shape, dtype float32.
    """
    scaled = scaler.transform(data).astype(np.float32)
    print(f"  [apply_scaler] Scaled data shape: {scaled.shape}  "
          f"min={scaled.min():.4f}  max={scaled.max():.4f}")
    return scaled


def preprocess(train_raw: np.ndarray,
               test_raw: np.ndarray):
    """
    Full preprocessing pipeline:
      1. Handle missing values
      2. Fit scaler on train only
      3. Apply scaler to both train and test

    Args:
        train_raw: shape (T_train, F)
        test_raw : shape (T_test,  F)

    Returns:
        train_scaled : np.ndarray (T_train, F)
        test_scaled  : np.ndarray (T_test,  F)
        scaler       : fitted MinMaxScaler (can be reused for inverse transform)
    """
    print("\n[preprocess] Starting preprocessing ...")

    train_raw = handle_missing_values(train_raw.copy())
    test_raw  = handle_missing_values(test_raw.copy())

    scaler       = fit_scaler(train_raw)
    train_scaled = apply_scaler(scaler, train_raw)
    test_scaled  = apply_scaler(scaler, test_raw)

    print("[preprocess] Done.\n")
    return train_scaled, test_scaled, scaler
