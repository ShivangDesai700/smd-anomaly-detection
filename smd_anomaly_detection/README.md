# SMD Anomaly Detection — Setup & Usage Guide

## Project Structure

```
smd_anomaly_detection/
├── preprocessing.py          # Data loading + MinMax normalization
├── windowing.py              # Sliding windows + window-level labels
├── train.py                  # Training loops (LSTM, GRU, USAD)
├── evaluate.py               # Scoring, thresholding, metrics
├── utils.py                  # Seed, device, plotting, table
├── main.py                   # Full pipeline runner
├── SMD_Anomaly_Detection.ipynb  # Colab notebook (recommended entry point)
└── models/
    ├── __init__.py
    ├── lstm_autoencoder.py   # LSTM Seq2Seq Autoencoder
    ├── gru_autoencoder.py    # GRU Seq2Seq Autoencoder
    └── usad.py               # USAD (two-AE adversarial model)
```

---

## Google Drive Setup

1. **Upload the dataset** to your Drive so the path is:
   ```
   MyDrive/ServerMachineDataset/
       train/        machine-1-1.txt  machine-1-2.txt  ...
       test/         machine-1-1.txt  machine-1-2.txt  ...
       test_label/   machine-1-1.txt  machine-1-2.txt  ...
   ```

2. **Upload this code folder** to:
   ```
   MyDrive/smd_anomaly_detection/
   ```

3. **Open** `SMD_Anomaly_Detection.ipynb` in Google Colab.

4. **Update** `CODE_SRC` and `DATASET_ROOT` in Step 1 of the notebook if your paths differ.

5. **Enable GPU**: Runtime → Change runtime type → GPU (T4 recommended).

6. **Run all cells** in order.

---

## Dataset File Formats

| Folder         | Format                               | Shape per machine         |
|----------------|--------------------------------------|---------------------------|
| `train/`       | CSV-like, 38 comma-separated floats  | (T_train, 38)             |
| `test/`        | Same format                          | (T_test,  38)             |
| `test_label/`  | One integer (0 or 1) per line        | (T_test,)                 |

---

## Key Configuration (in `main.py` and the notebook)

| Parameter         | Default | Description                                 |
|-------------------|---------|---------------------------------------------|
| `machine_id`      | machine-1-1 | Which machine to run on               |
| `window_size`     | 50      | Sliding window length (try 30, 50, 100)     |
| `hidden_size`     | 64      | LSTM/GRU hidden dimension                   |
| `num_layers`      | 2       | Stacked RNN layers                          |
| `usad_latent`     | 40      | USAD bottleneck size                        |
| `epochs`          | 50      | Training epochs                             |
| `lr`              | 1e-3    | Adam learning rate                          |
| `threshold_method`| percentile | "percentile" or "sigma"               |
| `percentile`      | 95.0    | Percentile for threshold (if method=percentile) |
| `n_sigma`         | 3.0     | Mean + n*std for threshold (if method=sigma)|

---

## Expected Outputs

After running, `MyDrive/smd_outputs/` will contain:

```
smd_outputs/
├── models/
│   ├── lstm_autoencoder.pt
│   ├── gru_autoencoder.pt
│   └── usad.pt
└── plots/
    ├── lstm_autoencoder_anomaly.png
    ├── gru_autoencoder_anomaly.png
    ├── usad_anomaly.png
    └── model_comparison.png
```

And the console will print a table like:

```
┌──────────────────────┬───────────┬────────┬──────────┐
│ Model                │ Precision │ Recall │ F1-Score │
├──────────────────────┼───────────┼────────┼──────────┤
│ LSTM Autoencoder     │   0.XXXX  │ 0.XXXX │  0.XXXX  │
│ GRU Autoencoder      │   0.XXXX  │ 0.XXXX │  0.XXXX  │
│ USAD                 │   0.XXXX  │ 0.XXXX │  0.XXXX  │
└──────────────────────┴───────────┴────────┴──────────┘
```

---

## No Data Leakage Guarantee

- `MinMaxScaler` is fitted **only** on training data.
- Test data is transformed with the training scaler.
- Labels are **never** seen during training — only during evaluation.

---

## Window Size Experiment

In the notebook, uncomment Step 8 to run:
```python
run_window_size_experiment([30, 50, 100])
```
This prints an F1 comparison table across window sizes for all three models.
