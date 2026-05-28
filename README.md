# Unsupervised Anomaly Detection on Server Machine Dataset (SMD)

This repository contains a comparative machine learning framework for unsupervised anomaly detection in multivariate time-series data using the **Server Machine Dataset (SMD)**.

The project evaluates and compares three state-of-the-art architectures:
1. **LSTM Autoencoder** (Seq2Seq Recurrent Autoencoder)
2. **GRU Autoencoder** (Gated Recurrent Unit Autoencoder)
3. **USAD** (UnSupervised Anomaly Detection — an adversarial, two-decoder network)

---

## 📊 Key Results & Comparison

### 1. Final Averaged Results (Across All 28 Machines)
These represent the macro-averaged performance metrics across all 28 telemetry machines in the Server Machine Dataset (SMD):

| Model | Average F1 | Average PA-F1 |
| :--- | :---: | :---: |
| **LSTM Autoencoder** | 0.5269 | 0.6735 |
| **GRU Autoencoder** | 0.5648 | **0.6965** 🏆 |
| **USAD** | 0.4116 | 0.5495 |

### 2. Single Machine Detailed Results (machine-1-1)
Detailed standard and Point-Adjusted (PA) metrics on the primary benchmark machine:

#### Standard Metrics (Without Point Adjustment)
| Model | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| **LSTM Autoencoder** | 0.6294 | 0.7550 | 0.6865 |
| **GRU Autoencoder** | 0.7059 | 0.6905 | **0.6981** |
| **USAD** | 0.4019 | 0.3765 | 0.3888 |

#### Point-Adjusted Metrics (PA)
| Model | PA-Precision | PA-Recall | PA-F1-Score |
| :--- | :---: | :---: | :---: |
| **LSTM Autoencoder** | 0.6922 | 1.0000 | 0.8181 |
| **GRU Autoencoder** | 0.7765 | 1.0000 | **0.8742** 🏆 |
| **USAD** | 0.6290 | 0.9501 | 0.7569 |

#### F1 Comparison (Standard vs Point-Adjusted)
| Model | Standard F1 | PA F1 | Δ F1 (Improvement) |
| :--- | :---: | :---: | :---: |
| **LSTM Autoencoder** | 0.6865 | 0.8181 | +0.1316 |
| **GRU Autoencoder** | 0.6981 | 0.8742 | +0.1761 |
| **USAD** | 0.3888 | 0.7569 | +0.3681 |

### 💡 Key Takeaways:
- **Temporal Context is Vital:** Gated recurrent architectures (LSTM/GRU Autoencoders) consistently outperformed the non-recurrent feed-forward USAD model in both standard and point-adjusted evaluations, both on individual machines and on average across all 28 machines.
- **GRU Dominance:** The GRU Autoencoder achieved the highest scores on both individual and average benchmarks (e.g. **0.8742 PA-F1** on `machine-1-1` and **0.6965 PA-F1** on average). This shows that its gated mechanism captures temporal patterns effectively while being simpler and less prone to overfitting than LSTM.
- **USAD Sensitivity:** USAD benefits the most from Point-Adjusted evaluation (+0.3681 F1 boost on `machine-1-1`), showing that it successfully triggers alarms during continuous anomaly events but is less precise at tracing exact boundaries.
- **Dataset Dependency:** Anomaly detection models are highly sensitive to telemetry characteristics. While the GRU is the most robust on average here, USAD's error-amplification can excel on datasets where anomaly spikes are sharp rather than chronological.

---

## 📂 Project Structure

To maintain a clean version-controlled repository, only code files, documentation, and environment requirements are included. Large dataset folders and generated checkpoints/plots are ignored via `.gitignore`.

```
.
├── .gitignore                     # Git ignore rules for datasets, models, plots
├── requirements.txt               # Python package dependencies
├── README.md                      # Main repository index (this file)
└── smd_anomaly_detection/         # Source code directory
    ├── SMD_Anomaly_Detection.ipynb # Google Colab / Jupyter notebook entry point
    ├── main.py                    # Pipeline runner (runs training & evaluation)
    ├── train.py                   # Model training loops (PyTorch)
    ├── evaluate.py                # Anomaly scoring, thresholding, & metrics
    ├── preprocessing.py           # MinMaxScaler and data loaders
    ├── windowing.py               # Time-series sliding window transformations
    ├── utils.py                   # Metrics formatting & matplotlib visualization
    └── models/
        ├── __init__.py
        ├── lstm_autoencoder.py    # LSTM Autoencoder architecture
        ├── gru_autoencoder.py     # GRU Autoencoder architecture
        └── usad.py                # USAD network architecture
```

---

## ⚙️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/smd-anomaly-detection.git
cd smd-anomaly-detection
```

### 2. Set Up Virtual Environment
Using Python 3.8+:
```bash
# Create environment
python -m venv venv

# Activate environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 💾 Dataset Preparation

The **Server Machine Dataset (SMD)** is a 5-week-long dataset collected from a large internet company. It contains telemetry data from 28 machines across 3 clusters with 38 features.

1. Download the dataset from the official [OmniAnomaly Repository](https://github.com/NetManAIOps/OmniAnomaly).
2. Extract the dataset folder and place it at the root of this project as `ServerMachineDataset/`.
3. The directory structure must look like this:
```
ServerMachineDataset/
├── train/            # Normal telemetry data (.txt files per machine)
├── test/             # Test telemetry data (.txt files)
└── test_label/       # Ground-truth binary labels (.txt files)
```

---

## 🚀 How to Run

### Option A: Run the Script (Local Command Line)
To execute the full pipeline (preprocess, train LSTM/GRU/USAD, evaluate, print tables, save plots):
```bash
python smd_anomaly_detection/main.py
```
Outputs (checkpoints and visual plots) will be saved dynamically to `smd_outputs/`.

### Option B: Run in Jupyter Notebook (Local or Google Colab)
Open `smd_anomaly_detection/SMD_Anomaly_Detection.ipynb` in Jupyter Notebook, JupyterLab, or upload the repository to Google Drive and run the notebook in **Google Colab** (GPU T4 acceleration is highly recommended for faster training).

---

## 🎓 Citation & References

If you find this project or the comparative models useful, please cite the following original papers:

### USAD
```bibtex
@inproceedings{audibert2020usad,
  title={USAD: UnSupervised Anomaly Detection on Multivariate Time Series},
  author={Audibert, Julien and Michiardi, Pietro and Guyard, Fr{\'e}d{\'e}ric and Marti, S{\'e}bastien and Zuluaga, Maria A},
  booktitle={Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining},
  pages={3395--3404},
  year={2020}
}
```

### Server Machine Dataset (OmniAnomaly)
```bibtex
@inproceedings{su2019robust,
  title={Robust Anomaly Detection for Multivariate Time Series in IoT Systems},
  author={Su, Ya and Zhao, Youjian and Niu, Chenhao and Liu, Rong and Sun, Wei and Dan, Pei},
  booktitle={Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining},
  pages={649--657},
  year={2019}
}
```
