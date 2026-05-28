import os
import sys
import pandas as pd
import numpy as np
from evidently.legacy.report import Report
from evidently.legacy.metric_preset import DataDriftPreset

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

def main():
    dataset_root = os.path.join(PROJECT_ROOT, "ServerMachineDataset")
    train_file = os.path.join(dataset_root, "train", "machine-1-1.txt")
    test_file = os.path.join(dataset_root, "test", "machine-1-1.txt")
    
    # Check if files exist, otherwise generate mock data for verification/CI
    if os.path.exists(train_file) and os.path.exists(test_file):
        print("[Monitor] Loading real machine telemetry data for drift detection...")
        try:
            ref_data = np.loadtxt(train_file, delimiter=",", dtype=np.float32)
            cur_data = np.loadtxt(test_file, delimiter=",", dtype=np.float32)
            # Use a subset of 1000 samples to keep report generation fast and lightweight
            ref_data = ref_data[:1000]
            cur_data = cur_data[:1000]
        except Exception as e:
            print(f"[Monitor] Error loading files: {e}. Falling back to mock data.")
            ref_data = np.random.normal(0, 1, size=(200, 38))
            cur_data = np.random.normal(0.5, 1.2, size=(200, 38))
    else:
        print("[Monitor] ServerMachineDataset files not found. Using mock telemetry data...")
        # Reference distribution: standard normal
        ref_data = np.random.normal(0.0, 1.0, size=(200, 38))
        # Current distribution: shifted mean and scaling (simulating drift)
        cur_data = np.random.normal(0.4, 1.3, size=(200, 38))
        
    # Convert arrays to pandas DataFrames with feature names
    columns = [f"sensor_{i}" for i in range(38)]
    df_ref = pd.DataFrame(ref_data, columns=columns)
    df_cur = pd.DataFrame(cur_data, columns=columns)
    
    print("[Monitor] Running Evidently AI Data Drift analysis...")
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=df_ref, current_data=df_cur)
    
    # Save the report HTML
    output_dir = os.path.join(PROJECT_ROOT, "smd_outputs", "plots")
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "drift_report.html")
    
    report.save_html(report_path)
    print(f"[Monitor] Drift report generated successfully and saved to: {report_path}")

if __name__ == "__main__":
    main()
