# One-Command Execution Guide (`RUN_PROJECT.ps1`)

**Project:** Deep Learning Framework for Zero-Day and Anomaly-Based Intrusion Detection  
**Team:** Lokesh Bohra (`24UADS1029`), Lalit Choudhary (`24UADS1028`)  
**Target OS:** Windows 11 (16 GB RAM, VS Code, Python 3.11 preferred; Python 3.12 / 3.13 also supported)

---

## 1. Quick Start (One Command)

1. Open the project folder in VS Code.
2. Configure Kaggle credentials once (see [DATASET_SETUP.md](DATASET_SETUP.md)) **or** place the 8 Parquet files into `data/raw/`.
3. Open a PowerShell terminal in VS Code and run:

```powershell
powershell -ExecutionPolicy Bypass -File .\RUN_PROJECT.ps1
```

You do **not** need to manually create or activate `.venv` or run individual Python training scripts.

---

## 2. What `RUN_PROJECT.ps1` Executes Automatically

1. **Prerequisites check:** Verifies 64-bit Python (3.11 preferred, 3.12/3.13 supported), free disk space, and system RAM.
2. **Virtual environment:** Creates `.venv` if it does not already exist.
3. **Dependency installation:** Upgrades `pip`, installs `requirements.txt`, and runs `pip check`.
4. **Environment verification:** Verifies all libraries and runs a TensorFlow CPU smoke test via `python -m src.verify_environment`, creating required directories.
5. **Dataset download & validation:** Downloads `dhoogla/cicids2017` (version 3) via Kaggle API if not already present in `data/raw/`, and validates all 8 Parquet files.
6. **Inspection, EDA & preprocessing:** Runs `src.data.loader`, `src.data.eda`, and `src.data.preprocessing` (train-only fitting, grouped split, memory-efficient streaming).
7. **Binary CNN training:** Trains `src.training.train_binary`.
8. **Multiclass CNN training:** Trains `src.training.train_multiclass`.
9. **Autoencoder training:** Trains `src.training.train_autoencoder` on benign training records only, calibrating threshold on benign validation records only.
10. **Unseen-attack experiment:** Prepares and trains the controlled withheld-Botnet experiment via `src.training.unseen_attack_experiment`.
11. **Model evaluation:** Evaluates all individual models plus the integrated engine and comparison suite via `src.evaluation.metrics`.
12. **Reports & plots:** Generates EDA plots, training curves, confusion matrices, ROC/PR curves, comparison CSVs, and updates `RESULTS.md`.
13. **Artifact verification:** Verifies all trained `.keras` checkpoints, `.joblib` bundles, and reports exist, and mirrors models into `models/`.
14. **Completion summary:** Prints exact output paths and log file location.
15. **Dashboard launch (optional):** Prompts to launch the Streamlit dashboard at `http://localhost:8501`.

---

## 3. Useful Command-Line Options

- **Resume after interruption / skip already completed steps:**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\RUN_PROJECT.ps1 -SkipCompleted
  ```
- **Launch the Streamlit dashboard only (after training is complete):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\RUN_PROJECT.ps1 -DashboardOnly
  ```
- **Quick initial smoke test with a smaller sample and fewer epochs (without launching dashboard):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\RUN_PROJECT.ps1 -SampleFraction 0.25 -Epochs 2 -NoDashboard
  ```
- **Use manually downloaded Parquet files from another folder:**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\RUN_PROJECT.ps1 -ManualDataDir "D:\Downloads\cicids2017"
  ```
- **Auto-launch dashboard immediately after training completes:**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\RUN_PROJECT.ps1 -LaunchDashboard
  ```

---

## 4. Safety Guarantees

- **No silent synthetic replacement:** If Kaggle credentials or dataset files are missing, the script stops with explicit setup instructions.
- **No deletion of trained models or datasets:** Existing `data/raw/` files and existing `artifacts/` / `models/` checkpoints are preserved. Use `-SkipCompleted` to resume or continue safely.
- **Full execution logging:** Every run writes a timestamped log to `logs/run_project_<timestamp>.log` and `logs/nids.log`.
