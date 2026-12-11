# Dataset Setup Guide (CIC-IDS2017 Cleaned Parquet v3)

- **Kaggle Dataset:** `dhoogla/cicids2017`
- **Preferred Version:** `3`
- **Dataset Page:** https://www.kaggle.com/datasets/dhoogla/cicids2017/versions/3
- **Storage Location:** `data/raw/`

---

## Expected Files (8 Parquet Files)

1. `Benign-Monday-no-metadata.parquet`
2. `Botnet-Friday-no-metadata.parquet`
3. `Bruteforce-Tuesday-no-metadata.parquet`
4. `DDoS-Friday-no-metadata.parquet`
5. `DoS-Wednesday-no-metadata.parquet`
6. `Infiltration-Thursday-no-metadata.parquet`
7. `Portscan-Friday-no-metadata.parquet`
8. `WebAttacks-Thursday-no-metadata.parquet`

---

## Option A: Automatic Download via Kaggle API (Recommended)

1. Sign in to Kaggle (https://www.kaggle.com) and navigate to **Account → Settings → API**.
2. Click **Create New Token** to download `kaggle.json`.
3. Place `kaggle.json` in:
   ```text
   C:\Users\<YourUsername>\.kaggle\kaggle.json
   ```
   (Or run in PowerShell:
   ```powershell
   New-Item -ItemType Directory -Force "$env:USERPROFILE\.kaggle" | Out-Null
   Copy-Item "$env:USERPROFILE\Downloads\kaggle.json" "$env:USERPROFILE\.kaggle\kaggle.json"
   ```
   Alternatively, place `kaggle.json` in the project root or set `$env:KAGGLE_USERNAME` and `$env:KAGGLE_KEY` in PowerShell.)
4. Run the one-command automation:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\RUN_PROJECT.ps1
   ```

> **Security note:** Never commit `kaggle.json` to Git (it is excluded by `.gitignore`), and the pipeline never prints or logs credential values.

---

## Option B: Manual Dataset Placement

If Kaggle API downloading is unavailable (e.g., restricted network or offline environment):

1. Download version 3 of `dhoogla/cicids2017` manually from https://www.kaggle.com/datasets/dhoogla/cicids2017/versions/3.
2. Extract all 8 `.parquet` files directly into `data/raw/`.
3. Run:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\RUN_PROJECT.ps1
   ```
   Or point the script to your extracted folder so it copies and validates the files automatically:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\RUN_PROJECT.ps1 -ManualDataDir "D:\path\to\extracted\parquet"
   ```

---

## Dataset Validation & Integrity Behavior

- If all 8 Parquet files already exist in `data/raw/` and pass schema/non-empty validation, `src.data.download` **skips downloading**.
- Partial temporary files (`.part`, `.tmp`) from interrupted downloads are cleaned up automatically.
- Corrupted or missing files trigger a clear error message and stop the pipeline safely — synthetic data is **never** silently substituted for the real dataset.
