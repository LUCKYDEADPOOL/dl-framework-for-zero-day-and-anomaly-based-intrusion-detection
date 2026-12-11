# Model Training, Unseen-Attack Experiment, and Detection Architecture

## 1. Preprocessing & Partitioning (`src/data/preprocessing.py`)

- **Streaming execution:** Processes raw Parquet files in bounded chunks (`batch_rows: 65536` in `config.yaml`) so peak memory stays suitable for 16 GB RAM.
- **Label normalization:** Preserves original `Label` column and maps into 8 broad categories via `label_mapping.yaml`:
  `BENIGN`, `BOTNET`, `BRUTEFORCE`, `DDOS`, `DOS`, `INFILTRATION`, `PORTSCAN`, `WEBATTACK`.
- **Leakage & identifier removal:** Excludes identifiers, provenance (`source_file`), and label/target columns via `src/data/feature_selection.py`, plus training-only constant/duplicate-column removal (`FeatureInspector`).
- **Missing & infinite values:** Normalizes `+/-inf` to `NaN`, imputes numeric columns using training-only means, and handles categorical features with explicit missing tokens and `OneHotEncoder(handle_unknown="ignore")`.
- **Group-aware split (`70% / 15% / 15%`, seed `42`):** Assigns rows with identical candidate-feature fingerprints to the same split using SplitMix64 hashing + disk-backed SQLite tracking to prevent duplicate rows from crossing train/validation/test boundaries.
- **Zero train/test leakage:** Scalers, means, categorical levels, and constant/redundant column decisions are fitted strictly on `train` (and on benign-only `train` rows for the autoencoder bundle).
- **Subset support:** `sample_fraction` defaults to `1.0` (full dataset). Smaller values (e.g., `0.25`) can be passed via `-SampleFraction` for initial smoke tests and are explicitly logged and recorded as `development_sample` in `feature_manifest.json`.

---

## 2. Trained Models (`config.yaml`)

| Model | Architecture | Training Data | Key Settings |
|---|---|---|---|
| **Binary CNN** (`src/training/train_binary.py`) | 1D CNN (`Conv1D [32, 64]`, `MaxPooling1D`, `GlobalAveragePooling1D`, `Dense(64)`, `Dropout(0.2)`, `Sigmoid`) | All `train` rows (`BENIGN=0`, `ATTACK=1`) | Inverse-frequency class weights, Adam `lr=0.001`, `batch_size=256`, max `30` epochs, early stopping patience `5` |
| **Multiclass CNN** (`src/training/train_multiclass.py`) | 1D CNN (`Conv1D [32, 64]`, `MaxPooling1D`, `GlobalAveragePooling1D`, `Dense(64)`, `Dropout(0.2)`, `8-class Softmax`) | All `train` rows across 8 classes | Inverse-frequency 8-class weights to handle rare classes (`Infiltration`, `Botnet`, `Web Attack`) |
| **Autoencoder** (`src/training/train_autoencoder.py`) | Dense reconstruction network (`[64, 32] -> latent 16 -> [32, 64] -> reconstruction`, L2 `1e-5`, dropout `0.1`) | **Benign `train` rows only** | Threshold selected at the **99th percentile** of **benign validation** reconstruction MSE only (never tuned on test data) |

---

## 3. Controlled Unseen-Attack Experiment (`src/training/unseen_attack_experiment.py`)

- **Withheld category:** `BOTNET` (configured via `zero_day.withheld_category` in `config.yaml`).
- **Protocol:**
  1. Forces all `BOTNET`-mapped records (and feature-equivalent rows) strictly into `test`.
  2. Verifies zero `BOTNET` rows appear in `train` or `validation`.
  3. Trains an independent 7-class CNN on the remaining known classes and an independent benign-only autoencoder with validation-only threshold calibration.
  4. Evaluates whether the autoencoder flags withheld `BOTNET` test records compared against benign test records, and records how the closed-set 7-class CNN forcibly misclassifies `BOTNET` rows.
- **Limitation:** Withholding a single labelled CIC-IDS2017 family is a controlled proxy experiment and does **not** prove detection of all real-world zero-day attacks.

---

## 4. Combined Detection Engine (`src/detection/detection_engine.py`)

Combines Binary CNN prediction, Multiclass CNN prediction, and Autoencoder anomaly score:

| Condition | Final Decision | Interpretation |
|---|---|---|
| Binary or multiclass confidence `< 0.80` | `NEEDS REVIEW` | Low supervised confidence; deferred for analyst inspection |
| Binary (`ATTACK` vs `BENIGN`) disagrees with Multiclass (`!= BENIGN`) | `NEEDS REVIEW` | Supervised models disagree |
| Both supervised models agree on attack | `KNOWN ATTACK` | High-confidence known-pattern attack prediction |
| Both supervised models agree on benign, **but** reconstruction MSE `> threshold` | `SUSPICIOUS` | Benign supervised match with abnormal reconstruction (potential unseen anomaly) |
| Both supervised models agree on benign and reconstruction MSE `<= threshold` | `NORMAL` | Consistent benign traffic |

> An anomaly score alone is never treated as proof of malicious activity. This prototype evaluates offline flow records and is not a live firewall.
