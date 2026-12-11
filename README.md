# Deep Learning Framework for Zero-Day and Anomaly-Based Intrusion Detection

## Project overview and problem statement

Signature-based intrusion detection is limited when traffic differs from known
attack patterns. This academic offline framework combines supervised network-flow
classification with benign-only anomaly detection and a conservative decision
policy. It is not a production IPS or evidence of real-world zero-day detection.

## Objectives

- Binary benign/attack and eight-class network-flow classification.
- Benign-only reconstruction-error anomaly detection.
- Reproducible withheld attack-family experiments with independent preprocessing.
- Transparent integrated decisions, evaluation reports and a Streamlit interface.

## Dataset and citation

The original CIC-IDS2017 benchmark contains labelled CICFlowMeter network flows
collected in a controlled five-day experiment. This project expects the derived
cleaned Parquet v3 release by dhoogla, not the original CSV release.
Use the eight expected filenames listed in src/data/loader.py; reuse existing files.
The eight broad classes are BENIGN, BOTNET, BRUTEFORCE, DDOS, DOS, INFILTRATION,
PORTSCAN and WEBATTACK. Original labels are preserved.

- Canadian Institute for Cybersecurity, University of New Brunswick:
  https://www.unb.ca/cic/datasets/ids-2017.html
- I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani, “Toward Generating a New
  Intrusion Detection Dataset and Intrusion Traffic Characterization,” ICISSP, 2018.
- Derived dataset: dhoogla, CICIDS2017, version 3:
  https://www.kaggle.com/datasets/dhoogla/cicids2017/versions/3

## System architecture and methodology

Raw Parquet → schema/label audit → grouped split → train-only feature selection,
imputation and scaling → saved supervised and benign-only preprocessing →
binary CNN, eight-class CNN, dense autoencoder → held-out evaluation →
integrated detection engine → Streamlit dashboard.

The supervised CNNs use ordered tabular features, Conv1D, pooling, dropout
and class weighting. Binary output is a sigmoid probability; multiclass
output is an eight-class softmax. The autoencoder reconstructs benign flows,
using validation-only benign reconstruction-error calibration. The separate
withheld experiment uses a seven-class CNN and a benign-only autoencoder.
The integrated engine defers low-confidence or conflicting predictions.
Feature order is not a true temporal sequence.

## Quick One-Command Execution on Windows 11

Use 64-bit Python 3.11 (preferred; 3.12 and 3.13 also supported) and VS Code.
Configure Kaggle credentials once (see [DATASET_SETUP.md](DATASET_SETUP.md)), open the project root in VS Code PowerShell, and run:

```powershell
powershell -ExecutionPolicy Bypass -File .\RUN_PROJECT.ps1
```

This single command automatically creates `.venv`, installs dependencies, verifies the environment, downloads and validates CIC-IDS2017 v3, runs EDA and train-only preprocessing, trains all models (Binary CNN, Multiclass CNN, Autoencoder, and withheld Botnet experiment), evaluates and plots all metrics, updates [RESULTS.md](RESULTS.md), verifies artifacts in `artifacts/` and `models/`, and optionally launches the Streamlit dashboard.

See:
- [RUN_ALL.md](RUN_ALL.md) — One-command automation options (`-SkipCompleted`, `-DashboardOnly`, `-SampleFraction`, `-Epochs`)
- [DATASET_SETUP.md](DATASET_SETUP.md) — Kaggle API (`kaggle.json`) and manual placement instructions
- [MODEL_TRAINING.md](MODEL_TRAINING.md) — Model architectures, unseen-attack protocol, and combined decision logic
- [RESULTS.md](RESULTS.md) — Measured benchmark results (populated after execution; never fabricated)

## Manual Step-by-Step Reference (Optional)

If you prefer manual step-by-step execution after creating `.venv`:

```powershell
python -m src.data.loader
python -m src.data.preprocessing --run-name baseline
python -m src.training.train_binary train --run-name baseline --model-run cnn
python -m src.training.train_multiclass train --run-name baseline --model-run cnn
python -m src.training.train_autoencoder train --run-name baseline --model-run ae
python -m src.training.unseen_attack_experiment prepare --run-name zero_day_botnet
python -m src.training.unseen_attack_experiment train --run-name zero_day_botnet --model-run experiment
python -m src.evaluation.metrics
python -m streamlit run dashboard/app.py
```

EDA is run separately using the notebook described below. The comprehensive
evaluation command also evaluates the withheld experiment. The individual
evaluate commands below are optional. Dashboard: http://localhost:8501.
Do not restart training simply to launch the interface.

## Results and limitations

Actual CIC-IDS2017 training and evaluation remain pending: source data and
trained real-data checkpoints are not bundled. No accuracy, F1, ROC-AUC or
screenshots of real-data results are claimed. The automated tests use synthetic
fixtures, including actual small-model training and held-out inference.
After full training, insert measured values from reports/metrics/comparison/model_comparison.csv
and figures from reports/figures/comparison. Selective engine metrics must be
reported with coverage. Do not compare the held-family task directly with
baseline classification. Group splits reduce exact-feature duplication leakage
but cannot guarantee temporal/session independence. Anomaly detection is
not a proof of malicious intent. Full Windows execution is not yet verified.

## Future scope

Independent temporal/cross-dataset evaluation, threshold calibration and
uncertainty analysis, drift monitoring, explainability, additional baselines
and authorized live-flow ingestion with security/privacy controls.

## Team

- Lokesh Bohra — 24UADS1029
- Lalit Choudhary — 24UADS1028

## Project structure

- src/data: loader, EDA, feature selection and preprocessing
- src/models: model definitions
- src/training: training and controlled withholding
- src/detection: inference and decision logic
- src/evaluation: comparative reports and plots
- src/utils: portable paths, configuration and logging
- dashboard: Streamlit presentation
- tests: synthetic unit and integration checks
- data, artifacts, reports, logs: locally generated outputs

The remaining sections provide detailed per-component commands and explanations.

## Component 2 — CIC-IDS2017 acquisition and audit

Use https://www.kaggle.com/datasets/dhoogla/cicids2017/versions/3 .
If you already have the eight extracted no-metadata Parquet files, reuse them.
Otherwise download version 3 through Kaggle and extract the eight files into
data/raw (or configure paths.raw_data to the existing directory).
No Kaggle API package or credentials are required by the loader.

```powershell
python -m src.data.loader
python -m src.data.loader --sample-fraction 0.05
python -m src.data.loader --data-dir "D:/Datasets/CIC-IDS2017"
python -m pytest -q
```

Full mode writes reports/dataset_summary.json; sample mode writes
reports/dataset_summary_sample.json. Sampling is seeded Bernoulli sampling
per file, not stratified, and the observed fraction may vary. Full mode
keeps every row. The loader validates exact Label and compatible primitive
Arrow schemas; differing schemas are errors rather than silently coerced.
Pandas Arrow-backed types retain original values, including missing labels.
Feature count excludes Label and source_file, but does not imply all other
columns will be safe model inputs. Missing counts include nulls and floating-point NaNs; infinity
is not counted as missing. Original rows are audited across all files
using exact canonical scalar keys on temporary SQLite disk storage
(normalizing null/NaN and signed zero); repeated occurrences after the first
are counted, not removed. Allow several GB of free disk space and time for
full audit. The temporary database is cleaned up after completion.
The source filenames alone cannot authenticate the Kaggle dataset version.
For integration, DatasetLoader.iter_batches() yields bounded pandas frames
with source_file appended; don't accumulate frames unless memory allows.

Component 2 changes: added src/data/loader.py and tests/test_loader.py;
updated config.yaml (sample_fraction and label_column) and README.md. No training or data
cleaning performed. The actual dataset must be supplied for real results.

## Component 3 — Exploratory data analysis
Install the optional notebook kernel in your existing activated environment:
```powershell
python -m pip install -r requirements-notebook.txt
python -m pytest -q
```
Install VS Code Python and Jupyter extensions, open notebooks/01_data_exploration.ipynb,
select .venv as kernel and Run All. The notebook reads paths.raw_data from config.yaml,
always audits the full data, and retains at most 30,000 uniformly sampled rows for
numeric visualizations. No dataset changes, model training or feature selection based
on held-out evaluation are performed. Check all unmapped labels before using the
eight-class grouping; Heartbleed is explicitly grouped with DoS. Full-dataset EDA is
descriptive and must not drive subsequent fitting or holdout-dependent decisions.

Outputs: eight PNGs under reports/figures, reports/dataset_summary.json,
reports/eda_statistics.json and reports/eda_report.md, generated on successful runs.
Full exact duplicate audit can take substantial disk space/time. Numerical statistics
and correlations are approximate sample descriptions; IQR flags do not imply malicious
traffic. No actual dataset is bundled. See reports/eda_report_pending.md for status.

## Component 4 — Preprocessing and feature engineering
Run after verifying the actual labels and reviewing schema/identifier exclusions:
```powershell
python -m src.data.preprocessing --run-name baseline
python -m pytest -v
```
Use --data-dir to override the configured path. Each unique run writes
data/processed/<run>/{binary,multiclass,anomaly}/{train,validation,test}.parquet
and artifacts/preprocessing/<run>/{supervised.joblib,anomaly.joblib,feature_manifest.json,label_mapping.yaml}.
No existing run is overwritten. Every original Label and source_file is retained.
All candidate-feature-equivalent rows are grouped by normalized feature fingerprint
before splitting; duplicates are retained and counted. The split is deterministic
but not stratified and may differ from requested ratios. Missing training classes
cause an error except intentionally held-out classes; absent validation/test classes
are recorded. This does not guarantee separation of related network sessions or
rows that become identical after feature removal/imputation. Review the manifest.
The no-metadata dataset lacks session identifiers, limiting group/time leakage checks.

The mapping file explicitly lists normalized original labels and fixed class IDs.
Unknown labels cause a descriptive error; review aliases against the real dataset.
Optional split.unseen_attack_labels takes exact original attack label strings;
their entire candidate-feature groups are assigned to test. Use separate run names
for baseline and held-out experiments. Never tune against held-out evaluation.
Supervised preprocessing fits only training rows; anomaly preprocessing fits only
benign training rows. Anomaly validation and test include known normal/attack data;
threshold calibration later must use only the intended validation subset.
Numerical missing/infinite values use training means; categorical values use a
missing token and one-hot encoding with unknown categories ignored. Constant and
equal training-value features are removed; no correlation-based removal.
Review preprocessing.exclude_columns for additional identifiers/leakage columns.

Inference (trusted local artifacts only):
```python
import joblib
from src.data.preprocessing import transform
bundle = joblib.load("artifacts/preprocessing/baseline/supervised.joblib")
X = transform(raw_frame, bundle)
```
Use anomaly.joblib for the anomaly experiment. Output features are float32 and
their ordered names and original sources are recorded in the manifest. Never pass
Label, source_file or target columns as predictive inputs. Temporary split files
are cleaned after a run; allow ample disk space for multiple Parquet outputs.
No models are trained. Actual CIC-IDS2017 preprocessing remains unverified until
the eight source files are available.

Component 4: added src/data/preprocessing.py, src/data/feature_selection.py,
label_mapping.yaml and tests/test_preprocessing.py; appended preprocessing settings
to config.yaml and instructions to README.md.

## Component 5 — Binary 1D CNN
Update the existing environment first: Keras 3.10.0 is explicitly pinned after
the previously resolved Keras 3.16.0 failed checkpoint serialization with NumPy 1.26.4.
```powershell
python -m pip install -r requirements.txt
python -m pip check
python -m src.training.train_binary train --run-name baseline --model-run cnn
python -m src.training.train_binary evaluate --run-name baseline --model-run cnn
python -m pytest -v
```
The training command reads only train and validation data plus the supervised
feature manifest. It streams batches from Parquet, randomizes row-group order
and uses bounded within-stream shuffling. Balanced sample weights are derived
from training labels only. Validation is unweighted. The model is CPU-only,
with default 10,561 parameters, binary cross-entropy, Adam, best validation-loss
checkpoint, early stopping, and learning-rate reduction. Use --epochs for a
development run and a new --model-run to avoid overwriting an existing model.
The evaluate command loads the best saved checkpoint and independently reads only
test data. It verifies the manifest hash and uses the fixed threshold 0.5.
ROC-AUC and false-positive rate are null when undefined. Precision, recall and
F1 use attack as positive class, with zero division reported as zero.

Outputs:
- artifacts/models/<preprocessing-run>/<model-run>/binary/best.keras and training_metadata.json
- reports/metrics/<preprocessing-run>/<model-run>/binary/history.json and test_metrics.json
- reports/figures/<preprocessing-run>/<model-run>/binary/binary_accuracy.png,
  binary_loss.png and binary_confusion_matrix.png

Inference must use the exact supervised.joblib corresponding to the model's
preprocessing run and preserve manifest feature order, then reshape X to
(batch, features, 1). Never expose Label, source_file or encoded targets.
The CNN treats neighboring feature positions as local patterns, not temporal
sequences; feature ordering is fixed and the approach should be compared to
simpler baselines. Balanced training weights can change probability calibration.
Do not tune against the test metrics. Real CIC-IDS2017 metrics are pending because
the actual processed data are not available in the development workspace.

Component 5: added src/models/cnn_binary.py, src/training/__init__.py,
src/training/train_binary.py, tests/test_binary.py; updated config.yaml,
requirements.txt and README.md.

## Component 6 — Multiclass 1D CNN
Use the same supervised preprocessing run as the binary model:
```powershell
python -m src.training.train_multiclass train --run-name baseline --model-run cnn
python -m src.training.train_multiclass evaluate --run-name baseline --model-run cnn
python -m pytest tests/test_multiclass.py -v
```
The baseline requires all eight classes in training; missing classes cause an
explicit error rather than silently changing the classifier output dimension.
The CNN has 11,016 parameters with default settings, eight Softmax outputs,
sparse categorical cross-entropy and balanced training-only sample weights.
Training reads only train and validation partitions, with unweighted validation.
The separate evaluation command verifies the manifest and saved class mapping,
then computes an eight-by-eight confusion matrix, per-class classification report,
accuracy, fixed-eight-class macro F1, weighted F1 and one-vs-rest ROC-AUC.
Full macro ROC-AUC is null if any class is absent; an explicitly named defined-class
average and per-class AUCs are also provided. No test-set threshold tuning occurs.
Predictions use argmax and fixed readable class names. Real CIC-IDS2017 metrics
remain pending actual data availability.

Outputs are under artifacts/models/<run>/<model-run>/multiclass/ (best.keras,
training_metadata.json, class_mapping.json), reports/metrics/<run>/<model-run>/multiclass/
(history.json, test_metrics.json, classification_report.txt and .json) and
reports/figures/<run>/<model-run>/multiclass/ (accuracy, loss, confusion matrix PNGs).
Use --epochs for a short smoke run, and a separate --model-run name.

Component 6: added src/models/cnn_multiclass.py, src/training/train_multiclass.py
and tests/test_multiclass.py; updated config.yaml and README.md only.

## Component 7 — Dense autoencoder anomaly detection
Use the benign-only anomaly preprocessing artifact from Component 04, not the
supervised scaler. The model uses a 64/32 encoder, undercomplete latent layer
(up to 16 dimensions), mirrored decoder, linear output, MSE, dropout, L2 and
early stopping. Train and benign validation reconstruction targets equal inputs.
```powershell
python -m src.training.train_autoencoder train --run-name baseline --model-run ae
python -m src.training.train_autoencoder evaluate --run-name baseline --model-run ae
python -m pytest tests/test_autoencoder.py -v
```
Training rejects any malicious training record and validates original labels
against the saved mapping. Only benign validation rows monitor checkpoint loss
and calibrate the threshold. The default 99th percentile uses the empirical
higher quantile and flags scores strictly above it (target 1% benign false
positives on calibration data, not guaranteed on future data). The same benign
validation set also selects the checkpoint; the test set remains untouched.
Validation reconstruction scores for all rows are saved for descriptive analysis.

For a controlled withheld attack experiment, set split.unseen_attack_labels in
config.yaml to exact original attack labels verified from the data; use a new
preprocessing run (e.g. held_bot) and train/evaluate with that run:
```powershell
python -m src.data.preprocessing --run-name held_bot
python -m src.training.train_autoencoder train --run-name held_bot --model-run ae
python -m src.training.train_autoencoder evaluate --run-name held_bot --model-run ae
```
The saved manifest determines which test labels are explicitly withheld;
all other mapped attack labels are called known for this experiment (the AE
itself has never trained on any attacks). Baseline without withheld labels
reports that subgroup as absent. Test reports include overall metrics,
benign/known/withheld flag rates and separate known-vs-benign and withheld-vs-benign
metrics. PR-AUC uses trapezoidal integration; average precision is separate.
The threshold and model hashes link calibration to the exact checkpoint.
High reconstruction error means unusual behaviour, not proof of malicious activity.

Outputs: artifacts/models/<run>/<model-run>/anomaly/{best.keras,threshold.json,
training_metadata.json}; reports/metrics/<run>/<model-run>/anomaly/{history.json,
validation_errors.npz,test_metrics.json,test_errors.npz}; reports/figures/<run>/<model-run>/anomaly/
{autoencoder_loss.png,validation_reconstruction_errors.png,test_reconstruction_errors.png,
anomaly_confusion_matrix.png}. No real dataset metrics are available until the
actual source files are provided. Use --epochs 2 and a distinct --model-run for a smoke run.

## Component 8 — Controlled unseen-category experiment

Set `zero_day.withheld_category` in config.yaml (initially BOTNET).
Use a fresh preprocessing run name for each category. All original label
aliases in that broad family are withheld, along with feature-equivalent
rows from other labels, using the existing group splitter. This experiment
does not replace the eight-class baseline.

```powershell
python -m src.training.unseen_attack_experiment prepare --run-name zero_day_botnet
python -m src.training.unseen_attack_experiment train --run-name zero_day_botnet --model-run experiment
python -m src.training.unseen_attack_experiment evaluate --run-name zero_day_botnet --model-run experiment
python -m pytest -q tests/test_zero_day.py
```

Training fits a fresh seven-output known-class CNN and benign-only
autoencoder. Threshold = empirical benign validation MSE quantile; no
test samples are used in training or calibration. The final anomaly
metrics compare benign test traffic against all withheld-family samples.
The CNN assignment histogram illustrates forced closed-set predictions
(not an explicit unknown-class detector). A prediction of BENIGN is an
attack miss; other predictions are incorrect family labels.
Results: reports/metrics/zero_day_botnet/experiment/zero_day/zero_day_metrics.json.
Figures: reports/figures/zero_day_botnet/experiment/zero_day/.
Autoencoder checkpoint and threshold are under the parallel anomaly folder.
A failed training run may leave partial outputs; use a new model-run name.
The grouped random split does not guarantee temporal or network independence.
Withholding a labelled family is a proxy, not evidence of real zero-day
performance. Precision depends on the evaluation mixture.

## Component 9 — Integrated detection engine

Train the baseline binary CNN, eight-class CNN and benign-only autoencoder
using Components 4–7 before running inference. Use locally generated,
trusted artifacts only (Joblib deserialization is not safe for untrusted files).
The engine accepts raw records, not already scaled f0000-style columns.
It reuses fitted supervised and anomaly transforms separately.

```powershell
python -m src.detection.detection_engine --input data/raw/Benign-Monday-no-metadata.parquet --held-out --limit 5
python -m pytest -q -s tests/test_detection_engine.py
```

The --held-out option reproduces the baseline feature-group partition on
the original unchanged raw dataset. For arbitrary new traffic omit it.
For Python integration use DetectionEngine(load_config()).predict(raw_dataframe).
Override model run names with --binary-run, --multiclass-run, --anomaly-run.
The default confidence floors in config.yaml are 0.80 for both CNNs;
these are conservative policy settings, not calibrated probabilities.
Low confidence or supervised disagreement yields NEEDS REVIEW.
Agreement on attack yields KNOWN ATTACK (model assessment, not confirmation);
agreement on benign yields SUSPICIOUS if the autoencoder flags it, otherwise
NORMAL. The saved binary and anomaly thresholds are not changed.
Extra metadata columns are ignored; missing required features are rejected.
Inference is bounded by configurable batch size; the caller owns the input
and output DataFrames. No network capture, blocking or live monitoring.

## Component 10 — Evaluation and comparative analysis

Complete baseline preprocessing/training (Components 4–7) and the independent
withheld experiment (Component 8) before evaluating. Retain the unchanged raw
Parquet files, saved test partitions, model metadata and training histories.
Run from the project root:

```powershell
python -m src.evaluation.metrics
python -m pytest -q tests/test_evaluation.py
```

Optional flags: --run-name baseline --binary-run cnn --multiclass-run cnn
--anomaly-run ae --held-run zero_day_botnet --held-model experiment
--output comparison. The configured withheld category must match the
withheld run. Reports go to reports/metrics/comparison and plots to
reports/figures/comparison. No models are fitted and no thresholds tuned.
Raw test predictions are cross-checked against processed test predictions.
Binary comparison includes the eight-class CNN collapsed to benign/attack.
Eight-class precision/recall/F1 are macro-averaged; class-level results
are exported separately. ROC and PR AUC are one-vs-rest macro for multiclass
and blank if a class is absent. PR AUC is trapezoidal integration, not average precision.
False positive rate is benign predicted attack for all models.
The integrated engine uses selective metrics on NORMAL and KNOWN ATTACK
decisions only; SUSPICIOUS and NEEDS REVIEW are deferred. Coverage and
all-record correct/attack detection rates prevent selective accuracy from
being mistaken for full-population accuracy. No combined continuous score
is defined, so integrated ROC/PR AUC is unavailable rather than fabricated.
Withheld results use benign versus withheld family only and are separate
from baseline model comparisons. The closed-set withheld CNN assignment
counts are exported separately (it cannot predict the omitted class).
Plots and CSVs contain only computed results. Synthetic tests do not
establish real-world performance. Output folders can be regenerated.

## Component 11 — Streamlit dashboard

From the project root with the existing virtual environment activated:

```powershell
python -m streamlit run dashboard/app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).
The dark theme and localhost-only server configuration are in .streamlit/config.toml.

- Overview: aggregate counts and charts for all analysed records in
  the current browser session; repeated analyses count as separate events.
- Traffic Analysis: choose a raw Parquet file and zero-based row index.
  Only one row is retained; original label is shown for offline inspection.
- Intrusion Detection: use the selected dataset features or upload a CSV
  containing exactly one raw, unscaled record. Label/target metadata is removed.
  Baseline models are loaded lazily and cached by artifact modification stamps.
- Zero-Day Simulation: select a family with a completed Component 8 evaluation.
  No training or threshold tuning occurs here.
- Model Performance: view Component 10 CSV tables and figures; missing
  reports are explicitly reported rather than replaced with fabricated data.
- About Project: abstract, objectives, methods, stack and team details.

Run Components 4–8 and 10 separately to populate trained model and report
artifacts. Dashboard uses the baseline run and default model run names.
No trained artifacts or dataset are included in the source archive.
Altair is explicitly pinned for reproducible dashboard charts.
Dashboard serves locally; it is not a live network monitor or production
security service. Use only trusted local model/preprocessing artifacts.

```powershell
python -m pytest -q tests/test_dashboard.py
python -m pytest -q
```
