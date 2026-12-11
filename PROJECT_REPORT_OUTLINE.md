# Minor project report outline

**Deep Learning Framework for Zero-Day and Anomaly-Based Intrusion Detection**

Team: Lokesh Bohra (24UADS1029), Lalit Choudhary (24UADS1028).

## Front matter
Title page, certificate (institution-approved wording only), declaration,
acknowledgement, abstract, table of contents, figures/tables and abbreviations.

## Chapter 1 — Introduction
Problem statement, motivation, objectives, scope, limitations of signature-based
detection, research questions and distinction between anomalies and intrusions.

## Chapter 2 — Literature and dataset
Prior IDS methods, supervised and unsupervised learning, original CIC-IDS2017
citation and derived Kaggle v3 dataset citation (see README). Describe actual
dataset schema and distributions from reports/dataset_summary.json and EDA.
Do not use counts from a different release.

## Chapter 3 — Requirements and architecture
Windows 11, 16 GB RAM, CPU-first Python environment; component diagram;
data flow; folder structure; model and preprocessing artifact contracts.

## Chapter 4 — Methodology
Label mapping; missing/infinite values; duplicate groups; identifier exclusions;
training-only fitting; baseline partition counts; feature manifest; class imbalance.
Explain CNNs, autoencoder reconstruction error and benign validation quantile.
Describe withheld-family protocol, separate fitted preprocessing and no test tuning.

## Chapter 5 — Implementation
Module responsibilities, integrated decision table, dashboard navigation and
actual screenshots captured only after launching the local application.

## Chapter 6 — Results and discussion
Populate from actual reports/metrics/comparison/model_comparison.csv.
- Standard binary metrics and eight-class per-class metrics.
- Confusion matrices, ROC/PR curves, training/validation history, anomaly errors.
- Separate benign vs withheld family evaluation and closed-set assignments.
- Integrated selective accuracy AND coverage, deferred decisions and full matrix.
- Record dataset version, seed, run names, actual hardware and observed runtime.
- Discuss imbalance, minority support, false positives and false negatives.
- Mark unavailable values honestly; leave results pending until executed.
Synthetic regression tests demonstrate software behavior, not benchmark accuracy.

## Chapter 7 — Testing and validation
Test summary, import checks, missing inputs, artifact compatibility, training
without test files, UI checks; note Windows execution status and warnings.

## Chapter 8 — Conclusion and future scope
Summarize measured findings only; discuss temporal leakage limits, dataset bias,
unseen-category proxy limitations, calibration and independent evaluation.

## References and appendices
Dataset references from README, relevant papers and verified framework references;
configuration, command sequence, feature manifest, test log and selected code.

## College demonstration (8–10 minutes)
1. 1 min: problem statement and architecture; explain offline scope.
2. 1 min: raw dataset and preserved labels; show actual EDA report.
3. 1 min: train-only preprocessing and withheld split manifest.
4. 2 min: select a held-out or clearly identified raw record, show features,
   remove label from inference, run detection, explain three outputs and decision.
5. 1 min: show a completed withheld experiment and explain its limitations.
6. 2 min: show model comparison CSV, ROC/PR and confusion matrices; explain coverage.
7. 1 min: test results, limitations, future scope and team contribution.
Pretrain before presentation. If artifacts are absent, show the empty-state behavior
and explain pending work; do not make up metrics or present test fixtures as real data.
