# Exploratory Data Analysis — Academic Minor Project
**Dataset:** CIC-IDS2017, requested cleaned Parquet V3 (dhoogla/cicids2017).
**Status:** Methodology implemented; actual dataset observations pending.

## Objective
Assess dataset structure, quality, class distribution, numerical feature behaviour
and imbalance before developing the intrusion detection models.

## Methodology
The notebook performs a read-only streaming audit of the eight expected files,
including shape, data types, missing and infinite values, exact duplicate occurrences,
original labels, eight-class grouping and binary grouping. A reproducible uniform
sample of at most 30,000 flows is used for distributions, Pearson correlations and
IQR outlier flags. Unknown labels are explicitly reported rather than inferred from
filenames. Full-dataset EDA is descriptive only.

## Results and interpretation
Actual records, features, label proportions, missing/infinite counts, duplicate rates,
correlations and outlier observations cannot be reported because the original dataset
was not present in the development workspace. The notebook generates
reports/eda_report.md and reports/eda_statistics.json from measured results.

## Conclusion
The EDA workflow is implemented and tested on synthetic fixtures. Run the notebook
on the original eight Parquet files before drawing conclusions. Future transformations
must be fit only on training data. No original records have been changed.
