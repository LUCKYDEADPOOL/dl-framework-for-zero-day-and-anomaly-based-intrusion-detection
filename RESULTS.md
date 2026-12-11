# Measured Results — Deep Learning Framework for Zero-Day and Anomaly-Based Intrusion Detection

**Team:** Lokesh Bohra (`24UADS1029`), Lalit Choudhary (`24UADS1028`)

> **Strict integrity note:** This document reports only values measured directly from executed pipeline outputs (`reports/` and `artifacts/`). Unexecuted metrics are never fabricated.

## 1. Dataset and Preprocessing Summary

- **Dataset:** `dhoogla/cicids2017` (requested version `3`, status `already_present`)
- **Scope:** `full` (`sample_fraction=1.0`)
- **Records loaded / available:** `2,313,810` / `2,313,810`
- **Raw feature count:** `77`
- **Missing cells:** `0`
- **Duplicate records (across all columns excluding provenance):** `82,004`
- **Preprocessing run:** `baseline` (seed `42`, scope `full`)
- **Retained supervised features:** `63`
- **Retained anomaly features:** `63`
- **Autoencoder benign training rows:** `1,383,376`

### Partition Class Distribution

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| BENIGN | 1,383,376 | 296,797 | 297,145 |
| BOTNET | 1,004 | 214 | 219 |
| BRUTEFORCE | 6,391 | 1,319 | 1,440 |
| DDOS | 89,872 | 19,075 | 19,067 |
| DOS | 135,520 | 28,948 | 29,288 |
| INFILTRATION | 21 | 7 | 8 |
| PORTSCAN | 1,389 | 294 | 273 |
| WEBATTACK | 1,524 | 303 | 316 |

## 2. Model Evaluation Comparison (Held-Out Test Set)

| Model | Protocol | Rows | Accuracy | Precision | Recall | F1 | Macro F1 | Weighted F1 | ROC-AUC | PR-AUC | FPR | Scope |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| binary_cnn | baseline_binary | 347,756 | 0.9596 | 0.8937 | 0.8204 | 0.8554 | 0.9160 | 0.9589 | 0.9881 | 0.9474 | 0.0166 | all test records |
| multiclass_binary | baseline_binary | 347,756 | 0.9879 | 0.9644 | 0.9517 | 0.9580 | 0.9754 | 0.9878 | 0.9980 | 0.9907 | 0.0060 | all test records |
| autoencoder | baseline_binary | 347,756 | 0.9435 | 0.9186 | 0.6710 | 0.7755 | 0.8716 | 0.9397 | 0.9127 | 0.8029 | 0.0101 | all test records |
| multiclass_cnn | baseline_multiclass | 347,756 | 0.9878 | 0.6802 | 0.7771 | 0.6488 | 0.6488 | 0.9881 | 0.9974 | 0.7395 | 0.0060 | all test records; macro OvR AUC |
| integrated_engine | baseline_selective | 347,756 | 0.9982 | 0.9994 | 0.9850 | 0.9921 | 0.9956 | 0.9982 | N/A | N/A | 0.0001 | covered records only; coverage separately reported |
| withheld_autoencoder | unseen_binary | 298,605 | 0.9851 | 0.0136 | 0.0292 | 0.0186 | 0.5055 | 0.9878 | 0.7047 | 0.0084 | 0.0102 | benign vs withheld family only |

## 3. Multiclass CNN Per-Class Metrics

| Class | Precision | Recall | F1-score | Support | ROC-AUC (OvR) | PR-AUC (OvR) |
|---|---:|---:|---:|---:|---:|---:|
| BENIGN | 0.9918 | 0.9940 | 0.9929 | 297145 | 0.9980 | 0.9996 |
| BOTNET | 0.2140 | 0.8082 | 0.3384 | 219 | 0.9958 | 0.5508 |
| BRUTEFORCE | 0.9986 | 0.9569 | 0.9773 | 1440 | 0.9992 | 0.9776 |
| DDOS | 0.9976 | 0.9852 | 0.9913 | 19067 | 0.9999 | 0.9993 |
| DOS | 0.9737 | 0.9410 | 0.9571 | 29288 | 0.9991 | 0.9918 |
| INFILTRATION | 0.1923 | 0.6250 | 0.2941 | 8 | 0.9926 | 0.2990 |
| PORTSCAN | 0.4265 | 0.8718 | 0.5728 | 273 | 0.9978 | 0.8274 |
| WEBATTACK | 0.6471 | 0.0348 | 0.0661 | 316 | 0.9965 | 0.2706 |
| accuracy | 0.9878 | 0.9878 | 0.9878 | 1 | N/A | N/A |
| macro avg | 0.6802 | 0.7771 | 0.6488 | 347756 | N/A | N/A |
| weighted avg | 0.9893 | 0.9878 | 0.9881 | 347756 | N/A | N/A |

## 4. Controlled Unseen-Attack Experiment (Withheld: BOTNET)

- **Validation-calibrated anomaly threshold:** `0.482387`
- **Withheld-attack detection rate (recall):** `0.0292`
- **Benign false-positive rate (FPR):** `0.0102`
- **Autoencoder F1-score:** `0.0186`
- **Autoencoder ROC-AUC:** `0.7047`
- **Autoencoder PR-AUC:** `0.0084`
- **Closed-set CNN benign assignment rate on withheld class:** `1.0000`
- **Note:** Closed-set outputs cannot name the withheld category. Label absence is not proof of real-world zero-day detection.

## 5. Limitations and Scope

- Group-based splitting reduces duplicate-feature leakage across partitions, but does not guarantee strict temporal or session independence.
- Withholding a single known CIC-IDS2017 attack family (`BOTNET`) is a controlled proxy experiment and does not prove detection of all real-world zero-day attacks.
- Anomaly scores alone do not prove malicious intent.
- The prototype evaluates offline network-flow records and is not a live network firewall or IPS.
