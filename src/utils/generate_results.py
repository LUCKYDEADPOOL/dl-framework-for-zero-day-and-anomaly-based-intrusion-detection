"""Generate RESULTS.md strictly from actual measured artifacts and report files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

from src.utils.config import ROOT, load_config


def _fmt(val, digits=4):
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "N/A"
    if isinstance(val, (int,)):
        return f"{val:,}"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def generate_results_markdown(
    cfg: dict,
    *,
    run_name: str = "baseline",
    held_run: str = "zero_day_botnet",
    held_model: str = "experiment",
    comparison_output: str = "comparison",
    output_path: Path | None = None,
) -> Path:
    reports_root = ROOT / "reports"
    metrics_dir = Path(cfg["paths"]["metrics"])
    prep_dir = Path(cfg["paths"]["preprocessing"])
    out_file = Path(output_path) if output_path is not None else ROOT / "RESULTS.md"

    summary_file = reports_root / "dataset_summary.json"
    if not summary_file.is_file():
        summary_file = reports_root / "dataset_summary_sample.json"

    manifest_file = prep_dir / run_name / "feature_manifest.json"
    comp_file = metrics_dir / comparison_output / "model_comparison.csv"
    per_class_file = metrics_dir / comparison_output / "multiclass_per_class.csv"
    zero_day_file = metrics_dir / held_run / held_model / "zero_day" / "zero_day_metrics.json"
    provenance_file = reports_root / "dataset_provenance.json"

    lines = [
        "# Measured Results — Deep Learning Framework for Zero-Day and Anomaly-Based Intrusion Detection",
        "",
        "**Team:** Lokesh Bohra (`24UADS1029`), Lalit Choudhary (`24UADS1028`)",
        "",
        "> **Strict integrity note:** This document reports only values measured directly from executed pipeline outputs (`reports/` and `artifacts/`). Unexecuted metrics are never fabricated.",
        "",
    ]

    if not comp_file.is_file():
        lines.extend([
            "## Current Status: Pending End-to-End Training on CIC-IDS2017",
            "",
            "Real-data training and evaluation have not yet been executed in this workspace (the CIC-IDS2017 Parquet files must be downloaded via Kaggle API or placed in `data/raw/` first).",
            "",
            "Run the one-command pipeline on Windows 11:",
            "",
            "```powershell",
            "powershell -ExecutionPolicy Bypass -File .\\RUN_PROJECT.ps1",
            "```",
            "",
            "Once executed, `RUN_PROJECT.ps1` automatically regenerates this file from:",
            "- `reports/dataset_summary.json` (or `dataset_summary_sample.json`)",
            "- `artifacts/preprocessing/<run>/feature_manifest.json`",
            "- `reports/metrics/comparison/model_comparison.csv`",
            "- `reports/metrics/comparison/multiclass_per_class.csv`",
            "- `reports/metrics/<held_run>/<held_model>/zero_day/zero_day_metrics.json`",
            "",
            "## Configuration Snapshot",
            "",
            f"- **Dataset source:** `dhoogla/cicids2017` (requested version 3)",
            f"- **Random seed:** `{cfg['project']['seed']}`",
            f"- **Split ratios (train / validation / test):** `{cfg['split']['train']}` / `{cfg['split']['validation']}` / `{cfg['split']['test']}`",
            f"- **Training defaults:** batch size `{cfg['training']['batch_size']}`, max epochs `{cfg['training']['epochs']}`, early stopping patience `{cfg['training']['early_stopping_patience']}`, learning rate `{cfg['training']['learning_rate']}`",
            f"- **Withheld unseen-attack category:** `{cfg['zero_day']['withheld_category']}`",
            f"- **Autoencoder threshold percentile (validation-only):** `{cfg['models']['autoencoder']['threshold_percentile']}`",
            "",
        ])
        out_file.write_text("\n".join(lines), encoding="utf-8")
        return out_file

    # Populate measured dataset & provenance info
    lines.extend(["## 1. Dataset and Preprocessing Summary", ""])
    if provenance_file.is_file():
        prov = json.loads(provenance_file.read_text(encoding="utf-8"))
        lines.append(f"- **Dataset:** `{prov.get('dataset', 'dhoogla/cicids2017')}` (requested version `{prov.get('requested_version', 3)}`, status `{prov.get('status')}`)")
    if summary_file.is_file():
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        lines.extend([
            f"- **Scope:** `{summary.get('scope')}` (`sample_fraction={summary.get('sample_fraction')}`)",
            f"- **Records loaded / available:** `{summary.get('total_loaded', 0):,}` / `{summary.get('total_available', 0):,}`",
            f"- **Raw feature count:** `{summary.get('feature_count')}`",
            f"- **Missing cells:** `{summary.get('missing_cells', 0):,}`",
            f"- **Duplicate records (across all columns excluding provenance):** `{summary.get('duplicate_records', 0):,}`",
        ])
    if manifest_file.is_file():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        lines.extend([
            f"- **Preprocessing run:** `{run_name}` (seed `{manifest.get('seed')}`, scope `{manifest.get('scope', 'full')}`)",
            f"- **Retained supervised features:** `{len(manifest['supervised']['output_features'])}`",
            f"- **Retained anomaly features:** `{len(manifest['anomaly']['output_features'])}`",
            f"- **Autoencoder benign training rows:** `{manifest.get('anomaly_train_rows', 0):,}`",
            "",
            "### Partition Class Distribution",
            "",
            "| Class | Train | Validation | Test |",
            "|---|---:|---:|---:|",
        ])
        sc = manifest["split_counts"]
        for cls in manifest["classes"]:
            lines.append(
                f"| {cls} | {sc.get('train', {}).get(cls, 0):,} | "
                f"{sc.get('validation', {}).get(cls, 0):,} | {sc.get('test', {}).get(cls, 0):,} |"
            )
    lines.append("")

    # Model comparison table
    df = pd.read_csv(comp_file)
    lines.extend([
        "## 2. Model Evaluation Comparison (Held-Out Test Set)",
        "",
        "| Model | Protocol | Rows | Accuracy | Precision | Recall | F1 | Macro F1 | Weighted F1 | ROC-AUC | PR-AUC | FPR | Scope |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for _, row in df.iterrows():
        lines.append(
            f"| {row['model']} | {row['protocol']} | {_fmt(int(row['rows']))} | "
            f"{_fmt(row.get('accuracy'))} | {_fmt(row.get('precision'))} | {_fmt(row.get('recall'))} | "
            f"{_fmt(row.get('f1_score'))} | {_fmt(row.get('macro_f1'))} | {_fmt(row.get('weighted_f1'))} | "
            f"{_fmt(row.get('roc_auc'))} | {_fmt(row.get('pr_auc'))} | {_fmt(row.get('false_positive_rate'))} | "
            f"{row.get('metric_scope', '')} |"
        )
    lines.append("")

    if per_class_file.is_file():
        pc = pd.read_csv(per_class_file, index_col=0)
        lines.extend([
            "## 3. Multiclass CNN Per-Class Metrics",
            "",
            "| Class | Precision | Recall | F1-score | Support | ROC-AUC (OvR) | PR-AUC (OvR) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for idx, row in pc.iterrows():
            lines.append(
                f"| {idx} | {_fmt(row.get('precision'))} | {_fmt(row.get('recall'))} | "
                f"{_fmt(row.get('f1-score'))} | {_fmt(row.get('support'), 0)} | "
                f"{_fmt(row.get('roc_auc'))} | {_fmt(row.get('pr_auc'))} |"
            )
        lines.append("")

    if zero_day_file.is_file():
        zd = json.loads(zero_day_file.read_text(encoding="utf-8"))
        ae_m = zd["autoencoder"]
        lines.extend([
            f"## 4. Controlled Unseen-Attack Experiment (Withheld: {zd.get('withheld_category')})",
            "",
            f"- **Validation-calibrated anomaly threshold:** `{zd.get('threshold'):.6g}`",
            f"- **Withheld-attack detection rate (recall):** `{_fmt(ae_m.get('unseen_attack_detection_rate'))}`",
            f"- **Benign false-positive rate (FPR):** `{_fmt(ae_m.get('false_positive_rate'))}`",
            f"- **Autoencoder F1-score:** `{_fmt(ae_m.get('f1_score'))}`",
            f"- **Autoencoder ROC-AUC:** `{_fmt(ae_m.get('roc_auc'))}`",
            f"- **Autoencoder PR-AUC:** `{_fmt(ae_m.get('pr_auc'))}`",
            f"- **Closed-set CNN benign assignment rate on withheld class:** `{_fmt(zd.get('supervised_benign_assignment_rate'))}`",
            f"- **Note:** {zd.get('note')}",
            "",
        ])

    lines.extend([
        "## 5. Limitations and Scope",
        "",
        "- Group-based splitting reduces duplicate-feature leakage across partitions, but does not guarantee strict temporal or session independence.",
        "- Withholding a single known CIC-IDS2017 attack family (`BOTNET`) is a controlled proxy experiment and does not prove detection of all real-world zero-day attacks.",
        "- Anomaly scores alone do not prove malicious intent.",
        "- The prototype evaluates offline network-flow records and is not a live network firewall or IPS.",
        "",
    ])

    out_file.write_text("\n".join(lines), encoding="utf-8")
    return out_file


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="baseline")
    parser.add_argument("--held-run", default="zero_day_botnet")
    parser.add_argument("--held-model", default="experiment")
    parser.add_argument("--output", default="comparison")
    args = parser.parse_args(argv)
    try:
        cfg = load_config()
        out = generate_results_markdown(
            cfg,
            run_name=args.run_name,
            held_run=args.held_run,
            held_model=args.held_model,
            comparison_output=args.output,
        )
        print(f"Generated {out}")
        return 0
    except Exception as exc:
        print(f"Failed to generate RESULTS.md: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
