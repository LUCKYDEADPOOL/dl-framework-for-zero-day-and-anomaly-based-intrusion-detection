"""Verify generated models, preprocessing bundles, and evaluation reports, and mirror into models/."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

from src.utils.config import ROOT, load_config
from src.utils.logger import get_logger
from src.utils.paths import safe_name


def expected_artifact_paths(
    cfg: dict,
    *,
    run_name: str = "baseline",
    model_run: str = "cnn",
    anomaly_run: str = "ae",
    held_run: str = "zero_day_botnet",
    held_model: str = "experiment",
    comparison_output: str = "comparison",
) -> list[Path]:
    run_name = safe_name(run_name)
    model_run = safe_name(model_run)
    anomaly_run = safe_name(anomaly_run)
    held_run = safe_name(held_run)
    held_model = safe_name(held_model)
    comparison_output = safe_name(comparison_output)

    prep = Path(cfg["paths"]["preprocessing"])
    models = Path(cfg["paths"]["models"])
    metrics = Path(cfg["paths"]["metrics"])
    figures = Path(cfg["paths"]["figures"])

    return [
        prep / run_name / "feature_manifest.json",
        prep / run_name / "supervised.joblib",
        prep / run_name / "anomaly.joblib",
        prep / run_name / "label_mapping.yaml",
        models / run_name / model_run / "binary" / "best.keras",
        models / run_name / model_run / "binary" / "training_metadata.json",
        models / run_name / model_run / "multiclass" / "best.keras",
        models / run_name / model_run / "multiclass" / "training_metadata.json",
        models / run_name / model_run / "multiclass" / "class_mapping.json",
        models / run_name / anomaly_run / "anomaly" / "best.keras",
        models / run_name / anomaly_run / "anomaly" / "threshold.json",
        models / run_name / anomaly_run / "anomaly" / "training_metadata.json",
        prep / held_run / "feature_manifest.json",
        models / held_run / held_model / "anomaly" / "best.keras",
        models / held_run / held_model / "anomaly" / "threshold.json",
        models / held_run / held_model / "zero_day" / "best.keras",
        models / held_run / held_model / "zero_day" / "training_metadata.json",
        metrics / held_run / held_model / "zero_day" / "zero_day_metrics.json",
        metrics / comparison_output / "model_comparison.csv",
        metrics / comparison_output / "multiclass_per_class.csv",
        figures / comparison_output / "baseline_binary_roc.png",
        figures / comparison_output / "multiclass_ovr_roc.png",
        figures / comparison_output / "unseen_roc.png",
    ]


def verify_and_mirror(
    cfg: dict,
    *,
    run_name: str = "baseline",
    model_run: str = "cnn",
    anomaly_run: str = "ae",
    held_run: str = "zero_day_botnet",
    held_model: str = "experiment",
    comparison_output: str = "comparison",
    mirror_dir: Path | None = None,
) -> dict:
    required = expected_artifact_paths(
        cfg,
        run_name=run_name,
        model_run=model_run,
        anomaly_run=anomaly_run,
        held_run=held_run,
        held_model=held_model,
        comparison_output=comparison_output,
    )
    missing = [str(p) for p in required if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(
            "Missing or empty required model/report artifacts:\n  " + "\n  ".join(missing)
        )

    target_root = Path(mirror_dir) if mirror_dir is not None else ROOT / "models"
    target_root.mkdir(parents=True, exist_ok=True)

    # Mirror trained models and preprocessing artifacts cleanly into models/
    # while preserving artifacts/ as the primary configured storage.
    prep_src = Path(cfg["paths"]["preprocessing"])
    models_src = Path(cfg["paths"]["models"])
    copied = 0
    for src_base, sub_dest in ((models_src, target_root), (prep_src, target_root / "preprocessing")):
        if not src_base.exists():
            continue
        for item in src_base.rglob("*"):
            if item.is_file() and item.name != ".gitkeep":
                rel = item.relative_to(src_base)
                dest = sub_dest / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dest)
                copied += 1

    summary = {
        "verified_files": len(required),
        "mirrored_to_models_dir": str(target_root),
        "mirrored_file_count": copied,
    }
    (target_root / "artifact_index.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="baseline")
    parser.add_argument("--model-run", default="cnn")
    parser.add_argument("--anomaly-run", default="ae")
    parser.add_argument("--held-run", default="zero_day_botnet")
    parser.add_argument("--held-model", default="experiment")
    parser.add_argument("--output", default="comparison")
    args = parser.parse_args(argv)
    try:
        cfg = load_config()
        log = get_logger(log_dir=cfg["paths"]["logs"], **cfg["logging"])
        summary = verify_and_mirror(
            cfg,
            run_name=args.run_name,
            model_run=args.model_run,
            anomaly_run=args.anomaly_run,
            held_run=args.held_run,
            held_model=args.held_model,
            comparison_output=args.output,
        )
        log.info("Artifact verification passed (%d verified, %d mirrored to models/)", summary["verified_files"], summary["mirrored_file_count"])
        print(json.dumps(summary, indent=2))
        return 0
    except Exception as exc:
        if "log" in locals():
            log.error("Artifact verification failed: %s", exc)
        print(f"Artifact verification failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
