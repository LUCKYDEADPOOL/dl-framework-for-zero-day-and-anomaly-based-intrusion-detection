"""Verify dependencies, system resources, directories, and TensorFlow CPU execution."""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import os
from pathlib import Path
import shutil
import struct
import sys

from src.utils.config import ROOT, load_config
from src.utils.logger import get_logger

PACKAGES = {
    "pandas": "pandas",
    "numpy": "numpy",
    "pyarrow": "pyarrow",
    "scikit-learn": "sklearn",
    "tensorflow": "tensorflow",
    "keras": "keras",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "streamlit": "streamlit",
    "altair": "altair",
    "joblib": "joblib",
    "PyYAML": "yaml",
    "pytest": "pytest",
    "kagglehub": "kagglehub",
    "psutil": "psutil",
}

OPTIONAL_PACKAGES = {
    "torch": "torch",
    "kaggle": "kaggle",
}

REQUIRED_DIRS = (
    "data/raw",
    "data/processed",
    "artifacts/models",
    "artifacts/preprocessing",
    "models",
    "reports/metrics",
    "reports/figures",
    "logs",
)


def ensure_directories(root: Path = ROOT) -> None:
    """Create standard project directories if missing."""
    for rel in REQUIRED_DIRS:
        (root / rel).mkdir(parents=True, exist_ok=True)


def check_system_resources(root: Path = ROOT, logger=None) -> dict:
    """Inspect available disk space and RAM without failing on restricted hosts."""
    info = {}
    try:
        usage = shutil.disk_usage(root)
        free_gb = usage.free / (1024 ** 3)
        total_gb = usage.total / (1024 ** 3)
        info["disk_free_gb"] = round(free_gb, 2)
        info["disk_total_gb"] = round(total_gb, 2)
        if logger:
            logger.info("Disk space on %s: %.2f GB free / %.2f GB total", root.anchor or root, free_gb, total_gb)
        if free_gb < 5.0 and logger:
            logger.warning("Low disk space (%.2f GB free). Full CIC-IDS2017 preprocessing needs >= 5 GB free.", free_gb)
    except OSError as exc:
        if logger:
            logger.warning("Could not inspect disk space: %s", exc)
    try:
        import psutil
        mem = psutil.virtual_memory()
        total_ram_gb = mem.total / (1024 ** 3)
        avail_ram_gb = mem.available / (1024 ** 3)
        info["ram_total_gb"] = round(total_ram_gb, 2)
        info["ram_available_gb"] = round(avail_ram_gb, 2)
        if logger:
            logger.info("Memory: %.2f GB available / %.2f GB total", avail_ram_gb, total_ram_gb)
    except Exception as exc:
        if logger:
            logger.warning("Could not inspect RAM: %s", exc)
    return info


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-global", action="store_true", help="Allow running outside .venv for diagnostics")
    args = parser.parse_args(argv)

    if struct.calcsize("P") * 8 != 64 or not ((3, 11) <= sys.version_info[:2] <= (3, 13)):
        print(
            f"Unsupported Python {sys.version.split()[0]}. Use 64-bit Python 3.11 (preferred), 3.12, or 3.13.",
            file=sys.stderr,
        )
        return 1
    if not args.allow_global and sys.prefix == sys.base_prefix:
        print(
            "Virtual environment is not active. Run via .venv\\Scripts\\python.exe -m src.verify_environment "
            "or activate .venv first.",
            file=sys.stderr,
        )
        return 1

    ensure_directories(ROOT)

    try:
        cfg = load_config()
        log = get_logger(log_dir=cfg["paths"]["logs"], **cfg["logging"])
    except Exception as exc:
        print(f"Setup failure: {exc}", file=sys.stderr)
        return 1

    log.info("Python %s (%s)", sys.version.split()[0], sys.executable)
    if sys.version_info[:2] != (3, 11):
        log.info("Note: Python 3.11 is preferred; running on %d.%d.", sys.version_info[0], sys.version_info[1])

    check_system_resources(ROOT, log)

    failures = []
    for dist, module in PACKAGES.items():
        try:
            importlib.import_module(module)
            log.info("%s %s OK", dist, importlib.metadata.version(dist))
        except Exception as exc:
            failures.append(dist)
            log.error("%s import failed: %s", dist, exc)

    for dist, module in OPTIONAL_PACKAGES.items():
        try:
            importlib.import_module(module)
            log.info("%s %s OK (optional)", dist, importlib.metadata.version(dist))
        except Exception:
            log.info("%s not installed (optional; TensorFlow/Keras is the active DL backend)", dist)

    if failures:
        print(
            f"Missing or broken required packages: {', '.join(failures)}. "
            "Run: .venv\\Scripts\\python.exe -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    try:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
        import tensorflow as tf
        with tf.device("/CPU:0"):
            result = tf.reduce_sum(tf.constant([1, 2, 3])).numpy()
        if result != 6:
            raise RuntimeError("Unexpected CPU tensor result")
        log.info("TensorFlow %s CPU smoke test passed", tf.__version__)
    except Exception as exc:
        log.exception("TensorFlow CPU test failed")
        print(f"TensorFlow CPU smoke test failed: {exc}", file=sys.stderr)
        return 1

    files = list(cfg["paths"]["raw_data"].glob(cfg["dataset"]["pattern"]))
    log.info("Dataset Parquet files currently in %s: %d", cfg["paths"]["raw_data"], len(files))
    log.info("Environment verification passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
