"""Automatic CIC-IDS2017 cleaned Parquet v3 download and validation via Kaggle API."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from src.data.loader import DatasetError, DatasetLoader, EXPECTED_FILES
from src.utils.config import ROOT, load_config
from src.utils.logger import get_logger

KAGGLE_DATASET = "dhoogla/cicids2017"
KAGGLE_VERSION = 3
KAGGLE_URL = "https://www.kaggle.com/datasets/dhoogla/cicids2017/versions/3"


class KaggleCredentialError(RuntimeError):
    """Kaggle API credentials are missing or malformed."""


def check_kaggle_credentials(project_root: Path = ROOT) -> tuple[bool, str, Path | None]:
    """Check whether Kaggle credentials exist without exposing any secret values.

    Returns:
        (is_configured, source_description, config_dir_if_json)
    """
    username = os.environ.get("KAGGLE_USERNAME", "").strip()
    key = os.environ.get("KAGGLE_KEY", "").strip()
    if username and key:
        return True, "environment variables (KAGGLE_USERNAME / KAGGLE_KEY)", None

    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if token:
        return True, "environment variable (KAGGLE_API_TOKEN)", None

    candidates: list[Path] = []
    env_cfg = os.environ.get("KAGGLE_CONFIG_DIR", "").strip()
    if env_cfg:
        candidates.append(Path(env_cfg) / "kaggle.json")
    candidates.append(Path.home() / ".kaggle" / "kaggle.json")
    candidates.append(Path(project_root) / "kaggle.json")

    for path in candidates:
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise KaggleCredentialError(
                f"Kaggle credential file at {path} is not valid JSON ({exc}). "
                "Replace it with a valid kaggle.json downloaded from your Kaggle account settings."
            ) from exc
        if not isinstance(payload, dict):
            raise KaggleCredentialError(f"Kaggle credential file at {path} must contain a JSON object.")
        has_user_key = bool(str(payload.get("username", "")).strip() and str(payload.get("key", "")).strip())
        has_token = bool(str(payload.get("token", "")).strip())
        if not (has_user_key or has_token):
            raise KaggleCredentialError(
                f"Kaggle credential file at {path} is missing required non-empty credentials "
                "('username' and 'key'). Regenerate kaggle.json from Kaggle Settings -> API."
            )
        return True, f"credential file ({path})", path.parent

    return False, "not configured", None


def kaggle_instructions(raw_dir: Path) -> str:
    """Return clear user-facing Kaggle setup and manual placement instructions."""
    home_kaggle = Path.home() / ".kaggle" / "kaggle.json"
    expected_list = "\n  - ".join(EXPECTED_FILES)
    return (
        "Kaggle API credentials are not configured.\n"
        "\n"
        "Option A — Configure Kaggle API credentials (recommended):\n"
        "  1. Sign in to https://www.kaggle.com and open Account -> Settings -> API.\n"
        "  2. Click 'Create New Token' to download kaggle.json.\n"
        f"  3. Save the file to: {home_kaggle}\n"
        "     (Or place kaggle.json in the project root, or set KAGGLE_USERNAME and KAGGLE_KEY\n"
        "      environment variables in PowerShell before running.)\n"
        "  4. Re-run: powershell -ExecutionPolicy Bypass -File .\\RUN_PROJECT.ps1\n"
        "\n"
        "Option B — Manual dataset placement (if Kaggle API is unavailable):\n"
        f"  1. Download version {KAGGLE_VERSION} of {KAGGLE_DATASET} from:\n"
        f"     {KAGGLE_URL}\n"
        f"  2. Extract all 8 Parquet files into: {raw_dir}\n"
        "     Expected files:\n"
        f"  - {expected_list}\n"
        "  3. Re-run: powershell -ExecutionPolicy Bypass -File .\\RUN_PROJECT.ps1\n"
        "     (Or pass -ManualDataDir <extracted_folder> to copy & validate automatically.)\n"
    )


def cleanup_partial_files(directory: Path) -> list[Path]:
    """Remove leftover temporary/incomplete download files (.part, .tmp)."""
    removed: list[Path] = []
    if not directory.exists():
        return removed
    for pattern in ("*.part", "*.tmp", "*.partial"):
        for path in directory.glob(pattern):
            if path.is_file():
                path.unlink(missing_ok=True)
                removed.append(path)
    return removed


def validate_raw_dataset(raw_dir: Path, logger=None) -> tuple[bool, dict | None, str]:
    """Verify all 8 expected Parquet files exist, are non-empty, and pass schema inspection."""
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        return False, None, f"Dataset directory does not exist: {raw_dir}"

    missing = [name for name in EXPECTED_FILES if not (raw_dir / name).is_file()]
    if missing:
        return False, None, f"Missing {len(missing)} of {len(EXPECTED_FILES)} dataset files: {', '.join(missing)}"

    empty = [name for name in EXPECTED_FILES if (raw_dir / name).stat().st_size == 0]
    if empty:
        return False, None, f"Incomplete/empty dataset files detected: {', '.join(empty)}"

    try:
        metadata = DatasetLoader(raw_dir).inspect()
        zero_row = [name for name, info in metadata.items() if info["available_rows"] < 1]
        if zero_row:
            return False, None, f"Empty Parquet files (0 rows): {', '.join(zero_row)}"
        if logger:
            total_rows = sum(info["available_rows"] for info in metadata.values())
            logger.info("Validated all %d dataset files in %s (%s total rows)", len(EXPECTED_FILES), raw_dir, f"{total_rows:,}")
        return True, metadata, "OK"
    except DatasetError as exc:
        return False, None, f"Corrupted or incompatible Parquet file in {raw_dir}: {exc}"


def _locate_expected_files(search_root: Path) -> dict[str, Path]:
    """Locate the 8 expected Parquet files recursively under a downloaded/manual directory."""
    found: dict[str, Path] = {}
    for name in EXPECTED_FILES:
        direct = search_root / name
        if direct.is_file():
            found[name] = direct
            continue
        matches = [p for p in search_root.rglob(name) if p.is_file()]
        if matches:
            found[name] = matches[0]
    return found


def _stage_and_copy(source_files: dict[str, Path], raw_dir: Path, logger=None) -> None:
    """Copy expected files into raw_dir safely using .part files, then validate before finalizing."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    cleanup_partial_files(raw_dir)
    missing = [name for name in EXPECTED_FILES if name not in source_files]
    if missing:
        raise DatasetError(
            "Incomplete dataset: missing expected files:\n  " + "\n  ".join(missing)
        )

    part_paths: list[tuple[Path, Path]] = []
    try:
        for name in EXPECTED_FILES:
            src = source_files[name]
            if src.resolve() == (raw_dir / name).resolve():
                continue
            part = raw_dir / f".{name}.part"
            shutil.copy2(src, part)
            part_paths.append((part, raw_dir / name))
        for part, dest in part_paths:
            part.replace(dest)
    except Exception:
        for part, _ in part_paths:
            part.unlink(missing_ok=True)
        raise

    ok, _, msg = validate_raw_dataset(raw_dir, logger=logger)
    if not ok:
        raise DatasetError(f"Copied dataset failed validation: {msg}")


def _download_via_kagglehub(handle: str, force: bool, logger=None) -> Path:
    import kagglehub

    if logger:
        logger.info("Downloading Kaggle dataset %s via kagglehub...", handle)
    path_str = kagglehub.dataset_download(handle, force_download=force)
    return Path(path_str)


def _download_via_kaggle_api(dataset: str, staging_dir: Path, logger=None) -> Path:
    from kaggle.api.kaggle_api_extended import KaggleApi

    if logger:
        logger.info("Downloading Kaggle dataset %s via KaggleApi...", dataset)
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(dataset, path=str(staging_dir), unzip=True, quiet=False)
    return staging_dir


def ensure_dataset(
    raw_dir: Path,
    *,
    manual_dir: Path | None = None,
    validate_only: bool = False,
    force: bool = False,
    reports_dir: Path | None = None,
    project_root: Path = ROOT,
    logger=None,
) -> dict:
    """Ensure all 8 expected CIC-IDS2017 v3 Parquet files exist and validate cleanly in raw_dir."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    removed_partials = cleanup_partial_files(raw_dir)
    if removed_partials and logger:
        logger.warning("Cleaned up %d incomplete partial file(s) in %s", len(removed_partials), raw_dir)

    if not force:
        ok, metadata, status_msg = validate_raw_dataset(raw_dir, logger=logger)
        if ok and metadata is not None:
            result = {
                "status": "already_present",
                "raw_dir": str(raw_dir),
                "dataset": KAGGLE_DATASET,
                "requested_version": KAGGLE_VERSION,
                "files_validated": len(EXPECTED_FILES),
                "total_rows": sum(info["available_rows"] for info in metadata.values()),
            }
            _write_provenance(reports_dir, result)
            return result
        if logger and any((raw_dir / name).exists() for name in EXPECTED_FILES):
            logger.warning("Existing files in %s are incomplete or invalid: %s", raw_dir, status_msg)

    if manual_dir is not None:
        manual_path = Path(manual_dir)
        if not manual_path.is_dir():
            raise DatasetError(f"Manual dataset directory not found: {manual_path}")
        found = _locate_expected_files(manual_path)
        _stage_and_copy(found, raw_dir, logger=logger)
        _, metadata, _ = validate_raw_dataset(raw_dir, logger=logger)
        result = {
            "status": "copied_from_manual_dir",
            "raw_dir": str(raw_dir),
            "dataset": KAGGLE_DATASET,
            "requested_version": KAGGLE_VERSION,
            "files_validated": len(EXPECTED_FILES),
            "total_rows": sum(info["available_rows"] for info in metadata.values()),
        }
        _write_provenance(reports_dir, result)
        return result

    if validate_only:
        ok, metadata, status_msg = validate_raw_dataset(raw_dir, logger=logger)
        if not ok:
            raise DatasetError(f"{status_msg}\n\n{kaggle_instructions(raw_dir)}")
        result = {
            "status": "validated",
            "raw_dir": str(raw_dir),
            "dataset": KAGGLE_DATASET,
            "requested_version": KAGGLE_VERSION,
            "files_validated": len(EXPECTED_FILES),
            "total_rows": sum(info["available_rows"] for info in metadata.values()),
        }
        _write_provenance(reports_dir, result)
        return result

    configured, source_desc, cfg_dir = check_kaggle_credentials(project_root)
    if not configured:
        raise KaggleCredentialError(kaggle_instructions(raw_dir))
    if logger:
        logger.info("Kaggle credentials detected via %s", source_desc)

    prev_cfg_dir = os.environ.get("KAGGLE_CONFIG_DIR")
    try:
        if cfg_dir is not None and not prev_cfg_dir:
            os.environ["KAGGLE_CONFIG_DIR"] = str(cfg_dir)

        handle = f"{KAGGLE_DATASET}/versions/{KAGGLE_VERSION}"
        download_root: Path | None = None
        last_exc: Exception | None = None

        try:
            download_root = _download_via_kagglehub(handle, force=force, logger=logger)
        except ImportError:
            download_root = None
        except Exception as exc:
            last_exc = exc
            if logger:
                logger.warning("kagglehub download attempt failed (%s); checking fallback...", exc)

        if download_root is None:
            with tempfile.TemporaryDirectory(prefix="kaggle-cicids-", dir=raw_dir) as tmp:
                try:
                    download_root = _download_via_kaggle_api(KAGGLE_DATASET, Path(tmp), logger=logger)
                except Exception as exc:
                    msg = (
                        f"Automatic Kaggle download failed.\n"
                        f"Primary error: {last_exc or exc}\n\n"
                        f"{kaggle_instructions(raw_dir)}"
                    )
                    raise DatasetError(msg) from exc
                found = _locate_expected_files(download_root)
                _stage_and_copy(found, raw_dir, logger=logger)
        else:
            found = _locate_expected_files(download_root)
            _stage_and_copy(found, raw_dir, logger=logger)
    finally:
        if cfg_dir is not None and prev_cfg_dir is None:
            os.environ.pop("KAGGLE_CONFIG_DIR", None)

    ok, metadata, status_msg = validate_raw_dataset(raw_dir, logger=logger)
    if not ok or metadata is None:
        raise DatasetError(f"Downloaded dataset failed validation: {status_msg}")

    result = {
        "status": "downloaded",
        "raw_dir": str(raw_dir),
        "dataset": KAGGLE_DATASET,
        "requested_version": KAGGLE_VERSION,
        "files_validated": len(EXPECTED_FILES),
        "total_rows": sum(info["available_rows"] for info in metadata.values()),
    }
    _write_provenance(reports_dir, result)
    return result


def _write_provenance(reports_dir: Path | None, payload: dict) -> None:
    if reports_dir is None:
        return
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    target = reports_dir / "dataset_provenance.json"
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Target raw dataset directory (default: config paths.raw_data)")
    parser.add_argument("--manual-dir", type=Path, help="Copy and validate manually downloaded Parquet files from this folder")
    parser.add_argument("--validate-only", action="store_true", help="Validate existing dataset files without downloading")
    parser.add_argument("--force", action="store_true", help="Re-download even if raw dataset files already exist")
    args = parser.parse_args(argv)

    try:
        cfg = load_config()
        log = get_logger(log_dir=cfg["paths"]["logs"], **cfg["logging"])
        raw_dir = args.data_dir if args.data_dir is not None else cfg["paths"]["raw_data"]
        result = ensure_dataset(
            raw_dir,
            manual_dir=args.manual_dir,
            validate_only=args.validate_only,
            force=args.force,
            reports_dir=ROOT / "reports",
            project_root=ROOT,
            logger=log,
        )
        print(json.dumps(result, indent=2))
        return 0
    except (KaggleCredentialError, DatasetError, ValueError, OSError) as exc:
        if "log" in locals():
            log.error("Dataset setup error: %s", exc)
        print(f"\n[DATASET SETUP ERROR]\n{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
