import json
import logging
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.data.download import (
    KaggleCredentialError,
    check_kaggle_credentials,
    ensure_dataset,
    kaggle_instructions,
    validate_raw_dataset,
)
from src.data.loader import DatasetError, EXPECTED_FILES


def _write_valid_raw(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in EXPECTED_FILES:
        pq.write_table(
            pa.table({"Duration": [1.0, 2.0], "Packets": [3, 4], "Label": ["BENIGN", "Bot"]}),
            directory / name,
        )


def test_missing_kaggle_credentials_never_logs_secrets(tmp_path, monkeypatch):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.delenv("KAGGLE_CONFIG_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")

    configured, desc, cfg_dir = check_kaggle_credentials(project_root=tmp_path)
    assert configured is False
    assert desc == "not configured"
    assert cfg_dir is None

    raw = tmp_path / "raw"
    with pytest.raises(KaggleCredentialError, match="kaggle.json"):
        ensure_dataset(raw, project_root=tmp_path)


def test_kaggle_credentials_secret_redaction(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.delenv("KAGGLE_CONFIG_DIR", raising=False)
    fake_home = tmp_path / "home"
    (fake_home / ".kaggle").mkdir(parents=True)
    secret_user = "super_secret_user_123"
    secret_key = "super_secret_api_key_999"
    (fake_home / ".kaggle" / "kaggle.json").write_text(
        json.dumps({"username": secret_user, "key": secret_key}), encoding="utf-8"
    )
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    with caplog.at_level(logging.INFO):
        configured, desc, cfg_dir = check_kaggle_credentials(project_root=tmp_path)
    assert configured is True
    assert cfg_dir == fake_home / ".kaggle"
    assert secret_user not in desc and secret_key not in desc
    assert secret_user not in caplog.text and secret_key not in caplog.text


def test_malformed_kaggle_json(tmp_path, monkeypatch):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.delenv("KAGGLE_CONFIG_DIR", raising=False)
    fake_home = tmp_path / "home"
    (fake_home / ".kaggle").mkdir(parents=True)
    (fake_home / ".kaggle" / "kaggle.json").write_text("{bad json", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    with pytest.raises(KaggleCredentialError, match="not valid JSON"):
        check_kaggle_credentials(project_root=tmp_path)


def test_dataset_already_present_skips_download(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    _write_valid_raw(raw)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "no_home")

    result = ensure_dataset(raw, reports_dir=tmp_path / "reports", project_root=tmp_path)
    assert result["status"] == "already_present"
    assert result["total_rows"] == 16
    assert (tmp_path / "reports" / "dataset_provenance.json").is_file()


def test_missing_and_corrupt_dataset_validation(tmp_path):
    raw = tmp_path / "raw"
    _write_valid_raw(raw)

    # Missing file
    (raw / EXPECTED_FILES[0]).unlink()
    ok, _, msg = validate_raw_dataset(raw)
    assert not ok
    assert EXPECTED_FILES[0] in msg

    # Corrupt file
    (raw / EXPECTED_FILES[0]).write_bytes(b"corrupt_bytes")
    ok, _, msg = validate_raw_dataset(raw)
    assert not ok
    assert "Corrupted" in msg

    # Validate-only raises DatasetError
    with pytest.raises(DatasetError, match="Corrupted"):
        ensure_dataset(raw, validate_only=True)


def test_manual_dataset_placement_and_partial_cleanup(tmp_path):
    manual = tmp_path / "manual_source"
    _write_valid_raw(manual)
    raw = tmp_path / "raw"
    raw.mkdir()
    stale_part = raw / f".{EXPECTED_FILES[0]}.part"
    stale_part.write_bytes(b"incomplete")

    result = ensure_dataset(raw, manual_dir=manual, reports_dir=tmp_path / "reports")
    assert result["status"] == "copied_from_manual_dir"
    assert not stale_part.exists()
    ok, _, _ = validate_raw_dataset(raw)
    assert ok
    assert "kaggle.json" in kaggle_instructions(raw)
