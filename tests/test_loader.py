import json
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.data.loader import DatasetLoader, DatasetError, EXPECTED_FILES, summarize

@pytest.fixture
def dataset(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in EXPECTED_FILES:
        pq.write_table(pa.table({"feature": [1.0, None, 1.0], "Label": ["BENIGN", "Attack", "BENIGN"]}), raw / name)
    return raw

def test_full(dataset, tmp_path):
    loader = DatasetLoader(dataset, batch_rows=2)
    result, path = summarize(loader, tmp_path / "reports")
    assert result["total_loaded"] == 24
    assert result["feature_count"] == 1
    assert result["missing_cells"] == 8
    assert result["duplicate_records"] == 22
    assert len(result["labels"]) == 2
    assert json.loads(path.read_text()) == result
    frames = list(loader.iter_batches())
    assert sum(map(len, frames)) == 24
    assert list(frames[0].columns) == ["feature", "Label", "source_file"]
    assert frames[0].iloc[0]["Label"] == "BENIGN"
    assert frames[0].iloc[0]["source_file"] == EXPECTED_FILES[0]

def test_sample(dataset, tmp_path):
    loader = DatasetLoader(dataset, sample_fraction=0.5, seed=42, batch_rows=2)
    first, path = summarize(loader, tmp_path)
    second, _ = summarize(loader, tmp_path)
    assert first == second
    assert 0 < first["total_loaded"] < 24
    assert path.name == "dataset_summary_sample.json"

def test_missing(dataset):
    (dataset / EXPECTED_FILES[0]).unlink()
    with pytest.raises(DatasetError, match=EXPECTED_FILES[0]):
        DatasetLoader(dataset).inspect()

def test_corrupt(dataset):
    (dataset / EXPECTED_FILES[0]).write_bytes(b"invalid")
    with pytest.raises(DatasetError, match="Cannot inspect"):
        DatasetLoader(dataset).inspect()

def test_schema_mismatch(dataset):
    pq.write_table(pa.table({"wrong": [1], "Label": ["A"]}), dataset / EXPECTED_FILES[-1])
    with pytest.raises(DatasetError, match="schema differs"):
        DatasetLoader(dataset).inspect()

def test_invalid_sampling(dataset):
    with pytest.raises(ValueError, match="sample_fraction"):
        DatasetLoader(dataset, sample_fraction=0)

def test_nan_and_signed_zero(dataset, tmp_path):
    for name in EXPECTED_FILES:
        pq.write_table(pa.table({"feature": [0.0, -0.0, float("nan"), None], "Label": ["A"] * 4}), dataset / name)
    result, _ = summarize(DatasetLoader(dataset, batch_rows=2), tmp_path / "audit")
    assert result["missing_cells"] == 16
    assert result["duplicate_records"] == 30


def test_compatible_integer_widths(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i, name in enumerate(EXPECTED_FILES):
        dtype = pa.int32() if i == 0 else pa.int8()
        pq.write_table(pa.table({"feature": pa.array([1, 2], type=dtype), "Label": ["BENIGN", "Bot"]}), raw / name)
    meta = DatasetLoader(raw).inspect()
    assert len(meta) == len(EXPECTED_FILES)
