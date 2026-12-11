"""Bounded dataset and report access; no model training."""
from pathlib import Path
import json
import pandas as pd
import pyarrow.parquet as pq
import streamlit as st
from src.data.loader import EXPECTED_FILES
from src.utils.config import ROOT


@st.cache_data(max_entries=16, show_spinner=False)
def file_info(path, stamp):
    with pq.ParquetFile(path) as f:
        return f.metadata.num_rows, f.schema_arrow.names


@st.cache_data(max_entries=16, show_spinner=False)
def record_at(path, stamp, index):
    with pq.ParquetFile(path) as f:
        if not 0 <= index < f.metadata.num_rows:
            raise ValueError("Record index out of range")
        for i in range(f.num_row_groups):
            n = f.metadata.row_group(i).num_rows
            if index < n:
                for b in f.iter_batches(row_groups=[i], batch_size=4096):
                    if index < len(b):
                        return b.slice(index, 1).to_pandas(types_mapper=pd.ArrowDtype)
                    index -= len(b)
            else:
                index -= n
    raise ValueError("Record not found")


def read_upload(upload):
    if upload.size > 20 * 1024 * 1024:
        raise ValueError("Upload exceeds 20 MB")
    frame = pd.read_csv(upload, nrows=2)
    if len(frame) != 1:
        raise ValueError("Upload exactly one raw feature record")
    return frame


def read_batch_upload(upload, max_rows=5000):
    if upload.size > 20 * 1024 * 1024:
        raise ValueError("Upload exceeds 20 MB")
    frame = pd.read_csv(upload, nrows=max_rows)
    if frame.empty:
        raise ValueError("Uploaded CSV contains no data rows")
    return frame


def report_runs(root):
    result = []
    for path in sorted(Path(root).glob("*/*/zero_day/zero_day_metrics.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            result.append((path, data))
        except (OSError, ValueError):
            continue
    return result


def dataset_files(cfg):
    return [Path(cfg["paths"]["raw_data"]) / name for name in EXPECTED_FILES if (Path(cfg["paths"]["raw_data"]) / name).is_file()]


def load_dataset_summary(cfg):
    reports_root = Path(cfg["paths"]["metrics"]).parent
    if not reports_root.exists():
        reports_root = ROOT / "reports"
    summary = None
    for candidate in ("dataset_summary.json", "dataset_summary_sample.json"):
        path = reports_root / candidate
        if path.is_file():
            try:
                summary = json.loads(path.read_text(encoding="utf-8"))
                break
            except (OSError, ValueError):
                continue
    eda_stats = None
    eda_path = reports_root / "eda_statistics.json"
    if eda_path.is_file():
        try:
            eda_stats = json.loads(eda_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            eda_stats = None
    return summary, eda_stats
