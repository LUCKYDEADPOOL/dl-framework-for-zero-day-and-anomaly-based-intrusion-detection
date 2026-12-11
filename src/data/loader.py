"""Read-only, batch-oriented CIC-IDS2017 V3 loader and dataset audit."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
import pickle
import io
import tempfile
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.utils.config import ROOT, load_config
from src.utils.logger import get_logger

EXPECTED_FILES = (
    "Benign-Monday-no-metadata.parquet",
    "Botnet-Friday-no-metadata.parquet",
    "Bruteforce-Tuesday-no-metadata.parquet",
    "DDoS-Friday-no-metadata.parquet",
    "DoS-Wednesday-no-metadata.parquet",
    "Infiltration-Thursday-no-metadata.parquet",
    "Portscan-Friday-no-metadata.parquet",
    "WebAttacks-Thursday-no-metadata.parquet",
)
LABEL = "Label"
SOURCE = "source_file"


class DatasetError(RuntimeError):
    """Dataset could not be read or validated."""


class DatasetLoader:
    """Yield pandas batches; never concatenate the full dataset."""

    def __init__(self, directory, batch_rows=65536, sample_fraction=1.0, seed=42):
        self.directory = Path(directory)
        if type(batch_rows) is not int or batch_rows < 1:
            raise ValueError("batch_rows must be a positive integer")
        if isinstance(sample_fraction, bool) or not isinstance(sample_fraction, (int, float)) or not math.isfinite(sample_fraction) or not 0 < sample_fraction <= 1:
            raise ValueError("sample_fraction must be in (0, 1]")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.batch_rows = batch_rows
        self.sample_fraction = float(sample_fraction)
        self.seed = seed

    def inspect(self):
        """Validate all eight files and return metadata without reading rows."""
        missing = [name for name in EXPECTED_FILES if not (self.directory / name).is_file()]
        if missing:
            raise DatasetError(f"Missing dataset files in {self.directory}:\n  " + "\n  ".join(missing) +
                               "\nPoint paths.raw_data to the extracted Kaggle V3 directory.")
        metadata = {}
        reference = None
        for name in EXPECTED_FILES:
            try:
                with pq.ParquetFile(self.directory / name) as parquet:
                    schema = parquet.schema_arrow
                    columns = schema.names
                    if len(set(columns)) != len(columns) or LABEL not in columns or SOURCE in columns:
                        raise DatasetError(f"{name}: duplicate columns, missing exact Label column, or reserved source_file collision")
                    families = {}
                    for field in schema:
                        kind = field.type
                        if pa.types.is_dictionary(kind):
                            kind = kind.value_type
                        if pa.types.is_signed_integer(kind):
                            families[field.name] = "signed_int"
                        elif pa.types.is_unsigned_integer(kind):
                            families[field.name] = "unsigned_int"
                        elif pa.types.is_floating(kind):
                            families[field.name] = "float"
                        elif pa.types.is_boolean(kind):
                            families[field.name] = "bool"
                        elif pa.types.is_string(kind) or pa.types.is_large_string(kind):
                            families[field.name] = "string"
                        elif pa.types.is_null(kind):
                            families[field.name] = "null"
                        else:
                            raise DatasetError(f"{name}: unsupported audit type {field.name}: {field.type}; no columns removed")
                    types = {field.name: str(field.type) for field in schema}
                    if reference is None:
                        reference = (columns, families)
                    elif (columns, families) != reference:
                        raise DatasetError(f"{name}: schema differs from first file; no automatic coercion or column deletion performed")
                    metadata[name] = {"available_rows": parquet.metadata.num_rows, "columns": columns, "arrow_dtypes": types}
            except DatasetError:
                raise
            except Exception as exc:
                raise DatasetError(f"Cannot inspect {name}: {exc}") from exc
        return metadata

    def iter_batches(self, metadata=None):
        """Yield original columns plus source_file; explicit Bernoulli sampling only."""
        metadata = self.inspect() if metadata is None else metadata
        canonical = metadata[EXPECTED_FILES[0]]["columns"]
        for index, name in enumerate(EXPECTED_FILES):
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, index]))
            try:
                with pq.ParquetFile(self.directory / name) as parquet:
                    for batch in parquet.iter_batches(batch_size=self.batch_rows, use_threads=False):
                        frame = batch.to_pandas(types_mapper=pd.ArrowDtype, ignore_metadata=True)
                        if self.sample_fraction < 1:
                            frame = frame.loc[rng.random(len(frame)) < self.sample_fraction]
                        frame = frame[canonical]
                        frame[SOURCE] = name
                        if not frame.empty:
                            yield frame
            except Exception as exc:
                raise DatasetError(f"Cannot read {name}: {exc}") from exc


def _row_key(row):
    # Canonicalize nulls, NaNs and signed zeros. Disable pickle memoization
    # so equal strings serialize identically regardless of object identity.
    values = tuple(None if pd.isna(v) else (0.0 if isinstance(v, float) and v == 0 else v) for v in row)
    buffer = io.BytesIO()
    encoder = pickle.Pickler(buffer, protocol=4)
    encoder.fast = True
    encoder.dump(values)
    return buffer.getvalue()


def summarize(loader, report_dir, logger=None):
    """Audit loaded rows with disk-backed exact row keys across all files."""
    metadata = loader.inspect()
    columns = metadata[EXPECTED_FILES[0]]["columns"]
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    missing = Counter({c: 0 for c in columns})
    labels = Counter()
    total = duplicates = 0
    for info in metadata.values():
        info.update(loaded_rows=0, labels={}, missing_values={c: 0 for c in columns}, pandas_dtypes={})
    # SQLite stores canonical row keys on disk, not in RAM.
    with tempfile.TemporaryDirectory(prefix="nids-audit-", dir=report_dir) as tmp:
        with closing(sqlite3.connect(Path(tmp) / "rows.sqlite")) as db:
            db.execute("PRAGMA cache_size=-16384")
            db.execute("CREATE TABLE seen (row_key BLOB PRIMARY KEY) WITHOUT ROWID")
            for frame in loader.iter_batches(metadata):
                name = frame[SOURCE].iloc[0]
                info = metadata[name]
                count = len(frame)
                total += count
                info["loaded_rows"] += count
                info["pandas_dtypes"] = {c: str(frame[c].dtype) for c in columns}
                counts = frame[columns].isna().sum()
                for c in columns:
                    if pd.api.types.is_float_dtype(frame[c].dtype):
                        counts[c] = np.isnan(frame[c].to_numpy(dtype="float64", na_value=np.nan)).sum()
                for col, value in counts.items():
                    missing[col] += int(value)
                    info["missing_values"][col] += int(value)
                # JSON-safe representation distinguishes null from a literal label.
                for label, value in frame[LABEL].value_counts(dropna=False).items():
                    key = json.dumps(None if pd.isna(label) else str(label), ensure_ascii=False)
                    labels[key] += int(value)
                    info["labels"][key] = info["labels"].get(key, 0) + int(value)
                # Include every original column, excluding provenance.
                before = db.total_changes
                db.executemany("INSERT OR IGNORE INTO seen VALUES (?)",
                               ((_row_key(row),) for row in frame[columns].itertuples(index=False, name=None)))
                duplicates += count - (db.total_changes - before)
                db.commit()
    if total == 0:
        raise DatasetError("No rows selected; use full mode or increase sample_fraction.")
    def label_rows(counter):
        return [{"label": json.loads(key), "records": count} for key, count in sorted(counter.items())]
    for name, info in metadata.items():
        info["labels"] = label_rows(info["labels"])
        if logger:
            logger.info("%s: %d / %d rows", name, info["loaded_rows"], info["available_rows"])
    summary = {
        "dataset": "dhoogla/cicids2017", "requested_version": 3,
        "version_verified": False,
        "scope": "full" if loader.sample_fraction == 1 else "development_sample",
        "sample_fraction": loader.sample_fraction, "seed": loader.seed,
        "total_available": sum(i["available_rows"] for i in metadata.values()),
        "total_loaded": total, "feature_count": len(columns) - 1,
        "original_columns": columns, "provenance_column": SOURCE,
        "labels": label_rows(labels), "records_per_file": metadata,
        "missing_values": dict(missing), "missing_cells": sum(missing.values()),
        "duplicate_records": duplicates,
        "duplicate_method": "Exact canonical scalar row keys in SQLite; repeated rows after first occurrence across files; includes Label, excludes source_file; null/NaN and signed zeros normalized",
    }
    target = report_dir / ("dataset_summary.json" if loader.sample_fraction == 1 else "dataset_summary_sample.json")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=report_dir, delete=False) as f:
        temporary = Path(f.name)
        try:
            json.dump(summary, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        except Exception:
            f.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return summary, target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--sample-fraction", type=float)
    parser.add_argument("--batch-rows", type=int)
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args(argv)
    try:
        cfg = load_config()
        log = get_logger(log_dir=cfg["paths"]["logs"], **cfg["logging"])
        loader = DatasetLoader(
            args.data_dir if args.data_dir is not None else cfg["paths"]["raw_data"],
            args.batch_rows if args.batch_rows is not None else cfg["dataset"]["batch_rows"],
            args.sample_fraction if args.sample_fraction is not None else cfg["dataset"].get("sample_fraction", 1.0),
            cfg["project"]["seed"],
        )
        summary, path = summarize(loader, args.report_dir, log)
        print(f"Scope: {summary['scope']}")
        print(f"Total records loaded: {summary['total_loaded']:,} / {summary['total_available']:,}")
        print(f"Number of features: {summary['feature_count']}")
        print("Unique labels and counts:", json.dumps(summary["labels"], ensure_ascii=False))
        print("Records per file:")
        for name, info in summary["records_per_file"].items():
            print(f"  {name}: {info['loaded_rows']:,} / {info['available_rows']:,}")
        print(f"Missing values: {summary['missing_cells']:,}")
        print("Missing values per column:", summary["missing_values"])
        print(f"Duplicate records: {summary['duplicate_records']:,}")
        print(f"Summary: {path}")
        return 0
    except (DatasetError, ValueError, OSError, sqlite3.Error) as exc:
        print(f"Dataset loader error: {exc}", file=sys.stderr)
        if "log" in locals():
            log.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
