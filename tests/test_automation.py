import io
import json
import subprocess
import numpy as np
import pandas as pd
import pytest

from dashboard.components.data import load_dataset_summary, read_batch_upload
from src.data.loader import DatasetLoader, EXPECTED_FILES
from src.data.preprocessing import run as preprocess_run
from src.data.eda import collect, analyze, plots, report
from src.training import train_binary, train_multiclass, train_autoencoder
from src.training import unseen_attack_experiment as held
from src.evaluation.metrics import evaluate
from src.utils.config import ROOT, load_config
from src.utils.generate_results import generate_results_markdown
from src.utils.verify_artifacts import verify_and_mirror


def test_generate_results_pending_never_fabricates(tmp_path):
    cfg = load_config()
    for k in ("raw_data", "processed_data", "preprocessing", "models", "metrics", "figures"):
        cfg["paths"][k] = tmp_path / k
    out = generate_results_markdown(cfg, output_path=tmp_path / "RESULTS.md")
    text = out.read_text(encoding="utf-8")
    assert "Pending End-to-End Training" in text
    assert "Accuracy" not in text


def test_sample_fraction_end_to_end_and_verify_artifacts(tmp_path):
    cfg = load_config()
    for k in ("raw_data", "processed_data", "preprocessing", "models", "metrics", "figures"):
        cfg["paths"][k] = tmp_path / k
    cfg["paths"]["raw_data"].mkdir(parents=True)
    cfg["training"].update(batch_size=32, cpu_threads=1)
    cfg["dataset"]["batch_rows"] = 32
    cfg["dataset"]["sample_fraction"] = 0.8
    cfg["models"]["autoencoder"].update(encoder_units=[8, 4], latent_units=2)
    for k in ("binary", "multiclass"):
        cfg["models"][k].update(conv_filters=[4, 8], dense_units=8)

    rng = np.random.default_rng(42)
    labels = ["BENIGN", "Bot", "FTP-Patator", "DDoS", "DoS Hulk", "Infiltration", "PortScan", "Web Attack XSS"]
    for i, (name, label) in enumerate(zip(EXPECTED_FILES, labels)):
        df = pd.DataFrame(rng.normal(size=(120, 4)) + i, columns=["Duration", "Packets", "Bytes", "Rate"])
        df["Label"] = label
        df.to_parquet(cfg["paths"]["raw_data"] / name, index=False)

    # Verify missing artifacts fails clearly before training
    with pytest.raises(FileNotFoundError, match="Missing or empty"):
        verify_and_mirror(cfg, mirror_dir=tmp_path / "models_mirror")

    loader = DatasetLoader(cfg["paths"]["raw_data"], batch_rows=32, sample_fraction=0.8, seed=42)
    audit, sample, numeric, inf, groups, binaries, unmapped = collect(loader, tmp_path / "reports", max_rows=100)
    assert audit["scope"] == "development_sample"
    selected, values, corr, outliers, stats = analyze(sample, numeric)
    plots(audit, sample, groups, binaries, selected, values, corr, cfg["paths"]["figures"])
    rep = report(audit, sample, numeric, inf, groups, binaries, unmapped, selected, corr, outliers, stats, tmp_path / "reports")
    assert "development sample" in rep.read_text(encoding="utf-8").lower()

    manifest, _, _ = preprocess_run(cfg, loader, "baseline")
    assert manifest["scope"] == "development_sample"
    assert manifest["sample_fraction"] == 0.8

    train_binary.train(cfg, "baseline", "cnn", 1)
    train_multiclass.train(cfg, "baseline", "cnn", 1)
    train_autoencoder.train(cfg, "baseline", "ae", 1)

    held.prepare(cfg, "zero_day_botnet", sample_fraction=0.8)
    held.train(cfg, "zero_day_botnet", "experiment", 1)

    df = evaluate(cfg)
    assert len(df) == 6

    summary = verify_and_mirror(cfg, mirror_dir=tmp_path / "models_mirror")
    assert summary["verified_files"] == 23
    assert (tmp_path / "models_mirror" / "baseline" / "cnn" / "binary" / "best.keras").is_file()
    assert (tmp_path / "models_mirror" / "preprocessing" / "baseline" / "supervised.joblib").is_file()

    # Re-training existing model run raises FileExistsError (preserves existing models)
    with pytest.raises(FileExistsError):
        train_binary.train(cfg, "baseline", "cnn", 1)

    results_md = generate_results_markdown(cfg, output_path=tmp_path / "RESULTS.md")
    text = results_md.read_text(encoding="utf-8")
    assert "Model Evaluation Comparison" in text
    assert "binary_cnn" in text


def test_batch_csv_upload_and_summary_helper(tmp_path):
    class Upload(io.BytesIO):
        @property
        def size(self):
            return len(self.getvalue())

    df = read_batch_upload(Upload(b"a,b\n1,2\n3,4\n"))
    assert df.shape == (2, 2)
    with pytest.raises(ValueError, match="no data rows"):
        read_batch_upload(Upload(b"a,b\n"))

    cfg = load_config()
    cfg["paths"]["metrics"] = tmp_path / "reports" / "metrics"
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "dataset_summary.json").write_text(
        json.dumps({"dataset": "dhoogla/cicids2017", "total_loaded": 100}), encoding="utf-8"
    )
    summary, eda = load_dataset_summary(cfg)
    assert summary["total_loaded"] == 100
    assert eda is None


def test_powershell_script_parses_and_help():
    ps_script = ROOT / "RUN_PROJECT.ps1"
    assert ps_script.is_file()
    parse_cmd = (
        f"$errors = $null; "
        f"[System.Management.Automation.Language.Parser]::ParseFile('{ps_script}', [ref]$null, [ref]$errors) | Out-Null; "
        f"if ($errors.Count -gt 0) {{ $errors | ForEach-Object {{ Write-Error $_.Message }}; exit 1 }}"
    )
    res = subprocess.run(["powershell", "-NoProfile", "-Command", parse_cmd], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    help_res = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_script), "-Help"],
        capture_output=True,
        text=True,
    )
    assert help_res.returncode == 0
    assert "RUN_PROJECT.ps1" in help_res.stdout


def test_eda_cli_and_download_cli(tmp_path, monkeypatch):
    from src.data.eda import main as eda_main
    from src.data.download import main as dl_main
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw = tmp_path / "raw"
    raw.mkdir()
    for i, name in enumerate(EXPECTED_FILES):
        pq.write_table(
            pa.table({"Duration": [float(i + 1), float(i + 2)], "Packets": [3, 4], "Label": ["BENIGN", "Bot"]}),
            raw / name,
        )

    rep_dir = tmp_path / "reports"
    fig_dir = tmp_path / "figures"
    rc = eda_main(["--data-dir", str(raw), "--sample-fraction", "0.9", "--report-dir", str(rep_dir), "--figures-dir", str(fig_dir)])
    assert rc == 0
    assert (rep_dir / "eda_report.md").is_file()
    assert (rep_dir / "eda_statistics.json").is_file()
    assert len(list(fig_dir.glob("eda_*.png"))) == 8

    # download CLI validates existing files without needing Kaggle credentials
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    rc_dl = dl_main(["--data-dir", str(raw), "--validate-only"])
    assert rc_dl == 0

    # download CLI fails cleanly with code 1 when files are missing and credentials are missing
    empty_dir = tmp_path / "empty_raw"
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path / "no_home")
    rc_fail = dl_main(["--data-dir", str(empty_dir)])
    assert rc_fail == 1

