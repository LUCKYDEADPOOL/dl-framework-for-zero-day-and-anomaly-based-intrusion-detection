import json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from src.data.loader import DatasetLoader, EXPECTED_FILES
from src.data.eda import collect, analyze, plots, report, category

def test_mapping():
    assert category("Web Attack – Brute Force") == "Web Attack"
    assert category("FTP-Patator") == "Brute Force"
    assert category("Heartbleed") == "DoS"
    assert category(None) == "Unmapped"
    assert category("unexpected") == "Unmapped"

def test_eda(tmp_path):
    raw=tmp_path/"raw";raw.mkdir()
    for name in EXPECTED_FILES:
        pq.write_table(pa.table({"f1":[1.,2.,float("inf"),None],"f2":[2.,4.,6.,8.],"Label":["BENIGN","Bot","DDoS","other"]}),raw/name)
    loader=DatasetLoader(raw,batch_rows=3)
    audit,sample,numeric,inf,groups,binaries,unmapped=collect(loader,tmp_path/"reports",max_rows=20)
    assert audit["total_loaded"]==32 and len(sample)==20 and inf["f1"]==8
    assert groups["Normal"]==8 and binaries["Attack"]==16 and binaries["Unmapped"]==8
    second=collect(loader,tmp_path/"reports",max_rows=20)[1]
    assert sample.equals(second)
    selected,values,corr,outliers,stats=analyze(sample,numeric)
    paths=plots(audit,sample,groups,binaries,selected,values,corr,tmp_path/"figures")
    assert len(paths)==8 and all(p.stat().st_size>0 for p in paths)
    p=report(audit,sample,numeric,inf,groups,binaries,unmapped,selected,corr,outliers,stats,tmp_path/"reports")
    assert p.is_file() and json.loads((p.parent/"eda_statistics.json").read_text())["sample_rows"]==20
