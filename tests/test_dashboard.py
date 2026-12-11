import io
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from dashboard.components.data import record_at,read_upload,report_runs
from src.utils.config import ROOT

def test_record(tmp_path):
    path=tmp_path/"records.parquet"
    pd.DataFrame({"x":range(10),"Label":["BENIGN"]*10}).to_parquet(path,row_group_size=3)
    assert record_at(path,path.stat().st_mtime_ns,7).x.iloc[0]==7
    with pytest.raises(ValueError):record_at(path,path.stat().st_mtime_ns,10)
    class Upload(io.BytesIO):
        @property
        def size(self):return len(self.getvalue())
    assert read_upload(Upload(b"x,y\n1,2\n")).shape==(1,2)
    with pytest.raises(ValueError):read_upload(Upload(b"x\n1\n2\n"))
    assert report_runs(tmp_path)==[]

def test_navigation():
    app=AppTest.from_file(str(ROOT/"dashboard/app.py")).run()
    assert not app.exception
    assert app.metric[0].value=="—"
    for page in ["Traffic Analysis","Intrusion Detection","Zero-Day Simulation","Model Performance","About Project","Overview"]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception
        assert not app.error
    app.sidebar.radio[0].set_value("About Project").run()
    assert "Lokesh Bohra" in app.table[0].value.to_string()

def test_record_to_dashboard(tmp_path,monkeypatch):
    import src.utils.config as config
    import src.detection.detection_engine as de
    from src.data.loader import EXPECTED_FILES
    cfg=config.load_config()
    for k in ("raw_data","models","preprocessing","metrics","figures"):cfg["paths"][k]=tmp_path/k
    cfg["paths"]["raw_data"].mkdir()
    pd.DataFrame({"x":[1.,2.],"Label":["BENIGN","Bot"]}).to_parquet(cfg["paths"]["raw_data"]/EXPECTED_FILES[0])
    monkeypatch.setattr(config,"load_config",lambda:cfg)
    # UI contract stub only; real model inference is exercised in test_detection_engine.py.
    class Stub:
        def __init__(self,cfg):pass
        def predict(self,frame):
            assert list(frame.columns)==["x"]
            return pd.DataFrame([dict(final_decision="NORMAL",decision_reason="UI fixture",binary_prediction="BENIGN",binary_confidence=.9,multiclass_prediction="BENIGN",multiclass_confidence=.9,anomaly_score=.1,anomaly_threshold=1.,is_anomaly=False,multiclass_probabilities={"BENIGN":.9,"BOTNET":.1})])
    monkeypatch.setattr(de,"DetectionEngine",Stub)
    app=AppTest.from_file(str(ROOT/"dashboard/app.py")).run()
    app.sidebar.radio[0].set_value("Traffic Analysis").run()
    assert not app.error
    app.button[0].click().run()
    app.sidebar.radio[0].set_value("Intrusion Detection").run()
    app.button[0].click().run()
    assert not app.error
    assert app.metric[0].value=="BENIGN"
    app.sidebar.radio[0].set_value("Overview").run()
    assert app.metric[0].value=="1"
