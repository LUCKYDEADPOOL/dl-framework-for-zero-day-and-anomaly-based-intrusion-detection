import json
import shutil
import numpy as np
import pandas as pd
import pytest
from src.utils.config import ROOT,load_config
from src.models.autoencoder import build_model
from src.training.train_autoencoder import train,evaluate,choose_threshold,anomaly_metrics

def test_threshold_and_metrics():
    c=choose_threshold(np.arange(100),95)
    assert c["observed_benign_validation_fpr"]<=.05
    assert c["threshold"]==95
    r=anomaly_metrics(np.array([0,0,1,1]),np.array([0,1,2,3]),1)
    assert r["roc_auc"]==r["pr_auc"]==r["f1_score"]==1
    assert r["confusion_matrix"]==[[2,0],[0,2]]
    assert anomaly_metrics([0],[0],1)["roc_auc"] is None

def test_model():
    m=build_model(3)
    assert m.input_shape==(None,3) and m.output_shape==(None,3)
    assert m.get_layer("latent").units==2

def test_pipeline(tmp_path):
    cfg=load_config()
    for k in ("processed_data","preprocessing","models","metrics","figures"): cfg["paths"][k]=tmp_path/k
    cfg["training"].update(batch_size=8,cpu_threads=1,early_stopping_patience=2)
    cfg["dataset"]["batch_rows"]=16
    cfg["models"]["autoencoder"].update(encoder_units=[8,4],latent_units=2,threshold_percentile=90)
    run="fixture";folder=cfg["paths"]["preprocessing"]/run;folder.mkdir(parents=True)
    f=["f0000","f0001","f0002"]
    (folder/"feature_manifest.json").write_text(json.dumps({"anomaly":{"benign_only":True,"output_features":[{"output":v} for v in f]},"target_encoding":{"binary":{"BENIGN":0,"ATTACK":1}},"unseen_original_labels":["Bot"]}))
    shutil.copyfile(ROOT/"label_mapping.yaml",folder/"label_mapping.yaml")
    data=cfg["paths"]["processed_data"]/run/"anomaly";data.mkdir(parents=True)
    rng=np.random.default_rng(42)
    def make(part,labels):
        y=np.array([int(v!="BENIGN") for v in labels]);x=rng.normal(size=(len(y),3)).astype(np.float32)+y[:,None].astype(np.float32)*4
        df=pd.DataFrame(x,columns=f);df["binary_target"]=y.astype(np.int8);df["Label"]=labels
        df.to_parquet(data/(part+".parquet"),index=False)
    make("train",["BENIGN"]*32+["DDoS"])
    make("validation",["BENIGN"]*20+["DDoS"]*10)
    with pytest.raises(ValueError,match="Attack record"): train(cfg,run,"ae",2)
    make("train",["BENIGN"]*32)
    # No test file exists until training and threshold calibration finish.
    info=train(cfg,run,"ae",2)
    assert info["training"]["benign_train_rows"]==32
    assert info["calibration"]["benign_validation_rows"]==20
    assert info["calibration"]["observed_benign_validation_fpr"]<=.1+1e-9
    make("test",["BENIGN"]*10+["DDoS"]*7+["Bot"]*5)
    r=evaluate(cfg,run,"ae")
    assert r["overall"]["rows"]==22
    assert r["subgroups"]["withheld_attack"]["rows"]==5
    assert r["subgroups"]["known_attack"]["rows"]==7
    assert r["withheld_attack_vs_benign"]["rows"]==15
    assert len(list((cfg["paths"]["figures"]/run/"ae/anomaly").glob("*.png")))==4
