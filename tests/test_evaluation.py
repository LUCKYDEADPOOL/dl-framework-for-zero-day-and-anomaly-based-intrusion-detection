import numpy as np
import pandas as pd
from src.data.loader import EXPECTED_FILES,DatasetLoader
from src.data.preprocessing import run
from src.utils.config import load_config
from src.training import train_binary,train_multiclass,train_autoencoder
from src.evaluation.metrics import evaluate, classification, integrated

def test_metrics():
    r,cm=classification(np.array([0,0,1,1]),np.array([0,1,1,1]),[0,1],np.array([.1,.7,.8,.9]))
    assert r["accuracy"]==.75 and r["false_positive_rate"]==.5 and r["roc_auc"]==1
    r,cm,names=integrated(np.array([0,1]),["NORMAL","NEEDS REVIEW"])
    assert r["coverage"]==.5 and r["accuracy"]==1 and r["all_record_attack_detection_rate"]==0
    r,cm,names=integrated(np.array([0,1]),["SUSPICIOUS","NEEDS REVIEW"])
    assert r["accuracy"] is None and r["coverage"]==0

def test_comparison(tmp_path):
    cfg=load_config()
    for k in ("raw_data","processed_data","preprocessing","models","metrics","figures"): cfg["paths"][k]=tmp_path/k
    cfg["paths"]["raw_data"].mkdir()
    cfg["training"].update(batch_size=32,cpu_threads=1)
    cfg["dataset"]["batch_rows"]=32
    cfg["models"]["autoencoder"].update(encoder_units=[8,4],latent_units=2)
    for k in ("binary","multiclass"): cfg["models"][k].update(conv_filters=[4,8],dense_units=8)
    rng=np.random.default_rng(42)
    labels=["BENIGN","Bot","FTP-Patator","DDoS","DoS Hulk","Infiltration","PortScan","Web Attack XSS"]
    for i,(name,label) in enumerate(zip(EXPECTED_FILES,labels)):
        df=pd.DataFrame(rng.normal(size=(80,4))+i,columns=["Duration","Packets","Bytes","Rate"])
        df["Label"]=label;df.to_parquet(cfg["paths"]["raw_data"]/name,index=False)
    loader=DatasetLoader(cfg["paths"]["raw_data"],32)
    manifest,_,_=run(cfg,loader,"baseline")
    train_binary.train(cfg,"baseline","cnn",1)
    train_multiclass.train(cfg,"baseline","cnn",1)
    train_autoencoder.train(cfg,"baseline","ae",1)
    from src.training import unseen_attack_experiment as held
    held.prepare(cfg,"zero_day_botnet")
    held.train(cfg,"zero_day_botnet","experiment",1)
    df=evaluate(cfg)
    assert len(df)==6
    assert df.loc[df.model=="withheld_autoencoder","rows"].iloc[0]>80
    assert (cfg["paths"]["metrics"]/"comparison"/"model_comparison.csv").exists()
    assert (cfg["paths"]["figures"]/"comparison"/"baseline_binary_roc.png").exists()
