import json
import numpy as np
import pandas as pd
import pytest
from src.utils.config import load_config
from src.training.train_binary import train,evaluate,binary_metrics,manifest_info
from src.models.cnn_binary import build_model

def test_metrics():
    m=binary_metrics(np.array([0,0,1,1]),np.array([.1,.9,.8,.2]))
    assert m["confusion_matrix"]==[[1,1],[1,1]]
    assert m["accuracy"]==m["precision"]==m["recall"]==m["f1_score"]==m["false_positive_rate"]==.5
    assert m["roc_auc"]==.5

def test_binary_training(tmp_path):
    cfg=load_config()
    for key in ("processed_data","preprocessing","models","metrics","figures"):
        cfg["paths"][key]=tmp_path/key
    cfg["training"].update(batch_size=16,cpu_threads=1,early_stopping_patience=2)
    cfg["dataset"]["batch_rows"]=32
    cfg["models"]["binary"].update(conv_filters=[4,8],dense_units=4)
    run="fixture"
    folder=cfg["paths"]["preprocessing"]/run;folder.mkdir(parents=True)
    features=["f0000","f0001","f0002"]
    (folder/"feature_manifest.json").write_text(json.dumps({"supervised":{"output_features":[{"output":c} for c in features]},"target_encoding":{"binary":{"BENIGN":0,"ATTACK":1}}}))
    data=cfg["paths"]["processed_data"]/run/"binary";data.mkdir(parents=True)
    rng=np.random.default_rng(42)
    def make(part,n):
        y=(np.arange(n)%4==0).astype(int) if part=="train" else np.arange(n)%2
        x=rng.normal(size=(n,3)).astype(np.float32)+y[:,None].astype(np.float32)
        f=pd.DataFrame(x,columns=features);f["binary_target"]=y.astype(np.int8)
        f.to_parquet(data/(part+".parquet"),index=False)
    make("train",64);make("validation",32)
    # Test file intentionally absent during fit.
    info=train(cfg,run,"cnn",epochs=2)
    assert info["train_rows"]==64 and info["validation_rows"]==32
    assert np.isclose(info["class_weights"]["0"],2/3) and info["class_weights"]["1"]==2.0
    assert info["input_shape"]==[3,1]
    make("test",32)
    m=evaluate(cfg,run,"cnn")
    assert m["test_rows"]==32 and sum(map(sum,m["confusion_matrix"]))==32
    assert 0<=m["roc_auc"]<=1
    assert (cfg["paths"]["models"]/run/"cnn/binary/best.keras").is_file()
    assert (cfg["paths"]["metrics"]/run/"cnn/binary/history.json").is_file()
    assert len(list((cfg["paths"]["figures"]/run/"cnn/binary").glob("*.png")))==3
    with pytest.raises(FileExistsError): train(cfg,run,"cnn",epochs=1)

def test_single_class_metrics():
    m=binary_metrics(np.array([1,1]),np.array([.2,.8]))
    assert m["roc_auc"] is None and m["false_positive_rate"] is None

def test_default_architecture():
    model=build_model(77)
    assert model.input_shape==(None,77,1) and model.output_shape==(None,1)
    assert model.count_params()==10561
