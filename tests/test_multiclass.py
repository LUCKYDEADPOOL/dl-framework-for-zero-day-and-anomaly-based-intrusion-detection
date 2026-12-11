import json
import numpy as np
import pandas as pd
import pytest
from src.utils.config import load_config
from src.training.train_multiclass import train,evaluate,multiclass_metrics,decode_predictions,CLASSES
from src.models.cnn_multiclass import build_model

def test_shape():
    model=build_model(77)
    assert model.input_shape==(None,77,1) and model.output_shape==(None,8)
    assert model.count_params()==11016

def test_metrics_and_mapping():
    y=np.arange(8)
    p=np.eye(8)
    m=multiclass_metrics(y,p)
    assert m["accuracy"]==m["macro_f1"]==m["weighted_f1"]==m["roc_auc_macro_ovr"]==1
    assert m["confusion_matrix"]==np.eye(8,dtype=int).tolist()
    assert decode_predictions(p)[1]==CLASSES
    assert multiclass_metrics(y[:2],p[:2])["roc_auc_macro_ovr"] is None
    with pytest.raises(ValueError): decode_predictions(np.ones((1,8)))

def test_training(tmp_path):
    cfg=load_config()
    for key in ("processed_data","preprocessing","models","metrics","figures"): cfg["paths"][key]=tmp_path/key
    cfg["training"].update(batch_size=16,cpu_threads=1,early_stopping_patience=2)
    cfg["dataset"]["batch_rows"]=32
    cfg["models"]["multiclass"].update(conv_filters=[4,8],dense_units=4)
    run="fixture";folder=cfg["paths"]["preprocessing"]/run;folder.mkdir(parents=True)
    features=["f0000","f0001","f0002"]
    (folder/"feature_manifest.json").write_text(json.dumps({"supervised":{"output_features":[{"output":c} for c in features]},"target_encoding":{"multiclass":dict(zip(CLASSES,range(8)))}}))
    data=cfg["paths"]["processed_data"]/run/"multiclass";data.mkdir(parents=True)
    rng=np.random.default_rng(42)
    def make(part,y):
        x=rng.normal(size=(len(y),3)).astype(np.float32)+y[:,None].astype(np.float32)
        f=pd.DataFrame(x,columns=features);f["multiclass_target"]=y.astype(np.int8)
        f.to_parquet(data/(part+".parquet"),index=False)
    make("train",np.repeat(np.arange(8),np.arange(1,9)*2))
    make("validation",np.tile(np.arange(8),2))
    assert not (data/"test.parquet").exists()
    info=train(cfg,run,"cnn",epochs=2)
    assert info["class_weights"]["BENIGN"]>info["class_weights"]["WEBATTACK"]
    make("test",np.tile(np.arange(8),2))
    result=evaluate(cfg,run,"cnn")
    assert result["test_rows"]==16 and sum(map(sum,result["confusion_matrix"]))==16
    assert set(CLASSES)<=set(result["classification_report"])
    assert (cfg["paths"]["metrics"]/run/"cnn/multiclass/classification_report.txt").is_file()
    assert (cfg["paths"]["models"]/run/"cnn/multiclass/class_mapping.json").is_file()
    assert len(list((cfg["paths"]["figures"]/run/"cnn/multiclass").glob("*.png")))==3
