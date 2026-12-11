import numpy as np
import pandas as pd
import pytest
from src.data.loader import EXPECTED_FILES
from src.utils.config import load_config
from src.training.unseen_attack_experiment import prepare,train,evaluate,context
from src.detection.zero_day_detector import known_ids

def test_holdout(tmp_path):
    cfg=load_config()
    for k in ("raw_data","processed_data","preprocessing","models","metrics","figures"): cfg["paths"][k]=tmp_path/k
    cfg["paths"]["raw_data"].mkdir()
    cfg["training"].update(batch_size=32,cpu_threads=1)
    cfg["dataset"]["batch_rows"]=32
    cfg["models"]["autoencoder"].update(encoder_units=[8,4],latent_units=2)
    cfg["models"]["multiclass"].update(conv_filters=[4,8],dense_units=8)
    rng=np.random.default_rng(42)
    labels=["BENIGN","Bot","FTP-Patator","DDoS","DoS Hulk","Infiltration","PortScan","Web Attack XSS"]
    for i,(name,label) in enumerate(zip(EXPECTED_FILES,labels)):
        x=rng.normal(size=(80,4))+i
        df=pd.DataFrame(x,columns=["Duration","Packets","Bytes","Rate"])
        df["Label"]=[label]*80
        if i==1: df.loc[:39,"Label"]="Botnet"
        df.to_parquet(cfg["paths"]["raw_data"]/name,index=False)
    m=prepare(cfg,"held")
    assert set(m["unseen_original_labels"])=={"Bot","Botnet"}
    assert m["split_counts"]["test"]["BOTNET"]==80
    assert not m["split_counts"]["train"].get("BOTNET")
    assert not m["split_counts"]["validation"].get("BOTNET")
    cfg["zero_day"]["withheld_category"]="DOS"
    with pytest.raises(ValueError): context(cfg,"held")
    cfg["zero_day"]["withheld_category"]="BOTNET"
    data=cfg["paths"]["processed_data"]/"held"
    for p in data.glob("*/test.parquet"): p.rename(p.with_suffix(".hidden"))
    info=train(cfg,"held","smoke",1)
    assert "BOTNET" not in info["class_mapping"] and len(info["class_mapping"])==7
    for p in data.glob("*/test.hidden"): p.rename(p.with_suffix(".parquet"))
    result=evaluate(cfg,"held","smoke")
    assert sum(result["supervised_forced_assignments"].values())==80
    assert result["autoencoder"]["tp"]+result["autoencoder"]["fn"]==80
    assert (cfg["paths"]["figures"]/"held"/"smoke"/"zero_day"/"roc_curve.png").exists()
    with pytest.raises(ValueError): known_ids(labels,"BENIGN")
