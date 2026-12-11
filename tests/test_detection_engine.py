import numpy as np
import pandas as pd
import pytest
from src.data.loader import EXPECTED_FILES,DatasetLoader
from src.data.preprocessing import run,clean,group_hash,partitions
from src.utils.config import load_config
from src.training import train_binary,train_multiclass,train_autoencoder
from src.detection.detection_engine import DetectionEngine,decision

@pytest.mark.parametrize("b,m,a,bc,mc,want",[
("BENIGN","BENIGN",False,.9,.9,"NORMAL"),
("BENIGN","BENIGN",True,.9,.9,"SUSPICIOUS"),
("ATTACK","BOTNET",False,.9,.9,"KNOWN ATTACK"),
("ATTACK","BOTNET",True,.9,.9,"KNOWN ATTACK"),
("ATTACK","BENIGN",True,.9,.9,"NEEDS REVIEW"),
("BENIGN","DOS",False,.9,.9,"NEEDS REVIEW"),
("ATTACK","DOS",True,.7,.9,"NEEDS REVIEW")])
def test_rules(b,m,a,bc,mc,want):
    assert decision(b,m,a,bc,mc,{"min_binary_confidence":.8,"min_multiclass_confidence":.8})[0]==want

def test_integration(tmp_path):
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
    engine=DetectionEngine(cfg)
    raw=pd.concat(list(loader.iter_batches()),ignore_index=True)
    cols=manifest["raw_group_columns"]
    test=raw.loc[partitions(group_hash(clean(raw,cols,{c:"numeric" for c in cols})),42,[.7,.15,.15],set())==2].head(5)
    assert engine.select_test_records(raw).head(5).equals(test)
    output=engine.predict(test)
    assert output.index.equals(test.index)
    assert len(output)==5
    assert np.allclose([sum(p.values()) for p in output.multiclass_probabilities],1)
    assert np.allclose([sum(p.values()) for p in output.binary_probabilities],1)
    assert (output.is_anomaly==(output.anomaly_score>output.anomaly_threshold)).all()
    assert engine.predict(test.drop(columns=["Label","source_file"])).equals(output)
    with pytest.raises(ValueError,match="Missing required"): engine.predict(test.drop(columns=[cols[0]]))
    with pytest.raises(ValueError): engine.predict(test.iloc[:0])
    with pytest.raises(ValueError): engine.predict(test.assign(**{cols[0]:"invalid"}))
    print("SYNTHETIC HELD-OUT PREDICTIONS:",output.to_json(orient="records"))
