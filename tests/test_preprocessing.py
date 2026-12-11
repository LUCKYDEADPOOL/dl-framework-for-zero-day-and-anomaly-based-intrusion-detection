import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import joblib
import pytest
from src.data.loader import DatasetLoader, EXPECTED_FILES, DatasetError
from src.data.preprocessing import run, transform, load_mapping, targets
from src.utils.config import load_config

@pytest.fixture
def fixture(tmp_path):
    raw=tmp_path/"raw";raw.mkdir()
    labels=["BENIGN","Bot","FTP-Patator","DDoS","DoS Hulk","Infiltration","PortScan","Web Attack - XSS"]
    for i,name in enumerate(EXPECTED_FILES):
        feature=list(range(100))+[0]
        pq.write_table(pa.table({"feature":feature,"copy":feature,"constant":[1]*101,"Flow ID":[str(j) for j in feature],
            "category_feature":["a" if j%2 else "b" for j in feature],"bad":[float(j) if j%5 else float("inf") for j in feature],
            "Label":[labels[i]]*101}),raw/name)
    cfg=load_config();cfg["paths"]["processed_data"]=tmp_path/"processed";cfg["paths"]["preprocessing"]=tmp_path/"artifacts"
    return cfg,DatasetLoader(raw,batch_rows=31)

def test_pipeline(fixture):
    cfg,loader=fixture
    manifest,data,art=run(cfg,loader,"test")
    assert manifest["total_rows"]==808
    assert "Flow ID" in manifest["supervised"]["removed"]
    assert "copy" in manifest["supervised"]["removed"]
    assert "constant" in manifest["supervised"]["removed"]
    assert sum(sum(x.values()) for x in manifest["split_counts"].values())==808
    assert manifest["anomaly_train_rows"]==manifest["anomaly"]["fit_rows"]
    ae=pd.read_parquet(data/"anomaly/train.parquet")
    assert set(ae.binary_target)=={0}
    bundle=joblib.load(art/"supervised.joblib")
    raw=next(loader.iter_batches())
    x=transform(raw,bundle)
    assert np.isfinite(x.to_numpy()).all()
    assert x.shape[1]==len(bundle["feature_names"])
    # Same feature-only grouping prevents duplicates from crossing splits.
    sets=[]
    for part in ("train","validation","test"):
        f=pd.read_parquet(data/"binary"/(part+".parquet"))
        sets.append(set(map(tuple,f[bundle["feature_names"]].to_numpy())))
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    assert set(pd.read_parquet(data/"multiclass/train.parquet").multiclass_target)==set(range(8))

def test_unknown_label():
    _,mapping=load_mapping()
    with pytest.raises(DatasetError,match="Unmapped"):
        targets(pd.DataFrame({"Label":["unknown"]}),mapping)

def test_unseen(fixture):
    cfg,loader=fixture
    # All feature rows are shared across every label in this fixture,
    # so withholding any category forces every group to test.
    cfg["split"]["unseen_attack_labels"]=["Bot"]
    with pytest.raises(DatasetError,match="split is empty"):
        run(cfg,loader,"held")

def test_unseen_and_training_only(tmp_path):
    raw=tmp_path/"raw";raw.mkdir()
    labels=["BENIGN","Bot","FTP-Patator","DDoS","DoS Hulk","Infiltration","PortScan","Web Attack - XSS"]
    for i,name in enumerate(EXPECTED_FILES):
        values=list(range(i*100,i*100+100))
        pq.write_table(pa.table({"feature":values,"Label":[labels[i]]*100}),raw/name)
    cfg=load_config();cfg["paths"]["processed_data"]=tmp_path/"processed";cfg["paths"]["preprocessing"]=tmp_path/"artifacts"
    cfg["split"]["unseen_attack_labels"]=["Bot"]
    loader=DatasetLoader(raw,batch_rows=37)
    manifest,data,art=run(cfg,loader,"held")
    bundle=joblib.load(art/"supervised.joblib")
    ae=joblib.load(art/"anomaly.joblib")
    from src.data.preprocessing import clean,group_hash,partitions
    from src.data.feature_selection import candidates
    train=[]
    for f in loader.iter_batches():
        x=clean(f,["feature"],{"feature":"numeric"})
        part=partitions(group_hash(x),42,[.7,.15,.15],set())
        if f.Label.iloc[0]!="Bot": train.extend(f.loc[part==0,"feature"].tolist())
    assert np.isclose(bundle["means"]["feature"],np.mean(train))
    assert np.isclose(bundle["scaler"].mean_[0],np.mean(train))
    assert np.isclose(ae["means"]["feature"],np.mean([v for v in train if v<100]))
    for key in ("train","validation"):
        assert "Bot" not in set(pd.read_parquet(data/"multiclass"/(key+".parquet")).Label)
    assert "Bot" in set(pd.read_parquet(data/"multiclass/test.parquet").Label)
    assert manifest["total_rows"]==800


def test_mixed_int_widths_and_dictionary_labels(tmp_path):
    raw=tmp_path/"raw";raw.mkdir()
    labels=["BENIGN","Bot","FTP-Patator","DDoS","DoS Hulk","Infiltration","PortScan","Web Attack - XSS"]
    int_types=[pa.int32(),pa.int8(),pa.int64(),pa.int16(),pa.int8(),pa.int16(),pa.int16(),pa.int8()]
    for i,(name,dtype) in enumerate(zip(EXPECTED_FILES,int_types)):
        vals=[j%100 for j in range(40)]
        lbl=pa.array([labels[i]]*40,type=pa.string()).dictionary_encode()
        pq.write_table(pa.table({"feature":pa.array(vals,type=dtype),"Label":lbl}),raw/name)
    cfg=load_config();cfg["paths"]["processed_data"]=tmp_path/"processed";cfg["paths"]["preprocessing"]=tmp_path/"artifacts"
    manifest,data,_=run(cfg,DatasetLoader(raw,batch_rows=25),"mixed")
    assert manifest["total_rows"]==320
    assert (data/"binary/train.parquet").is_file()
