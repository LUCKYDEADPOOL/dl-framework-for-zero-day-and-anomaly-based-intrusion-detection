"""Offline inference using trusted, locally generated baseline artifacts."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import tensorflow as tf
from src.data.preprocessing import transform, load_mapping, clean, group_hash, partitions
from src.training import train_binary as binary, train_multiclass as multi, train_autoencoder as ae
from src.utils.config import load_config
from src.utils.logger import get_logger

def decision(b, m, anomaly, b_conf, m_conf, policy):
    """Return decision and reason; disagreement never confirms an attack."""
    if b_conf < policy["min_binary_confidence"] or m_conf < policy["min_multiclass_confidence"]:
        return "NEEDS REVIEW", "Low supervised confidence"
    if (b == "ATTACK") != (m != "BENIGN"):
        return "NEEDS REVIEW", "Supervised models disagree"
    if b == "ATTACK":
        return "KNOWN ATTACK", "Both supervised models indicate attack"
    if anomaly:
        return "SUSPICIOUS", "Benign classifications but abnormal reconstruction"
    return "NORMAL", "Both supervised models indicate benign; reconstruction within threshold"

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

class DetectionEngine:
    def __init__(self, cfg, run="baseline", binary_run="cnn", multiclass_run="cnn", anomaly_run="ae"):
        self.policy = dict(cfg["detection"])
        for k in ("min_binary_confidence","min_multiclass_confidence"):
            v=self.policy[k]
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not 0.5<=v<=1:
                raise ValueError(f"{k} must be between 0.5 and 1")
        self.batch_size=self.policy["batch_size"]
        if type(self.batch_size) is not int or self.batch_size<1: raise ValueError("Invalid detection batch size")
        binary.configure(cfg["project"]["seed"],cfg["training"]["cpu_threads"])
        folder=Path(cfg["paths"]["preprocessing"])/binary.safe_name(run)
        manifest=read_json(folder/"feature_manifest.json")
        if manifest.get("unseen_original_labels"): raise ValueError("Use the full baseline, not a withheld experiment")
        self.manifest=manifest
        self.classes,_=load_mapping(folder/"label_mapping.yaml")
        sf,digest=binary.manifest_info(cfg,run)
        mf,md=multi.manifest_info(cfg,run)
        af,ad,_,_=ae.manifest_info(cfg,run)
        if sf!=mf or digest!=md or digest!=ad: raise ValueError("Inconsistent manifest")
        self.supervised,self.anomaly=[joblib.load(folder/(k+".joblib")) for k in ("supervised","anomaly")]
        for bundle,features,key in ((self.supervised,sf,"supervised"),(self.anomaly,af,"anomaly")):
            if bundle["feature_names"]!=features or bundle["manifest"]!=manifest[key]:
                raise ValueError("Preprocessing bundle does not match manifest")
        self.required_features=sorted(set(self.supervised["numeric"]+self.supervised["categorical"]+
                                          self.anomaly["numeric"]+self.anomaly["categorical"]))
        paths=[binary.output_dirs(cfg,run,binary_run)[0],multi.output_dirs(cfg,run,multiclass_run)[0],ae.output_dirs(cfg,run,anomaly_run)[0]]
        for folder_, features, model_run in zip(paths,(sf,sf,af),(binary_run,multiclass_run,anomaly_run)):
            info=read_json(folder_/"training_metadata.json")
            if info["manifest_sha256"]!=digest or info["features"]!=features or info["preprocessing_run"]!=run or info["model_run"]!=model_run:
                raise ValueError(f"Incompatible model metadata: {folder_}")
        if read_json(paths[1]/"class_mapping.json")!={str(i):c for i,c in enumerate(self.classes)}:
            raise ValueError("Invalid multiclass mapping")
        cal=read_json(paths[2]/"threshold.json")
        if cal["manifest_sha256"]!=digest or cal["model_sha256"]!=hashlib.sha256((paths[2]/"best.keras").read_bytes()).hexdigest():
            raise ValueError("Anomaly threshold provenance mismatch")
        self.threshold=float(cal["threshold"])
        if not np.isfinite(self.threshold) or self.threshold<0: raise ValueError("Invalid anomaly threshold")
        self.binary_threshold=float(read_json(paths[0]/"training_metadata.json")["threshold"])
        if not 0<self.binary_threshold<1: raise ValueError("Invalid binary threshold")
        self.binary,self.multiclass,self.autoencoder=[tf.keras.models.load_model(p/"best.keras",compile=False) for p in paths]
        for model,inp,out in ((self.binary,(len(sf),1),1),(self.multiclass,(len(sf),1),8),(self.autoencoder,(len(af),),len(af))):
            if model.input_shape[1:]!=inp or model.output_shape[1:]!=(out,): raise ValueError("Incompatible model dimensions")

    def select_test_records(self, frame):
        """Recover the baseline feature-group test assignment from raw records."""
        columns=self.manifest["raw_group_columns"]
        types=self.supervised["types"]
        ratios=self.manifest["requested_split_fractions"]
        h=group_hash(clean(frame,columns,types))
        mask=partitions(h,self.manifest["seed"],[ratios[k] for k in ("train","validation","test")],set())==2
        return frame.loc[mask]

    def predict(self, frame):
        """Accept raw features only; return one result per input row, in original order."""
        if not isinstance(frame,pd.DataFrame) or frame.empty or not frame.columns.is_unique:
            raise ValueError("Expected a nonempty DataFrame with unique columns")
        missing=set(self.required_features)-set(frame.columns)
        if missing: raise ValueError(f"Missing required raw features: {sorted(missing)}")
        if frame[self.required_features].isna().all(axis=1).any(): raise ValueError("Row contains no observed required features")
        records=[]
        for start in range(0,len(frame),self.batch_size):
            chunk=frame.iloc[start:start+self.batch_size]
            # Identical fitted transformations; no label or source-file columns consumed.
            x=transform(chunk,self.supervised).to_numpy(dtype=np.float32)[...,None]
            z=transform(chunk,self.anomaly).to_numpy(dtype=np.float32)
            b=np.asarray(self.binary(x,training=False)).reshape(-1)
            m=np.asarray(self.multiclass(x,training=False))
            errors=ae.reconstruction_errors(self.autoencoder,z)
            if b.shape!=(len(chunk),) or m.shape!=(len(chunk),8) or not np.isfinite(b).all() or not np.isfinite(m).all() or ((b<0)|(b>1)).any() or ((m<0)|(m>1)).any() or not np.allclose(m.sum(axis=1),1,atol=1e-5):
                raise ValueError("Invalid model probabilities")
            for p,probs,error in zip(b,m,errors):
                bp="ATTACK" if p>=self.binary_threshold else "BENIGN"
                bc=float(p if bp=="ATTACK" else 1-p)
                i=int(probs.argmax()); mp=self.classes[i]; mc=float(probs[i])
                flag=bool(error>self.threshold)
                final,reason=decision(bp,mp,flag,bc,mc,self.policy)
                records.append({"traffic_status":final,"binary_prediction":bp,"binary_confidence":bc,
                    "binary_probabilities":{"BENIGN":float(1-p),"ATTACK":float(p)},
                    "multiclass_prediction":mp,"multiclass_confidence":mc,
                    "multiclass_probabilities":dict(zip(self.classes,map(float,probs))),
                    "anomaly_score":float(error),"anomaly_threshold":self.threshold,"is_anomaly":flag,
                    "final_decision":final,"decision_reason":reason})
        return pd.DataFrame(records,index=frame.index)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,type=Path);p.add_argument("--limit",type=int,default=10)
    p.add_argument("--held-out",action="store_true",help="Select baseline test groups from raw input");p.add_argument("--run-name",default="baseline");p.add_argument("--binary-run",default="cnn")
    p.add_argument("--multiclass-run",default="cnn");p.add_argument("--anomaly-run",default="ae")
    a=p.parse_args(argv)
    try:
        cfg=load_config();log=get_logger(log_dir=cfg["paths"]["logs"],**cfg["logging"])
        if a.limit<1: raise ValueError("--limit must be positive")
        engine=DetectionEngine(cfg,a.run_name,a.binary_run,a.multiclass_run,a.anomaly_run)
        if a.held_out:
            if a.input.suffix.lower()!=".parquet": raise ValueError("--held-out requires original raw Parquet")
            selected=[]; remaining=a.limit
            with pq.ParquetFile(a.input) as f:
                for batch in f.iter_batches(batch_size=8192):
                    part=engine.select_test_records(batch.to_pandas(types_mapper=pd.ArrowDtype,ignore_metadata=True)).head(remaining)
                    if len(part): selected.append(part);remaining-=len(part)
                    if remaining==0: break
            if not selected: raise ValueError("No baseline test groups found in input")
            frame=pd.concat(selected,ignore_index=True)
        elif a.input.suffix.lower()==".csv": frame=pd.read_csv(a.input,nrows=a.limit)
        elif a.input.suffix.lower()==".parquet":
            with pq.ParquetFile(a.input) as f:
                frame=next(f.iter_batches(batch_size=a.limit)).to_pandas()
        else: raise ValueError("Input must be raw CSV or Parquet")
        result=engine.predict(frame)
        print(result.to_json(orient="records",indent=2));log.info("Inference completed: %s rows",len(result));return 0
    except Exception as exc:
        if "log" in locals(): log.exception("Inference failed")
        print(f"Inference failed: {exc}",file=sys.stderr);return 1

if __name__=="__main__": raise SystemExit(main())
