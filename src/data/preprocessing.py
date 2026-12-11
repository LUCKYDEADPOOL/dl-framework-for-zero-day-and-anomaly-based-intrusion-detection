"""Streaming train-only preprocessing for supervised and benign-only experiments."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import uuid
import sys

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import yaml

from src.data.loader import DatasetLoader, DatasetError, LABEL, SOURCE
from src.data.feature_selection import candidates, normalized, FeatureInspector
from src.utils.config import ROOT, load_config
from src.utils.logger import get_logger

TARGETS=["binary_target","multiclass_target"]
PARTITIONS=("train","validation","test")

def load_mapping(path=ROOT/"label_mapping.yaml"):
    data=yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    classes=data["classes"]
    if classes != ["BENIGN","BOTNET","BRUTEFORCE","DDOS","DOS","INFILTRATION","PORTSCAN","WEBATTACK"]:
        raise ValueError("Unexpected class order")
    mapping={}
    for i,c in enumerate(classes):
        for alias in data["aliases"][c]:
            k=normalized(alias)
            if k in mapping and mapping[k]!=i: raise ValueError(f"Ambiguous label alias {alias}")
            mapping[k]=i
    return classes,mapping

def targets(frame,mapping):
    y=frame[LABEL].map(lambda v: mapping.get(normalized(v),-1) if not pd.isna(v) else -1).to_numpy(dtype=np.int64)
    if (y<0).any():
        unknown=frame.loc[y<0,LABEL].unique().tolist()
        raise DatasetError(f"Unmapped or missing labels: {unknown!r}. Review label_mapping.yaml; no rows dropped.")
    return y

def clean(frame, columns, types):
    if not frame.columns.is_unique: raise ValueError("Duplicate input columns")
    out={}
    for c in columns:
        if c not in frame: raise ValueError(f"Missing required inference feature: {c}")
        if types[c]=="numeric":
            # Strict conversion: reject invalid nonnumeric values, normalize infinity.
            x=pd.to_numeric(frame[c],errors="raise").to_numpy(dtype=np.float64,na_value=np.nan,copy=True)
            x[~np.isfinite(x)]=np.nan
            x[x==0]=0.0
            out[c]=x
        else:
            # Prefix distinguishes literal strings from the missing token.
            out[c]=frame[c].map(lambda v: "M:" if pd.isna(v) else "V:"+str(v)).astype(str).to_numpy()
    return pd.DataFrame(out,index=frame.index)

def group_hash(frame):
    return pd.util.hash_pandas_object(frame,index=False).to_numpy(dtype=np.uint64)

def partitions(hashes,seed,ratios,forced):
    # SplitMix64: stable mixing of the raw feature fingerprint and seed.
    x=hashes.copy() ^ np.uint64(seed % (1<<64))
    with np.errstate(over="ignore"):
        x=(x ^ (x>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
        x=(x ^ (x>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
        x=x ^ (x>>np.uint64(31))
    u=(x>>np.uint64(11)).astype(np.float64)/(1<<53)
    result=np.where(u<ratios[0],0,np.where(u<ratios[0]+ratios[1],1,2))
    if forced: result[np.fromiter((int(h) in forced for h in hashes),dtype=bool,count=len(hashes))]=2
    return result

def batches(path,batch_rows):
    with pq.ParquetFile(path) as f:
        for batch in f.iter_batches(batch_size=batch_rows,use_threads=False):
            yield batch.to_pandas(types_mapper=pd.ArrowDtype,ignore_metadata=True)

def fit_bundle(path,columns,types,excluded,batch_rows,benign_only,max_categories):
    inspector=FeatureInspector(columns)
    sums={c:0.0 for c in columns if types[c]=="numeric"}
    counts=Counter(); levels={c:set() for c in columns if types[c]=="categorical"}
    n=0
    for frame in batches(path,batch_rows):
        if benign_only: frame=frame[frame["binary_target"]==0]
        if frame.empty: continue
        x=clean(frame,columns,types); n+=len(x)
        # Categorical missing token is intentionally a category.
        inspector.update(x)
        for c in sums:
            z=x[c].to_numpy(); finite=np.isfinite(z)
            sums[c]+=float(z[finite].sum());counts[c]+=int(finite.sum())
        for c in levels:
            levels[c].update(x[c].unique())
            if len(levels[c])>max_categories:
                raise DatasetError(f"Categorical feature {c!r} exceeds {max_categories} training levels; review identifier exclusions")
    if not n: raise DatasetError("No benign training rows" if benign_only else "No training rows")
    kept,removed=inspector.finish(types)
    numeric=[c for c in kept if types[c]=="numeric"]; cats=[c for c in kept if types[c]=="categorical"]
    if not kept: raise DatasetError("No nonconstant training features remain")
    means={c:sums[c]/counts[c] for c in numeric}
    if not all(np.isfinite(v) for v in means.values()): raise DatasetError("Nonfinite training imputation mean")
    scaler=StandardScaler() if numeric else None
    if scaler:
        for frame in batches(path,batch_rows):
            if benign_only: frame=frame[frame["binary_target"]==0]
            if len(frame): scaler.partial_fit(clean(frame,numeric,types).fillna(means))
    encoder=None
    if cats:
        encoder=OneHotEncoder(categories=[sorted(levels[c]) for c in cats],handle_unknown="ignore",sparse_output=False,dtype=np.float32)
        # Every listed level was observed in training; one row is sufficient
        # to initialize explicitly enumerated categories.
        encoder.fit(pd.DataFrame({c:[sorted(levels[c])[0]] for c in cats}))
    names=[f"f{i:04d}" for i in range(len(numeric)+sum(len(levels[c]) for c in cats))]
    descriptions=[{"output":names[i],"source":c,"category":None} for i,c in enumerate(numeric)]
    j=len(numeric)
    for c in cats:
        for level in sorted(levels[c]):
            descriptions.append({"output":names[j],"source":c,"category":level});j+=1
    manifest={"retained":kept,"removed":{**excluded,**removed},"output_features":descriptions,"fit_rows":n,"benign_only":benign_only,
              "redundancy_method":"training-only SHA-256 of per-value hashes; constant and exact-value-equivalent columns; no correlation-based removal"}
    return {"numeric":numeric,"categorical":cats,"types":types,"means":means,"scaler":scaler,"encoder":encoder,"feature_names":names,"manifest":manifest}

def transform(frame,bundle):
    """Same deterministic transform for every partition and inference."""
    numeric=bundle["numeric"]; cats=bundle["categorical"]
    x=clean(frame,numeric+cats,bundle["types"])
    pieces=[]
    if numeric: pieces.append(bundle["scaler"].transform(x[numeric].fillna(bundle["means"])))
    if cats: pieces.append(bundle["encoder"].transform(x[cats]))
    values=np.concatenate(pieces,axis=1).astype(np.float32)
    if not np.isfinite(values).all(): raise DatasetError("Nonfinite transformed feature; inspect raw values")
    return pd.DataFrame(values,columns=bundle["feature_names"],index=frame.index)

def write_frame(stack,writers,key,path,frame,widen_numeric=False):
    table=pa.Table.from_pandas(frame,preserve_index=False)
    fields=[]; arrays=[]
    for field,col in zip(table.schema,table.columns):
        t=field.type
        if pa.types.is_dictionary(t):
            target_t=t.value_type
        elif widen_numeric and field.name not in TARGETS and pa.types.is_signed_integer(t):
            target_t=pa.int64()
        elif widen_numeric and field.name not in TARGETS and pa.types.is_unsigned_integer(t):
            target_t=pa.uint64()
        elif widen_numeric and pa.types.is_floating(t):
            target_t=pa.float64()
        else:
            target_t=t
        if target_t != t:
            col=col.cast(target_t)
        fields.append(pa.field(field.name,target_t,nullable=field.nullable))
        arrays.append(col)
    table=pa.Table.from_arrays(arrays,schema=pa.schema(fields))
    if key not in writers:
        path.parent.mkdir(parents=True,exist_ok=True)
        writers[key]=stack.enter_context(pq.ParquetWriter(path,table.schema,compression="snappy"))
    writers[key].write_table(table)

def run(cfg,loader,run_name=None,mapping_path=ROOT/"label_mapping.yaml",logger=None):
    if loader.sample_fraction!=1 and logger:
        logger.warning("Running preprocessing on a subset (sample_fraction=%.4f); documented as development_sample.", loader.sample_fraction)
    classes,mapping=load_mapping(mapping_path)
    metadata=loader.inspect(); schema=next(iter(metadata.values()))
    feature_cols,excluded=candidates(schema["columns"]+[SOURCE],cfg.get("preprocessing",{}).get("exclude_columns",[]))
    if not feature_cols: raise DatasetError("No candidate features")
    types={c:("numeric" if schema["arrow_dtypes"][c].startswith(("int","uint","float","double","halffloat")) else "categorical") for c in feature_cols}
    ratios=[cfg["split"][k] for k in PARTITIONS]
    seed=cfg["project"]["seed"];batch_rows=loader.batch_rows
    max_categories=cfg.get("preprocessing",{}).get("max_categories",128)
    if type(max_categories) is not int or max_categories<1: raise ValueError("max_categories must be positive")
    unseen=set(cfg["split"].get("unseen_attack_labels",[]))
    if any(mapping.get(normalized(label),-1)<=0 for label in unseen):
        raise ValueError("Unseen labels must map to known non-benign attack labels")
    # Force all feature-equivalent rows of a held-out original label into test.
    forced=set()
    seen_unseen=set()
    if unseen:
        for frame in loader.iter_batches(metadata):
            mask=frame[LABEL].isin(unseen).to_numpy(dtype=bool)
            if mask.any():
                seen_unseen.update(frame.loc[mask,LABEL].tolist())
                forced.update(map(int,group_hash(clean(frame.loc[mask],feature_cols,types))))
        if seen_unseen!=unseen: raise DatasetError(f"Configured unseen labels not found: {unseen-seen_unseen}")
    name=run_name or "run-"+uuid.uuid4().hex[:12]
    from src.utils.paths import safe_name
    safe_name(name)
    processed=Path(cfg["paths"]["processed_data"]); artifacts=Path(cfg["paths"]["preprocessing"])
    processed.mkdir(parents=True,exist_ok=True);artifacts.mkdir(parents=True,exist_ok=True)
    final_data=processed/name; final_art=artifacts/name
    if final_data.exists() or final_art.exists(): raise FileExistsError(f"Run already exists: {name}")
    stage_data=Path(tempfile.mkdtemp(prefix=".stage-",dir=processed))
    stage_art=Path(tempfile.mkdtemp(prefix=".stage-",dir=artifacts))
    try:
        with tempfile.TemporaryDirectory(prefix="split-",dir=stage_data) as tmp:
            tmp=Path(tmp); counts={k:Counter() for k in PARTITIONS}; original=Counter(); writers={}
            # Grouping by all candidate raw features (not labels/identifiers).
            # Track unique feature fingerprints in disk-backed SQLite, not full rows.
            import sqlite3
            from contextlib import closing
            duplicate=0
            with closing(sqlite3.connect(tmp/"groups.sqlite")) as db, ExitStack() as stack:
                db.execute("CREATE TABLE groups (h BLOB PRIMARY KEY) WITHOUT ROWID")
                for frame in loader.iter_batches(metadata):
                    y=targets(frame,mapping); original.update(map(int,y))
                    clean_x=clean(frame,feature_cols,types); h=group_hash(clean_x)
                    before=db.total_changes
                    db.executemany("INSERT OR IGNORE INTO groups VALUES (?)",((int(v).to_bytes(8,"little"),) for v in h))
                    duplicate+=len(h)-(db.total_changes-before);db.commit()
                    part=partitions(h,seed,ratios,forced)
                    for i,key in enumerate(PARTITIONS):
                        mask=part==i
                        if not mask.any(): continue
                        subset=frame.loc[mask,feature_cols+[LABEL,SOURCE]].copy()
                        subset["binary_target"]=(y[mask]!=0).astype(np.int8)
                        subset["multiclass_target"]=y[mask].astype(np.int8)
                        counts[key].update(map(int,y[mask]))
                        write_frame(stack,writers,key,tmp/(key+".parquet"),subset,widen_numeric=True)
            if any(not counts[k] for k in PARTITIONS): raise DatasetError("A split is empty; review dataset and group sizes")
            # Do not silently omit classes that vanished from training.
            held_classes={mapping[normalized(label)] for label in unseen}
            absent=set(original)-set(counts["train"])-held_classes
            if absent: raise DatasetError(f"Observed classes absent from train: {[classes[i] for i in sorted(absent)]}; review seed/group sizes or use a larger sample_fraction (e.g. 1.0)")
            supervised=fit_bundle(tmp/"train.parquet",feature_cols,types,excluded,batch_rows,False,max_categories)
            anomaly=fit_bundle(tmp/"train.parquet",feature_cols,types,excluded,batch_rows,True,max_categories)
            joblib.dump(supervised,stage_art/"supervised.joblib")
            joblib.dump(anomaly,stage_art/"anomaly.joblib")
            manifest={"classes":classes,"supervised":supervised["manifest"],"anomaly":anomaly["manifest"],
                      "scope":"full" if loader.sample_fraction==1 else "development_sample",
                      "sample_fraction":loader.sample_fraction,
                      "split_counts":{k:{classes[i]:v for i,v in c.items()} for k,c in counts.items()},
                      "total_rows":sum(original.values()),"candidate_feature_duplicate_fingerprint_count":duplicate,
                      "duplicate_policy":"retain all; same candidate-feature fingerprint assigned to same split; probabilistic hash collisions conservatively group rows",
                      "seed":seed,"unseen_original_labels":sorted(unseen),"anomaly_train_rows":counts["train"][0],
                      "requested_split_fractions":dict(zip(PARTITIONS,ratios)),
                      "achieved_split_fractions":{k:sum(c.values())/sum(original.values()) for k,c in counts.items()},
                      "classes_absent_by_split":{k:[classes[i] for i in sorted(set(original)-set(c))] for k,c in counts.items()},
                      "class_counts_before_split":{classes[i]:v for i,v in original.items()},
                      "raw_group_columns":feature_cols,
                      "limitations":"Group split is not stratified; post-transform collisions and correlated flows are not guaranteed isolated. Inspect identifiers and configured exclusions manually.",
                      "target_encoding":{"binary":{"BENIGN":0,"ATTACK":1},"multiclass":dict(zip(classes,range(8)))}}
            with ExitStack() as stack:
                writers={}
                for key in PARTITIONS:
                    for frame in batches(tmp/(key+".parquet"),batch_rows):
                        xs=transform(frame,supervised).reset_index(drop=True)
                        for exp,target in (("binary","binary_target"),("multiclass","multiclass_target")):
                            out=pd.concat([xs,frame[[LABEL,SOURCE,target]].reset_index(drop=True)],axis=1)
                            write_frame(stack,writers,(exp,key),stage_data/exp/(key+".parquet"),out)
                        subset=frame[frame["binary_target"]==0] if key=="train" else frame
                        if len(subset):
                            xa=transform(subset,anomaly).reset_index(drop=True)
                            out=pd.concat([xa,subset[[LABEL,SOURCE,*TARGETS]].reset_index(drop=True)],axis=1)
                            write_frame(stack,writers,("anomaly",key),stage_data/"anomaly"/(key+".parquet"),out)
            (stage_art/"feature_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
            shutil.copyfile(mapping_path,stage_art/"label_mapping.yaml")
        stage_art.rename(final_art)
        try: stage_data.rename(final_data)
        except Exception:
            shutil.rmtree(final_art);raise
        if logger: logger.info("Preprocessing complete: %s; %s",final_data,final_art)
        return manifest,final_data,final_art
    finally:
        shutil.rmtree(stage_data,ignore_errors=True);shutil.rmtree(stage_art,ignore_errors=True)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path);p.add_argument("--run-name");p.add_argument("--sample-fraction",type=float)
    args=p.parse_args(argv)
    try:
        cfg=load_config();log=get_logger(log_dir=cfg["paths"]["logs"],**cfg["logging"])
        frac=args.sample_fraction if args.sample_fraction is not None else cfg["dataset"].get("sample_fraction",1.0)
        loader=DatasetLoader(args.data_dir or cfg["paths"]["raw_data"],cfg["dataset"]["batch_rows"],frac,cfg["project"]["seed"])
        manifest,data,art=run(cfg,loader,args.run_name,logger=log)
        print(json.dumps(manifest,indent=2));print("Processed:",data,"Artifacts:",art)
        return 0
    except Exception as exc:
        if "log" in locals(): log.exception("Preprocessing failed")
        print(f"Preprocessing failed: {exc}",file=sys.stderr);return 1

if __name__=="__main__": raise SystemExit(main())
