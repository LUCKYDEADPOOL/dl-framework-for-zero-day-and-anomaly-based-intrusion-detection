"""Prepare, train and evaluate a separate family-withholding experiment."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
from collections import Counter
import numpy as np
import pyarrow.parquet as pq
from src.data.loader import DatasetLoader
from src.data.preprocessing import run as preprocess, load_mapping
from src.data.feature_selection import normalized
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.training import train_autoencoder as ae, train_multiclass as mc
from src.detection.zero_day_detector import known_ids, build_known_model, evaluate_scores
import tensorflow as tf

def category(cfg):
    return str(cfg["zero_day"]["withheld_category"]).strip().upper()

def prepare(cfg, run, data_dir=None, sample_fraction=None):
    classes,mapping=load_mapping()
    held=category(cfg);known=known_ids(classes,held);hid=classes.index(held)
    frac=sample_fraction if sample_fraction is not None else cfg["dataset"].get("sample_fraction",1.0)
    loader=DatasetLoader(data_dir or cfg["paths"]["raw_data"],cfg["dataset"]["batch_rows"],frac,cfg["project"]["seed"])
    labels=set()
    for frame in loader.iter_batches():
        labels.update(v for v in frame["Label"].unique().tolist() if mapping.get(normalized(v))==hid)
    if not labels: raise ValueError(f"No records map to {held}")
    local=copy.deepcopy(cfg);local["split"]["unseen_attack_labels"]=sorted(labels)
    manifest,_,_=preprocess(local,loader,run)
    return manifest

def context(cfg,run):
    folder=Path(cfg["paths"]["preprocessing"])/mc.safe_name(run)
    manifest=json.loads((folder/"feature_manifest.json").read_text())
    classes,mapping=load_mapping(folder/"label_mapping.yaml")
    held=category(cfg);known=known_ids(classes,held);hid=classes.index(held)
    labels=manifest["unseen_original_labels"]
    if not labels or {mapping.get(normalized(v)) for v in labels}!={hid}:
        raise ValueError("Prepared run does not match configured withheld category")
    counts=manifest["split_counts"]
    if counts["train"].get(held,0) or counts["validation"].get(held,0) or counts["test"].get(held,0)!=manifest["class_counts_before_split"].get(held,0):
        raise ValueError("Withheld family split audit failed")
    features,digest=mc.manifest_info(cfg,run)
    return classes,mapping,known,hid,features,digest

def audit(path,mapping,hid,read_rows,training):
    counts=np.zeros(8,dtype=np.int64)
    with pq.ParquetFile(path) as f:
        for b in f.iter_batches(batch_size=read_rows,columns=["Label","multiclass_target"]):
            y=np.asarray(b.column(1).to_pylist())
            ids=np.array([mapping.get(normalized(v),-1) for v in b.column(0).to_pylist()])
            if not np.isin(ids,np.arange(8)).all() or not np.array_equal(ids,y): raise ValueError("Original label/target mismatch")
            if training and (ids==hid).any(): raise ValueError("Withheld family leaked into training or validation")
            counts+=np.bincount(ids,minlength=8)
    return counts

def folders(cfg,run,model_run):
    key=Path(mc.safe_name(run))/mc.safe_name(model_run)/"zero_day"
    return tuple(Path(cfg["paths"][k])/key for k in ("models","metrics","figures"))

def train(cfg,run,model_run,epochs=None):
    classes,mapping,known,hid,features,digest=context(cfg,run)
    s=cfg["training"];seed=cfg["project"]["seed"];rows=min(cfg["dataset"]["batch_rows"],8192);bs=s["batch_size"]
    epochs=s["epochs"] if epochs is None else epochs
    if epochs<1: raise ValueError("Epochs must be positive")
    tp=mc.data_path(cfg,run,"train");vp=mc.data_path(cfg,run,"validation")
    for p in (tp,vp): mc.validate_file(p,features)
    counts=audit(tp,mapping,hid,rows,True);val=audit(vp,mapping,hid,rows,True)
    if not val.sum() or np.any(counts[known]==0): raise ValueError("Empty validation or missing known training class")
    models,metrics,figures=folders(cfg,run,model_run)
    if any(p.exists() for p in (models,metrics,figures)): raise FileExistsError("Choose a new model run")
    # Independently train the benign-only AE, including benign-only threshold calibration.
    ae.train(cfg,run,model_run,epochs)
    mc.configure(seed,s["cpu_threads"])
    for p in (models,metrics,figures): p.mkdir(parents=True)
    remap=np.full(8,-1,dtype=np.int32);remap[known]=np.arange(len(known))
    weights=np.sqrt(counts.sum()/(len(known)*counts[known]))
    def dataset(path,n,training):
        iteration=0
        def gen():
            nonlocal iteration
            order_seed=seed+iteration if training else None
            iteration+=1
            for x,y in mc.scan(path,features,rows,order_seed):
                z=remap[y]
                if (z<0).any(): raise ValueError("Withheld target in model data")
                yield (x,z,weights[z].astype(np.float32)) if training else (x,z)
        sig=(tf.TensorSpec((None,len(features),1),tf.float32),tf.TensorSpec((None,),tf.int32))
        if training: sig+=(tf.TensorSpec((None,),tf.float32),)
        ds=tf.data.Dataset.from_generator(gen,output_signature=sig).unbatch()
        if training: ds=ds.shuffle(min(int(n),8192),seed=seed)
        ds=ds.batch(bs).apply(tf.data.experimental.assert_cardinality(math.ceil(n/bs)))
        opts=tf.data.Options();opts.threading.private_threadpool_size=1
        return ds.with_options(opts).prefetch(1)
    model=build_known_model(len(features),len(known),cfg["models"]["multiclass"],s["learning_rate"])
    h=model.fit(dataset(tp,counts.sum(),True),validation_data=dataset(vp,val.sum(),False),epochs=epochs,verbose=2,
                callbacks=[tf.keras.callbacks.ModelCheckpoint(models/"best.keras",save_best_only=True,monitor="val_loss"),
                           tf.keras.callbacks.EarlyStopping(patience=s["early_stopping_patience"],monitor="val_loss"),
                           tf.keras.callbacks.TerminateOnNaN()]).history
    if not all(np.isfinite(v) for seq in h.values() for v in seq): raise RuntimeError("Nonfinite training history")
    info={"category":classes[hid],"class_mapping":[classes[i] for i in known],"manifest_sha256":digest,
          "model_sha256":hashlib.sha256((models/"best.keras").read_bytes()).hexdigest(),
          "train_counts":counts.tolist(),"validation_counts":val.tolist(),"seed":seed}
    mc.write_json(models/"training_metadata.json",info);mc.write_json(metrics/"history.json",h)
    return info

def evaluate(cfg,run,model_run):
    classes,mapping,known,hid,features,digest=context(cfg,run)
    mc.configure(cfg["project"]["seed"],cfg["training"]["cpu_threads"])
    models,metrics,figures=folders(cfg,run,model_run)
    info=json.loads((models/"training_metadata.json").read_text())
    if info["manifest_sha256"]!=digest or info["class_mapping"]!=[classes[i] for i in known] or info["model_sha256"]!=hashlib.sha256((models/"best.keras").read_bytes()).hexdigest(): raise ValueError("Classifier provenance mismatch")
    ae_result=ae.evaluate(cfg,run,model_run)
    _,ametrics,_=ae.output_dirs(cfg,run,model_run)
    with np.load(ametrics/"test_errors.npz") as scores:
        result=evaluate_scores(scores["errors"],scores["groups"],ae_result["threshold"],figures)
    model=tf.keras.models.load_model(models/"best.keras",compile=False)
    rows=min(cfg["dataset"]["batch_rows"],8192);path=mc.data_path(cfg,run,"test")
    counts=audit(path,mapping,hid,rows,False)
    assignments=Counter({classes[i]:0 for i in known})
    for x,y in mc.scan(path,features,rows):
        x=x[y==hid]
        for start in range(0,len(x),cfg["training"]["batch_size"]):
            pred=np.asarray(model(x[start:start+cfg["training"]["batch_size"]],training=False))
            if not np.isfinite(pred).all(): raise ValueError("Invalid predictions")
            assignments.update(classes[known[i]] for i in pred.argmax(axis=1))
    if sum(assignments.values())!=counts[hid] or counts[hid]!=result["tp"]+result["fn"]: raise ValueError("Withheld evaluation counts disagree")
    output={"withheld_category":classes[hid],"threshold":ae_result["threshold"],"autoencoder":result,
            "supervised_forced_assignments":dict(assignments),"supervised_incorrect_known_class_rate":sum(assignments.values())/int(counts[hid]),
            "supervised_benign_assignment_rate":assignments["BENIGN"]/int(counts[hid]),
            "supervised_known_attack_assignment_rate":1-assignments["BENIGN"]/int(counts[hid]),
            "note":"Closed-set outputs cannot name the withheld category. Label absence is not proof of real-world zero-day detection."}
    mc.write_json(metrics/"zero_day_metrics.json",output)
    return output

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["prepare","train","evaluate"])
    p.add_argument("--run-name",default="zero_day_botnet");p.add_argument("--model-run",default="experiment")
    p.add_argument("--data-dir");p.add_argument("--epochs",type=int);p.add_argument("--sample-fraction",type=float);a=p.parse_args(argv)
    try:
        cfg=load_config();log=get_logger(log_dir=cfg["paths"]["logs"],**cfg["logging"])
        if a.action=="prepare": result=prepare(cfg,a.run_name,a.data_dir,a.sample_fraction)
        elif a.action=="train": result=train(cfg,a.run_name,a.model_run,a.epochs)
        else: result=evaluate(cfg,a.run_name,a.model_run)
        log.info("Zero-day %s complete",a.action);print(json.dumps(result,indent=2));return 0
    except Exception as exc:
        if "log" in locals(): log.exception("Zero-day experiment failed")
        print(f"Zero-day experiment failed: {exc}",file=sys.stderr);return 1
if __name__=="__main__": raise SystemExit(main())
