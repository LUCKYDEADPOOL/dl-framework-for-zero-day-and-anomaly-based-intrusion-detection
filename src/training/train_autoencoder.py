"""Benign-only autoencoder training, validation calibration, independent evaluation."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,
                             roc_auc_score,precision_recall_curve,auc,average_precision_score,confusion_matrix)
from src.models.autoencoder import build_model
from src.data.preprocessing import load_mapping
from src.data.feature_selection import normalized
from src.training.train_binary import safe_name,configure,write_json
from src.utils.config import load_config
from src.utils.logger import get_logger

TARGET="binary_target"

def manifest_info(cfg,run):
    folder=Path(cfg["paths"]["preprocessing"])/safe_name(run)
    raw=(folder/"feature_manifest.json").read_bytes()
    manifest=json.loads(raw)
    anomaly=manifest["anomaly"]
    features=[f["output"] for f in anomaly["output_features"]]
    if anomaly["benign_only"] is not True or len(features)<2 or len(set(features))!=len(features) or set(features)&{"Label","source_file","binary_target","multiclass_target"}:
        raise ValueError("Invalid benign-fitted anomaly manifest")
    if manifest["target_encoding"]["binary"]!={"BENIGN":0,"ATTACK":1}: raise ValueError("Unexpected target mapping")
    _,mapping=load_mapping(folder/"label_mapping.yaml")
    return features,hashlib.sha256(raw).hexdigest(),set(manifest.get("unseen_original_labels",[])),mapping

def path_for(cfg,run,part):
    return Path(cfg["paths"]["processed_data"])/safe_name(run)/"anomaly"/(part+".parquet")

def output_dirs(cfg,run,model_run):
    key=Path(safe_name(run))/safe_name(model_run)/"anomaly"
    return tuple(Path(cfg["paths"][k])/key for k in ("models","metrics","figures"))

def scan(path,features,mapping,read_rows,seed=None):
    with pq.ParquetFile(path) as f:
        schema=f.schema_arrow
        if len(schema.names)!=len(set(schema.names)): raise ValueError("Duplicate input columns")
        required=features+[TARGET,"Label"]
        if not set(required)<=set(schema.names): raise ValueError(f"Missing columns in {path}")
        if not all(pa.types.is_float32(schema.field(c).type) for c in features) or not pa.types.is_integer(schema.field(TARGET).type):
            raise ValueError("Expected float32 features and integer targets")
        groups=list(range(f.num_row_groups))
        if seed is not None: np.random.default_rng(seed).shuffle(groups)
        for b in f.iter_batches(batch_size=read_rows,row_groups=groups,columns=required,use_threads=False):
            arrays=[b.column(b.schema.get_field_index(c)) for c in required]
            if any(c.null_count for c in arrays): raise ValueError(f"Null data in {path}")
            x=np.column_stack([c.to_numpy(zero_copy_only=False) for c in arrays[:-2]]).astype(np.float32,copy=False)
            y=arrays[-2].to_numpy(zero_copy_only=False)
            labels=np.asarray(arrays[-1].to_pylist(),dtype=object)
            ids=np.array([mapping.get(normalized(v),-1) for v in labels])
            if not np.isfinite(x).all() or not np.isin(y,[0,1]).all() or (ids<0).any() or not np.array_equal(y,(ids!=0).astype(int)):
                raise ValueError(f"Invalid features or original/binary label mismatch in {path}")
            yield x,y.astype(np.int8),labels

def check_counts(path,features,mapping,read_rows,withheld,training=False):
    n=benign=0
    for x,y,labels in scan(path,features,mapping,read_rows):
        if training and (y!=0).any(): raise ValueError("Attack record in autoencoder training partition")
        if any(v in withheld for v in labels): raise ValueError("Withheld label present in train/validation")
        n+=len(y);benign+=int((y==0).sum())
    if not benign: raise ValueError(f"No benign rows in {path}")
    return n,benign

def dataset(path,features,mapping,n,batch_size,read_rows,seed,training):
    iteration=0
    def generate():
        nonlocal iteration
        order=seed+iteration if training else None
        iteration+=1
        for x,y,_ in scan(path,features,mapping,read_rows,order):
            if training and (y!=0).any(): raise ValueError("Attack record in training")
            x=x[y==0]
            if len(x): yield x,x
    sig=(tf.TensorSpec((None,len(features)),tf.float32),)*2
    ds=tf.data.Dataset.from_generator(generate,output_signature=sig).unbatch()
    if training: ds=ds.shuffle(min(n,8192),seed=seed,reshuffle_each_iteration=True)
    ds=ds.batch(batch_size).apply(tf.data.experimental.assert_cardinality(math.ceil(n/batch_size)))
    opts=tf.data.Options();opts.threading.private_threadpool_size=1;opts.threading.max_intra_op_parallelism=1
    return ds.with_options(opts).prefetch(1)

def reconstruction_errors(model,x):
    pred=np.asarray(model(x,training=False),dtype=np.float64)
    x=np.asarray(x,dtype=np.float64)
    if x.shape!=pred.shape or x.ndim!=2: raise ValueError("Reconstruction shape mismatch")
    scores=np.mean(np.square(x-pred),axis=1)
    if not np.isfinite(scores).all(): raise ValueError("Nonfinite reconstruction error")
    return scores

def score_partition(model,path,features,mapping,read_rows,batch_size,withheld):
    with pq.ParquetFile(path) as f: n=f.metadata.num_rows
    if not n: raise ValueError("Empty evaluation partition")
    errors=np.empty(n,dtype=np.float64); ys=np.empty(n,dtype=np.int8); groups=np.empty(n,dtype=np.int8)
    offset=0
    # 0 benign, 1 known attack, 2 explicitly withheld original label.
    for x,y,labels in scan(path,features,mapping,read_rows):
        for i in range(0,len(y),batch_size):
            j=min(i+batch_size,len(y));k=offset+j-i
            errors[offset:k]=reconstruction_errors(model,x[i:j]);ys[offset:k]=y[i:j]
            groups[offset:k]=np.where(y[i:j]==0,0,np.fromiter((2 if v in withheld else 1 for v in labels[i:j]),dtype=np.int8))
            offset=k
    if offset!=n: raise ValueError("Partition row count mismatch")
    return errors,ys,groups

def choose_threshold(errors,percentile=99):
    e=np.asarray(errors,dtype=np.float64)
    if e.ndim!=1 or not len(e) or not np.isfinite(e).all() or np.any(e<0) or not 0<percentile<100:
        raise ValueError("Invalid calibration scores or percentile")
    threshold=float(np.quantile(e,percentile/100,method="higher"))
    return {"threshold":threshold,"percentile":percentile,"target_false_positive_rate":1-percentile/100,
            "observed_benign_validation_fpr":float(np.mean(e>threshold)),"benign_validation_rows":len(e),
            "method":"Benign validation reconstruction MSE empirical quantile, numpy higher interpolation; anomaly if strictly greater than threshold",
            "calibration_note":"Benign validation also monitors early stopping; target is empirical, not a guarantee on future traffic."}

def error_plot(errors,groups,threshold,path,title):
    fig,ax=plt.subplots(figsize=(9,5))
    all_values=np.log1p(errors)
    lo,hi=float(all_values.min()),float(all_values.max())
    bins=np.linspace(lo,hi if hi>lo else lo+1,51)
    if hi==lo: bins=np.linspace(lo,lo+1,51)
    for i,name in enumerate(("Benign","Known attack","Withheld attack")):
        x=all_values[groups==i]
        if len(x): ax.hist(x,bins=bins,density=True,histtype="step",linewidth=1.8,label=f"{name} (n={len(x):,})")
    ax.axvline(np.log1p(threshold),color="black",linestyle="--",label="Calibrated threshold")
    ax.set(xlabel="log(1 + reconstruction MSE)",ylabel="Density",title=title);ax.legend()
    fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)

def train(cfg,run,model_run="ae",epochs=None):
    settings=cfg["training"]; params=cfg["models"]["autoencoder"];seed=cfg["project"]["seed"]
    configure(seed,settings["cpu_threads"])
    bs=settings["batch_size"];read_rows=min(cfg["dataset"]["batch_rows"],8192)
    epochs=settings["epochs"] if epochs is None else epochs
    patience=settings["early_stopping_patience"]
    if type(epochs) is not int or epochs<1 or type(patience) is not int or patience<1: raise ValueError("Invalid epochs or patience")
    features,digest,withheld,mapping=manifest_info(cfg,run)
    tp=path_for(cfg,run,"train");vp=path_for(cfg,run,"validation")
    n,nb=check_counts(tp,features,mapping,read_rows,withheld,True)
    v,vb=check_counts(vp,features,mapping,read_rows,withheld)
    dirs=output_dirs(cfg,run,model_run)
    if any(p.exists() for p in dirs): raise FileExistsError("Model run already exists")
    stages=[];published=[]
    try:
        for p in dirs:
            p.parent.mkdir(parents=True,exist_ok=True);stages.append(Path(tempfile.mkdtemp(prefix=".stage-",dir=p.parent)))
        models,metrics,figures=stages
        model=build_model(len(features),tuple(params["encoder_units"]),params["latent_units"],params.get("dropout",.1),settings["learning_rate"],params.get("l2",1e-5))
        callbacks=[tf.keras.callbacks.ModelCheckpoint(models/"best.keras",monitor="val_loss",save_best_only=True,mode="min"),
                   tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=patience,restore_best_weights=True),
                   tf.keras.callbacks.TerminateOnNaN()]
        h=model.fit(dataset(tp,features,mapping,nb,bs,read_rows,seed,True),
                    validation_data=dataset(vp,features,mapping,vb,bs,read_rows,seed,False),
                    epochs=epochs,callbacks=callbacks,verbose=2).history
        history={k:[float(x) for x in vs] for k,vs in h.items()}
        if not (models/"best.keras").is_file() or not all(np.isfinite(x) for vs in history.values() for x in vs): raise RuntimeError("Training failed")
        best=tf.keras.models.load_model(models/"best.keras",compile=False)
        errors,y,groups=score_partition(best,vp,features,mapping,read_rows,bs,withheld)
        calibration=choose_threshold(errors[y==0],params["threshold_percentile"])
        calibration.update(manifest_sha256=digest,model_sha256=hashlib.sha256((models/"best.keras").read_bytes()).hexdigest())
        write_json(models/"threshold.json",calibration)
        write_json(metrics/"history.json",history)
        np.savez_compressed(metrics/"validation_errors.npz",errors=errors,labels=y,groups=groups)
        error_plot(errors,groups,calibration["threshold"],figures/"validation_reconstruction_errors.png","Validation reconstruction errors")
        fig,ax=plt.subplots(figsize=(8,4.5))
        for k,label in (("loss","Training"),("val_loss","Benign validation")): ax.plot(range(1,len(history[k])+1),history[k],label=label)
        ax.set(xlabel="Epoch",ylabel="Reconstruction loss (including regularization)",title="Autoencoder training loss");ax.legend()
        fig.tight_layout();fig.savefig(figures/"autoencoder_loss.png",dpi=160);plt.close(fig)
        info={"preprocessing_run":run,"model_run":model_run,"manifest_sha256":digest,"features":features,"train_rows":n,"benign_train_rows":nb,
              "validation_rows":v,"benign_validation_rows":vb,"withheld_original_labels":sorted(withheld),"seed":seed,
              "latent_dimensions":best.get_layer("latent").units,"parameters":best.count_params(),"best_epoch":int(np.argmin(history["val_loss"]))+1}
        write_json(models/"training_metadata.json",info)
        for s,p in zip(stages,dirs): s.rename(p);published.append(p)
        return {"training":info,"calibration":calibration}
    except Exception:
        for p in published: shutil.rmtree(p,ignore_errors=True)
        raise
    finally:
        for p in stages: shutil.rmtree(p,ignore_errors=True)

def anomaly_metrics(y,errors,threshold):
    y=np.asarray(y);e=np.asarray(errors)
    if not len(y): return None
    if y.ndim!=1 or e.shape!=y.shape or not np.isin(y,[0,1]).all() or not np.isfinite(e).all() or np.any(e<0) or not np.isfinite(threshold) or threshold<0: raise ValueError("Invalid evaluation data")
    pred=e>threshold;cm=confusion_matrix(y,pred,labels=[0,1]);tn,fp,fn,tp=map(int,cm.ravel())
    both=len(np.unique(y))==2
    pr=None
    if both:
        precision,recall,_=precision_recall_curve(y,e);pr=float(auc(recall,precision))
    return {"rows":len(y),"accuracy":float(accuracy_score(y,pred)),"precision":float(precision_score(y,pred,zero_division=0)),
            "recall":float(recall_score(y,pred,zero_division=0)),"f1_score":float(f1_score(y,pred,zero_division=0)),
            "roc_auc":float(roc_auc_score(y,e)) if both else None,"pr_auc":pr,
            "average_precision":float(average_precision_score(y,e)) if both else None,
            "false_positive_rate":fp/(fp+tn) if fp+tn else None,"confusion_matrix":cm.tolist(),
            "confusion_matrix_labels":["BENIGN","ATTACK"],"tn":tn,"fp":fp,"fn":fn,"tp":tp}

def evaluate(cfg,run,model_run="ae"):
    configure(cfg["project"]["seed"],cfg["training"]["cpu_threads"])
    features,digest,withheld,mapping=manifest_info(cfg,run)
    models,metrics,figures=output_dirs(cfg,run,model_run)
    info=json.loads((models/"training_metadata.json").read_text(encoding="utf-8"))
    cal=json.loads((models/"threshold.json").read_text(encoding="utf-8"))
    if info["manifest_sha256"]!=digest or info["features"]!=features or cal["manifest_sha256"]!=digest or cal["model_sha256"]!=hashlib.sha256((models/"best.keras").read_bytes()).hexdigest():
        raise ValueError("Model, calibration or feature manifest mismatch")
    model=tf.keras.models.load_model(models/"best.keras",compile=False)
    if model.input_shape[-1]!=len(features) or model.output_shape[-1]!=len(features): raise ValueError("Model feature mismatch")
    threshold=cal["threshold"]
    errors,y,groups=score_partition(model,path_for(cfg,run,"test"),features,mapping,min(cfg["dataset"]["batch_rows"],8192),cfg["training"]["batch_size"],withheld)
    result={"preprocessing_run":run,"model_run":model_run,"manifest_sha256":digest,"threshold":threshold,"overall":anomaly_metrics(y,errors,threshold),
            "subgroups":{},"withheld_original_labels":sorted(withheld),"notes":"PR-AUC uses trapezoidal integration; average precision is separate. Missing classes yield null AUC; zero-division precision/recall/F1 use zero."}
    for i,name in enumerate(("benign","known_attack","withheld_attack")):
        mask=groups==i
        result["subgroups"][name]={"rows":int(mask.sum()),"flagged":int((errors[mask]>threshold).sum()),"flag_rate":float(np.mean(errors[mask]>threshold)) if mask.any() else None}
        if i:
            subset=(groups==0)|mask
            result[name+"_vs_benign"]=anomaly_metrics(y[subset],errors[subset],threshold) if mask.any() and (groups==0).any() else None
    error_plot(errors,groups,threshold,figures/"test_reconstruction_errors.png","Held-out test reconstruction errors")
    cm=np.array(result["overall"]["confusion_matrix"])
    fig,ax=plt.subplots(figsize=(5,4.5));ax.imshow(cm,cmap="Blues")
    for i,j in np.ndindex(cm.shape): ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Normal","Anomaly"],yticklabels=["Benign","Attack"],xlabel="Predicted",ylabel="Actual",title="Autoencoder test confusion matrix")
    fig.tight_layout();fig.savefig(figures/"anomaly_confusion_matrix.png",dpi=160);plt.close(fig)
    write_json(metrics/"test_metrics.json",result)
    np.savez_compressed(metrics/"test_errors.npz",errors=errors,labels=y,groups=groups)
    return result

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["train","evaluate"]);p.add_argument("--run-name",default="baseline");p.add_argument("--model-run",default="ae");p.add_argument("--epochs",type=int)
    args=p.parse_args(argv)
    try:
        cfg=load_config();logger=get_logger(log_dir=cfg["paths"]["logs"],**cfg["logging"])
        if args.action=="evaluate" and args.epochs is not None: raise ValueError("--epochs applies only to training")
        result=train(cfg,args.run_name,args.model_run,args.epochs) if args.action=="train" else evaluate(cfg,args.run_name,args.model_run)
        logger.info("Autoencoder %s complete",args.action);print(json.dumps(result,indent=2));return 0
    except Exception as exc:
        if "logger" in locals(): logger.exception("Autoencoder failed")
        print(f"Autoencoder failed: {exc}",file=sys.stderr);return 1

if __name__=="__main__": raise SystemExit(main())
