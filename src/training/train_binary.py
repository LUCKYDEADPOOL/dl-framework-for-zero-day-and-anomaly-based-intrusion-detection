"""Train or evaluate a binary CNN. Training never opens the test partition."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from src.models.cnn_binary import build_model
from src.utils.config import load_config
from src.utils.logger import get_logger

TARGET="binary_target"

from src.utils.paths import safe_name

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def manifest_info(cfg,run):
    p=Path(cfg["paths"]["preprocessing"])/safe_name(run)/"feature_manifest.json"
    raw=p.read_bytes()
    data=json.loads(raw)
    features=[x["output"] for x in data["supervised"]["output_features"]]
    if not features or len(set(features))!=len(features) or any(x in (TARGET,"Label","source_file","multiclass_target") for x in features):
        raise ValueError("Invalid ordered feature manifest")
    if data["target_encoding"]["binary"]!={"BENIGN":0,"ATTACK":1}:
        raise ValueError("Unexpected binary target mapping")
    return features,hashlib.sha256(raw).hexdigest()

def data_path(cfg,run,part):
    return Path(cfg["paths"]["processed_data"])/safe_name(run)/"binary"/(part+".parquet")

def validate_file(path,features):
    with pq.ParquetFile(path) as f:
        schema=f.schema_arrow
        if len(set(schema.names))!=len(schema.names): raise ValueError(f"Duplicate columns: {path}")
        missing=set(features+[TARGET])-set(schema.names)
        if missing: raise ValueError(f"{path}: missing columns {sorted(missing)}")
        if not all(pa.types.is_float32(schema.field(c).type) for c in features):
            raise ValueError(f"{path}: features must be float32 as defined by Component 04")
        if not pa.types.is_integer(schema.field(TARGET).type):
            raise ValueError(f"{path}: binary targets must be integers")
        if f.metadata.num_rows<1: raise ValueError(f"Empty partition: {path}")
        return f.metadata.num_rows

def scan(path,features,read_rows,seed=None):
    """Read only feature and target columns in bounded batches."""
    with pq.ParquetFile(path) as f:
        groups=list(range(f.num_row_groups))
        if seed is not None: np.random.default_rng(seed).shuffle(groups)
        for b in f.iter_batches(batch_size=read_rows,row_groups=groups,columns=features+[TARGET],use_threads=False):
            # Projection order is explicitly restored from manifest.
            cols=[b.column(b.schema.get_field_index(c)) for c in features]
            if any(c.null_count for c in cols): raise ValueError(f"{path}: null feature")
            x=np.column_stack([c.to_numpy(zero_copy_only=False) for c in cols]).astype(np.float32,copy=False)
            yc=b.column(b.schema.get_field_index(TARGET))
            if yc.null_count: raise ValueError(f"{path}: null target")
            y=yc.to_numpy(zero_copy_only=False)
            if not np.isfinite(x).all() or not np.isin(y,[0,1]).all():
                raise ValueError(f"{path}: nonfinite feature or invalid binary target")
            yield x[...,None],y.astype(np.float32)

def count_classes(path,read_rows):
    counts=np.zeros(2,dtype=np.int64)
    with pq.ParquetFile(path) as f:
        for b in f.iter_batches(batch_size=read_rows,columns=[TARGET],use_threads=False):
            c=b.column(0)
            if c.null_count: raise ValueError("Null target")
            y=c.to_numpy(zero_copy_only=False)
            if not np.isin(y,[0,1]).all(): raise ValueError("Invalid binary target")
            counts+=np.bincount(y.astype(np.int64),minlength=2)
    if np.any(counts==0): raise ValueError("Training must contain both BENIGN and ATTACK")
    return counts

def dataset(path,features,n,batch_size,read_rows,seed,weights=None,shuffle_buffer=8192):
    iteration=0
    def generate():
        nonlocal iteration
        order_seed=seed+iteration if weights is not None else None
        iteration+=1
        for x,y in scan(path,features,read_rows,order_seed):
            if weights is None: yield x,y
            else: yield x,y,np.asarray(weights,dtype=np.float32)[y.astype(np.int64)]
    shape=(None,len(features),1)
    sig=(tf.TensorSpec(shape,tf.float32),tf.TensorSpec((None,),tf.float32))
    if weights is not None: sig+=(tf.TensorSpec((None,),tf.float32),)
    ds=tf.data.Dataset.from_generator(generate,output_signature=sig).unbatch()
    if weights is not None:
        ds=ds.shuffle(min(n,shuffle_buffer),seed=seed,reshuffle_each_iteration=True)
    ds=ds.batch(batch_size).apply(tf.data.experimental.assert_cardinality(math.ceil(n/batch_size)))
    opts=tf.data.Options();opts.threading.private_threadpool_size=1;opts.threading.max_intra_op_parallelism=1
    return ds.with_options(opts).prefetch(1)

def configure(seed,threads):
    if type(threads) is not int or threads<1: raise ValueError("cpu_threads must be positive")
    try:
        tf.config.set_visible_devices([],"GPU")
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        if tf.config.get_visible_devices("GPU"): raise RuntimeError("CPU-only configuration must occur before TensorFlow initialization")
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()

def output_dirs(cfg,run,model_run):
    key=Path(safe_name(run))/safe_name(model_run)/"binary"
    return tuple(Path(cfg["paths"][k])/key for k in ("models","metrics","figures"))

def history_plot(history,fig_dir):
    for key in ("accuracy","loss"):
        fig,ax=plt.subplots(figsize=(8,4.5))
        epochs=range(1,len(history[key])+1)
        ax.plot(epochs,history[key],label="Training")
        ax.plot(epochs,history["val_"+key],label="Validation")
        ax.set(xlabel="Epoch",ylabel=key.title(),title="Binary CNN — "+key.title())
        if len(history[key])<=15: ax.set_xticks(list(epochs))
        ax.legend();ax.grid(alpha=.2);fig.tight_layout()
        fig.savefig(fig_dir/("binary_"+key+".png"),dpi=160);plt.close(fig)

def train(cfg,run,model_run="cnn",epochs=None):
    settings=cfg["training"]; params=cfg["models"]["binary"]
    seed=cfg["project"]["seed"];configure(seed,settings["cpu_threads"])
    batch_size=settings["batch_size"];read_rows=min(cfg["dataset"]["batch_rows"],8192)
    epochs=settings["epochs"] if epochs is None else epochs
    if type(epochs) is not int or epochs<1: raise ValueError("epochs must be positive")
    patience=settings["early_stopping_patience"]
    if type(patience) is not int or patience<1: raise ValueError("early stopping patience must be positive")
    features,digest=manifest_info(cfg,run)
    train_path=data_path(cfg,run,"train"); val_path=data_path(cfg,run,"validation")
    n=validate_file(train_path,features); v=validate_file(val_path,features)
    count=count_classes(train_path,read_rows)
    weights=(count.sum()/(2*count)).tolist()
    dirs=output_dirs(cfg,run,model_run)
    if any(p.exists() for p in dirs): raise FileExistsError("Model run already exists; choose a new --model-run")
    stages=[]
    published=[]
    try:
        for p in dirs:
            p.parent.mkdir(parents=True,exist_ok=True);stages.append(Path(tempfile.mkdtemp(prefix=".stage-",dir=p.parent)))
        models,metrics,figures=stages
        model=build_model(len(features),filters=tuple(params.get("conv_filters",[32,64])),
                          kernel_size=params.get("kernel_size",3),dense_units=params.get("dense_units",64),
                          dropout=params["dropout"],learning_rate=settings["learning_rate"])
        model.summary()
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(str(models/"best.keras"),monitor="val_loss",mode="min",save_best_only=True),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss",mode="min",patience=patience,restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",mode="min",factor=0.5,patience=max(1,patience//2),min_lr=min(1e-6,settings["learning_rate"])),
            tf.keras.callbacks.TerminateOnNaN(),
        ]
        h=model.fit(dataset(train_path,features,n,batch_size,read_rows,seed,weights),
                    validation_data=dataset(val_path,features,v,batch_size,read_rows,seed),
                    epochs=epochs,callbacks=callbacks,verbose=2).history
        history={k:[float(x) for x in vs] for k,vs in h.items()}
        if not (models/"best.keras").is_file() or not all(np.isfinite(x) for vs in history.values() for x in vs):
            raise RuntimeError("Training did not produce finite history and a best checkpoint")
        write_json(metrics/"history.json",history);history_plot(history,figures)
        info={"preprocessing_run":run,"model_run":model_run,"manifest_sha256":digest,"features":features,"input_shape":[len(features),1],
              "class_weights":{"0":weights[0],"1":weights[1]},"train_class_counts":{"0":int(count[0]),"1":int(count[1])},
              "train_rows":n,"validation_rows":v,"threshold":0.5,"best_epoch":int(np.argmin(history["val_loss"]))+1,
              "parameters":model.count_params(),"seed":seed,"epochs_completed":len(history["loss"]),"tensorflow_version":tf.__version__}
        write_json(models/"training_metadata.json",info)
        for s,p in zip(stages,dirs): s.rename(p);published.append(p)
        return info
    except Exception:
        for p in published: shutil.rmtree(p,ignore_errors=True)
        raise
    finally:
        for p in stages: shutil.rmtree(p,ignore_errors=True)

def binary_metrics(y,p,threshold=.5):
    if not len(y) or not np.isfinite(p).all() or not np.isin(y,[0,1]).all() or np.any((p<0)|(p>1)):
        raise ValueError("Invalid evaluation predictions")
    pred=(p>=threshold).astype(np.int8)
    cm=confusion_matrix(y,pred,labels=[0,1]);tn,fp,fn,tp=map(int,cm.ravel())
    return {"test_rows":len(y),"threshold":threshold,"accuracy":float(accuracy_score(y,pred)),
            "precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),
            "f1_score":float(f1_score(y,pred,zero_division=0)),
            "roc_auc":float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
            "false_positive_rate":fp/(fp+tn) if fp+tn else None,
            "confusion_matrix":cm.tolist(),"confusion_matrix_labels":["BENIGN","ATTACK"],
            "tn":tn,"fp":fp,"fn":fn,"tp":tp,
            "undefined_metrics_note":"ROC-AUC requires both classes; FPR requires benign records; zero-division precision/recall/F1 use 0."}

def evaluate(cfg,run,model_run="cnn"):
    configure(cfg["project"]["seed"],cfg["training"]["cpu_threads"])
    features,digest=manifest_info(cfg,run)
    models,metrics,figures=output_dirs(cfg,run,model_run)
    info=json.loads((models/"training_metadata.json").read_text(encoding="utf-8"))
    if info["manifest_sha256"]!=digest or info["features"]!=features:
        raise ValueError("Preprocessing manifest differs from the training manifest")
    path=data_path(cfg,run,"test");n=validate_file(path,features)
    model=tf.keras.models.load_model(models/"best.keras",compile=False)
    if tuple(model.input_shape[1:])!=(len(features),1): raise ValueError("Model input mismatch")
    ys=np.empty(n,dtype=np.int8);ps=np.empty(n,dtype=np.float32);offset=0
    for x,y in scan(path,features,min(cfg["dataset"]["batch_rows"],8192)):
        for i in range(0,len(y),cfg["training"]["batch_size"]):
            j=min(i+cfg["training"]["batch_size"],len(y));size=j-i
            pred=np.asarray(model(x[i:j],training=False)).reshape(-1)
            ys[offset:offset+size]=y[i:j];ps[offset:offset+size]=pred;offset+=size
    if offset!=n: raise ValueError("Test record count mismatch")
    result=binary_metrics(ys,ps,info["threshold"])
    result.update(preprocessing_run=run,model_run=model_run,manifest_sha256=digest)
    fig,ax=plt.subplots(figsize=(5,4.5))
    cm=np.asarray(result["confusion_matrix"])
    ax.imshow(cm,cmap="Blues")
    for i,j in np.ndindex(cm.shape): ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["BENIGN","ATTACK"],yticklabels=["BENIGN","ATTACK"],xlabel="Predicted",ylabel="Actual",title="Binary CNN — held-out test confusion matrix")
    fig.tight_layout();fig.savefig(figures/"binary_confusion_matrix.png",dpi=160);plt.close(fig)
    write_json(metrics/"test_metrics.json",result)
    return result

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["train","evaluate"]);p.add_argument("--run-name",default="baseline");p.add_argument("--model-run",default="cnn");p.add_argument("--epochs",type=int)
    args=p.parse_args(argv)
    try:
        cfg=load_config();logger=get_logger(log_dir=cfg["paths"]["logs"],**cfg["logging"])
        if args.action=="evaluate" and args.epochs is not None: raise ValueError("--epochs applies only to training")
        result=train(cfg,args.run_name,args.model_run,args.epochs) if args.action=="train" else evaluate(cfg,args.run_name,args.model_run)
        logger.info("Binary CNN %s completed",args.action);print(json.dumps(result,indent=2));return 0
    except Exception as exc:
        if "logger" in locals(): logger.exception("Binary CNN failed")
        print(f"Binary CNN failed: {exc}",file=sys.stderr);return 1

if __name__=="__main__": raise SystemExit(main())
