"""Evaluate frozen baseline and withheld models; never tune on the test set."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,
    confusion_matrix,roc_auc_score,precision_recall_curve,auc,classification_report)
from src.data.loader import DatasetLoader
from src.data.preprocessing import load_mapping,targets
from src.detection.detection_engine import DetectionEngine
from src.training import train_binary as binary,train_multiclass as multi,train_autoencoder as ae
from src.training import unseen_attack_experiment as unseen
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.evaluation import visualizations as vis

def scores(y,s):
    if len(np.unique(y))!=2: return None,None
    p,r,_=precision_recall_curve(y,s)
    return float(roc_auc_score(y,s)),float(auc(r,p))

def classification(y,p,labels,score=None):
    y=np.asarray(y);p=np.asarray(p)
    if not len(y) or y.shape!=p.shape or not np.isin(y,labels).all() or not np.isin(p,labels).all(): raise ValueError("Invalid classification arrays")
    avg="binary" if len(labels)==2 else "macro"
    kw={"average":avg,"zero_division":0,"labels":labels}
    cm=confusion_matrix(y,p,labels=labels)
    roc,pr=scores(y,score) if score is not None else (None,None)
    return dict(rows=len(y),accuracy=accuracy_score(y,p),precision=precision_score(y,p,**kw),recall=recall_score(y,p,**kw),
        f1_score=f1_score(y,p,**kw),macro_f1=f1_score(y,p,labels=labels,average="macro",zero_division=0),
        weighted_f1=f1_score(y,p,labels=labels,average="weighted",zero_division=0),
        roc_auc=roc,pr_auc=pr,false_positive_rate=float(cm[0,1:].sum()/cm[0].sum()) if cm[0].sum() else None),cm

def integrated(y,decisions):
    d=np.asarray(decisions); covered=np.isin(d,["NORMAL","KNOWN ATTACK"])
    names=["NORMAL","KNOWN ATTACK","SUSPICIOUS","NEEDS REVIEW"]
    if not np.isin(d,names).all(): raise ValueError("Unexpected engine decision")
    cm=np.array([[np.sum((y==i)&(d==name)) for name in names] for i in (0,1)])
    m=classification(y[covered],(d[covered]=="KNOWN ATTACK").astype(int),[0,1])[0] if covered.any() else dict.fromkeys(["accuracy","precision","recall","f1_score","macro_f1","weighted_f1","roc_auc","pr_auc","false_positive_rate"])
    m.update(rows=len(y),coverage=float(covered.mean()),decided_rows=int(covered.sum()),
             all_record_correct_decision_rate=float((cm[0,0]+cm[1,1])/len(y)),
             all_record_attack_detection_rate=float(cm[1,1]/cm[1].sum()) if cm[1].sum() else None,
             all_record_benign_attack_rate=float(cm[0,1]/cm[0].sum()) if cm[0].sum() else None)
    return m,cm,names

def evaluate(cfg,run="baseline",binary_run="cnn",multiclass_run="cnn",anomaly_run="ae",held_run="zero_day_botnet",held_model="experiment",output="comparison"):
    output=binary.safe_name(output);engine=DetectionEngine(cfg,run,binary_run,multiclass_run,anomaly_run)
    _,mapping=load_mapping(Path(cfg["paths"]["preprocessing"])/run/"label_mapping.yaml")
    loader=DatasetLoader(cfg["paths"]["raw_data"],min(cfg["dataset"]["batch_rows"],8192),engine.manifest.get("sample_fraction",1.0),engine.manifest["seed"])
    # Only compact labels, scalar scores and eight probabilities retained.
    ys=[];bs=[];ms=[];es=[];ds=[]
    for raw in loader.iter_batches():
        test=engine.select_test_records(raw)
        if test.empty: continue
        pred=engine.predict(test)
        ys.append(targets(test,mapping));bs.append(np.array([p["ATTACK"] for p in pred.binary_probabilities],dtype=np.float32))
        ms.append(np.array([list(p.values()) for p in pred.multiclass_probabilities],dtype=np.float32))
        es.append(pred.anomaly_score.to_numpy());ds.append(pred.final_decision.to_numpy())
    if not ys: raise ValueError("No held-out records")
    y,b,m,e,d=map(np.concatenate,(ys,bs,ms,es,ds));yb=(y!=0).astype(int)
    expected=engine.manifest["split_counts"]["test"]
    if dict(zip(engine.classes,np.bincount(y,minlength=8)))!={c:expected.get(c,0) for c in engine.classes}: raise ValueError("Raw test counts differ from saved manifest")
    # Require the exact saved transformed test arrays, not only matching counts.
    features=engine.supervised["feature_names"]; rows=min(cfg["dataset"]["batch_rows"],8192)
    saved_y=np.concatenate([v for _,v in multi.scan(multi.data_path(cfg,run,"test"),features,rows)])
    if not np.array_equal(y,saved_y): raise ValueError("Saved test label order differs")
    # Cross-check scores against existing processed test files in their original row order.
    offset=0
    for x,v in multi.scan(multi.data_path(cfg,run,"test"),features,rows):
        for start in range(0,len(v),engine.batch_size):
            chunk=x[start:start+engine.batch_size];n=len(chunk)
            if not np.allclose(np.asarray(engine.multiclass(chunk,training=False)),m[offset:offset+n],atol=1e-6) or not np.allclose(np.asarray(engine.binary(chunk,training=False)).reshape(-1),b[offset:offset+n],atol=1e-6): raise ValueError("Raw and saved test predictions differ")
            offset+=n
    af,digest,w,am=ae.manifest_info(cfg,run)
    ae_scores,ay,_=ae.score_partition(engine.autoencoder,ae.path_for(cfg,run,"test"),af,am,rows,engine.batch_size,w)
    if not np.array_equal(ay,yb) or not np.allclose(ae_scores,e,atol=1e-6): raise ValueError("Raw and saved anomaly scores differ")
    held=unseen.evaluate(cfg,held_run,held_model)
    _,hm,_=ae.output_dirs(cfg,held_run,held_model)
    with np.load(hm/"test_errors.npz") as z:
        mask=np.isin(z["groups"],[0,2]);hy=(z["groups"][mask]==2).astype(int);he=z["errors"][mask]
    out=Path(cfg["paths"]["metrics"])/output;fig=Path(cfg["paths"]["figures"])/output
    out.mkdir(parents=True,exist_ok=True);fig.mkdir(parents=True,exist_ok=True)
    table=[]
    def add(name,protocol,result,cm,actual,predicted,scope):
        table.append(dict(model=name,protocol=protocol,metric_scope=scope,**result))
        pd.DataFrame(cm,index=actual,columns=predicted).to_csv(out/f"{name}_confusion_matrix.csv")
        vis.matrix(cm,actual,predicted,fig/f"{name}_confusion_matrix.png",name)
    names=["BENIGN","ATTACK"]
    for name,p,s in [("binary_cnn",b>=engine.binary_threshold,b),("multiclass_binary",(m.argmax(1)!=0),1-m[:,0]),("autoencoder",e>engine.threshold,e)]:
        r,cm=classification(yb,p.astype(int),[0,1],s);add(name,"baseline_binary",r,cm,names,names,"all test records")
    r,cm=classification(y,m.argmax(1),list(range(8)))
    ovr=[scores((y==i).astype(int),m[:,i]) for i in range(8)]
    if all(a is not None for a,_ in ovr): r["roc_auc"],r["pr_auc"]=np.mean(ovr,axis=0)
    add("multiclass_cnn","baseline_multiclass",r,cm,engine.classes,engine.classes,"all test records; macro OvR AUC")
    report=pd.DataFrame(classification_report(y,m.argmax(1),labels=list(range(8)),target_names=engine.classes,output_dict=True,zero_division=0)).T
    for i,c in enumerate(engine.classes): report.loc[c,["roc_auc","pr_auc"]]=ovr[i]
    report.to_csv(out/"multiclass_per_class.csv")
    r,cm,labels=integrated(yb,d);add("integrated_engine","baseline_selective",r,cm,names,labels,"covered records only; coverage separately reported")
    r,cm=classification(hy,(he>held["threshold"]).astype(int),[0,1],he)
    r["unseen_attack_detection_rate"]=r["recall"]
    add("withheld_autoencoder","unseen_binary",r,cm,["BENIGN",held["withheld_category"]],names,"benign vs withheld family only")
    pd.DataFrame(list(held["supervised_forced_assignments"].items()),columns=["predicted_known_class","count"]).to_csv(out/"withheld_cnn_assignments.csv",index=False)
    vis.curves([("Binary CNN",yb,b),("Multiclass attack probability",yb,1-m[:,0]),("Autoencoder",yb,e)],fig,"baseline_binary")
    vis.curves([(c,(y==i).astype(int),m[:,i]) for i,c in enumerate(engine.classes)],fig,"multiclass_ovr")
    vis.curves([("Withheld autoencoder",hy,he)],fig,"unseen")
    ae.error_plot(e,yb,engine.threshold,fig/"baseline_reconstruction_errors.png","Baseline reconstruction error")
    ae.error_plot(he,hy*2,held["threshold"],fig/"withheld_reconstruction_errors.png","Withheld reconstruction error")
    for name,mod,mrun in [("binary",binary,binary_run),("multiclass",multi,multiclass_run),("autoencoder",ae,anomaly_run)]:
        _,p,_=mod.output_dirs(cfg,run,mrun);vis.history(json.loads((p/"history.json").read_text()),fig,name)
    for name,p in [("withheld_autoencoder",hm),("withheld_cnn",unseen.folders(cfg,held_run,held_model)[1])]:
        vis.history(json.loads((p/"history.json").read_text()),fig,name)
    df=pd.DataFrame(table);df.to_csv(out/"model_comparison.csv",index=False)
    for protocol,g in df.groupby("protocol"): g.to_csv(out/f"{protocol}_metrics.csv",index=False)
    vis.comparison(df,fig)
    (out/"evaluation_notes.json").write_text(json.dumps({"baseline_run":run,"withheld_run":held_run,"withheld_category":held["withheld_category"],"policy":engine.policy,"binary_threshold":engine.binary_threshold,"anomaly_threshold":engine.threshold,"withheld_threshold":held["threshold"],"auc":"PR AUC trapezoidal; multiclass macro OvR requires all classes; integrated has no single validated ranking score","selective":"Metrics on covered records only; full rectangular confusion matrix includes deferrals","fpr":"Benign assigned attack; selective FPR conditional on coverage","undefined":"Blank for undefined AUC or no covered rows; zero division for precision/recall/F1 uses zero"},indent=2))
    return df

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name,default in [("run-name","baseline"),("binary-run","cnn"),("multiclass-run","cnn"),("anomaly-run","ae"),("held-run","zero_day_botnet"),("held-model","experiment"),("output","comparison")]: p.add_argument("--"+name,default=default)
    a=p.parse_args(argv)
    try:
        cfg=load_config();log=get_logger(log_dir=cfg["paths"]["logs"],**cfg["logging"])
        print(evaluate(cfg,a.run_name,a.binary_run,a.multiclass_run,a.anomaly_run,a.held_run,a.held_model,a.output).to_string(index=False));log.info("Evaluation complete");return 0
    except Exception as exc:
        if "log" in locals(): log.exception("Evaluation failed")
        print(f"Evaluation failed: {exc}",file=sys.stderr);return 1
if __name__=="__main__": raise SystemExit(main())
