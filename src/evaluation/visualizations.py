"""Headless, reproducible evaluation figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, auc

def save(fig,path):
    fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)

def matrix(cm,actual,predicted,path,title):
    cm=np.asarray(cm)
    fig,ax=plt.subplots(figsize=(max(5,len(predicted)*1.15),max(4,len(actual)*.8)))
    ax.imshow(cm,cmap="Blues")
    for i,j in np.ndindex(cm.shape):
        ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
    ax.set(xticks=range(len(predicted)),yticks=range(len(actual)),xticklabels=predicted,yticklabels=actual,xlabel="Predicted",ylabel="Actual",title=title)
    ax.tick_params(axis="x",rotation=40);save(fig,path)

def curves(series,folder,prefix):
    for kind in ("roc","pr"):
        fig,ax=plt.subplots(figsize=(8,5))
        for name,y,s in series:
            if len(np.unique(y))!=2: continue
            if kind=="roc":
                x,z,_=roc_curve(y,s);score=roc_auc_score(y,s)
            else:
                z,x,_=precision_recall_curve(y,s);score=auc(x,z)
            ax.plot(x,z,label=f"{name} (AUC {score:.3f})")
        if kind=="roc": ax.plot([0,1],[0,1],"--",color="gray")
        ax.set(xlabel="False positive rate" if kind=="roc" else "Recall",ylabel="True positive rate" if kind=="roc" else "Precision",title=f"{prefix}: {kind.upper()} curves")
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8)
        save(fig,folder/f"{prefix}_{kind}.png")

def history(data,folder,name):
    for key in ("accuracy","loss"):
        if key not in data or "val_"+key not in data: continue
        fig,ax=plt.subplots()
        for k,label in ((key,"Training"),("val_"+key,"Validation")):
            ax.plot(range(1,len(data[k])+1),data[k],label=label)
        ax.set(xlabel="Epoch",ylabel=key.title(),title=f"{name}: {key}");ax.legend();save(fig,folder/f"{name}_{key}.png")

def comparison(frame,folder):
    for protocol,group in frame.groupby("protocol"):
        cols=["accuracy","f1_score","roc_auc","pr_auc"]
        ax=group.set_index("model")[cols].plot.bar(figsize=(10,5),ylim=(0,1),rot=20)
        ax.set(ylabel="Score",title=f"{protocol} (missing bars = unavailable)")
        save(ax.figure,folder/f"comparison_{protocol}.png")
