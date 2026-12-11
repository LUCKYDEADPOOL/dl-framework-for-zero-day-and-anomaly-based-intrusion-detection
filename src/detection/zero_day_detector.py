"""Closed-set comparison and benign-versus-withheld anomaly evaluation."""
import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_curve
from src.training.train_autoencoder import anomaly_metrics, error_plot
import matplotlib.pyplot as plt

def known_ids(classes, category):
    if category not in classes[1:]:
        raise ValueError("withheld_category must be a non-benign broad class")
    return [i for i,c in enumerate(classes) if c != category]

def build_known_model(n, k, params, lr):
    if n < 1 or k < 2: raise ValueError("Invalid feature/class dimensions")
    layers=[tf.keras.Input((n,1))]
    for filters in params["conv_filters"]:
        layers.extend([tf.keras.layers.Conv1D(filters,params["kernel_size"],padding="same",activation="relu"),
                       tf.keras.layers.MaxPooling1D(2,padding="same")])
    layers.extend([tf.keras.layers.GlobalAveragePooling1D(),
                   tf.keras.layers.Dense(params["dense_units"],activation="relu"),
                   tf.keras.layers.Dropout(params["dropout"]),tf.keras.layers.Dense(k,activation="softmax")])
    model=tf.keras.Sequential(layers)
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    return model

def evaluate_scores(errors, groups, threshold, folder):
    mask=np.isin(groups,[0,2]); e=errors[mask]; g=groups[mask]
    y=(g==2).astype(int)
    if len(np.unique(y))!=2: raise ValueError("Both benign and withheld test samples are required")
    result=anomaly_metrics(y,e,threshold)
    result["unseen_attack_detection_rate"]=result["recall"]
    error_plot(e,g,threshold,folder/"anomaly_scores.png","Benign versus withheld attack")
    fpr,tpr,_=roc_curve(y,e)
    fig,ax=plt.subplots();ax.plot(fpr,tpr,label=f"Autoencoder AUC = {result['roc_auc']:.4f}")
    ax.plot([0,1],[0,1],"--",color="gray");ax.set(xlabel="False positive rate",ylabel="True positive rate",title="Withheld attack ROC");ax.legend()
    fig.tight_layout();fig.savefig(folder/"roc_curve.png",dpi=160);plt.close(fig)
    cm=np.asarray(result["confusion_matrix"])
    fig,ax=plt.subplots();ax.imshow(cm,cmap="Blues")
    for i,j in np.ndindex(cm.shape):
        ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Normal","Anomaly"],yticklabels=["Benign","Withheld"],xlabel="Predicted",ylabel="Actual",title="Withheld attack confusion matrix")
    fig.tight_layout();fig.savefig(folder/"confusion_matrix.png",dpi=160);plt.close(fig)
    return result
