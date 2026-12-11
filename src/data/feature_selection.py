"""Schema-based leakage exclusion and training-only redundancy inspection."""
import re
import hashlib
import numpy as np
import pandas as pd

def normalized(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())

def candidates(columns, extra=()):
    excluded = {}
    exact = {"label","sourcefile","flowid","srcip","dstip","sourceip","destinationip","timestamp","time","date","binarytarget","multiclasstarget","target","class","attack","attacklabel","edacategory","labelbinary","labelmulticlass","category","attackcategory","attacktype","classlabel","labelencoded","isattack","y","binarylabel","multiclasslabel"}
    for c in columns:
        n = normalized(c)
        if c in extra or n in exact or "timestamp" in n or "ipaddress" in n or n.startswith(("label","target")):
            excluded[c] = "identifier, provenance, target or configured exclusion"
    return [c for c in columns if c not in excluded], excluded

class FeatureInspector:
    """Incremental per-feature equality fingerprints and constancy checks."""
    def __init__(self, columns):
        self.columns=columns
        self.hashes={c:hashlib.sha256() for c in columns}
        self.first={}
        self.variable=set()
        self.nonmissing=set()

    def update(self, frame):
        for c in self.columns:
            s=frame[c]
            h=pd.util.hash_pandas_object(s,index=False).to_numpy(dtype="<u8")
            self.hashes[c].update(h.tobytes())
            valid=s.dropna()
            if len(valid): self.nonmissing.add(c)
            if len(h):
                first=self.first.setdefault(c,int(h[0]))
                if np.any(h!=first): self.variable.add(c)

    def finish(self, types):
        kept=[]; removed={}; signatures={}
        for c in self.columns:
            if c not in self.nonmissing: removed[c]="all missing in training"; continue
            if c not in self.variable: removed[c]="constant in training"; continue
            key=(types[c],self.hashes[c].hexdigest())
            if key in signatures: removed[c]="identical training values to "+signatures[key]; continue
            signatures[key]=c; kept.append(c)
        return kept,removed
