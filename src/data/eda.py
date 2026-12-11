"""Read-only EDA helpers; full audit plus bounded random sample."""
from collections import Counter
from pathlib import Path
import re
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import sys
from src.data.loader import DatasetLoader, summarize, LABEL, SOURCE, DatasetError
from src.utils.config import ROOT, load_config
from src.utils.logger import get_logger

CLASSES = ["Normal", "Botnet", "Brute Force", "DDoS", "DoS", "Infiltration", "Port Scan", "Web Attack"]

def category(label):
    if label is None or pd.isna(label):
        return "Unmapped"
    key = re.sub(r"[^a-z0-9]", "", str(label).lower())
    if key in {"benign", "normal"}: return "Normal"
    if key in {"bot", "botnet"}: return "Botnet"
    if key.startswith("webattack") or key in {"bruteforceweb", "bruteforcexss", "sqlinjection", "xss"}: return "Web Attack"
    if key in {"ftppatator", "sshpatator", "bruteforce", "ftpbruteforce", "sshbruteforce"}: return "Brute Force"
    if key.startswith("ddos"): return "DDoS"
    if key.startswith("dos") or key == "heartbleed": return "DoS"
    if key in {"infiltration", "infilteration"}: return "Infiltration"
    if key == "portscan": return "Port Scan"
    return "Unmapped"

def binary(label):
    c = category(label)
    return "Unmapped" if c == "Unmapped" else ("Normal" if c == "Normal" else "Attack")

def collect(loader, report_dir, max_rows=30000):
    if type(max_rows) is not int or max_rows < 1:
        raise ValueError("max_rows must be positive")
    audit, _ = summarize(loader, report_dir)
    rng = np.random.default_rng(loader.seed)
    sample = None
    priorities = np.empty(0)
    inf = Counter()
    total = 0
    numeric = None
    for frame in loader.iter_batches():
        if numeric is None:
            numeric = [c for c in frame if c not in (LABEL, SOURCE) and pd.api.types.is_numeric_dtype(frame[c].dtype) and not pd.api.types.is_bool_dtype(frame[c].dtype)]
        total += len(frame)
        for c in numeric:
            x = frame[c].to_numpy(dtype="float64", na_value=np.nan)
            inf[c] += int(np.isinf(x).sum())
        # Keep the globally lowest random priorities: uniform without replacement.
        keys = rng.random(len(frame))
        idx = np.argpartition(keys, min(max_rows,len(keys))-1)[:max_rows]
        candidate = frame.iloc[idx].copy()
        merged = candidate if sample is None else pd.concat([sample, candidate], ignore_index=True)
        combined = np.concatenate([priorities, keys[idx]])
        keep = np.argpartition(combined,min(max_rows,len(combined))-1)[:max_rows]
        sample = merged.iloc[keep].reset_index(drop=True)
        priorities = combined[keep]
    if total != audit["total_loaded"]:
        raise DatasetError("Row count changed between audit and sampling passes")
    if sample is None:
        raise DatasetError("No sample available")
    groups = Counter({c: 0 for c in CLASSES})
    binaries = Counter({"Normal":0,"Attack":0})
    unmapped = []
    for item in audit["labels"]:
        label,n = item["label"],item["records"]
        groups[category(label)] += n
        binaries[binary(label)] += n
        if category(label) == "Unmapped": unmapped.append(item)
    sample["eda_category"] = sample[LABEL].map(category)
    return audit, sample, numeric or [], dict(inf), dict(groups), dict(binaries), unmapped

def analyze(sample, numeric, max_features=6, max_corr=15):
    if not numeric:
        raise DatasetError("No numerical features available for visual analysis")
    # Select by original schema order, not using label associations or test performance.
    selected = numeric[:max_features]
    corr_cols = numeric[:max_corr]
    values = pd.DataFrame({c: sample[c].to_numpy(dtype="float64",na_value=np.nan) for c in corr_cols})
    values = values.replace([np.inf,-np.inf],np.nan)
    corr = values.corr(min_periods=2)
    outliers = {}
    stats = {}
    for c in numeric:
        x = sample[c].to_numpy(dtype="float64",na_value=np.nan)
        x = x[np.isfinite(x)]
        if not len(x):
            stats[c] = {"finite":0}
            continue
        q1,med,q3 = np.quantile(x,[.25,.5,.75])
        iqr = q3-q1
        count = int(((x<q1-1.5*iqr)|(x>q3+1.5*iqr)).sum())
        outliers[c] = {"count":count,"finite":len(x),"percentage":100*count/len(x),"iqr":float(iqr)}
        stats[c] = {"finite":len(x),"min":float(x.min()),"median":float(med),"max":float(x.max()),"mean":float(x.mean()),"q1":float(q1),"q3":float(q3)}
    return selected, values, corr, outliers, stats

def plots(audit, sample, groups, binaries, selected, values, corr, figures):
    figures = Path(figures); figures.mkdir(parents=True,exist_ok=True)
    sns.set_theme(style="whitegrid")
    paths = []
    def save(fig,name):
        p=figures/name
        fig.tight_layout(); fig.savefig(p,dpi=160,bbox_inches="tight"); plt.close(fig); paths.append(p)
    def bars(counts,title,name,xlabel="Records"):
        fig,ax=plt.subplots(figsize=(9,max(3,len(counts)*.4)))
        names=list(counts); nums=list(counts.values())
        if names: ax.barh(names,nums,color="#3276a8"); ax.invert_yaxis()
        else: ax.text(.5,.5,"No nonzero missing counts",ha="center",transform=ax.transAxes)
        ax.set(title=title,xlabel=xlabel); save(fig,name)
    bars({str(x["label"]) if x["label"] is not None else "(missing label)":x["records"] for x in audit["labels"]},"Original label distribution (full dataset)","eda_original_labels.png")
    bars(groups,"Eight-class distribution (full dataset; unmapped shown if present)","eda_eight_classes.png")
    bars(binaries,"Normal versus attack (full dataset)","eda_binary_classes.png")
    missing={k:v for k,v in sorted(audit["missing_values"].items(),key=lambda item:-item[1]) if v}
    bars(dict(list(missing.items())[:20]),"Missing values: top 20 affected columns (full dataset)","eda_missing_values.png","Missing cells")
    fig,ax=plt.subplots(figsize=(12,10))
    sns.heatmap(corr,mask=corr.isna(),vmin=-1,vmax=1,cmap="vlag",center=0,ax=ax)
    ax.set_title("Pearson correlation (sample; selected numeric features)"); save(fig,"eda_correlation.png")
    fig,axes=plt.subplots(len(selected),1,figsize=(9,2.7*len(selected)),squeeze=False)
    for c,ax in zip(selected,axes.flat):
        x=values[c].dropna()
        if len(x): ax.hist(x,bins=40,color="#3276a8")
        else: ax.text(.5,.5,"No finite observations",ha="center",transform=ax.transAxes)
        ax.set(title=c,xlabel="Original feature value",ylabel="Sample records")
    fig.suptitle("Selected feature distributions (sample)"); save(fig,"eda_feature_distributions.png")
    fig,axes=plt.subplots(len(selected),1,figsize=(9,2.2*len(selected)),squeeze=False)
    for c,ax in zip(selected,axes.flat):
        x=values[c].dropna()
        if len(x): ax.boxplot(x,orientation="horizontal")
        ax.set(title=c,xlabel="Original feature value")
    fig.suptitle("Selected feature boxplots (sample)"); save(fig,"eda_boxplots.png")
    fig,ax=plt.subplots(figsize=(10,5))
    c=selected[0]
    compare=pd.DataFrame({"Category":sample["eda_category"].astype(str), "Value":values[c]})
    compare=compare.dropna(subset=["Value"])
    if len(compare): sns.boxplot(data=compare,x="Category",y="Value",ax=ax,showfliers=False)
    else: ax.text(.5,.5,"No finite observations",ha="center",transform=ax.transAxes)
    ax.tick_params(axis="x",rotation=35); ax.set(title=f"Attack category comparison: {c} (sample; fliers hidden)",ylabel=c)
    save(fig,"eda_attack_comparison.png")
    return paths

def report(audit,sample, numeric,inf,groups,binaries,unmapped,selected,corr,outliers,stats,report_dir):
    report_dir=Path(report_dir); report_dir.mkdir(parents=True,exist_ok=True)
    total=audit["total_loaded"]
    active={k:v for k,v in groups.items() if v and k!="Unmapped"}
    ratio=max(active.values())/min(active.values()) if active else None
    pairs=[(a,b,float(corr.loc[a,b])) for i,a in enumerate(corr.columns) for b in corr.columns[i+1:] if pd.notna(corr.loc[a,b])]
    pairs.sort(key=lambda x:abs(x[2]),reverse=True)
    scope_note = (
        "Read-only full audit and reproducible uniform sample."
        if audit["scope"] == "full"
        else f"Read-only development sample audit (sample_fraction={audit['sample_fraction']})."
    )
    text=["# CIC-IDS2017 — Exploratory Data Analysis", "", "## Method",
          f"{scope_note} Dataset version is requested, not independently authenticated. Observations are descriptive only; future feature selection and preprocessing must use training data only.",
          "", "## Findings", f"- Shape: {total:,} rows × {len(audit['original_columns'])} original columns; {len(numeric)} numerical features.",
          f"- Missing cells: {audit['missing_cells']:,}; infinite numerical cells: {sum(inf.values()):,}. These are separate counts.",
          f"- Duplicate occurrences: {audit['duplicate_records']:,} ({100*audit['duplicate_records']/total:.2f}%); includes Label, excludes source_file. No rows deleted.",
          f"- Original label counts: {audit['labels']}.",
          f"- Eight-class counts: {groups}. Heartbleed is grouped with DoS as an explicit project convention.",
          f"- Binary counts: {binaries}. Unknown or missing labels are not assumed malicious.",
          f"- Class imbalance (largest/smallest observed mapped class): {ratio:.2f}:1." if ratio is not None else "- No mapped classes available.",
          f"- Unmapped labels: {unmapped}. Review mapping before model training.",
          f"- Sample: {len(sample):,} rows; selected plot features: {', '.join(selected)}.",
          "- Numerical summaries use finite sampled values. See eda_statistics.json for per-feature statistics.",
          f"- Strongest selected correlation: {pairs[0][0]} / {pairs[0][1]} (r={pairs[0][2]:.3f}). Correlation does not establish causation." if pairs else "- No defined pairwise correlations.",
          "- IQR outliers are statistical flags, not attacks or errors. Highest sampled outlier rates: " + str(sorted(outliers.items(),key=lambda x:-x[1]["percentage"])[:3]),
          "", "## Implications", "Review missing/infinite values and duplicate groups before splitting. Preserve rare classes where possible, fit transformations only on training partitions, and report per-class metrics. Do not remove outliers solely because of their magnitude. No model was trained and no original data modified."]
    text.extend(["", "## Measured distributions", "", "| Category | Rows | Share |", "|---|---:|---:|"])
    text.extend(f"| {k} | {v:,} | {100*v/total:.2f}% |" for k,v in groups.items())
    text.extend(["", "| Binary category | Rows | Share |", "|---|---:|---:|"])
    text.extend(f"| {k} | {v:,} | {100*v/total:.2f}% |" for k,v in binaries.items())
    text.extend(["", "## Feature quality and sampled ranges", "", "| Feature | Missing (full) | Infinite (full) | Sample median | Sample range |", "|---|---:|---:|---:|---|"])
    for c in selected:
        st=stats[c]
        med=f"{st['median']:.5g}" if st["finite"] else "Undefined"
        span=f"{st['min']:.5g} to {st['max']:.5g}" if st["finite"] else "Undefined"
        text.append(f"| {c.replace('|','/')} | {audit['missing_values'][c]:,} | {inf[c]:,} | {med} | {span} |")
    if audit["missing_cells"]:
        worst=max(audit["missing_values"],key=audit["missing_values"].get)
        text.append(f"\nMost affected missing-value column: {worst} ({audit['missing_values'][worst]:,} missing cells).")
    if sum(inf.values()):
        worst=max(inf,key=inf.get)
        text.append(f"\nMost affected infinite-value column: {worst} ({inf[worst]:,} infinite cells).")
    text.append("\nCompare class counts and sampled feature boxplots cautiously: rare classes can be absent from the sample.")
    p=report_dir/"eda_report.md"; p.write_text("\n".join(text)+"\n",encoding="utf-8")
    (report_dir/"eda_statistics.json").write_text(json.dumps({"audit":audit,"sample_rows":len(sample),"infinite_values":inf,"eight_class":groups,"binary":binaries,"unmapped":unmapped,"numerical_statistics":stats,"outliers":outliers,"correlation_pairs":pairs},indent=2,allow_nan=False),encoding="utf-8")
    return p


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--sample-fraction", type=float)
    parser.add_argument("--batch-rows", type=int)
    parser.add_argument("--max-rows", type=int, default=30000)
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--figures-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        cfg = load_config()
        log = get_logger(log_dir=cfg["paths"]["logs"], **cfg["logging"])
        frac = args.sample_fraction if args.sample_fraction is not None else cfg["dataset"].get("sample_fraction", 1.0)
        loader = DatasetLoader(
            args.data_dir if args.data_dir is not None else cfg["paths"]["raw_data"],
            args.batch_rows if args.batch_rows is not None else cfg["dataset"]["batch_rows"],
            frac,
            cfg["project"]["seed"],
        )
        audit, sample, numeric, inf, groups, binaries, unmapped = collect(loader, args.report_dir, max_rows=args.max_rows)
        selected, values, corr, outliers, stats = analyze(sample, numeric)
        fig_dir = args.figures_dir if args.figures_dir is not None else cfg["paths"]["figures"]
        fig_paths = plots(audit, sample, groups, binaries, selected, values, corr, fig_dir)
        rep_path = report(audit, sample, numeric, inf, groups, binaries, unmapped, selected, corr, outliers, stats, args.report_dir)
        log.info("EDA complete: %s (%d figures)", rep_path, len(fig_paths))
        print(f"EDA report written: {rep_path}")
        return 0
    except (DatasetError, ValueError, OSError) as exc:
        if "log" in locals():
            log.error("EDA failed: %s", exc)
        print(f"EDA failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
