"""Presentation pages; predictions delegated to DetectionEngine."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
from dashboard.components.data import (
    dataset_files,
    file_info,
    record_at,
    read_upload,
    read_batch_upload,
    report_runs,
    load_dataset_summary,
)

COLORS = {"NORMAL": "#34d399", "KNOWN ATTACK": "#fb7185", "SUSPICIOUS": "#fbbf24", "NEEDS REVIEW": "#94a3b8"}


def bar(counts):
    import altair as alt
    df = pd.DataFrame({"Category": list(counts), "Count": list(counts.values())})
    chart = alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
        x="Count:Q",
        y=alt.Y("Category:N", sort="-x"),
        color=alt.Color("Category:N", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())), legend=None),
        tooltip=["Category", "Count"],
    )
    st.altair_chart(chart, use_container_width=True)


def overview(cfg):
    st.header("Security overview")
    st.caption("Offline flow-record analysis prototype · Not a live network firewall or production IPS")
    rows = st.session_state.get("analysed", {})
    if not rows:
        for c, label in zip(st.columns(4), ["Analysed records", "Normal", "Known attacks", "Anomalies"]):
            c.metric(label, "—")
        st.info("No records analysed in this session. Open Intrusion Detection to begin.")
    else:
        counts = rows["decisions"]
        for c, (label, value) in zip(
            st.columns(4),
            [
                ("Analysed records", rows["total"]),
                ("Normal", counts.get("NORMAL", 0)),
                ("Known attacks", counts.get("KNOWN ATTACK", 0)),
                ("Anomalies", rows["anomalies"]),
            ],
        ):
            c.metric(label, value)
        st.caption("Anomalies overlap the decision categories. Counts are predictions, not verified attacks.")
        st.subheader("Decision distribution")
        bar({k: counts.get(k, 0) for k in COLORS})
        st.subheader("Predicted traffic classes")
        st.bar_chart(pd.Series(rows["classes"], dtype=int))
        if st.button("Clear session analysis"):
            st.session_state["analysed"] = {}
            st.rerun()

    st.divider()
    st.subheader("Dataset summary and class distribution")
    summary, eda_stats = load_dataset_summary(cfg)
    if summary is None:
        st.info("Dataset audit summary not generated yet. Run RUN_PROJECT.ps1 or `python -m src.data.loader` to inspect CIC-IDS2017.")
    else:
        st.write(
            f"**Dataset:** `{summary.get('dataset', 'dhoogla/cicids2017')}` (v{summary.get('requested_version', 3)}) · "
            f"**Scope:** `{summary.get('scope')}` (`sample_fraction={summary.get('sample_fraction')}`) · "
            f"**Records:** `{summary.get('total_loaded', 0):,}` / `{summary.get('total_available', 0):,}` · "
            f"**Features:** `{summary.get('feature_count', 0)}` · "
            f"**Duplicates:** `{summary.get('duplicate_records', 0):,}`"
        )
        if eda_stats and "eight_class" in eda_stats:
            class_df = pd.DataFrame(
                [{"Category": k, "Records": v} for k, v in eda_stats["eight_class"].items()]
            )
            st.dataframe(class_df, use_container_width=True, hide_index=True)
            st.bar_chart(class_df.set_index("Category")["Records"])
        else:
            label_df = pd.DataFrame(summary.get("labels", []))
            if not label_df.empty:
                st.dataframe(label_df, use_container_width=True, hide_index=True)


def traffic(cfg):
    st.header("Traffic analysis")
    paths = dataset_files(cfg)
    if not paths:
        st.info("No raw Parquet files found. Run RUN_PROJECT.ps1 or place the 8 CIC-IDS2017 v3 Parquet files in data/raw/.")
        return
    p = st.selectbox("Dataset file", paths, format_func=lambda x: x.name)
    stamp = p.stat().st_mtime_ns
    n, _ = file_info(p, stamp)
    if not n:
        st.warning("Selected file is empty.")
        return
    index = st.number_input("Record index (zero-based)", 0, n - 1, 0, key=f"record:{p.name}")
    df = record_at(p, stamp, int(index))
    st.metric("Records in selected file", f"{n:,}")
    if "Label" in df:
        st.info(f"Actual label (offline evaluation only): {df.Label.iloc[0]}")
    clean = df.drop(columns=["Label", "source_file", "binary_target", "multiclass_target"], errors="ignore")
    st.dataframe(
        pd.DataFrame({"Feature": clean.columns, "Value": [str(v) for v in clean.iloc[0]]}),
        use_container_width=True,
        hide_index=True,
    )
    if st.button("Use features for detection"):
        st.session_state["prepared_record"] = clean
        st.success("Record prepared. Open Intrusion Detection and select Dataset record.")


def _flatten_predictions_for_download(pred_df: pd.DataFrame) -> pd.DataFrame:
    out = pred_df.copy()
    for col in ("binary_probabilities", "multiclass_probabilities"):
        if col in out.columns:
            out[col] = out[col].map(lambda d: json.dumps(d) if isinstance(d, dict) else str(d))
    return out


def detection(cfg, load_engine):
    st.header("Intrusion detection")
    st.caption("Raw, unscaled offline flow records only. Saved models are loaded once and never retrained. Not a live firewall.")
    mode = st.radio("Input source", ["Dataset record", "Single-record CSV", "Batch CSV (up to 5,000 rows)"], horizontal=True)
    frame = None
    is_batch = mode.startswith("Batch CSV")

    if mode == "Dataset record":
        frame = st.session_state.get("prepared_record")
        if frame is None:
            st.info("Select a record on Traffic Analysis first, or switch to CSV upload.")
    elif mode == "Single-record CSV":
        upload = st.file_uploader("Upload one raw feature record", type=["csv"])
        if upload:
            frame = read_upload(upload)
    else:
        upload = st.file_uploader("Upload offline flow CSV for batch analysis", type=["csv"], key="batch_csv_upload")
        if upload:
            frame = read_batch_upload(upload)

    if frame is None:
        return

    frame = frame.drop(columns=["Label", "source_file", "binary_target", "multiclass_target"], errors="ignore")
    st.dataframe(frame.head(20), use_container_width=True)
    if len(frame) > 20:
        st.caption(f"Previewing first 20 of {len(frame):,} uploaded rows.")

    if st.button("Run detection", type="primary"):
        with st.spinner("Loading saved models and analysing flow records…"):
            engine = load_engine()
            pred_df = engine.predict(frame)
        history = st.session_state.get("analysed") or {"total": 0, "anomalies": 0, "decisions": {}, "classes": {}}
        history["total"] += len(pred_df)
        history["anomalies"] += int(pred_df["is_anomaly"].sum())
        for val, cnt in pred_df["final_decision"].value_counts().items():
            history["decisions"][val] = history["decisions"].get(val, 0) + int(cnt)
        for val, cnt in pred_df["multiclass_prediction"].value_counts().items():
            history["classes"][val] = history["classes"].get(val, 0) + int(cnt)
        st.session_state["analysed"] = history
        st.session_state["latest_df"] = pred_df
        st.session_state["latest"] = pred_df.iloc[0].to_dict() if len(pred_df) == 1 else None

    r = st.session_state.get("latest")
    latest_df = st.session_state.get("latest_df")

    if r and not is_batch:
        st.subheader("Latest completed prediction")
        message = f"{r['final_decision']} — {r['decision_reason']}"
        {"NORMAL": st.success, "KNOWN ATTACK": st.error, "SUSPICIOUS": st.warning, "NEEDS REVIEW": st.info}[r["final_decision"]](message)
        a, b, c = st.columns(3)
        a.metric("Binary", r["binary_prediction"], f"{r['binary_confidence']:.1%}")
        b.metric("Multiclass", r["multiclass_prediction"], f"{r['multiclass_confidence']:.1%}")
        c.metric("Anomaly score", f"{r['anomaly_score']:.6g}")
        st.caption(f"Saved threshold: {r['anomaly_threshold']:.6g} · Anomaly: {r['is_anomaly']}")
        st.subheader("Multiclass probabilities")
        st.bar_chart(pd.Series(r["multiclass_probabilities"]))
        st.caption("Uncalibrated model probabilities. An anomaly score alone does not establish confirmed malicious activity.")

    if latest_df is not None and not latest_df.empty:
        if len(latest_df) > 1 or is_batch:
            st.subheader(f"Batch prediction results ({len(latest_df):,} records)")
            summary_counts = latest_df["final_decision"].value_counts().to_dict()
            bar({k: summary_counts.get(k, 0) for k in COLORS})
            display_cols = [
                "final_decision",
                "decision_reason",
                "binary_prediction",
                "binary_confidence",
                "multiclass_prediction",
                "multiclass_confidence",
                "anomaly_score",
                "anomaly_threshold",
                "is_anomaly",
            ]
            st.dataframe(latest_df[[c for c in display_cols if c in latest_df.columns]], use_container_width=True)
        export_df = _flatten_predictions_for_download(latest_df)
        st.download_button(
            "Download prediction results (CSV)",
            export_df.to_csv(index=False).encode("utf-8"),
            "nids_predictions.csv",
            "text/csv",
        )


def zero_day(cfg):
    st.header("Zero-day simulation")
    st.caption("Controlled withheld-category evaluation, not proof of real zero-day detection.")
    category = st.selectbox("Withheld attack category", ["BOTNET", "BRUTEFORCE", "DDOS", "DOS", "INFILTRATION", "PORTSCAN", "WEBATTACK"])
    matches = [(p, d) for p, d in report_runs(cfg["paths"]["metrics"]) if d.get("withheld_category") == category]
    if not matches:
        st.info("No completed evaluation for this category. Run RUN_PROJECT.ps1 or unseen_attack_experiment outside the dashboard.")
        return
    idx = st.selectbox("Completed experiment", range(len(matches)), format_func=lambda i: str(matches[i][0].relative_to(cfg["paths"]["metrics"])))
    p, d = matches[idx]
    m = d["autoencoder"]
    for c, (label, key) in zip(st.columns(4), [("Detection rate", "recall"), ("Benign FPR", "false_positive_rate"), ("F1", "f1_score"), ("ROC-AUC", "roc_auc")]):
        v = m.get(key)
        c.metric(label, "—" if v is None else f"{v:.3f}")
    st.write(f"Test records: {m['rows']:,} · Threshold: {d['threshold']:.6g}")
    st.dataframe(pd.DataFrame(m["confusion_matrix"], index=["Benign", category], columns=["Normal", "Anomaly"]))
    rel = p.parent.relative_to(cfg["paths"]["metrics"])
    fig = Path(cfg["paths"]["figures"]) / rel
    for name in ("anomaly_scores.png", "roc_curve.png", "confusion_matrix.png"):
        if (fig / name).is_file():
            st.image(str(fig / name), use_container_width=True)
    st.subheader("Closed-set CNN assignments")
    st.bar_chart(pd.Series(d["supervised_forced_assignments"]))
    st.caption("Unknown family cannot be named by the closed-set classifier.")


def performance(cfg):
    st.header("Model performance")
    root = Path(cfg["paths"]["metrics"])
    files = sorted(root.glob("*/model_comparison.csv"))
    if not files:
        st.info("No comparison reports found. Run RUN_PROJECT.ps1 or `python -m src.evaluation.metrics` first.")
        return
    p = st.selectbox("Evaluation report", files, format_func=lambda x: x.parent.name)
    df = pd.read_csv(p)
    protocol = st.selectbox("Evaluation protocol", df.protocol.unique())
    subset = df[df.protocol == protocol]
    st.dataframe(subset, use_container_width=True, hide_index=True)
    st.download_button("Download comparison CSV", p.read_bytes(), "model_comparison.csv", "text/csv")
    st.caption("Missing metrics are undefined or unavailable. Selective performance requires coverage; unseen-class results are separate.")

    per_class = p.parent / "multiclass_per_class.csv"
    if per_class.is_file():
        with st.expander("Multiclass CNN per-class metrics"):
            st.dataframe(pd.read_csv(per_class, index_col=0), use_container_width=True)

    fig = Path(cfg["paths"]["figures"]) / p.parent.name
    images = sorted(fig.glob("*.png"))
    if images:
        chosen = st.selectbox("Evaluation figure", images, format_func=lambda x: x.stem.replace("_", " ").title())
        st.image(str(chosen), use_container_width=True)
    notes = p.parent / "evaluation_notes.json"
    if notes.exists():
        with st.expander("Evaluation methodology"):
            st.json(json.loads(notes.read_text()))


def about(cfg):
    st.header("About project")
    st.subheader("Deep Learning Framework for Zero-Day and Anomaly-Based Intrusion Detection")
    st.write("An academic offline network intrusion detection framework combining supervised learning and benign-only anomaly detection on CIC-IDS2017 network-flow records. It is not a live network firewall or production IPS.")
    st.subheader("Objectives")
    st.markdown("- Binary and eight-class intrusion classification\n- Benign-only reconstruction-error anomaly detection\n- Controlled withheld attack evaluation\n- Transparent integrated detection and comparative analysis")
    st.subheader("Methodology")
    st.write("Parquet dataset → group-aware train/validation/test split → train-only preprocessing → CNN classifiers and autoencoder → held-out evaluation → integrated decision engine.")
    st.subheader("Technology stack")
    st.write("Python · TensorFlow/Keras · scikit-learn · Pandas · PyArrow · Streamlit · Matplotlib")
    st.subheader("Team members")
    st.table(pd.DataFrame({"Name": ["Lokesh Bohra", "Lalit Choudhary"], "Registration number": ["24UADS1029", "24UADS1028"]}))
