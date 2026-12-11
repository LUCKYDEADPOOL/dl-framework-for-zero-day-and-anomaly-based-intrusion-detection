"""Streamlit entrypoint. Run from the project root."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import streamlit as st
from src.utils.config import load_config
from dashboard.components import pages

@st.cache_resource(max_entries=2,show_spinner=False)
def cached_engine(config_stamp,artifact_stamps):
    from src.detection.detection_engine import DetectionEngine
    return DetectionEngine(load_config())

def main():
    st.set_page_config(page_title="NIDS Intelligence",page_icon="🛡️",layout="wide")
    st.sidebar.title("🛡️ NIDS Intelligence")
    st.sidebar.caption("NETWORK SECURITY / OFFLINE LAB")
    nav=st.sidebar.radio("Workspace",["Overview","Traffic Analysis","Intrusion Detection","Zero-Day Simulation","Model Performance","About Project"])
    st.sidebar.divider();st.sidebar.caption("CIC-IDS2017 · CPU inference\n\nNo automatic training or blocking")
    try:
        cfg=load_config()
        def load_engine():
            paths=[]
            for base in (Path(cfg["paths"]["preprocessing"])/"baseline",Path(cfg["paths"]["models"])/"baseline"):
                paths.extend((str(p),p.stat().st_mtime_ns,p.stat().st_size) for p in sorted(base.rglob("*")) if p.is_file())
            return cached_engine((ROOT/"config.yaml").stat().st_mtime_ns,tuple(paths))
        if nav=="Intrusion Detection":pages.detection(cfg,load_engine)
        else:{"Overview":pages.overview,"Traffic Analysis":pages.traffic,"Zero-Day Simulation":pages.zero_day,"Model Performance":pages.performance,"About Project":pages.about}[nav](cfg)
    except Exception as exc:
        st.error(f"Unable to complete this action: {exc}")
        st.caption("Check configured paths and saved artifacts. Training is performed separately.")
        from src.utils.logger import get_logger
        if "cfg" in locals():get_logger(log_dir=cfg["paths"]["logs"],**cfg["logging"]).exception("Dashboard action failed")
if __name__=="__main__":main()
