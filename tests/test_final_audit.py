import importlib
from pathlib import Path
import pytest
import yaml
from src.utils.config import ROOT, load_config
from src.utils.paths import safe_name
from src.data.loader import DatasetLoader, DatasetError
from src.detection.detection_engine import DetectionEngine

def test_all_module_imports():
    for folder in ("src","dashboard"):
        for path in (ROOT/folder).rglob("*.py"):
            name=".".join(path.relative_to(ROOT).with_suffix("").parts)
            if name.endswith(".__init__"):name=name[:-9]
            importlib.import_module(name)

@pytest.mark.parametrize("name",["../escape","a/b","a\\b","CON","nul.txt","LPT9","a?b","a.","a ","","C:drive"])
def test_invalid_portable_name(name):
    with pytest.raises(ValueError):safe_name(name)

def test_paths_and_missing_artifacts(tmp_path):
    assert safe_name("zero_day_botnet")=="zero_day_botnet"
    data=yaml.safe_load((ROOT/"config.yaml").read_text())
    data["paths"]["raw_data"]=str(tmp_path/"dataset with spaces")
    config=tmp_path/"config.yaml";config.write_text(yaml.safe_dump(data))
    cfg=load_config(config)
    assert cfg["paths"]["raw_data"]==tmp_path/"dataset with spaces"
    with pytest.raises(DatasetError,match="Missing dataset files"):DatasetLoader(cfg["paths"]["raw_data"]).inspect()
    cfg["paths"]["preprocessing"]=tmp_path/"missing artifacts"
    with pytest.raises(FileNotFoundError):DetectionEngine(cfg)
