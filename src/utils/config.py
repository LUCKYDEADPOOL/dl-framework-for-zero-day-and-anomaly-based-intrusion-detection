"""Central configuration loader; paths are relative to the project root."""
from pathlib import Path
import math
import yaml

ROOT = Path(__file__).resolve().parents[2]

def load_config(path=None):
    source = Path(path) if path is not None else ROOT / "config.yaml"
    if not source.is_absolute():
        source = ROOT / source
    try:
        cfg = yaml.safe_load(source.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            raise ValueError("Configuration must be a mapping")
        for key in ("project", "paths", "dataset", "split", "training", "models", "logging"):
            if not isinstance(cfg.get(key), dict):
                raise ValueError(f"Missing or invalid section: {key}")
        ratios = [cfg["split"][k] for k in ("train", "validation", "test")]
        if any(not isinstance(x, (int, float)) or isinstance(x, bool) or not 0 < x < 1 for x in ratios) or not math.isclose(sum(ratios), 1.0):
            raise ValueError("Split fractions must be positive and sum to one")
        for key in ("batch_size", "epochs", "cpu_threads"):
            value = cfg["training"][key]
            if type(value) is not int or value <= 0:
                raise ValueError(f"training.{key} must be a positive integer")
        if type(cfg["project"]["seed"]) is not int or cfg["project"]["seed"] < 0:
            raise ValueError("Seed must be a nonnegative integer")
        for key in ("raw_data", "processed_data", "models", "preprocessing", "metrics", "figures", "logs"):
            value = cfg["paths"][key]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Invalid paths.{key}")
            cfg["paths"][key] = ROOT / value
        return cfg
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid configuration {source}: {exc}") from exc
