"""Portable single-directory run names."""
import re

def safe_name(name):
    if not isinstance(name,str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,63}",name) or name.endswith("."):
        raise ValueError("Invalid run name: use 1–64 letters, digits, underscores, hyphens or dots")
    if name.split(".")[0].upper() in {"CON","PRN","AUX","NUL",*(f"COM{i}" for i in range(1,10)),*(f"LPT{i}" for i in range(1,10))}:
        raise ValueError("Invalid run name: Windows reserved device name")
    return name
