"""Console and rotating UTF-8 file logging; one configuration per process."""
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

def get_logger(name="nids", *, log_dir, level="INFO", max_bytes=5242880, backup_count=3):
    if not isinstance(name, str) or not name or any(x in name for x in ("/", "\\", ":")):
        raise ValueError("Invalid logger name")
    level = level.upper()
    if level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        raise ValueError("Invalid logging level")
    if max_bytes <= 0 or backup_count < 1:
        raise ValueError("Invalid rotation settings")
    directory = Path(log_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        file_handler = RotatingFileHandler(directory / "nids.log", maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8")
        console = logging.StreamHandler()
        for handler in (file_handler, console):
            handler.setFormatter(formatter)
            logger.addHandler(handler)
    return logger
