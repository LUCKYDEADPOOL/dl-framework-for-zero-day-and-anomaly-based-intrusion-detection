import logging
import tempfile
import unittest
from pathlib import Path
from src.utils.config import load_config, ROOT
from src.utils.logger import get_logger

class SetupTests(unittest.TestCase):
    def test_configuration(self):
        cfg = load_config()
        self.assertEqual(cfg["project"]["seed"], 42)
        self.assertEqual(cfg["paths"]["raw_data"], ROOT / "data/raw")
    def test_invalid_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text("invalid: true", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)
    def test_logger(self):
        with tempfile.TemporaryDirectory() as tmp:
            logger = get_logger("nids.test", log_dir=tmp)
            try:
                self.assertIs(logger, get_logger("nids.test", log_dir=tmp))
                self.assertEqual(len(logger.handlers), 2)
                logger.info("setup test")
                self.assertIn("setup test", (Path(tmp) / "nids.log").read_text(encoding="utf-8"))
            finally:
                for handler in logger.handlers[:]:
                    handler.close()
                    logger.removeHandler(handler)
    def test_invalid_logger(self):
        with self.assertRaises(ValueError):
            get_logger("nids.test", log_dir=".", level="INVALID")

if __name__ == "__main__":
    unittest.main()
