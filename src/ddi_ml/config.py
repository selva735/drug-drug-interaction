"""Project configuration constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "ddi_pairs.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "ddi_model.json"
METRICS_PATH = MODEL_DIR / "metrics.json"
