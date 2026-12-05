"""Central configuration: paths, seeds, schema, and temporal fold definitions."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

SEED = 42

# The assessment ships files with hyphens; its README mentions underscores. Accept both.
FILE_CANDIDATES = {
    "train": ["train-test.csv", "train_test.csv"],
    "validation": ["validation.csv"],
    "template": ["validation-predictions-template.csv", "validation_predictions_template.csv"],
    "december": ["december-chart-inputs.csv", "december_chart_inputs.csv"],
}

TARGET = "posted_rate"
ID_COL = "load_id"
EQUIPMENT_LEVELS = ["Dry Van", "Flatbed", "Reefer"]

EXPECTED_VALIDATION_ROWS = 12_000
DECEMBER_COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
DECEMBER_FIXED = {
    "pickup": "Lexington",
    "delivery": "Fort Wayne",
    "distance": 360.0,
    "equipment": "Dry Van",
    "weight": 32_000.0,
}

# Expanding-window temporal folds. The official validation set covers Nov-Dec 2025
# (a ~2-month-ahead forecast), so each fold forecasts a 2-month block that lies
# strictly after its training window. The last fold (Sep-Oct) mirrors the real task most closely.
TEMPORAL_FOLDS = [
    {"name": "fold1", "train_end": "2025-04-30", "test_start": "2025-05-01", "test_end": "2025-06-30"},
    {"name": "fold2", "train_end": "2025-06-30", "test_start": "2025-07-01", "test_end": "2025-08-31"},
    {"name": "fold3", "train_end": "2025-08-31", "test_start": "2025-09-01", "test_end": "2025-10-31"},
]
