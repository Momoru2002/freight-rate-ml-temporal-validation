"""Generate and validate official validation predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .train import FreightModel


def predict_validation(model: FreightModel, validation: pd.DataFrame, template: pd.DataFrame) -> pd.DataFrame:
    """Predict every validation load; IDs and order are taken from the official template."""
    for label, frame in (("validation", validation), ("template", template)):
        if "load_id" not in frame:
            raise ValueError(f"{label} is missing load_id")
        if frame["load_id"].isna().any() or frame["load_id"].duplicated().any():
            raise ValueError(f"{label} contains missing or duplicate load_id values")

    validation_ids = validation["load_id"].astype(str)
    template_ids = template["load_id"].astype(str)
    if len(validation_ids) != len(template_ids) or set(validation_ids) != set(template_ids):
        raise ValueError("validation.csv and the template do not contain exactly the same load_id values")

    pred = pd.Series(model.predict(validation), index=validation_ids.to_numpy())
    out = pd.DataFrame({"load_id": template["load_id"].to_numpy()})
    out["predicted_rate"] = pred.loc[template_ids.to_numpy()].to_numpy()
    validate_predictions(out)
    return out


def validate_predictions(df: pd.DataFrame, expected_rows: int = config.EXPECTED_VALIDATION_ROWS) -> None:
    if list(df.columns) != ["load_id", "predicted_rate"]:
        raise ValueError("Predictions must have exactly: load_id,predicted_rate")
    if len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(df)}")
    if df["load_id"].isna().any() or df["load_id"].duplicated().any():
        raise ValueError("Predictions contain missing or duplicate IDs")
    values = pd.to_numeric(df["predicted_rate"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Predictions contain NaN, infinity, or non-numeric values")
    if (values <= 0).any():
        raise ValueError("Predictions contain non-positive values")
