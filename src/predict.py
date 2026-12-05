"""Generate the official validation predictions from a fitted model."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .train import FreightModel


def predict_validation(model: FreightModel, validation: pd.DataFrame, template: pd.DataFrame) -> pd.DataFrame:
    """Predict every validation load; IDs and order are taken from the official template."""
    if set(validation["load_id"]) != set(template["load_id"]):
        raise ValueError("validation.csv and the template do not contain the same load_id values")
    pred = pd.Series(model.predict(validation), index=validation["load_id"].to_numpy())
    out = pd.DataFrame({"load_id": template["load_id"].to_numpy()})
    out["predicted_rate"] = pred.loc[out["load_id"]].to_numpy()
    validate_predictions(out)
    return out


def validate_predictions(df: pd.DataFrame, expected_rows: int = config.EXPECTED_VALIDATION_ROWS) -> None:
    assert list(df.columns) == ["load_id", "predicted_rate"], "wrong columns"
    assert len(df) == expected_rows, f"expected {expected_rows} rows, got {len(df)}"
    assert not df["load_id"].duplicated().any(), "duplicate ids"
    assert df["predicted_rate"].notna().all() and np.isfinite(df["predicted_rate"]).all(), "NaN/inf predictions"
    assert (df["predicted_rate"] > 0).all(), "non-positive predictions"
