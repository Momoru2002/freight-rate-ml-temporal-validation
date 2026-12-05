import numpy as np
import pandas as pd
import pytest

from src.preprocessing import Cleaner, fill_daily_market_index
from src.train import encode_target
from src.predict import validate_predictions


def minimal_training_frame():
    return pd.DataFrame({
        "weight": [30000.0, -32000.0, np.nan, 28000.0],
        "equipment": ["Dry Van", "Dry Van", "Flatbed", "Reefer"],
        "market_index": [0.9, 0.9, 1.0, 1.0],
        "quote_signal": [2.0, 2.1, 1.9, 2.0],
        "pickup": ["A", "A", "B", "C"],
        "delivery": ["B", "C", "A", "A"],
        "pickup_lat": [38.0, 38.0, 39.0, 40.0],
        "pickup_lon": [-84.0, -84.0, -85.0, -86.0],
        "delivery_lat": [39.0, 40.0, 38.0, 38.0],
        "delivery_lon": [-85.0, -86.0, -84.0, -84.0],
        "date": pd.to_datetime(["2025-01-01"] * 4),
    })


def test_cleaner_requires_fit_before_transform():
    cleaner = Cleaner()
    with pytest.raises(RuntimeError):
        cleaner.transform(minimal_training_frame())


def test_cleaner_fills_missing_weight_and_daily_market_signal():
    train = minimal_training_frame()
    cleaner = Cleaner().fit(train)
    frame = train.copy()
    frame.loc[2, "market_index"] = np.nan
    frame.loc[2, "weight"] = np.nan
    transformed = cleaner.transform(frame)
    assert transformed["weight"].notna().all()
    assert transformed["market_index"].notna().all()
    assert transformed.loc[2, "weight_was_missing"] == 1
    assert transformed.loc[2, "market_index_was_missing"] == 1


def test_target_encoding_rejects_invalid_values():
    with pytest.raises(ValueError):
        encode_target(np.array([100.0, 0.0]), np.array([10.0, 20.0]), "log_rpm")
    with pytest.raises(ValueError):
        encode_target(np.array([100.0]), np.array([0.0]), "log_rpm")


def test_prediction_validator_rejects_infinite_values():
    frame = pd.DataFrame({"load_id": ["TE-000001"], "predicted_rate": [np.inf]})
    with pytest.raises(ValueError):
        validate_predictions(frame, expected_rows=1)


def test_prediction_validator_rejects_duplicate_ids():
    frame = pd.DataFrame({"load_id": ["TE-000001", "TE-000001"], "predicted_rate": [100.0, 101.0]})
    with pytest.raises(ValueError):
        validate_predictions(frame, expected_rows=2)
