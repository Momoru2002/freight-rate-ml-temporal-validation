"""December 2025 fixed-lane predictions.

The December input file has no ``market_index`` / ``quote_signal``. Those are day-level market
signals that cannot be known from the lane alone, and extrapolating them from Jan-Oct history would
be arbitrary. The only legitimate source of those signals for 1-31 Dec 2025 is the *feature columns*
of the supplied ``validation.csv`` (loads dated Nov-Dec 2025). We use the per-day median of those
unlabeled features -- never any target -- and document it as an assumption: it relies on the
validation features being available at prediction time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .train import FreightModel


def daily_market_signals(validation: pd.DataFrame) -> pd.DataFrame:
    required = {"date", "market_index", "quote_signal"}
    missing = required - set(validation.columns)
    if missing:
        raise ValueError(f"Validation features missing columns: {sorted(missing)}")
    if validation.empty:
        raise ValueError("Cannot derive December signals from an empty validation frame")
    frame = validation.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].isna().any():
        raise ValueError("Validation contains invalid dates")
    g = frame.groupby("date")[["market_index", "quote_signal"]].median()
    g["n_loads"] = frame.groupby("date").size()
    return g


def build_december_frame(december: pd.DataFrame, validation: pd.DataFrame, model: FreightModel) -> pd.DataFrame:
    sig = daily_market_signals(validation)
    df = december.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        raise ValueError("December input contains invalid dates")
    if df["date"].duplicated().any():
        raise ValueError("December input contains duplicate dates")
    missing = sorted(set(df["date"]) - set(sig.index))
    if missing:
        raise ValueError(f"no market signals available in validation.csv for dates: {missing[:3]}...")
    df["market_index"] = df["date"].map(sig["market_index"])
    df["quote_signal"] = df["date"].map(sig["quote_signal"])
    coords = model.cleaner.city_coords
    for city_col, lat, lon in (("pickup", "pickup_lat", "pickup_lon"), ("delivery", "delivery_lat", "delivery_lon")):
        missing_city = set(df[city_col]) - set(coords)
        if missing_city:
            raise ValueError(f"no coordinates known for {missing_city}")
        df[lat] = df[city_col].map(lambda c: coords[c][0])
        df[lon] = df[city_col].map(lambda c: coords[c][1])
    return df


def predict_december(model: FreightModel, december: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    frame = build_december_frame(december, validation, model)
    expected_dates = pd.date_range("2025-12-01", "2025-12-31", freq="D")
    if len(frame) != 31 or set(frame["date"]) != set(expected_dates):
        raise ValueError("December input must contain exactly one row for every date in December 2025")
    for column, expected in config.DECEMBER_FIXED.items():
        if column not in frame:
            raise ValueError(f"December input is missing {column}")
        if column in {"distance", "weight"}:
            if not np.isclose(pd.to_numeric(frame[column]), expected).all():
                raise ValueError(f"Unexpected December fixed input for {column}")
        elif not frame[column].eq(expected).all():
            raise ValueError(f"Unexpected December fixed input for {column}")

    out = december.copy()  # preserves original columns and date representation
    out["predicted_rate"] = np.round(model.predict(frame), 2)
    if list(out.columns) != config.DECEMBER_COLUMNS:
        raise ValueError(f"Unexpected December output columns: {list(out.columns)}")
    if not np.isfinite(out["predicted_rate"]).all() or (out["predicted_rate"] <= 0).any():
        raise ValueError("December predictions must be finite and positive")
    return out
