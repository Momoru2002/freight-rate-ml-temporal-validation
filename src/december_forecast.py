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
    g = validation.groupby("date")[["market_index", "quote_signal"]].median()
    g["n_loads"] = validation.groupby("date").size()
    return g


def build_december_frame(december: pd.DataFrame, validation: pd.DataFrame, model: FreightModel) -> pd.DataFrame:
    sig = daily_market_signals(validation)
    df = december.copy()
    df["date"] = pd.to_datetime(df["date"])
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
    out = december.copy()  # preserves the original seven columns, their order and original string dates
    out["predicted_rate"] = np.round(model.predict(frame), 2)
    assert list(out.columns) == config.DECEMBER_COLUMNS
    assert (out["predicted_rate"] > 0).all() and len(out) == 31
    return out
