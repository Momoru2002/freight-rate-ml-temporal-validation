"""Feature engineering. Every feature is computable from the load row + same-day public signals."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

EARTH_RADIUS_MI = 3958.8

# Feature groups used for ablation (see scripts/run_experiments.py).
BASE = ["distance", "weight", "equipment_code", "market_index", "quote_signal"]
GEO = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "haversine_mi", "circuity",
       "d_lat", "d_lon"]
LOG_SCALE = ["log_distance", "weight_x_distance"]
INTERACTION = ["market_x_distance", "quote_x_distance", "market_x_quote"]
CALENDAR = ["dow", "is_weekend"]
TREND = ["day_of_year", "month"]  # kept only for ablation: cannot extrapolate to Nov/Dec

FEATURE_SETS = {
    "base": BASE,
    "base+geo": BASE + GEO,
    "base+geo+log": BASE + GEO + LOG_SCALE,
    "base+geo+log+interact": BASE + GEO + LOG_SCALE + INTERACTION,
    "base+geo+log+interact+dow": BASE + GEO + LOG_SCALE + INTERACTION + CALENDAR,
    "base+geo+log+interact+dow+trend": BASE + GEO + LOG_SCALE + INTERACTION + CALENDAR + TREND,
}
DEFAULT_FEATURES = FEATURE_SETS["base+geo+log+interact"]


def haversine_mi(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(a))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Expects a *cleaned* frame (see preprocessing.Cleaner). Returns all candidate features."""
    f = pd.DataFrame(index=df.index)
    f["distance"] = df["distance"].astype(float)
    f["weight"] = df["weight"].astype(float)
    f["equipment_code"] = pd.Categorical(df["equipment"], categories=config.EQUIPMENT_LEVELS).codes.astype(float)
    f.loc[f["equipment_code"] < 0, "equipment_code"] = np.nan
    f["market_index"] = df["market_index"].astype(float)
    f["quote_signal"] = df["quote_signal"].astype(float)

    for c in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        f[c] = df[c].astype(float)
    f["haversine_mi"] = haversine_mi(f["pickup_lat"], f["pickup_lon"], f["delivery_lat"], f["delivery_lon"])
    f["circuity"] = f["distance"] / f["haversine_mi"].clip(lower=1.0)
    f["d_lat"] = f["delivery_lat"] - f["pickup_lat"]
    f["d_lon"] = f["delivery_lon"] - f["pickup_lon"]

    f["log_distance"] = np.log1p(f["distance"])
    f["weight_x_distance"] = f["weight"] * f["distance"] / 1e6
    f["market_x_distance"] = f["market_index"] * f["distance"]
    f["quote_x_distance"] = f["quote_signal"] * f["distance"]
    f["market_x_quote"] = f["market_index"] * f["quote_signal"]

    d = pd.to_datetime(df["date"])
    f["dow"] = d.dt.day_of_week.astype(float)
    f["is_weekend"] = (f["dow"] >= 5).astype(float)
    f["day_of_year"] = d.dt.day_of_year.astype(float)
    f["month"] = d.dt.month.astype(float)
    return f
