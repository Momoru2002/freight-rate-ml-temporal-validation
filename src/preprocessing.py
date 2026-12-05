"""Leakage-safe cleaning.

Everything learned from data (medians, city coordinate tables) is learned in ``fit`` on the
training window only. ``transform`` is stateless with respect to the frame being scored,
except for ``fill_daily_market_index`` which only uses *feature* values of loads that share
the same calendar date (never targets).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def fill_daily_market_index(df: pd.DataFrame, fallback: float) -> pd.DataFrame:
    """Fill missing ``market_index`` with the median of the same date.

    EDA shows market_index is a day-level series (between-day std ~0.167 vs within-day std ~0.025),
    so the same-day median of other loads is a far better estimate than a global median.
    Only features are used -- no target information. Falls back to ``fallback`` (a training-window
    median) if an entire day is missing.
    """
    out = df.copy()
    if "market_index" not in out.columns:
        out["market_index"] = np.nan
    out["market_index_was_missing"] = out["market_index"].isna().astype(int)
    day_median = out.groupby("date")["market_index"].transform("median")
    out["market_index"] = out["market_index"].fillna(day_median).fillna(fallback)
    return out


@dataclass
class Cleaner:
    """Fit on training window; apply anywhere."""

    weight_median_by_equipment: dict[str, float] = field(default_factory=dict)
    weight_median: float = float("nan")
    market_index_median: float = float("nan")
    quote_signal_median: float = float("nan")
    city_coords: dict[str, tuple[float, float]] = field(default_factory=dict)

    def fit(self, train: pd.DataFrame) -> "Cleaner":
        required = {"weight", "equipment", "market_index", "quote_signal",
                    "pickup", "delivery", "pickup_lat", "pickup_lon",
                    "delivery_lat", "delivery_lon"}
        missing = required - set(train.columns)
        if missing:
            raise ValueError(f"Cleaner.fit missing columns: {sorted(missing)}")
        if train.empty:
            raise ValueError("Cleaner.fit received an empty training frame")

        w = train["weight"].abs()  # negative weights are treated as sign errors (EDA assumption)
        self.weight_median = float(w.median())
        self.weight_median_by_equipment = w.groupby(train["equipment"]).median().to_dict()
        self.market_index_median = float(train["market_index"].median())
        self.quote_signal_median = float(train["quote_signal"].median())
        if not np.isfinite(self.weight_median):
            raise ValueError("Training weight has no usable values for imputation")
        if not np.isfinite(self.market_index_median):
            raise ValueError("Training market_index has no usable values for fallback")
        if not np.isfinite(self.quote_signal_median):
            raise ValueError("Training quote_signal has no usable values for fallback")
        coords: dict[str, tuple[float, float]] = {}
        for city_col, lat, lon in (("pickup", "pickup_lat", "pickup_lon"), ("delivery", "delivery_lat", "delivery_lon")):
            for city, row in train.groupby(city_col)[[lat, lon]].first().iterrows():
                if pd.notna(row[lat]) and pd.notna(row[lon]):
                    coords.setdefault(str(city), (float(row[lat]), float(row[lon])))
        self.city_coords = coords
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        required = {"weight", "equipment", "date", "market_index", "quote_signal"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Cleaner.transform missing columns: {sorted(missing)}")
        if not self.weight_median_by_equipment and not np.isfinite(self.weight_median):
            raise RuntimeError("Cleaner must be fitted before transform")
        out = df.copy()
        out["weight_was_negative"] = (out["weight"] < 0).astype(int)
        out["weight"] = out["weight"].abs()
        out["weight_was_missing"] = out["weight"].isna().astype(int)
        fill = out["equipment"].map(self.weight_median_by_equipment).fillna(self.weight_median)
        out["weight"] = out["weight"].fillna(fill)
        out = fill_daily_market_index(out, self.market_index_median)
        if "quote_signal" in out.columns:
            out["quote_signal"] = out["quote_signal"].fillna(self.quote_signal_median)
        return out
