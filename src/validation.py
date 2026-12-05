"""Temporal validation utilities and metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def temporal_splits(df: pd.DataFrame, folds: list[dict] | None = None):
    """Yield (name, train_idx, test_idx) with strictly increasing time. Training data always ends
    before the test block begins (no overlap, no shuffling)."""
    folds = folds or config.TEMPORAL_FOLDS
    for fold in folds:
        train_mask = df["date"] <= pd.Timestamp(fold["train_end"])
        test_mask = (df["date"] >= pd.Timestamp(fold["test_start"])) & (df["date"] <= pd.Timestamp(fold["test_end"]))
        assert df.loc[train_mask, "date"].max() < df.loc[test_mask, "date"].min()
        yield fold["name"], np.flatnonzero(train_mask.to_numpy()), np.flatnonzero(test_mask.to_numpy())


def describe_folds(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, tr, te in temporal_splits(df):
        rows.append({
            "fold": name,
            "train_start": df.iloc[tr]["date"].min().date(), "train_end": df.iloc[tr]["date"].max().date(),
            "n_train": len(tr),
            "test_start": df.iloc[te]["date"].min().date(), "test_end": df.iloc[te]["date"].max().date(),
            "n_test": len(te),
        })
    return pd.DataFrame(rows)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    denom = np.maximum(np.abs(y_true), 1.0)  # guards zero/near-zero actuals (min observed rate is $57)
    mape = float(np.mean(np.abs(err) / denom) * 100)
    wape = float(np.sum(np.abs(err)) / max(np.sum(np.abs(y_true)), 1e-9) * 100)
    return {"mae": mae, "rmse": rmse, "r2": 1 - ss_res / ss_tot, "mape_pct": mape, "wape_pct": wape}
