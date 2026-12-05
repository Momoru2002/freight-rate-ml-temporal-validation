"""Dataset loading with schema checks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config

TRAIN_COLUMNS = [
    "load_id", "pickup", "delivery", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "distance", "equipment", "weight", "date", "market_index", "quote_signal", "posted_rate",
]
VALIDATION_COLUMNS = TRAIN_COLUMNS[:-1]


def resolve(kind: str, data_dir: Path | None = None) -> Path:
    data_dir = Path(data_dir) if data_dir else config.DATA_DIR
    for name in config.FILE_CANDIDATES[kind]:
        if (data_dir / name).is_file():
            return data_dir / name
    raise FileNotFoundError(
        f"Could not find the {kind} file in {data_dir}. Expected one of {config.FILE_CANDIDATES[kind]}. "
        "Copy the supplied assessment CSVs into the data/ folder (see data/README.md)."
    )


def _check_columns(df: pd.DataFrame, expected: list[str], label: str) -> None:
    if list(df.columns) != expected:
        raise ValueError(f"{label}: unexpected columns {list(df.columns)}; expected {expected}")


def _check_load_rows(df: pd.DataFrame, label: str) -> None:
    if df.empty:
        raise ValueError(f"{label}: file contains no rows")
    if df["load_id"].isna().any() or df["load_id"].duplicated().any():
        raise ValueError(f"{label}: load_id must be present and unique")
    dates = pd.to_datetime(df["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError(f"{label}: date contains missing or invalid values")
    distance = pd.to_numeric(df["distance"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(distance).all() or (distance <= 0).any():
        raise ValueError(f"{label}: distance must contain finite positive numbers")


def load_train(data_dir: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(resolve("train", data_dir))
    _check_columns(df, TRAIN_COLUMNS, "train-test.csv")
    _check_load_rows(df, "train-test.csv")
    df["date"] = pd.to_datetime(df["date"])
    target = pd.to_numeric(df[config.TARGET], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(target).all() or not (target > 0).all():
        raise ValueError("train-test.csv: posted_rate must contain finite positive numbers")
    return df.sort_values(["date", "load_id"]).reset_index(drop=True)


def load_validation(data_dir: Path | None = None) -> pd.DataFrame:
    """Unlabeled official validation loads. Never used for fitting."""
    df = pd.read_csv(resolve("validation", data_dir))
    _check_columns(df, VALIDATION_COLUMNS, "validation.csv")
    _check_load_rows(df, "validation.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df  # original row order preserved


def load_template(data_dir: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(resolve("template", data_dir))
    _check_columns(df, ["load_id", "predicted_rate"], "validation-predictions-template.csv")
    return df


def load_december(data_dir: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(resolve("december", data_dir))
    _check_columns(df, config.DECEMBER_COLUMNS, "december-chart-inputs.csv")
    return df
