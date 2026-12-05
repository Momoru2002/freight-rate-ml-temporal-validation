"""Dataset loading with schema checks."""
from __future__ import annotations

from pathlib import Path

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


def load_train(data_dir: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(resolve("train", data_dir))
    _check_columns(df, TRAIN_COLUMNS, "train-test.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["date", "load_id"]).reset_index(drop=True)


def load_validation(data_dir: Path | None = None) -> pd.DataFrame:
    """Unlabeled official validation loads. Never used for fitting."""
    df = pd.read_csv(resolve("validation", data_dir))
    _check_columns(df, VALIDATION_COLUMNS, "validation.csv")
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
