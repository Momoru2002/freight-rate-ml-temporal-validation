"""Model registry, target transformations, and training helpers."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config

TARGET_MODES = ("raw", "log", "log_rpm")


def encode_target(y: np.ndarray, distance: np.ndarray, mode: str) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    distance = np.asarray(distance, dtype=float)
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Target values must be finite and strictly positive")
    if not np.isfinite(distance).all() or (distance <= 0).any():
        raise ValueError("Distance values must be finite and strictly positive")
    if mode == "raw":
        return y
    if mode == "log":
        return np.log(y)
    if mode == "log_rpm":  # log of rate per mile
        return np.log(y / distance)
    raise ValueError(mode)


def decode_target(z: np.ndarray, distance: np.ndarray, mode: str) -> np.ndarray:
    if mode == "raw":
        return z
    if mode == "log":
        return np.exp(z)
    if mode == "log_rpm":
        return np.exp(z) * distance
    raise ValueError(mode)


class BaselineRPM:
    """Naive baseline: training-window median rate-per-mile per equipment x distance."""

    def __init__(self):
        self.rpm = {}
        self.fallback = np.nan

    def fit(self, X, z):  # z is the encoded target (log_rpm mode is required for this baseline)
        self.fallback = float(np.median(np.exp(z)))
        for code in np.unique(X["equipment_code"]):
            self.rpm[code] = float(np.median(np.exp(z[(X["equipment_code"] == code).to_numpy()])))
        return self

    def predict(self, X):
        return np.log(X["equipment_code"].map(self.rpm).fillna(self.fallback).to_numpy())


def make_model(name: str, seed: int = config.SEED, fast: bool = False):
    """Return an unfitted regressor. ``fast`` shrinks ensembles for quick experimentation."""
    s = 0.5 if fast else 1.0
    if name == "baseline_rpm":
        return BaselineRPM()
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0, random_state=seed))
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=int(150 * s), min_samples_leaf=5, max_features=0.6, n_jobs=-1, random_state=seed)
    if name == "extra_trees":
        return ExtraTreesRegressor(n_estimators=int(300 * s), min_samples_leaf=3, max_features=1.0, n_jobs=-1, random_state=seed)
    if name == "hist_gb":
        return HistGradientBoostingRegressor(max_iter=int(400 * s), learning_rate=0.05, max_leaf_nodes=31,
                                             min_samples_leaf=40, l2_regularization=1.0, random_state=seed)
    if name == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(n_estimators=int(600 * s), learning_rate=0.03, num_leaves=31, min_child_samples=40,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                                 random_state=seed, n_jobs=-1, verbose=-1)
    if name == "xgboost":
        import xgboost as xgb
        return xgb.XGBRegressor(n_estimators=int(600 * s), learning_rate=0.03, max_depth=6, min_child_weight=10,
                                subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
                                random_state=seed, n_jobs=-1)
    if name == "catboost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=int(800 * s), learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
                                 random_seed=seed, verbose=0, thread_count=-1, allow_writing_files=False)
    raise ValueError(f"unknown model {name}")


MODEL_NAMES = ["baseline_rpm", "ridge", "random_forest", "extra_trees", "hist_gb", "lightgbm", "xgboost", "catboost"]


class FreightModel:
    """Fitted artifact = cleaner + feature list + target mode + one or more regressors (+ weights).

    Bundling the Cleaner and feature list guarantees identical preprocessing at train and predict time."""

    def __init__(self, cleaner, feature_cols, target_mode, regressors, weights=None):
        self.cleaner = cleaner
        self.feature_cols = list(feature_cols)
        self.target_mode = target_mode
        self.regressors = regressors  # dict name -> fitted regressor
        self.weights = weights or {k: 1 / len(regressors) for k in regressors}

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        from .features import build_features
        if "distance" not in df:
            raise ValueError("Prediction input is missing distance")
        distance = pd.to_numeric(df["distance"], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(distance).all() or (distance <= 0).any():
            raise ValueError("Prediction distances must be finite and strictly positive")
        X = build_features(self.cleaner.transform(df))[self.feature_cols]
        if X.isna().any().any() or not np.isfinite(X.to_numpy(dtype=float)).all():
            raise ValueError("Feature matrix contains NaN or infinite values")
        z = sum(w * self.regressors[k].predict(X) for k, w in self.weights.items())
        pred = decode_target(np.asarray(z, dtype=float), distance, self.target_mode)
        if not np.isfinite(pred).all() or (pred <= 0).any():
            raise ValueError("Model produced non-finite or non-positive predictions")
        return pred

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "FreightModel":
        return joblib.load(path)


# ---- Final model recipe (selected from temporal-CV experiments; see README) ----
FINAL_MODEL = "extra_trees"
FINAL_TARGET = "log_rpm"
FINAL_CLIP_Q = 0.02  # winsorize the *training* log-rate-per-mile target at the 2nd/98th percentile


def fit_final(train: pd.DataFrame, features=None, seed: int = config.SEED, model_name: str = FINAL_MODEL) -> FreightModel:
    """Fit cleaner + model on the supplied labeled frame only."""
    from .features import DEFAULT_FEATURES, build_features
    from .preprocessing import Cleaner
    features = list(features or DEFAULT_FEATURES)
    cleaner = Cleaner().fit(train)
    X = build_features(cleaner.transform(train))[features]
    z = encode_target(train[config.TARGET].to_numpy(float), train["distance"].to_numpy(float), FINAL_TARGET)
    lo, hi = np.quantile(z, [FINAL_CLIP_Q, 1 - FINAL_CLIP_Q])
    model = make_model(model_name, seed=seed).fit(X, np.clip(z, lo, hi))
    return FreightModel(cleaner, features, FINAL_TARGET, {model_name: model})
