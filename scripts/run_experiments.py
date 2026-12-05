"""Model/feature/target experiments on identical expanding-window temporal folds.

Usage: python scripts/run_experiments.py [stage ...]
Stages: models targets features outliers ensemble   (default: all). Results -> outputs/experiments/.
Preprocessing (Cleaner) is fit on each fold's training window only.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src import config, data_loader
from src.features import DEFAULT_FEATURES, FEATURE_SETS, build_features
from src.preprocessing import Cleaner
from src.train import MODEL_NAMES, decode_target, encode_target, make_model
from src.validation import describe_folds, regression_metrics, temporal_splits

EXP_DIR = config.OUTPUTS_DIR / "experiments"
EXP_DIR.mkdir(parents=True, exist_ok=True)


def prepare_folds(train: pd.DataFrame):
    folds = []
    for name, tr_i, te_i in temporal_splits(train):
        tr, te = train.iloc[tr_i], train.iloc[te_i]
        cleaner = Cleaner().fit(tr)  # fit on training window only
        folds.append({
            "name": name, "tr": tr, "te": te,
            "Xtr": build_features(cleaner.transform(tr)), "Xte": build_features(cleaner.transform(te)),
            "ytr": tr[config.TARGET].to_numpy(), "yte": te[config.TARGET].to_numpy(),
            "dtr": tr["distance"].to_numpy(), "dte": te["distance"].to_numpy(),
        })
    return folds


def run_cv(folds, model_name, target_mode="log_rpm", features=DEFAULT_FEATURES, params=None, clip_q=None, fast=False):
    preds, rows = {}, []
    for f in folds:
        t0 = time.time()
        z = encode_target(f["ytr"], f["dtr"], target_mode)
        if clip_q:  # winsorize *training* target only (bounds learned on this fold's training window)
            lo, hi = np.quantile(z, [clip_q, 1 - clip_q]); z = np.clip(z, lo, hi)
        m = make_model(model_name, fast=fast)
        if params:
            m.set_params(**params)
        m.fit(f["Xtr"][features], z)
        p = decode_target(np.asarray(m.predict(f["Xte"][features]), dtype=float), f["dte"], target_mode)
        p = np.clip(p, 1.0, None)
        preds[f["name"]] = p
        rows.append({"fold": f["name"], **regression_metrics(f["yte"], p), "seconds": time.time() - t0})
    return preds, pd.DataFrame(rows)


def summarize(df):
    g = df.drop(columns=["fold"]).mean(numeric_only=True)
    last = df[df.fold == "fold3"].iloc[0]
    return {**{f"{k}_mean": g[k] for k in ["mae", "rmse", "r2", "mape_pct", "wape_pct"]},
            "mae_fold3": last["mae"], "rmse_fold3": last["rmse"], "r2_fold3": last["r2"], "mae_std": df["mae"].std()}


def log(msg):
    print(msg, flush=True)


def stage_models(folds):
    log("\n=== Stage: model comparison (target=log_rpm, features=default) ===")
    out, allp = [], {}
    for name in MODEL_NAMES:
        preds, df = run_cv(folds, name)
        allp[name] = preds
        out.append({"model": name, **summarize(df)}); log(f"{name:14s} MAE={out[-1]['mae_mean']:.2f} RMSE={out[-1]['rmse_mean']:.1f} R2={out[-1]['r2_mean']:.4f}")
        df.assign(model=name).to_csv(EXP_DIR / f"per_fold_{name}.csv", index=False)
    pd.DataFrame(out).to_csv(EXP_DIR / "model_comparison.csv", index=False)
    return allp


def stage_targets(folds):
    log("\n=== Stage: target transformation ===")
    out = []
    for name in ("hist_gb", "lightgbm"):
        for mode in ("raw", "log", "log_rpm"):
            _, df = run_cv(folds, name, mode)
            out.append({"model": name, "target": mode, **summarize(df)}); log(f"{name:10s} {mode:8s} MAE={out[-1]['mae_mean']:.2f} RMSE={out[-1]['rmse_mean']:.1f} R2={out[-1]['r2_mean']:.4f}")
    pd.DataFrame(out).to_csv(EXP_DIR / "target_comparison.csv", index=False)


def stage_features(folds):
    log("\n=== Stage: feature-set ablation (lightgbm, log_rpm) ===")
    out = []
    for fs, cols in FEATURE_SETS.items():
        _, df = run_cv(folds, "lightgbm", "log_rpm", cols)
        out.append({"feature_set": fs, "n_features": len(cols), **summarize(df)}); log(f"{fs:36s} MAE={out[-1]['mae_mean']:.2f} RMSE={out[-1]['rmse_mean']:.1f} R2={out[-1]['r2_mean']:.4f}")
    pd.DataFrame(out).to_csv(EXP_DIR / "feature_ablation.csv", index=False)


def stage_outliers(folds):
    log("\n=== Stage: outlier-robust training (lightgbm, log_rpm; evaluation always on raw, untouched test labels) ===")
    out = []
    variants = {"l2 (default)": dict(), "winsorize train target 0.5%": dict(clip_q=0.005), "winsorize train target 1%": dict(clip_q=0.01),
                "huber objective": dict(params={"objective": "huber", "alpha": 0.5}), "l1 objective": dict(params={"objective": "l1"})}
    for vname, kw in variants.items():
        _, df = run_cv(folds, "lightgbm", "log_rpm", **kw)
        out.append({"variant": vname, **summarize(df)}); log(f"{vname:30s} MAE={out[-1]['mae_mean']:.2f} RMSE={out[-1]['rmse_mean']:.1f} R2={out[-1]['r2_mean']:.4f}")
    pd.DataFrame(out).to_csv(EXP_DIR / "outlier_handling.csv", index=False)


def stage_robust(folds):
    log("\n=== Stage: robust-loss variants across models (log_rpm) ===")
    out = []
    variants = [
        ("lightgbm", "l1", dict(params={"objective": "l1"})),
        ("lightgbm", "winsor 2%", dict(clip_q=0.02)),
        ("lightgbm", "winsor 3%", dict(clip_q=0.03)),
        ("lightgbm", "l1 + winsor 1%", dict(params={"objective": "l1"}, clip_q=0.01)),
        ("hist_gb", "absolute_error", dict(params={"loss": "absolute_error"})),
        ("hist_gb", "winsor 2%", dict(clip_q=0.02)),
        ("xgboost", "reg:absoluteerror", dict(params={"objective": "reg:absoluteerror"})),
        ("xgboost", "winsor 2%", dict(clip_q=0.02)),
        ("catboost", "MAE loss", dict(params={"loss_function": "MAE"})),
        ("catboost", "winsor 2%", dict(clip_q=0.02)),
        ("extra_trees", "winsor 2%", dict(clip_q=0.02)),
    ]
    for model, vname, kw in variants:
        _, df = run_cv(folds, model, "log_rpm", **kw)
        out.append({"model": model, "variant": vname, **summarize(df)})
        log(f"{model:12s} {vname:20s} MAE={out[-1]['mae_mean']:.2f} RMSE={out[-1]['rmse_mean']:.1f} R2={out[-1]['r2_mean']:.4f} MAE_f3={out[-1]['mae_fold3']:.2f}")
    pd.DataFrame(out).to_csv(EXP_DIR / "robust_variants.csv", index=False)


def stage_ensemble(folds, allp=None):
    log("\n=== Stage: ensembling (equal-weight averages; every member trained with 2% winsorized log_rpm target) ===")
    members = ["extra_trees", "hist_gb", "lightgbm", "catboost", "xgboost"]
    allp = {m: run_cv(folds, m, "log_rpm", clip_q=0.02)[0] for m in members}
    combos = [[m] for m in members] + [["extra_trees", "hist_gb"], ["extra_trees", "hist_gb", "catboost"],
                                        ["extra_trees", "hist_gb", "lightgbm"], members]
    out = []
    for combo in combos:
        rows = []
        for f in folds:
            p = np.mean([allp[m][f["name"]] for m in combo], axis=0)
            rows.append({"fold": f["name"], **regression_metrics(f["yte"], p)})
        s = summarize(pd.DataFrame(rows)); out.append({"members": "+".join(combo), **s})
        log(f"{'+'.join(combo):52s} MAE={s['mae_mean']:.2f} RMSE={s['rmse_mean']:.1f} R2={s['r2_mean']:.4f} MAE_f3={s['mae_fold3']:.2f} MAEstd={s['mae_std']:.2f}")
    pd.DataFrame(out).to_csv(EXP_DIR / "ensemble_comparison.csv", index=False)


def main():
    stages = sys.argv[1:] or ["models", "targets", "features", "outliers", "robust", "ensemble"]
    train = data_loader.load_train()
    log(describe_folds(train).to_string(index=False))
    describe_folds(train).to_csv(EXP_DIR / "fold_definition.csv", index=False)
    folds = prepare_folds(train)
    allp = None
    if "models" in stages:
        allp = stage_models(folds)
    if "targets" in stages:
        stage_targets(folds)
    if "features" in stages:
        stage_features(folds)
    if "outliers" in stages:
        stage_outliers(folds)
    if "robust" in stages:
        stage_robust(folds)
    if "ensemble" in stages:
        stage_ensemble(folds, {k: v for k, v in (allp or {}).items()} or None)


if __name__ == "__main__":
    main()
