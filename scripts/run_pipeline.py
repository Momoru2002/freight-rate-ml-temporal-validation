"""End-to-end: validate (temporal CV) -> fit final model on all labeled data -> predict -> run official scorer."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, data_loader
from src.december_forecast import daily_market_signals, predict_december
from src.predict import predict_validation
from src.train import FINAL_CLIP_Q, FINAL_MODEL, FINAL_TARGET, fit_final
from src.validation import describe_folds, regression_metrics, temporal_splits


def temporal_cv_final(train: pd.DataFrame):
    """Evaluate the exact final recipe on every temporal fold; also a naive baseline."""
    from src.features import build_features
    from src.preprocessing import Cleaner
    from src.train import BaselineRPM, encode_target
    res, oof = [], []
    for name, tr_i, te_i in temporal_splits(train):
        tr, te = train.iloc[tr_i], train.iloc[te_i]
        model = fit_final(tr)
        p = model.predict(te)
        cl = Cleaner().fit(tr)
        b = BaselineRPM().fit(build_features(cl.transform(tr)), encode_target(tr.posted_rate.to_numpy(), tr.distance.to_numpy(), "log_rpm"))
        pb = np.exp(b.predict(build_features(cl.transform(te)))) * te.distance.to_numpy()
        res.append({"fold": name, "model": "final", **regression_metrics(te.posted_rate, p)})
        res.append({"fold": name, "model": "baseline_median_rpm", **regression_metrics(te.posted_rate, pb)})
        oof.append(te.assign(pred=p))
    return pd.DataFrame(res), pd.concat(oof)


def residual_figures(oof: pd.DataFrame):
    last = oof[oof.date >= "2025-09-01"].copy()
    last["err"] = last.pred - last.posted_rate
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    ax[0, 0].scatter(last.posted_rate, last.pred, s=3, alpha=.3); m = last.posted_rate.max()
    ax[0, 0].plot([0, m], [0, m], "r--", lw=1); ax[0, 0].set_xlabel("actual"); ax[0, 0].set_ylabel("predicted"); ax[0, 0].set_title("Sep-Oct holdout: predicted vs actual")
    ax[0, 1].hist(last.err.clip(-1500, 1500), 100, color="#064A56"); ax[0, 1].set_title("Residuals (clipped +/-1500)")
    last["dist_bin"] = pd.cut(last.distance, [0, 300, 600, 1000, 1500, 2000, 4000])
    last.groupby("dist_bin", observed=True).err.apply(lambda e: e.abs().mean()).plot.bar(ax=ax[1, 0], color="#064A56"); ax[1, 0].set_title("MAE by distance bin"); ax[1, 0].set_ylabel("MAE ($)")
    last.groupby("equipment").err.apply(lambda e: e.abs().mean()).plot.bar(ax=ax[1, 1], color="#064A56"); ax[1, 1].set_title("MAE by equipment")
    plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "11_residual_analysis.png", dpi=110); plt.close()
    seg = {
        "mae_by_equipment": last.groupby("equipment").err.apply(lambda e: float(e.abs().mean())).round(2).to_dict(),
        "mae_by_distance_bin": {str(k): round(float(v), 2) for k, v in last.groupby("dist_bin", observed=True).err.apply(lambda e: e.abs().mean()).items()},
        "mean_signed_error": float(last.err.mean()),
        "median_abs_error": float(last.err.abs().median()),
        "p90_abs_error": float(last.err.abs().quantile(.9)),
        "share_rows_abs_pct_error_gt_20pct": float((last.err.abs() / last.posted_rate > .2).mean()),
    }
    return seg


def cold_start_check(train: pd.DataFrame, n_cities: int = 8):
    """Do unseen cities hurt? Remove 8 random cities from the training window and score rows touching them."""
    rng = np.random.default_rng(config.SEED)
    cities = sorted(set(train.pickup) | set(train.delivery))
    held = set(rng.choice(cities, n_cities, replace=False))
    tr = train[train.date <= "2025-08-31"]; te = train[(train.date >= "2025-09-01")]
    touches = lambda d: d.pickup.isin(held) | d.delivery.isin(held)
    te_h = te[touches(te)]
    full = fit_final(tr); cold = fit_final(tr[~touches(tr)])
    return {"held_out_cities": sorted(held), "n_test_rows": int(len(te_h)),
            "mae_cities_seen": float(regression_metrics(te_h.posted_rate, full.predict(te_h))["mae"]),
            "mae_cities_unseen": float(regression_metrics(te_h.posted_rate, cold.predict(te_h))["mae"])}


def main():
    config.OUTPUTS_DIR.mkdir(exist_ok=True); config.MODELS_DIR.mkdir(exist_ok=True); config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    train, validation = data_loader.load_train(), data_loader.load_validation()
    template, december = data_loader.load_template(), data_loader.load_december()

    print("== Temporal validation of the final recipe ==")
    folds = describe_folds(train); print(folds.to_string(index=False))
    cv, oof = temporal_cv_final(train)
    cv.to_csv(config.OUTPUTS_DIR / "final_model_cv.csv", index=False)
    summary = cv.groupby("model")[["mae", "rmse", "r2", "mape_pct", "wape_pct"]].mean()
    print(cv.round(3).to_string(index=False)); print(summary.round(3))
    seg = residual_figures(oof)
    print("== Cold-start check =="); cold = cold_start_check(train); print(cold)

    print("== Fit final model on all labeled data (train-test.csv only) ==")
    model = fit_final(train)
    model.save(config.MODELS_DIR / "final_model.joblib")
    preds = predict_validation(model, validation, template)
    preds.to_csv(config.OUTPUTS_DIR / "validation_predictions.csv", index=False)
    shutil.copy(config.OUTPUTS_DIR / "validation_predictions.csv", config.ROOT / "validation_predictions.csv")
    dec = predict_december(model, december, validation)
    dec.to_csv(config.OUTPUTS_DIR / "december_chart_inputs.csv", index=False)
    sig = daily_market_signals(validation).loc["2025-12-01":"2025-12-31"]
    sig.assign(predicted_rate=dec.set_index(pd.to_datetime(dec.date)).predicted_rate).to_csv(config.OUTPUTS_DIR / "december_signals_used.csv")
    print(dec.predicted_rate.describe().round(2))

    metrics = {
        "note": "CV metrics are measured on labeled development data (temporal folds). Official hidden-validation metrics are computed by Spotter and are NOT known.",
        "final_recipe": {"model": FINAL_MODEL, "target": FINAL_TARGET, "train_target_winsor_quantile": FINAL_CLIP_Q, "seed": config.SEED},
        "folds": folds.astype(str).to_dict("records"),
        "temporal_cv_mean": summary.round(4).to_dict("index"),
        "temporal_cv_per_fold": cv.round(4).to_dict("records"),
        "fold3_segment_errors": seg, "cold_start_check": cold,
        "validation_prediction_summary": preds.predicted_rate.describe().round(2).to_dict(),
        "december_prediction_summary": dec.predicted_rate.describe().round(2).to_dict(),
    }
    (config.OUTPUTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))

    print("== Official scorer (unmodified score.py) ==")
    r = subprocess.run([sys.executable, "score.py", "--predictions", "validation_predictions.csv",
                        "--december-predictions", "outputs/december_chart_inputs.csv"], cwd=config.ROOT, capture_output=True, text=True)
    print(r.stdout, r.stderr); 
    if r.returncode: raise SystemExit("scorer failed")


if __name__ == "__main__":
    main()
