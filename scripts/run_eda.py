"""Exploratory data analysis. Writes figures to reports/figures and findings to reports/eda_findings.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, data_loader
from src.features import haversine_mi

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
F = config.FIGURES_DIR
F.mkdir(parents=True, exist_ok=True)


def save(name):
    plt.tight_layout()
    plt.savefig(F / name)
    plt.close()


def main():
    tr = data_loader.load_train()
    va = data_loader.load_validation()
    out: dict = {}

    out["train_shape"] = list(tr.shape)
    out["validation_shape"] = list(va.shape)
    out["train_date_range"] = [str(tr.date.min().date()), str(tr.date.max().date())]
    out["validation_date_range"] = [str(va.date.min().date()), str(va.date.max().date())]
    out["missing_train"] = tr.isna().sum()[tr.isna().sum() > 0].to_dict()
    out["missing_validation"] = va.isna().sum()[va.isna().sum() > 0].to_dict()
    out["duplicate_rows_excl_id_train"] = int(tr.drop(columns="load_id").duplicated().sum())
    out["duplicate_load_ids_train"] = int(tr.load_id.duplicated().sum())
    out["n_pickups_train"] = int(tr.pickup.nunique()); out["n_deliveries_train"] = int(tr.delivery.nunique())
    out["n_routes_train"] = int(tr.groupby(["pickup", "delivery"]).ngroups)
    out["cities_only_in_validation"] = sorted((set(va.pickup) | set(va.delivery)) - (set(tr.pickup) | set(tr.delivery)))
    seen = set(zip(tr.pickup, tr.delivery))
    out["validation_rows_unseen_route_pct"] = float(np.mean([(a, b) not in seen for a, b in zip(va.pickup, va.delivery)]) * 100)
    out["validation_rows_unseen_city_pct"] = float(((~va.pickup.isin(set(tr.pickup) | set(tr.delivery))) |
                                                    (~va.delivery.isin(set(tr.pickup) | set(tr.delivery)))).mean() * 100)
    out["equipment_share_train"] = tr.equipment.value_counts(normalize=True).round(4).to_dict()
    out["negative_weight_train"] = int((tr.weight < 0).sum()); out["negative_weight_validation"] = int((va.weight < 0).sum())
    out["abs_weight_range_train"] = [float(tr.weight.abs().min()), float(tr.weight.abs().max())]
    out["nonpositive_distance"] = int((tr.distance <= 0).sum()); out["nonpositive_rate"] = int((tr.posted_rate <= 0).sum())

    # Negative weights: sign errors or genuinely different loads?
    neg = tr[tr.weight < 0]; pos = tr[tr.weight > 0]
    out["rpm_mean_negative_weight_rows"] = float((neg.posted_rate / neg.distance).mean())
    out["rpm_mean_positive_weight_rows"] = float((pos.posted_rate / pos.distance).mean())
    out["abs_weight_mean_negative_rows"] = float(neg.weight.abs().mean()); out["weight_mean_positive_rows"] = float(pos.weight.mean())

    # Coordinates
    out["cities_with_multiple_coordinates"] = int((tr.groupby("pickup").pickup_lat.nunique() > 1).sum())
    hav = haversine_mi(tr.pickup_lat, tr.pickup_lon, tr.delivery_lat, tr.delivery_lon)
    out["corr_distance_vs_haversine"] = float(np.corrcoef(tr.distance, hav)[0, 1])
    out["distance_over_haversine_median"] = float((tr.distance / hav).median())

    tr["rpm"] = tr.posted_rate / tr.distance
    out["rpm_quantiles"] = tr.rpm.quantile([0, .01, .05, .5, .95, .99, 1]).round(3).to_dict()
    out["corr_with_rate"] = tr[["distance", "weight", "market_index", "quote_signal"]].corrwith(tr.posted_rate).round(4).to_dict()
    out["corr_with_rpm"] = tr[["distance", "weight", "market_index", "quote_signal"]].corrwith(tr.rpm).round(4).to_dict()
    out["market_index_within_day_std"] = float(tr.groupby("date").market_index.std().mean())
    out["market_index_between_day_std"] = float(tr.groupby("date").market_index.mean().std())
    out["quote_signal_within_day_std"] = float(tr.groupby("date").quote_signal.std().mean())
    out["quote_signal_between_day_std"] = float(tr.groupby("date").quote_signal.mean().std())
    out["validation_market_index_mean"] = float(va.market_index.mean()); out["train_market_index_mean"] = float(tr.market_index.mean())

    # Outlier investigation: extreme rate-per-mile
    q_hi = tr.rpm.quantile(0.995); q_lo = tr.rpm.quantile(0.005)
    ext = tr[(tr.rpm > q_hi) | (tr.rpm < q_lo)]
    out["extreme_rpm_rows"] = int(len(ext))
    out["extreme_rpm_share_short_haul_lt200mi_pct"] = float((ext.distance < 200).mean() * 100)
    out["all_share_short_haul_lt200mi_pct"] = float((tr.distance < 200).mean() * 100)
    out["extreme_rpm_equipment_share"] = ext.equipment.value_counts(normalize=True).round(3).to_dict()
    out["extreme_rpm_neg_weight_share_pct"] = float((ext.weight < 0).mean() * 100)
    hi = tr[tr.rpm > 6]
    out["rows_rpm_gt_6"] = int(len(hi)); out["rows_rpm_gt_6_median_distance"] = float(hi.distance.median()) if len(hi) else None
    mo = tr.groupby(tr.date.dt.to_period("M")).agg(n=("rpm", "size"), mean_rate=("posted_rate", "mean"), mean_rpm=("rpm", "mean"),
                                                   mean_market=("market_index", "mean"), mean_quote=("quote_signal", "mean"))
    out["monthly"] = {str(k): v for k, v in mo.round(4).to_dict("index").items()}

    # ---- Figures
    plt.figure(figsize=(7, 4)); plt.hist(tr.posted_rate, 100, color="#064A56"); plt.yscale("log")
    plt.xlabel("posted_rate ($)"); plt.title("Target distribution (log y)"); save("01_target_distribution.png")

    s = tr.sample(8000, random_state=config.SEED)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for e, c in zip(config.EQUIPMENT_LEVELS, ["#064A56", "#E07A1F", "#7A9E3B"]):
        m = s.equipment == e; ax[0].scatter(s.distance[m], s.posted_rate[m], s=4, alpha=.4, label=e, color=c)
    ax[0].set_xlabel("distance (mi)"); ax[0].set_ylabel("posted_rate"); ax[0].legend(); ax[0].set_title("Rate vs distance")
    ax[1].hist(tr.rpm.clip(upper=8), 120, color="#064A56"); ax[1].set_xlabel("rate per mile (clipped at 8)"); ax[1].set_title("Rate per mile")
    save("02_rate_vs_distance.png")

    plt.figure(figsize=(6, 4)); tr.boxplot(column="rpm", by="equipment", showfliers=False, grid=False)
    plt.suptitle(""); plt.title("Rate per mile by equipment"); plt.ylabel("$/mile"); save("03_equipment_rpm.png")

    w = tr.weight.dropna()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4)); ax[0].hist(w, 100, color="#064A56"); ax[0].set_title("Weight (raw; note negative mirror)")
    ax[1].scatter(s.weight.abs(), s.rpm.clip(upper=8), s=4, alpha=.3); ax[1].set_xlabel("|weight|"); ax[1].set_ylabel("rpm"); ax[1].set_title("|Weight| vs rpm")
    save("04_weight.png")

    d = tr.groupby("date").agg(rate=("posted_rate", "mean"), rpm=("rpm", "mean"), mi=("market_index", "mean"), qs=("quote_signal", "mean"))
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax[0].plot(d.index, d.rpm, color="#064A56"); ax[0].set_ylabel("mean $/mile")
    ax[1].plot(d.index, d.mi, color="#E07A1F"); ax[1].set_ylabel("market_index (daily mean)")
    ax[2].plot(d.index, d.qs, color="#7A9E3B"); ax[2].set_ylabel("quote_signal (daily mean)")
    ax[0].set_title("Daily means over time (train)"); save("05_daily_series.png")

    dv = va.groupby("date").agg(mi=("market_index", "mean"), qs=("quote_signal", "mean"))
    plt.figure(figsize=(10, 4)); plt.plot(d.index, d.mi, label="train"); plt.plot(dv.index, dv.mi, label="validation (Nov-Dec, features only)", color="#B00020")
    plt.legend(); plt.title("market_index daily mean: train vs validation window"); save("06_market_index_train_vs_validation.png")

    plt.figure(figsize=(6, 4.5)); plt.scatter(s.market_index, s.rpm.clip(upper=8), s=4, alpha=.3)
    plt.xlabel("market_index"); plt.ylabel("rpm"); plt.title("market_index vs rpm"); save("07_market_index_vs_rpm.png")
    plt.figure(figsize=(6, 4.5)); plt.scatter(s.quote_signal, s.rpm.clip(upper=8), s=4, alpha=.3)
    plt.xlabel("quote_signal"); plt.ylabel("rpm"); plt.title("quote_signal vs rpm"); save("08_quote_signal_vs_rpm.png")

    top = tr.groupby(["pickup", "delivery"]).rpm.agg(["mean", "size"]).query("size>=15").sort_values("mean")
    plt.figure(figsize=(8, 4)); plt.hist(top["mean"], 40, color="#064A56"); plt.title("Route-level mean $/mile (routes with >=15 loads)")
    plt.xlabel("$/mile"); save("09_route_mean_rpm.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    cities = tr[["pickup", "pickup_lat", "pickup_lon"]].drop_duplicates("pickup")
    ax[0].scatter(cities.pickup_lon, cities.pickup_lat, s=14); ax[0].set_title("City coordinates as supplied (train)")
    hs = hav.sample(5000, random_state=1)
    ax[1].scatter(hs, tr.distance.loc[hs.index], s=3, alpha=.3)
    ax[1].set_xlabel("haversine (mi)"); ax[1].set_ylabel("distance (mi)"); ax[1].set_title("distance vs haversine")
    save("10_geography.png")

    (config.REPORTS_DIR / "eda_findings.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({k: out[k] for k in out if k != "monthly"}, indent=1, default=str))


if __name__ == "__main__":
    main()
