# freight-rate-ml-temporal-validation

Spotter freight rate prediction — independent ML solution with leakage-safe temporal validation.

Predicts `posted_rate` for spot truckload freight. Independently implemented; the six public repositories were
used only for methodological benchmarking (no code, predictions, metrics or reports reused).

> `score.py` only validates file structure and draws the December chart. It does **not** measure accuracy.
> Hidden-validation MAE/RMSE/R² are computed by Spotter and are unknown to us.

## Setup and run

Place the four supplied CSVs in `data/` (see `data/README.md`).

**Linux / macOS**
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_eda.py            # figures + reports/eda_findings.json
python scripts/run_experiments.py    # model/target/feature/outlier/ensemble studies -> outputs/experiments/
python scripts/run_pipeline.py       # validate, fit, predict, run official score.py
python -m pytest -q
```
**Windows PowerShell**
```powershell
# if `python` is not found, use `py` instead for the first line (py -m venv .venv)
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\run_eda.py; python scripts\run_experiments.py; python scripts\run_pipeline.py
python -m pytest -q
```
Outputs: `validation_predictions.csv` (also `outputs/`), `outputs/december_chart_inputs.csv`,
`outputs/metrics.json`, `scorer_results/candidate_december.png`.
Official scorer command used (unmodified `score.py`):
`python score.py --predictions validation_predictions.csv --december-predictions outputs/december_chart_inputs.csv`

Re-running the pipeline reproduces byte-identical prediction files (seed 42; checked by MD5).

## Key data findings (measured, `reports/eda_findings.json`)
- 48,000 labeled loads, 2025-01-01..2025-10-31. Official validation: 12,000 loads, **2025-11-01..2025-12-31** (strictly future).
- No duplicates. Missing: weight 0.6%, market_index 0.8%. 292 negative weights: sign errors (|weight| in [5000, 47500], same $/mile as positives) → `abs()`.
- `distance` correlates 0.91 with rate; rate/mile falls with distance; Reefer > Flatbed > Dry Van per mile.
- `market_index` is a day-level signal (between-day std 0.167 vs within-day 0.025). Validation-period mean (0.93) is inside the training range.
- City coordinates are consistent per city and ≈ collinear with distance (r=0.9995 vs haversine).
- 8 cities appear only in validation (≈12% of validation rows).
- ~0.5% of rows have extreme $/mile (up to 14 vs median 2.1) that look like noise, not a data error; kept in evaluation, down-weighted only in training.

## Validation
Chronological expanding-window, 2-month-ahead folds (mirrors the Nov–Dec task); same folds for every model; cleaner/imputers fit on each fold's training window only.

| fold | train | test | n_train | n_test |
|---|---|---|---|---|
| 1 | Jan–Apr | May–Jun | 19,110 | 9,696 |
| 2 | Jan–Jun | Jul–Aug | 28,806 | 9,671 |
| 3 | Jan–Aug | Sep–Oct | 38,477 | 9,523 |

## Measured results (mean of 3 temporal folds; `outputs/experiments/`)
Model comparison (target = log rate/mile, default features, no outlier handling):

| model | MAE | RMSE | R² |
|---|---|---|---|
| baseline (median $/mile by equipment) | 219.34 | 662.6 | 0.8101 |
| ridge | 131.05 | 637.2 | 0.8245 |
| random forest | 129.53 | 636.6 | 0.8248 |
| extra trees | 125.52 | 635.9 | 0.8252 |
| hist gradient boosting | 126.56 | 635.6 | 0.8254 |
| lightgbm | 132.90 | 636.9 | 0.8247 |
| xgboost | 136.99 | 638.6 | 0.8237 |
| catboost | 129.18 | 636.8 | 0.8247 |

Other experiments: target `log_rpm` beat `log` and `raw`; calendar-trend features (`day_of_year`, `month`) **hurt** (LightGBM MAE 133→150: they cannot extrapolate to Nov–Dec) so they are excluded; geo features help (136→133); winsorizing the training target at 2% cuts MAE ~10% across all models; blending gave no meaningful gain (116.2 vs 116.4), so a single model is used.

**Final model**: ExtraTrees (min_samples_leaf=3, max_features=1.0, 300 trees), target log($/mile), training target winsorized 2%, features = distance, weight, equipment, market_index, quote_signal, coordinates, haversine, circuity, Δlat/Δlon, log distance, interactions.

| | MAE | RMSE | R² | MAPE | WAPE |
|---|---|---|---|---|---|
| final (3-fold mean) | 115.78 | 633.0 | 0.827 | 5.0% | 4.8% |
| final, fold 3 (Sep–Oct) | 121.86 | 638.7 | 0.825 | 5.3% | 5.1% |
| baseline (3-fold mean) | 219.34 | 662.6 | 0.810 | 10.5% | 9.1% |

RMSE/R² are dominated by the ~0.5% noise-like outlier loads, so all models sit on the same ≈633 / 0.827 ceiling; MAE is the discriminating metric.
Unseen-city check (8 random cities removed from training): MAE 128.7 vs 127.6 with them seen.

## Leakage controls
Only `train-test.csv` has labels and is the only fitting data; `validation.csv` is never used for fitting. Medians/coordinate tables are fit on training windows. No city-ID or route target encoding. The only transductive step uses *features* of same-day loads to fill a missing `market_index`.

## December forecast
The input file lacks `market_index`/`quote_signal`. We use the per-day median of those two **feature** columns from `validation.csv` (Dec 1–31 rows; no labels). This assumes those features are legitimately available at prediction time. Result: 788–810 $ (std ≈ 4.9), i.e. the daily variation comes solely from market_index; the lane/date alone cannot produce larger swings and none was manufactured.

## Limitations
- Hidden validation performance is unknown; CV is on Jan–Oct and may not carry to Nov–Dec regime.
- The December chart is nearly flat by construction; quote_signal is noisy per load and weakly informative.
- Robust training improves MAE but pulls predictions toward the typical load: on the Sep–Oct fold the mean signed error is −$93 (about 4% of the average rate), so the model slightly under-predicts on average. RMSE-style metrics would not reward this trade-off.
- The 2% winsorization choice and the ExtraTrees choice were selected on the same folds (small selection optimism; differences between top models are within fold-to-fold noise).
- Hyperparameter tuning was light (1 CPU budget).

## Figures and report
- `reports/figures/`: EDA figures, `12_temporal_folds.png` (split design), `11_residual_analysis.png`.
- `scorer_results/candidate_december.png`: chart produced by the unmodified `score.py`.
- A written report (PDF/DOCX) accompanies the submission.