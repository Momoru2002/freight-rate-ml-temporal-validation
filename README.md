# Freight Rate Prediction — Temporal Validation

An independent machine-learning solution for the Spotter freight-rate assessment. The project predicts
`posted_rate` from load attributes and evaluates candidate models using chronological, expanding-window
validation rather than a random train/test split.

> **Important:** `score.py` validates the submission files and creates the December chart. It does not
> calculate MAE, RMSE, or R². Official hidden-validation metrics are calculated by Spotter after submission
> and are not available in this repository.

## 1. Repository structure

```text
.
├── data/                       # Private assessment CSVs; not committed
├── notebooks/
│   └── 01_exploratory_analysis.ipynb
├── outputs/
│   ├── experiments/            # Model/feature/target experiment results
│   ├── final_model_cv.csv
│   ├── metrics.json
│   ├── validation_predictions.csv
│   ├── december_chart_inputs.csv
│   └── december_signals_used.csv
├── reports/
│   ├── eda_findings.json
│   └── figures/
├── scorer_results/
├── scripts/
│   ├── run_eda.py
│   ├── run_experiments.py
│   └── run_pipeline.py
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── train.py
│   ├── validation.py
│   ├── predict.py
│   └── december_forecast.py
├── tests/
├── requirements.txt
├── score.py                   # Assessment-provided scorer; keep unmodified
└── validation_predictions.csv
```

## 2. Data setup

Copy the four assessment CSV files into `data/`:

| File | Purpose |
|---|---|
| `train-test.csv` | Labeled training data (January–October 2025) |
| `validation.csv` | Unlabeled official validation data (November–December 2025) |
| `validation-predictions-template.csv` | Required validation ID order and output schema |
| `december-chart-inputs.csv` | 31 fixed-lane December rows for the chart |

The loader also accepts underscore variants for the training, template, and December filenames.
The CSVs are excluded from Git because they are private assessment data. Do not commit them.

## 3. Environment and execution

Python 3.10+ is recommended.

### Windows PowerShell

If `python` is not recognised, use `py -m venv .venv` for the first line; inside the activated venv `python` works.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

python scripts\run_eda.py
python scripts\run_experiments.py
python scripts\run_pipeline.py
python -m pytest -q
```

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

python scripts/run_eda.py
python scripts/run_experiments.py
python scripts/run_pipeline.py
python -m pytest -q
```

`run_experiments.py` runs the model, target transformation, feature ablation, outlier-handling, robust-loss,
and ensemble experiments. It is more computationally expensive than the final pipeline. To run selected
stages only:

```bash
python scripts/run_experiments.py models targets
```

The end-to-end pipeline performs temporal CV, fits the final model on all labeled training rows, writes
validation and December predictions, and invokes the assessment scorer.

**Verification of this revision (experimentally checked):** with the original assessment CSVs in `data/`, the full
test suite passes (20 tests), `run_pipeline.py` completes, the unmodified `score.py` validates the 12,000
validation predictions and the 31 December rows, and the regenerated `validation_predictions.csv` and
`outputs/december_chart_inputs.csv` are byte-identical (MD5) to the files produced before the hardening pass.

## 4. Methodology

### Data quality and preprocessing

The exploratory analysis recorded the following characteristics:

- 48,000 labeled loads dated 2025-01-01 through 2025-10-31.
- 12,000 unlabeled validation loads dated 2025-11-01 through 2025-12-31.
- Missing values were observed in `weight` and `market_index`.
- 292 negative `weight` values were observed. The solution treats their magnitudes as sign errors and
  applies absolute value. This is an assumption based on the observed data distribution, not a universal
  rule for freight data.
- A small fraction of records have extreme rate-per-mile values. These records remain in evaluation;
  the final model clips the **training target only** at the 2nd and 98th percentiles.

The `Cleaner` learns global medians, equipment-specific weight medians, and city-coordinate lookup values
from the supplied training window. It is fitted separately inside each temporal fold. Missing
`market_index` values are imputed using the median of other available load features on the same date,
falling back to the training-window median if an entire date has no observed value. No target values are
used for this step.

### Features and target

The target is transformed to:

```text
log(posted_rate / distance)
```

The prediction is transformed back by exponentiating the model output and multiplying by distance.
Features include distance, weight, equipment, market signals, supplied coordinates, haversine distance,
route geometry, log distance, and selected interactions.

Calendar trend features (`day_of_year` and `month`) were evaluated but excluded from the final feature set
because they reduced temporal validation performance in the recorded experiments.

### Temporal validation

Three expanding-window folds are used. Every test period occurs strictly after its training period.

| Fold | Training period | Test period | Training rows | Test rows |
|---|---|---|---:|---:|
| 1 | Jan–Apr 2025 | May–Jun 2025 | 19,110 | 9,696 |
| 2 | Jan–Jun 2025 | Jul–Aug 2025 | 28,806 | 9,671 |
| 3 | Jan–Aug 2025 | Sep–Oct 2025 | 38,477 | 9,523 |

Preprocessing is fitted on each fold's training partition. The held-out fold is transformed using that
fitted preprocessing. The same-day `market_index` imputation is feature-only and transductive: it can
use other unlabeled load rows from the same date. This is an explicit availability assumption and should
be checked against the real prediction workflow.

## 5. Recorded experiments and results

The following values are read from the experiment outputs already present in this repository. They are
development-period temporal-CV results, not official Spotter hidden-validation scores.

### Model comparison without target clipping

| Model | Mean MAE ($) | Mean RMSE ($) | Mean R² |
|---|---:|---:|---:|
| Baseline median rate/mile | 219.34 | 662.6 | 0.8101 |
| Ridge | 131.05 | 637.2 | 0.8245 |
| Random Forest | 129.53 | 636.6 | 0.8248 |
| ExtraTrees | 125.52 | 635.9 | 0.8252 |
| HistGradientBoosting | 126.56 | 635.6 | 0.8254 |
| LightGBM | 132.90 | 636.9 | 0.8247 |
| XGBoost | 136.99 | 638.6 | 0.8237 |
| CatBoost | 129.18 | 636.8 | 0.8247 |

### Final recipe

- Estimator: ExtraTreesRegressor
- Trees: 300
- `min_samples_leaf=3`
- `max_features=1.0`
- Target: log rate per mile
- Training-target clipping: 2nd/98th percentiles, with bounds learned from the current training partition
- Random seed: 42

Recorded final-recipe temporal-CV mean:

| Metric | Mean across 3 folds |
|---|---:|
| MAE | $115.78 |
| RMSE | $633.03 |
| R² | 0.8267 |
| MAPE | 5.01% |
| WAPE | 4.81% |

Fold 3 (September–October) MAE was $121.86. The fold-3 mean signed error was approximately -$93, indicating average underprediction in that period. This bias is reported as a limitation; no blanket offset is added to predictions.

RMSE is much larger than MAE because a small number of extreme target values contribute disproportionately to squared error. Model selection and clipping were informed by the same development folds, so some selection optimism is possible.

## 6. December fixed-lane forecast

The December input contains the fixed lane and does not include `market_index` or `quote_signal`. The current implementation derives each date's median `market_index` **and** median `quote_signal` from the corresponding feature columns in `validation.csv`. It does not use validation labels.

This is a transductive feature-availability assumption: those unlabeled feature values must be available when December predictions are made. If they are not available in the actual assessment/production setting, the December procedure must be changed and the alternative assumption documented. The model does not manufacture daily price movement.

The recorded December predictions range from approximately $788.24 to $809.84. Both daily market-signal columns contribute to the variation. Measured by holding one signal at its December median while the other varies, the standard deviation of the 31 predictions is $2.78 (`market_index` only), $3.52 (`quote_signal` only) and $4.81 (both). The result should not be described as variation caused by `market_index` alone.

## 7. Output contracts

### Validation predictions

`validation_predictions.csv` must contain exactly two columns, in this order:

```csv
load_id,predicted_rate
TE-000001,123.45
```

The pipeline checks row count, unique IDs, finite numeric predictions, and positive rates. IDs are emitted in the order of the supplied template. The official `score.py` performs its own exact ID-set and schema checks.

### December chart input

`outputs/december_chart_inputs.csv` must preserve the original seven input columns and append `predicted_rate`:

```text
pickup,delivery,distance,equipment,weight,date,predicted_rate
```

It must contain exactly one row for each date from 2025-12-01 through 2025-12-31 and preserve the fixed scenario values.

## 8. Leakage and reproducibility controls

- Only `train-test.csv` contains labels and is used to fit the model.
- `validation.csv` is not used to fit the estimator or calculate preprocessing medians.
- Preprocessing is re-fitted inside each temporal training fold.
- Target clipping thresholds are calculated from the training partition only.
- No route-level or city-level target encoding is used.
- Validation feature rows are used only for prediction and for the explicitly documented daily market-signal extraction for the December scenario.
- Randomized estimators use a fixed seed.

The repository includes 20 tests (15 behaviour tests plus 5 input-guard tests) for data schemas, temporal split ordering, preprocessing, feature consistency, prediction formatting, serialization, and December output structure. Run the test suite in an environment containing the assessment CSVs. The data-independent hardening tests can run without those private CSV files.

## 9. Known limitations

1. Official hidden-validation metrics are unknown until Spotter evaluates the submission.
2. The market-signal approach for December depends on the availability of unlabeled validation features at prediction time.
3. The final model underpredicts on average in the September–October fold.
4. Extreme targets dominate RMSE and make the metric less discriminating between the tested models.
5. Model and clipping choices were selected using the same three temporal folds; a separate untouched development period would provide a stronger estimate of selection performance.
6. The interpretation of negative weights as sign errors is an assumption that should be confirmed with the data provider if this were a production system.

## 10. Scorer

Keep the supplied `score.py` unchanged. Run:

```bash
python score.py --predictions validation_predictions.csv --december-predictions outputs/december_chart_inputs.csv
```

A successful run confirms the required file structures and creates `scorer_results/candidate_december.png`. It does **not** certify model accuracy.
