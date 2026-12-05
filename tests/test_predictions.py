import numpy as np
import pandas as pd

from src import config, data_loader
from src.december_forecast import predict_december
from src.predict import predict_validation, validate_predictions
from src.train import FreightModel, fit_final


def test_prediction_schema_ids_and_positivity(validation, small_model):
    t = data_loader.load_template()
    p = predict_validation(small_model, validation, t)
    validate_predictions(p)
    assert (p.load_id.to_numpy() == t.load_id.to_numpy()).all()  # template order preserved


def test_serialization_roundtrip(tmp_path, validation, small_model):
    f = tmp_path / "m.joblib"; small_model.save(f)
    loaded = FreightModel.load(f)
    np.testing.assert_allclose(loaded.predict(validation.head(200)), small_model.predict(validation.head(200)))


def test_reproducible_given_seed(train):
    s = train.sample(2500, random_state=1)
    a = fit_final(s).predict(s.head(100)); b = fit_final(s).predict(s.head(100))
    np.testing.assert_allclose(a, b)


def test_december_coverage_and_structure(validation, small_model):
    dec_in = data_loader.load_december()
    out = predict_december(small_model, dec_in, validation)
    assert list(out.columns) == config.DECEMBER_COLUMNS and len(out) == 31
    assert set(pd.to_datetime(out.date)) == set(pd.date_range("2025-12-01", "2025-12-31"))
    assert out[["pickup", "delivery", "distance", "equipment", "weight"]].equals(dec_in[["pickup", "delivery", "distance", "equipment", "weight"]])
    assert (out.predicted_rate > 0).all()


def test_generated_outputs_if_present():
    from pathlib import Path
    p = config.OUTPUTS_DIR / "validation_predictions.csv"
    if p.exists():
        validate_predictions(pd.read_csv(p))
