import numpy as np

from src.features import DEFAULT_FEATURES, build_features


def test_features_identical_columns_train_and_predict(train, validation, small_model):
    a = build_features(small_model.cleaner.transform(train.head(500)))[DEFAULT_FEATURES]
    b = build_features(small_model.cleaner.transform(validation.head(500)))[DEFAULT_FEATURES]
    assert list(a.columns) == list(b.columns) == small_model.feature_cols


def test_no_nan_or_inf_features(validation, small_model):
    X = build_features(small_model.cleaner.transform(validation))[DEFAULT_FEATURES]
    assert not X.isna().any().any() and np.isfinite(X.to_numpy()).all()


def test_no_target_in_features():
    assert "posted_rate" not in DEFAULT_FEATURES
    assert not any("rate" in c for c in DEFAULT_FEATURES)
