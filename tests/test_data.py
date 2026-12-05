import numpy as np
import pandas as pd

from src import config, data_loader
from src.preprocessing import Cleaner, fill_daily_market_index
from src.validation import temporal_splits


def test_loading_schema(train, validation):
    assert train.shape == (48000, 14) and validation.shape == (12000, 13)
    assert train.load_id.is_unique and validation.load_id.is_unique
    assert "posted_rate" not in validation.columns


def test_template_ids_match_validation(validation):
    t = data_loader.load_template()
    assert set(t.load_id) == set(validation.load_id) and len(t) == 12000


def test_cleaner_handles_missing_and_negative(train):
    c = Cleaner().fit(train)
    out = c.transform(train)
    assert out.weight.notna().all() and (out.weight > 0).all()
    assert out.market_index.notna().all()


def test_cleaner_fit_uses_only_given_rows(train):
    early = train[train.date <= "2025-03-31"]
    c = Cleaner().fit(early)
    assert c.weight_median == early.weight.abs().median()


def test_daily_market_fill_uses_same_day_only():
    df = pd.DataFrame({"date": pd.to_datetime(["2025-01-01"] * 3 + ["2025-01-02"] * 2),
                       "market_index": [1.0, 1.2, np.nan, 2.0, np.nan]})
    out = fill_daily_market_index(df, fallback=9.0)
    assert out.market_index.tolist() == [1.0, 1.2, 1.1, 2.0, 2.0]


def test_temporal_folds_have_no_overlap(train):
    for _, tr, te in temporal_splits(train):
        assert train.iloc[tr].date.max() < train.iloc[te].date.min()
        assert not set(tr) & set(te)


def test_validation_is_after_training(train, validation):
    assert validation.date.min() > train.date.max()
