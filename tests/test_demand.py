"""Demand model: feature correctness (no future leakage), training, serialization, inference."""
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor

from src.demand_forecasting import FEATURES, forecast_next_days, make_features, train_demand
from src.preprocessing import load_m5


@pytest.fixture(scope="module")
def sales(data_dir):
    return load_m5(data_dir, max_series=12)


@pytest.fixture(scope="module")
def trained(tmp_path_factory, sales):
    path = tmp_path_factory.mktemp("models") / "demand_model.pkl"
    metrics = train_demand(sales, path)
    return metrics, path


def test_lag_and_rolling_use_past_only(sales):
    feat = make_features(sales)
    key = feat.groupby(["product_id", "store_id"]).size().idxmax()
    g = feat[(feat.product_id == key[0]) & (feat.store_id == key[1])].sort_values("date")
    raw = sales[(sales.product_id == key[0]) & (sales.store_id == key[1])].set_index("date")

    # lag_1 at date t must equal units_sold at t-1 day (never t or later)
    expected_lag = raw.units_sold.reindex(g.date - pd.Timedelta(days=1))
    mask = expected_lag.notna().values
    assert mask.sum() > 100
    assert np.allclose(g.lag_1.values[mask], expected_lag.values[mask])

    # rolling_7 at date t = mean of the 7 days ending at t-1
    expected_roll = raw.units_sold.rolling(7).mean().shift(1).reindex(g.date)
    mask = expected_roll.notna().values
    assert mask.sum() > 100
    assert np.allclose(g.rolling_7.values[mask], expected_roll.values[mask])

    # no feature row may be dated in the future relative to its inputs
    assert g.date.max() <= sales.date.max()


def test_train_demand_metrics_and_serialization(trained):
    metrics, path = trained
    assert set(metrics) >= {"MAE", "RMSE", "WAPE", "test_rows", "train_rows"}
    assert metrics["MAE"] >= 0 and metrics["RMSE"] >= 0
    assert 0 <= metrics["WAPE"] <= 5
    assert metrics["test_rows"] > 0 and metrics["train_rows"] > 0
    assert path.exists() and path.stat().st_size > 0

    import joblib
    model = joblib.load(path)
    assert isinstance(model, LGBMRegressor)


def test_demand_prediction(trained, sales):
    _, path = trained
    import joblib
    model = joblib.load(path)

    subset = sales[sales.date >= sales.date.max() - pd.Timedelta(days=60)]
    fc = forecast_next_days(subset, model, days=7)

    assert list(fc.columns) == ["date", "product_id", "store_id", "forecast_units"]
    n_series = subset.groupby(["product_id", "store_id"]).ngroups
    assert len(fc) == n_series * 7
    assert (fc.forecast_units >= 0).all()
    assert fc.notna().all().all()
    assert fc.date.min() > subset.date.max()  # strictly in the future
    assert set(fc.product_id) <= set(subset.product_id)
