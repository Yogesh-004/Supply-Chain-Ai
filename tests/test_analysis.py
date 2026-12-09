"""Guided-workflow analysis: real model execution, no fabricated outputs."""
import json

import numpy as np
import pytest

from src.analysis import run_analysis
from src.delay_prediction import train_delay
from src.demand_forecasting import train_demand
from src.preprocessing import load_dataco, load_m5


@pytest.fixture(scope="module")
def inputs(data_dir):
    sales = load_m5(data_dir, max_series=8)
    shipments = load_dataco(data_dir / "DataCoSupplyChainDataset.csv", nrows=4000)
    return sales, shipments


@pytest.fixture(scope="module")
def models(tmp_path_factory, inputs):
    sales, shipments = inputs
    folder = tmp_path_factory.mktemp("models")
    demand = train_demand(sales, folder / "demand_model.pkl")
    delay = train_delay(shipments, folder / "delay_model.cbm",
                        folder / "delay_model_meta.json")
    import joblib
    from src.delay_prediction import load_delay_model
    return (joblib.load(folder / "demand_model.pkl"),
            load_delay_model(folder / "delay_model.cbm"),
            demand, delay)


def test_run_analysis_produces_real_results(inputs, models):
    sales, shipments = inputs
    demand_model, delay_model, _, _ = models

    result = run_analysis(sales, shipments, demand_model, delay_model,
                          current_stock=200, lead_time_days=5, safety_days=3,
                          top_n=5)

    # assumptions are echoed exactly as supplied (not invented by the code)
    assert result["assumptions"]["current_stock"] == 200
    assert result["assumptions"]["lead_time_days"] == 5
    assert result["assumptions"]["safety_days"] == 3
    assert result["sample"]["m5_rows"] == len(sales)
    assert result["sample"]["dataco_rows"] == len(shipments)

    d = result["demand"]
    assert len(d["daily"]) == 7                      # exactly 7 forecast days
    assert (d["daily"].forecast_units >= 0).all()
    assert d["total_7d"] > 0 and d["daily_avg"] > 0
    assert d["series"] == sales.groupby(["product_id", "store_id"]).ngroups
    n_products = sales["product_id"].nunique()
    assert len(d["by_product"]) == n_products
    assert len(d["by_product"].head(5)) == min(5, n_products)

    dl = result["delay"]
    assert 0.0 <= dl["mean_probability"] <= 1.0
    assert 0.0 <= dl["high_risk_share"] <= 1.0
    assert sum(dl["buckets"]) == dl["rows"] == len(shipments)
    assert len(dl["by_mode"]) >= 1
    assert len(dl["top_risk"]) == min(10, len(shipments))
    assert dl["by_mode"]["mean_probability"].between(0, 1).all()

    inv = result["inventory"]
    expected_items = min(5, n_products)
    assert len(inv["items"]) == expected_items
    assert set(inv["status_counts"]) == {"HEALTHY", "REORDER", "HIGH RISK"}
    assert sum(inv["status_counts"].values()) == expected_items
    for item in inv["items"]:
        assert item["status"] in {"HEALTHY", "REORDER", "HIGH RISK"}
        assert item["daily_demand"] >= 0
        assert item["reorder_point"] == round(
            item["daily_demand"] * (5 + 3), 2)  # rule engine, not a model
        assert item["recommendations"]
    assert inv["recommendations"], "expected at least one recommendation"


def test_run_analysis_result_is_json_serializable(inputs, models):
    """History persistence requires plain JSON types."""
    from src.ui.workflow import build_history_entry
    sales, shipments = inputs
    demand_model, delay_model, _, _ = models
    result = run_analysis(sales, shipments, demand_model, delay_model,
                          current_stock=0, lead_time_days=4, safety_days=3,
                          top_n=3)
    entry = build_history_entry(result)
    text = json.dumps(entry)
    loaded = json.loads(text)
    assert loaded["status"] == "completed"
    assert len(loaded["daily"]) == 7
    assert 0 <= loaded["delay_mean"] <= 1


def test_run_analysis_rejects_empty_inputs(models):
    demand_model, delay_model, _, _ = models
    import pandas as pd
    with pytest.raises(ValueError, match="empty"):
        run_analysis(pd.DataFrame(), pd.DataFrame(columns=["late"]),
                     demand_model, delay_model, 0, 5)


def test_run_analysis_missing_feature_fails(inputs, models):
    sales, shipments = inputs
    demand_model, delay_model, _, _ = models
    with pytest.raises(ValueError, match="missing model features"):
        run_analysis(sales, shipments.drop(columns=["Shipping Mode"]),
                     demand_model, delay_model, 0, 5)


def test_probabilities_come_from_model_not_constants(inputs, models):
    sales, shipments = inputs
    demand_model, delay_model, _, _ = models
    r1 = run_analysis(sales, shipments, demand_model, delay_model,
                      current_stock=10, lead_time_days=2, safety_days=1, top_n=3)
    assert np.isfinite(r1["delay"]["mean_probability"])
    assert 0 < r1["delay"]["mean_probability"] < 1
    vals = [round(v, 6) for v in r1["delay"]["top_risk"]["delay_probability"]]
    assert len(set(vals)) > 1, "model returned a constant score (not a real prediction)"
