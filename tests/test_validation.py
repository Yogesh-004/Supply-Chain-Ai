"""Validation checks used to gate the guided workflow."""
import pandas as pd

from src.delay_prediction import FEATURES
from src.validation import validate_dataco, validate_m5, validate_models


def test_validate_m5_passes_on_real_data(data_dir):
    result = validate_m5(data_dir, max_series=25)
    assert result["passed"], [c for c in result["checks"] if not c["passed"]]
    assert len(result["checks"]) >= 6
    assert all({"name", "passed", "detail"} <= set(c) for c in result["checks"])


def test_validate_m5_fails_when_files_missing(tmp_path):
    result = validate_m5(tmp_path)
    assert not result["passed"]
    assert result["checks"][0]["name"].startswith("Required M5 files")
    assert not result["checks"][0]["passed"]


def test_validate_dataco_passes_on_real_data(data_dir):
    result = validate_dataco(data_dir / "DataCoSupplyChainDataset.csv",
                             model_features=FEATURES)
    assert result["passed"], [c for c in result["checks"] if not c["passed"]]
    names = [c["name"] for c in result["checks"]]
    assert any("no target leakage" in n for n in names)
    assert any("Personal information" in n for n in names)


def test_validate_dataco_fails_without_target(tmp_path):
    p = tmp_path / "DataCoSupplyChainDataset.csv"
    p.write_text("Type,Order Item Total,order date (DateOrders)\n"
                 "DEBIT,10,8/26/2015 0:00\n", encoding="utf-8")
    result = validate_dataco(p)
    assert not result["passed"]


def test_validate_models_reflects_disk_state(models_dir):
    result = validate_models(models_dir)
    expected = all((models_dir / f).exists() and (models_dir / f).stat().st_size > 0
                   for f in ("demand_model.pkl", "delay_model.cbm",
                             "delay_model_meta.json"))
    assert result["passed"] is expected
    assert len(result["checks"]) == 3


def test_validation_loader_override(data_dir, monkeypatch):
    """The UI passes a cached loader; validation must use it, not the raw one."""
    calls = []

    def fake_loader(path, max_series=None):
        calls.append((str(path), max_series))
        return pd.DataFrame({
            "date": pd.date_range("2011-01-29", periods=40),
            "product_id": ["P"] * 40, "store_id": ["S"] * 40,
            "units_sold": [1] * 40, "price": [1.5] * 40,
        })

    result = validate_m5(data_dir, max_series=25, loader=fake_loader)
    assert calls == [(str(data_dir), 25)]
    assert result["passed"], [c for c in result["checks"] if not c["passed"]]
