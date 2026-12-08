"""Smoke tests: raw dataset loading, cleaning and leakage guards."""
import pandas as pd
import pytest

from src.preprocessing import (DATACO_CATEGORICAL, DATACO_FEATURES,
                               DATACO_LEAKY, DATACO_NUMERICAL, DATACO_PII,
                               load_dataco, load_m5)

# --------------------------------------------------------------------------- #
# M5
# --------------------------------------------------------------------------- #
def test_load_m5_small_sample(data_dir):
    df = load_m5(data_dir, max_series=8)
    assert list(df.columns) == ["date", "product_id", "store_id", "units_sold", "price"]
    assert df.groupby(["product_id", "store_id"]).ngroups == 8
    assert len(df) >= 8 * 1900  # nearly full history kept per series
    assert df[["date", "units_sold", "price"]].notna().all().all()
    assert (df.units_sold >= 0).all()
    assert (df.price > 0).all()
    assert pd.api.types.is_datetime64_any_dtype(df.date)
    # sorted by store/product/date (loader contract)
    assert df.equals(df.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True))


def test_load_m5_deterministic_sample(data_dir):
    a = load_m5(data_dir, max_series=5)
    b = load_m5(data_dir, max_series=5)
    assert a.equals(b)


def test_load_m5_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_m5(tmp_path)


def test_load_m5_no_day_columns(tmp_path):
    # sales file without d_* day columns must fail loudly, not silently
    (tmp_path / "sales_train_validation.csv").write_text(
        "id,item_id,store_id\nd_1,x,y\n", encoding="utf-8")
    (tmp_path / "calendar.csv").write_text("date,wm_yr_wk\n2011-01-29,11101\n", encoding="utf-8")
    (tmp_path / "sell_prices.csv").write_text(
        "store_id,item_id,wm_yr_wk,sell_price\nx,y,11101,1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="day columns"):
        load_m5(tmp_path)


def test_load_m5_missing_required_column(tmp_path):
    (tmp_path / "sales_train_validation.csv").write_text("id,d_1\na,1\n", encoding="utf-8")
    (tmp_path / "calendar.csv").write_text("date,wm_yr_wk,d\n2011-01-29,11101,d_1\n",
                                           encoding="utf-8")
    (tmp_path / "sell_prices.csv").write_text(
        "store_id,item_id,wm_yr_wk,sell_price\nx,y,11101,1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        load_m5(tmp_path)


# --------------------------------------------------------------------------- #
# DataCo
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def dataco(data_dir):
    return load_dataco(data_dir / "DataCoSupplyChainDataset.csv", nrows=6000)


def test_load_dataco_columns(data_dir, dataco):
    assert set(DATACO_FEATURES) | {"late"} <= set(dataco.columns)
    assert dataco[DATACO_FEATURES + ["late"]].notna().all().all()
    assert set(dataco.late.unique()) <= {0, 1}
    assert dataco.late.mean() > 0.2  # both classes present in the sample
    assert dataco.order_month.between(1, 12).all()
    assert dataco.order_dow.between(0, 6).all()
    for col in DATACO_CATEGORICAL:
        assert dataco[col].dtype == object
        assert (dataco[col].str.len() > 0).all()


def test_load_dataco_no_leakage_or_pii(data_dir, dataco):
    present = set(dataco.columns)
    assert not (present & set(DATACO_LEAKY)), "outcome-revealing columns leaked"
    assert not (present & set(DATACO_PII)), "personal information leaked"
    assert "Delivery Status" not in present and "Days for shipping (real)" not in present


def test_load_dataco_missing_target(tmp_path):
    p = tmp_path / "DataCoSupplyChainDataset.csv"
    p.write_text("Type,Order Item Total,order date (DateOrders)\nDEBIT,10,8/26/2015 0:00\n",
                 encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        load_dataco(p)


def test_load_dataco_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataco(tmp_path / "nope.csv")
