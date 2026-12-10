"""Dataset validation checks for the guided workflow.

Each validator returns {"passed": bool, "checks": [{"name","passed","detail"}]}.
The workflow refuses to advance when "passed" is False.
"""
from pathlib import Path

import pandas as pd

from src.preprocessing import (DATACO_FEATURES, DATACO_LEAKY, DATACO_PII,
                               load_dataco, load_m5)

M5_FILES = ("sales_train_validation.csv", "calendar.csv", "sell_prices.csv")

# User-facing count of excluded personal-information columns. Derived from the
# collection itself so the message can never drift from the actual exclusion
# list (it previously said "22" while DATACO_PII held 24).
PII_EXCLUSION_DETAIL = f"0 of {len(DATACO_PII)} PII/identifier columns reach the model"


def _add(checks, name, passed, detail):
    checks.append({"name": name, "passed": bool(passed), "detail": str(detail)})


def validate_m5(data_dir, max_series=None, loader=None):
    """Format / column / missing-value checks for the M5 dataset.

    `loader` may be supplied by the UI to reuse its cached frame loader.
    """
    checks = []
    data_dir = Path(data_dir)
    loader = loader or load_m5
    missing = [f for f in M5_FILES if not (data_dir / f).exists()]
    _add(checks, "Required M5 files present", not missing,
         f"missing: {', '.join(missing)}" if missing else ", ".join(M5_FILES))
    if missing:
        return {"passed": False, "checks": checks}

    try:
        header = pd.read_csv(data_dir / M5_FILES[0], nrows=0)
        day_cols = [c for c in header.columns if c.startswith("d_") and c[2:].isdigit()]
        ok = {"id", "item_id", "store_id"} <= set(header.columns) and len(day_cols) > 0
        _add(checks, "Wide sales format (id, item_id, store_id, d_* day columns)", ok,
             f"{len(header.columns)} columns, {len(day_cols)} day columns")
        if not ok:
            return {"passed": False, "checks": checks}

        cal = pd.read_csv(data_dir / "calendar.csv")
        ok = ({"date", "wm_yr_wk", "d"} <= set(cal.columns)
              and not cal["d"].duplicated().any())
        _add(checks, "Calendar maps every day code exactly once", ok,
             f"{len(cal)} days, {cal['date'].min()} .. {cal['date'].max()}"
             if "date" in cal.columns else f"{len(cal)} rows")

        prices = pd.read_csv(data_dir / "sell_prices.csv")
        ok = {"store_id", "item_id", "wm_yr_wk", "sell_price"} <= set(prices.columns)
        _add(checks, "Price table columns (store_id, item_id, wm_yr_wk, sell_price)", ok,
             f"{len(prices):,} price rows")

        df = loader(data_dir, max_series)
        n_series = df.groupby(["product_id", "store_id"]).ngroups
        _add(checks, "Wide → long conversion (date, product_id, store_id, units_sold, price)",
             len(df) > 0, f"{len(df):,} rows · {n_series} product/store series")
        nulls = int(df.isna().sum().sum())
        _add(checks, "No missing values after cleaning", nulls == 0,
             f"{nulls} nulls found" if nulls else "0 nulls")
        _add(checks, "Non-negative units and positive prices",
             bool((df.units_sold >= 0).all() and (df.price > 0).all()),
             f"units 0–{int(df.units_sold.max())} · price {df.price.min():.2f}–{df.price.max():.2f}")
        _add(checks, "Date range usable for lag/rolling features",
             bool(df.date.notna().all() and len(df) >= 30 * n_series),
             f"{df.date.min().date()} .. {df.date.max().date()}")
    except Exception as exc:  # noqa: BLE001 - surface any load failure as a failed check
        _add(checks, "M5 dataset loads without errors", False, repr(exc))

    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def validate_dataco(path, model_features=None, loader=None):
    """Format / column / missing-value / leakage checks for the DataCo dataset.

    `loader` may be supplied by the UI to reuse its cached frame loader.
    """
    checks = []
    path = Path(path)
    loader = loader or load_dataco
    if not path.exists():
        _add(checks, "DataCo file present", False, f"missing: {path.name}")
        return {"passed": False, "checks": checks}
    _add(checks, "DataCo file present", True, path.name)

    try:
        raw_cols = set(pd.read_csv(path, encoding="latin1", nrows=0).columns)
        _add(checks, "Target column 'Late_delivery_risk' exists in source",
             "Late_delivery_risk" in raw_cols, "required to derive target `late`")

        df = loader(path)
        ok = set(DATACO_FEATURES) <= set(df.columns)
        _add(checks, "All model feature columns present", ok,
             f"{len(DATACO_FEATURES)} features available")
        if not ok:
            return {"passed": False, "checks": checks}

        _add(checks, "Target is binary with both classes",
             df.late.nunique() == 2,
             f"positive rate {df.late.mean():.1%} over {len(df):,} rows")
        nulls = int(df[DATACO_FEATURES + ["late"]].isna().sum().sum())
        _add(checks, "No missing values in model features", nulls == 0,
             f"{nulls} nulls found" if nulls else "0 nulls")
        _add(checks, "Categorical features stored as text",
             all(df[c].dtype == object for c in
                 ["Type", "Market", "Order Region", "Shipping Mode",
                  "Customer Segment", "Category Name", "Department Name"]),
             "7 categorical features")
        _add(checks, "Outcome-revealing columns excluded (no target leakage)",
             not (set(DATACO_LEAKY) & set(df.columns)),
             "excluded: " + ", ".join(DATACO_LEAKY))
        _add(checks, "Personal information excluded",
             not (set(DATACO_PII) & set(df.columns)),
             PII_EXCLUSION_DETAIL)
        if model_features:
            _add(checks, "Compatible with trained delay model",
                 list(model_features) == list(DATACO_FEATURES),
                 "feature order matches the saved model metadata")
    except Exception as exc:  # noqa: BLE001
        _add(checks, "DataCo dataset loads without errors", False, repr(exc))

    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def validate_models(models_dir):
    """Check that both trained artifacts (and metadata) are available."""
    checks = []
    models_dir = Path(models_dir)
    for name in ("demand_model.pkl", "delay_model.cbm", "delay_model_meta.json"):
        p = models_dir / name
        ok = p.exists() and p.stat().st_size > 0
        _add(checks, f"Trained model artifact: {name}", ok,
             f"{p.stat().st_size:,} bytes" if ok else "missing or empty")
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def combine(*results):
    checks = [c for r in results for c in r["checks"]]
    return {"passed": all(c["passed"] for c in checks), "checks": checks}
