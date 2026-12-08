"""Loading and cleaning for the two source datasets.

Dataset 1 - M5 Walmart sales forecasting (raw, wide format):
    sales_train_validation.csv, calendar.csv, sell_prices.csv
    -> long format: date / product_id / store_id / units_sold / price

Dataset 2 - DataCo Smart Supply Chain (raw):
    DataCoSupplyChainDataset.csv
    -> feature table + binary target ``late`` (1 = delayed)

Nothing here invents columns: required raw columns are validated and a
ValueError is raised when they are missing.
"""
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------- #
# M5
# --------------------------------------------------------------------------- #
M5_REQUIRED = {"id", "item_id", "store_id"}
M5_CALENDAR_REQUIRED = {"date", "wm_yr_wk", "d"}
M5_PRICES_REQUIRED = {"store_id", "item_id", "wm_yr_wk", "sell_price"}


def load_m5(data_dir, max_series=None, random_state=42):
    """Load the raw M5 files and return one row per product/store/day.

    Parameters
    ----------
    data_dir : path to the folder containing sales_train_validation.csv,
               calendar.csv and sell_prices.csv.
    max_series : optionally keep only a deterministic sample of product/store
               series (rows of the wide file) to bound memory/runtime.
               None means melt every series (needs a lot of RAM).
    """
    data_dir = Path(data_dir)
    sales_path = data_dir / "sales_train_validation.csv"
    calendar_path = data_dir / "calendar.csv"
    prices_path = data_dir / "sell_prices.csv"
    for p in (sales_path, calendar_path, prices_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing M5 file: {p}")

    header = pd.read_csv(sales_path, nrows=0)
    missing = M5_REQUIRED - set(header.columns)
    if missing:
        raise ValueError(f"sales_train_validation.csv missing columns: {sorted(missing)}")

    # day columns: d_1 ... d_1913
    day_cols = [c for c in header.columns if c.startswith("d_") and c[2:].isdigit()]
    if not day_cols:
        raise ValueError("sales_train_validation.csv contains no d_* day columns")

    # int16 keeps the wide file (~120 MB) compact in memory
    dtypes = {c: "int16" for c in day_cols}
    sales = pd.read_csv(
        sales_path,
        usecols=["id", "item_id", "store_id"] + day_cols,
        dtype=dtypes,
    )
    if max_series is not None and 0 < max_series < len(sales):
        sales = sales.sample(n=int(max_series), random_state=random_state).sort_index()

    long = sales.melt(
        id_vars=["item_id", "store_id"],
        value_vars=day_cols,
        var_name="d",
        value_name="units_sold",
    )

    calendar = pd.read_csv(calendar_path, usecols=sorted(M5_CALENDAR_REQUIRED), parse_dates=["date"])
    missing = M5_CALENDAR_REQUIRED - set(calendar.columns)
    if missing:
        raise ValueError(f"calendar.csv missing columns: {sorted(missing)}")
    if calendar["d"].duplicated().any():
        raise ValueError("calendar.csv has duplicate d_ codes")
    long = long.merge(calendar[["date", "wm_yr_wk", "d"]], on="d", how="left")

    # price lookup restricted to the sampled store/item pairs
    pairs = long[["store_id", "item_id"]].drop_duplicates()
    prices = pd.read_csv(prices_path)
    missing = M5_PRICES_REQUIRED - set(prices.columns)
    if missing:
        raise ValueError(f"sell_prices.csv missing columns: {sorted(missing)}")
    prices = prices.merge(pairs, on=["store_id", "item_id"], how="inner")
    prices = prices.rename(columns={"sell_price": "price"})
    long = long.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")

    long = long.sort_values(["store_id", "item_id", "date"])
    # sell_prices only lists weeks from an item's first sale in a store:
    # carry the known price backwards (pre-launch) and forwards (discontinued).
    long["price"] = long.groupby(["store_id", "item_id"])["price"].ffill().bfill()
    long["units_sold"] = pd.to_numeric(long["units_sold"], errors="coerce").fillna(0).clip(lower=0)
    long = long.dropna(subset=["date", "price"])

    out = long.rename(columns={"item_id": "product_id"})
    return out[["date", "product_id", "store_id", "units_sold", "price"]].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# DataCo
# --------------------------------------------------------------------------- #
DATACO_TARGET = "late"

# Features that are only known AFTER the shipment outcome, or that encode the
# outcome itself -> must never be model inputs (target leakage).
DATACO_LEAKY = [
    "Late_delivery_risk",          # the target itself
    "Days for shipping (real)",    # actual transit duration -> reveals the outcome
    "Delivery Status",             # literally "Late delivery" / "Shipping on time"
    "shipping date (DateOrders)",  # actual dispatch date
    "Order Status",                # lifecycle state captured after fulfilment
]

# Personal information / identifiers that are not needed for modelling.
DATACO_PII = [
    "Customer Email", "Customer Fname", "Customer Lname", "Customer Password",
    "Customer Id", "Order Customer Id", "Customer Street", "Customer Zipcode",
    "Customer City", "Customer State", "Customer Country",
    "Order Zipcode", "Latitude", "Longitude",
    "Order Id", "Order Item Id", "Order Item Cardprod Id",
    "Product Card Id", "Product Category Id", "Category Id", "Department Id",
    "Product Image", "Product Description", "Product Status",
]

# Outcome-derived financials (not needed for a delay model).
DATACO_OUTCOME_FINANCIAL = [
    "Benefit per order", "Sales per customer", "Order Profit Per Order",
    "Order Item Profit Ratio", "Sales",
]

DATACO_CATEGORICAL = [
    "Type", "Market", "Order Region", "Shipping Mode",
    "Customer Segment", "Category Name", "Department Name",
]
DATACO_NUMERICAL = [
    "Days for shipment (scheduled)", "Order Item Discount Rate",
    "Order Item Discount", "Order Item Quantity",
    "Order Item Product Price", "Order Item Total",
]
DATACO_DERIVED = ["order_month", "order_dow"]
DATACO_FEATURES = DATACO_NUMERICAL + DATACO_DERIVED + DATACO_CATEGORICAL


def load_dataco(path, nrows=None):
    """Load the raw DataCo dataset and return features + the ``late`` target.

    The target is ``Late_delivery_risk`` (1 = the shipment is late).
    Outcome-revealing columns and personal information are dropped.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing DataCo file: {path}")

    raw = pd.read_csv(path, encoding="latin1", nrows=nrows)
    required = set(DATACO_NUMERICAL) | set(DATACO_CATEGORICAL) | {
        "Late_delivery_risk",  # raw name of DATACO_TARGET
        "order date (DateOrders)",
    }
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"DataCoSupplyChainDataset.csv missing columns: {sorted(missing)}")

    out = pd.DataFrame(index=raw.index)
    for col in DATACO_NUMERICAL:
        out[col] = pd.to_numeric(raw[col], errors="coerce")
    for col in DATACO_CATEGORICAL:
        # strip stray whitespace; CatBoost needs plain python strings
        out[col] = raw[col].astype("string").str.strip().fillna("Unknown").astype(str)

    order_date = pd.to_datetime(raw["order date (DateOrders)"], errors="coerce")
    out["order_month"] = order_date.dt.month
    out["order_dow"] = order_date.dt.dayofweek

    out[DATACO_TARGET] = pd.to_numeric(raw["Late_delivery_risk"], errors="coerce")

    out = out.dropna(subset=DATACO_NUMERICAL + DATACO_DERIVED + [DATACO_TARGET])
    out[DATACO_TARGET] = out[DATACO_TARGET].astype(int)
    return out.reset_index(drop=True)


def load_delay_meta(path):
    """Load the categorical-level metadata written next to the delay model."""
    import json

    with open(path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    meta.setdefault("features", DATACO_FEATURES)
    meta.setdefault("categorical", DATACO_CATEGORICAL)
    meta.setdefault("levels", {})
    return meta
