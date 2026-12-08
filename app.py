import os
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.preprocessing import load_delay_meta, load_m5
from src.demand_forecasting import forecast_next_days
from src.delay_prediction import load_delay_model, FEATURES, CATEGORICAL
from src.inventory_risk import assess_inventory
from src.recommendations import make_recommendation

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"

st.set_page_config(page_title="SupplyChain AI", page_icon="📦", layout="wide")
st.title("📦 SupplyChain AI")
st.caption("Demand forecasting • Shipment delay prediction • Inventory risk recommendations")

# --------------------------------------------------------------------------- #
# File checks
# --------------------------------------------------------------------------- #
required = [
    DATA / "sales_train_validation.csv", DATA / "calendar.csv", DATA / "sell_prices.csv",
    DATA / "DataCoSupplyChainDataset.csv",
    MODELS / "demand_model.pkl", MODELS / "delay_model.cbm", MODELS / "delay_model_meta.json",
]
missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
if missing:
    st.error("Required files are missing: " + ", ".join(missing))
    st.info("Put the raw M5 and DataCo CSVs in data/, then run: `python train.py`")
    st.stop()

raw = os.environ.get("M5_MAX_SERIES", "5000").strip().lower()
MAX_SERIES = None if raw in ("", "0", "all", "none") else int(raw)


# --------------------------------------------------------------------------- #
# Cached loaders (the M5 melt is expensive; do it once per process)
# --------------------------------------------------------------------------- #
@st.cache_resource
def get_sales(max_series):
    return load_m5(DATA, max_series=max_series)


@st.cache_resource
def get_demand_model():
    return joblib.load(MODELS / "demand_model.pkl")


@st.cache_resource
def get_delay_model():
    return load_delay_model(MODELS / "delay_model.cbm")


@st.cache_data
def forecast_product(product, max_series, days=7):
    sales = get_sales(max_series)
    subset = sales[sales.product_id == product]
    return forecast_next_days(subset, get_demand_model(), days)


@st.cache_data
def shipment_record_count():
    with open(DATA / "DataCoSupplyChainDataset.csv", "r", encoding="latin1") as fh:
        return max(0, sum(1 for _ in fh) - 1)


sales = get_sales(MAX_SERIES)
delay_meta = load_delay_meta(MODELS / "delay_model_meta.json")
LEVELS = delay_meta.get("levels", {})

c1, c2, c3 = st.columns(3)
c1.metric("Products", int(sales.product_id.nunique()))
c2.metric("Shipment records", f"{shipment_record_count():,}")
c3.metric("Forecast horizon", "7 days")

# --------------------------------------------------------------------------- #
# 1. Demand forecast (LightGBM)
# --------------------------------------------------------------------------- #
st.subheader("1. Product demand forecast")
products = sorted(sales.product_id.unique())
selected = st.selectbox("Choose product", products)
forecast = forecast_product(selected, MAX_SERIES, 7)
chart_df = forecast.groupby("date", as_index=False).forecast_units.sum()
st.plotly_chart(
    px.line(chart_df, x="date", y="forecast_units", markers=True,
            title=f"Next 7 days — {selected}"),
    use_container_width=True)
st.dataframe(chart_df, use_container_width=True, hide_index=True)

# --------------------------------------------------------------------------- #
# 2. Shipment delay risk (CatBoost on DataCo features, known at order time)
# --------------------------------------------------------------------------- #
st.subheader("2. Shipment delay risk")

NUMERIC_INPUTS = {
    "Days for shipment (scheduled)": dict(min_value=1, max_value=30, value=4, step=1),
    "Order Item Discount Rate": dict(min_value=0.0, max_value=0.5, value=0.05, step=0.01),
    "Order Item Discount": dict(min_value=0.0, max_value=500.0, value=10.0, step=1.0),
    "Order Item Quantity": dict(min_value=1, max_value=20, value=1, step=1),
    "Order Item Product Price": dict(min_value=0.0, max_value=2000.0, value=99.0, step=1.0),
    "Order Item Total": dict(min_value=0.0, max_value=10000.0, value=150.0, step=1.0),
}
MONTH_LABELS = {m: m for m in range(1, 13)}
DOW_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

submitted = False
with st.form("delay_form"):
    cols = st.columns(4)
    values = {}
    for i, feature in enumerate(FEATURES):
        with cols[i % 4]:
            if feature in NUMERIC_INPUTS:
                values[feature] = st.number_input(feature, **NUMERIC_INPUTS[feature])
            elif feature == "order_month":
                values[feature] = st.selectbox("Order month", list(MONTH_LABELS), index=5)
            elif feature == "order_dow":
                values[feature] = st.selectbox("Order weekday", DOW_LABELS, index=0)
            elif feature in CATEGORICAL:
                options = LEVELS.get(feature) or ["Unknown"]
                values[feature] = st.selectbox(feature, options, index=0)
            else:  # pragma: no cover - defensive
                values[feature] = st.number_input(feature, value=0.0)
    submitted = st.form_submit_button("Predict shipment risk")

delay_probability = None
if submitted:
    x = pd.DataFrame([values], columns=FEATURES)
    delay_probability = float(get_delay_model().predict_proba(x)[0, 1])
    st.metric("Predicted delay probability", f"{delay_probability:.1%}")
    st.warning("Higher risk — investigate shipment." if delay_probability >= .5
               else "Lower predicted delay risk.")

# --------------------------------------------------------------------------- #
# 3. Inventory risk (rule-based business logic, not a third model)
# --------------------------------------------------------------------------- #
st.subheader("3. Inventory risk calculator")
x, y, z = st.columns(3)
stock = x.number_input("Current stock (units)", min_value=0, value=100)
daily = y.number_input("Expected daily demand (units)", min_value=0.0, value=25.0)
leadtime = z.number_input("Supplier lead time (days)", min_value=0, value=4)
inv = assess_inventory(stock, daily, leadtime)
m1, m2, m3 = st.columns(3)
m1.metric("Inventory status", inv["status"])
m2.metric("Reorder point", inv["reorder_point"])
m3.metric("Suggested replenishment", inv["suggested_replenishment"])
st.write("**Recommended actions**")
for item in make_recommendation(inv, delay_probability if delay_probability is not None else 0.5):
    st.write("• " + item)
st.caption("Assessment demo. DataCo/M5 are public research datasets; replace them "
           "with appropriately licensed business data before making real operational decisions.")
