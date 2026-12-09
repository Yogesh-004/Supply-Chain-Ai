"""Technical details: datasets, preprocessing, model architectures, real metrics, limits."""
import streamlit as st

from src.delay_prediction import FEATURES as DELAY_FEATURES
from src.delay_prediction import CATEGORICAL
from src.demand_forecasting import FEATURES as DEMAND_FEATURES
from src.preprocessing import (DATACO_CATEGORICAL, DATACO_LEAKY, DATACO_NUMERICAL,
                               DATACO_PII)
from src.ui import resources as res
from src.ui import theme


def render():
    st.title("Technical Details")
    st.caption("Datasets, preprocessing, model architectures, measured metrics and "
               "the assumptions behind every number shown in this app.")

    # ------------------------------------------------------------------ data
    with st.expander("Datasets & preprocessing", expanded=True):
        st.markdown(
            """
**Dataset 1 — M5 Walmart sales forecasting**
`sales_train_validation.csv` · `calendar.csv` · `sell_prices.csv`

- Wide daily sales (`d_1 … d_1913`, 2011-01-29 → 2016-04-24) are melted to one row per
  **date × product (item_id) × store**: `date, product_id, store_id, units_sold, price`.
- Calendar merges `date ↔ wm_yr_wk ↔ d`; prices join on `store_id + item_id + wm_yr_wk`.
- `sell_prices` only lists weeks from an item's first sale: prices are carried **backwards**
  (pre-launch weeks) and **forwards** (discontinued items) per series, then validated (`price > 0`).
- The UI loads a deterministic sample of **{{ui_max}} product/store series** to bound RAM and
  latency (`M5_MAX_SERIES=0` → full 30,490 series; `train.py` defaults to 5,000).

**Dataset 2 — DataCo Smart Supply Chain**
`DataCoSupplyChainDataset.csv` (180,519 rows · 53 columns · read as `latin1`)

- Target: **`late`** derived from `Late_delivery_risk` (1 = shipment arrived late).
- **Excluded for leakage:** {leaky}.
- **Excluded for privacy (22 columns):** {pii}.
- Kept: {num} (order-time values) + 7 categoricals: {cats}.
- Derived: `order_month`, `order_dow` from `order date (DateOrders)`; whitespace stripped,
  categoricals filled with `"Unknown"`, rows with null model features dropped.
""".replace("{ui_max}", f"{res.ui_max_series() or 'all'}")
              .replace("{leaky}", ", ".join(f"`{c}`" for c in DATACO_LEAKY))
              .replace("{pii}", ", ".join(f"`{c}`" for c in DATACO_PII))
              .replace("{num}", ", ".join(f"`{c}`" for c in DATACO_NUMERICAL))
              .replace("{cats}", ", ".join(f"`{c}`" for c in DATACO_CATEGORICAL)))

    # --------------------------------------------------------------- lightgbm
    with st.expander("LightGBM demand forecasting architecture", expanded=True):
        st.markdown(
            f"""
**Model** — `LGBMRegressor`, 350 trees, learning rate 0.04, 20 leaves,
subsample / colsample 0.85, `random_state=42` · artifact `models/demand_model.pkl`.

**Features** ({len(DEMAND_FEATURES)}): `{", ".join(DEMAND_FEATURES)}`

- Calendar: day-of-week, month, day-of-year (no future information).
- `lag_1 / lag_7 / lag_14`: shift(1) of past sales — never same-day or future values.
- `rolling_7 / rolling_28`: `shift(1).rolling(n).mean()` — windows end **before** the
  forecasted day (verified by `tests/test_demand.py::test_lag_and_rolling_use_past_only`).
- `price`: series' sell price for that week.

**Split** — chronological: last 20% of unique dates is the holdout (1,885,000 test rows
on the default 5,000-series sample); no random shuffling of time.

**Inference** — recursive 7-day forecast per series: each predicted day is appended to the
history so it becomes `lag_1` for the next step; predictions clipped at 0.""")

    # -------------------------------------------------------------- catboost
    with st.expander("CatBoost shipment delay architecture", expanded=True):
        st.markdown(
            f"""
**Model** — `CatBoostClassifier`, 350 iterations, depth 6, lr 0.05, `Logloss`,
`auto_class_weights="Balanced"`, `random_seed=42` · artifact `models/delay_model.cbm`
(+ `delay_model_meta.json` listing categorical levels for the UI).

**Target** — `late` (from `Late_delivery_risk`): 54.8% positive on the full dataset.

**Features** ({len(DELAY_FEATURES)}) — all known **at order time**:
`{", ".join(DELAY_FEATURES)}` · categoricals: `{", ".join(CATEGORICAL)}`.

**Split** — stratified 80/20 (`random_state=42`) → 144,415 train / 36,104 test rows.

**Outputs** — `predict_proba` for the delay probability (threshold 0.5 for the
high-risk flag); the dashboard and workflow only ever show measured values.""")

    # ------------------------------------------------------------- inventory
    with st.expander("Inventory risk business logic (not an ML model)", expanded=True):
        st.markdown(
            """
`src/inventory_risk.py` — transparent rules, no training, no parameters to fit:

```
reorder_point   = daily_demand × (lead_time_days + safety_stock_days)
shortage        = max(0, reorder_point − current_stock)
status          = "HIGH RISK" if current_stock < daily_demand × lead_time
                  else "REORDER" if shortage > 0 else "HEALTHY"
```

`src/recommendations.py` maps `(inventory status, delay probability)` to actions:
probability ≥ 0.65 → alternate delivery plan; ≥ 0.40 → monitor milestones;
HIGH RISK → prioritize replenishment/transfer; REORDER → create replenishment order;
otherwise → routine monitoring.

In the workflow, `daily_demand` comes from the LightGBM forecast, the delay probability
from CatBoost, and stock / lead time / safety days are **user-declared scenario inputs**.""")

    # --------------------------------------------------------------- metrics
    with st.expander("Actual model evaluation metrics", expanded=True):
        metrics = res.get_metrics()
        if not metrics:
            st.warning("No `reports/metrics.json` found — run `python train.py` to record "
                        "real evaluation metrics.")
        else:
            dm, sm = metrics["demand_forecasting"], metrics["shipment_delay"]
            st.markdown("**Demand forecasting (LightGBM)** — chronological holdout")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("MAE", f"{dm['MAE']:.3f}")
            m2.metric("RMSE", f"{dm['RMSE']:.3f}")
            m3.metric("WAPE", f"{dm['WAPE']:.1%}")
            m4.metric("Test rows", f"{dm['test_rows']:,}")
            st.markdown("**Shipment delay (CatBoost)** — stratified holdout")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Precision", f"{sm['precision']:.3f}")
            k2.metric("Recall", f"{sm['recall']:.3f}")
            k3.metric("F1", f"{sm['f1']:.3f}")
            k4.metric("ROC-AUC", f"{sm['roc_auc']:.3f}")
            cm = sm["confusion_matrix"]
            st.markdown(f"**Confusion matrix** — TN {cm['tn']:,} · FP {cm['fp']:,} · "
                        f"FN {cm['fn']:,} · TP {cm['tp']:,} · accuracy "
                        f"{sm['accuracy']:.3f} · test rows {sm['test_rows']:,}")
            if "data" in metrics:
                st.caption(f"Training data: {metrics['data']['m5_rows']:,} M5 rows "
                           f"(max_series={metrics['data']['m5_max_series']}), "
                           f"{metrics['data']['dataco_rows']:,} DataCo rows.")
            st.caption("Source: reports/metrics.json, written by `python train.py`. "
                       "Metrics are never computed or displayed by the UI itself.")

    # ------------------------------------------------------------ limits
    with st.expander("Limitations & assumptions", expanded=True):
        st.markdown(
            """
- **Assessment prototype, not production-ready** — smoke tests only prove the pipeline runs.
- **M5 subset**: UI uses a deterministic 1,000-series sample (`M5_MAX_SERIES` overrides);
  training used 5,000/30,490 series. Metrics are representative of those samples only.
- **WAPE 71%** — M5 demand is intermittent; the model predicts the conditional mean.
  No SNAP or event features yet.
- **Delay split is stratified-random**: items from the same order can appear in both
  train and test (slightly optimistic). A time-based split on `order date (DateOrders)`
  is preferable for production evaluation.
- **Recall ≈ 0.55** at the 0.5 threshold — tune the threshold to the cost of missed delays.
- **Scenario inputs** (stock, lead time, safety days) are user assumptions, not measured
  inventory; a stock of 0 marks everything HIGH RISK by construction.
- **Pre-launch prices are back-filled** with the first known price.
- **Public research datasets** (M5, DataCo) — validate on licensed business data before
  any real operational use. Datasets and model binaries are never committed to git.
""")
