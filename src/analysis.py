"""Guided-workflow analysis: runs the two trained models + inventory rule engine.

Pure backend (no Streamlit imports) so it can be unit-tested directly.
Input frames must come from src.preprocessing.load_m5 / load_dataco.
"""
from datetime import datetime

import numpy as np
import pandas as pd

from src.demand_forecasting import forecast_next_days
from src.delay_prediction import FEATURES as DELAY_FEATURES
from src.inventory_risk import assess_inventory
from src.recommendations import make_recommendation

DELAY_BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0001]
DELAY_LABELS = ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"]


def run_analysis(sales, shipments, demand_model, delay_model,
                 current_stock, lead_time_days, safety_days=3, top_n=10,
                 progress=None):
    """Execute the existing models on the given data and return real results.

    Parameters
    ----------
    current_stock, lead_time_days, safety_days : scenario inputs supplied by
        the user in the workflow (never invented here).
    progress : optional callable(str) used for UI progress messages.
    """
    def phase(msg):
        if progress:
            progress(msg)

    sales = sales if isinstance(sales, pd.DataFrame) else pd.DataFrame(sales)
    shipments = shipments if isinstance(shipments, pd.DataFrame) else pd.DataFrame(shipments)
    if sales.empty:
        raise ValueError("Sales dataset is empty — nothing to forecast.")
    if shipments.empty:
        raise ValueError("Shipment dataset is empty — nothing to classify.")
    missing = set(DELAY_FEATURES) - set(shipments.columns)
    if missing:
        raise ValueError(f"Shipment data missing model features: {sorted(missing)}")

    # 1. Demand forecasting (LightGBM, existing model) ----------------------
    phase("Forecasting demand for the next 7 days (LightGBM)…")
    forecast = forecast_next_days(sales, demand_model, days=7)
    if forecast.empty:
        raise ValueError("Demand forecast produced no rows.")
    daily = (forecast.groupby("date", as_index=False)
             .forecast_units.sum().sort_values("date"))
    by_product = (forecast.groupby("product_id", as_index=False)
                  .forecast_units.sum()
                  .sort_values("forecast_units", ascending=False))
    demand = {
        "forecast": forecast,
        "daily": daily,
        "by_product": by_product,
        "total_7d": float(forecast.forecast_units.sum()),
        "daily_avg": float(forecast.forecast_units.sum() / 7.0),
        "top_product": str(by_product.iloc[0].product_id),
        "series": int(forecast.groupby(["product_id", "store_id"]).ngroups),
    }

    # 2. Shipment delay prediction (CatBoost, existing model) ---------------
    phase("Predicting shipment delay probabilities (CatBoost)…")
    X = shipments[DELAY_FEATURES]
    proba = delay_model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    by_mode = (pd.DataFrame({"mode": shipments["Shipping Mode"].astype(str).values,
                             "p": proba})
               .groupby("mode", as_index=False)
               .agg(mean_probability=("p", "mean"),
                    high_risk_share=("p", lambda s: float((s >= 0.5).mean())),
                    shipments=("p", "size"))
               .sort_values("mean_probability", ascending=False))
    top_risk = (shipments.assign(delay_probability=proba)
                .sort_values("delay_probability", ascending=False)
                .head(10)[["Shipping Mode", "Order Region", "Category Name",
                           "Days for shipment (scheduled)", "delay_probability"]])
    counts, _ = np.histogram(proba, bins=DELAY_BINS)
    delay = {
        "mean_probability": float(proba.mean()),
        "high_risk_share": float((proba >= 0.5).mean()),
        "rows": int(len(proba)),
        "bucket_labels": DELAY_LABELS,
        "buckets": [int(c) for c in counts],
        "by_mode": by_mode,
        "top_risk": top_risk,
        "positive_rate": float(shipments["late"].mean()) if "late" in shipments else None,
    }

    # 3. Inventory risk (rule-based business logic, NOT a third model) -------
    phase("Computing inventory risk and recommendations…")
    lead = int(lead_time_days)
    safety = int(safety_days)
    stock = float(current_stock)
    items = []
    for row in by_product.head(int(top_n)).itertuples():
        daily_demand = round(float(row.forecast_units) / 7.0, 2)
        result = assess_inventory(stock, daily_demand, lead, safety)
        items.append({
            "product_id": row.product_id,
            "forecast_7d": round(float(row.forecast_units), 2),
            "daily_demand": daily_demand,
            **result,
            "recommendations": make_recommendation(result, delay["mean_probability"]),
        })
    status_counts = {"HEALTHY": 0, "REORDER": 0, "HIGH RISK": 0}
    for it in items:
        status_counts[it["status"]] = status_counts.get(it["status"], 0) + 1
    recommendations = []
    for it in items:
        for rec in it["recommendations"]:
            if rec not in recommendations:
                recommendations.append(rec)

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sample": {"m5_rows": int(len(sales)), "dataco_rows": int(len(shipments))},
        "assumptions": {"current_stock": stock, "lead_time_days": lead,
                        "safety_days": safety, "top_products": int(top_n)},
        "demand": demand,
        "delay": delay,
        "inventory": {"items": items, "status_counts": status_counts,
                      "recommendations": recommendations},
    }
