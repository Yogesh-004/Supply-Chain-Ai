"""Train both models from the raw datasets.

Usage:
    python train.py                 # default: deterministic5000-series M5 sample
    $env:M5_MAX_SERIES=0            # 0 (or "all") = melt every M5 series (heavy RAM)
"""
import json
import os
from pathlib import Path

from src.preprocessing import load_dataco, load_m5
from src.demand_forecasting import train_demand
from src.delay_prediction import train_delay

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

raw = os.environ.get("M5_MAX_SERIES", "5000").strip().lower()
max_series = None if raw in ("", "0", "all", "none") else int(raw)

print(f"Loading M5 (max_series={max_series}) ...")
sales = load_m5(DATA, max_series=max_series)
print(f"  {len(sales):,} rows | {sales.product_id.nunique()} products | "
      f"{sales.store_id.nunique()} stores | {sales.date.min().date()}..{sales.date.max().date()}")

print("Loading DataCo ...")
shipments = load_dataco(DATA / "DataCoSupplyChainDataset.csv")
print(f"  {len(shipments):,} rows | late rate {shipments.late.mean():.1%}")

metrics = {
    "demand_forecasting": train_demand(sales, MODELS / "demand_model.pkl"),
    "shipment_delay": train_delay(
        shipments, MODELS / "delay_model.cbm", MODELS / "delay_model_meta.json"),
    "data": {
        "m5_max_series": max_series,
        "m5_rows": int(len(sales)),
        "dataco_rows": int(len(shipments)),
    },
}
(REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps(metrics, indent=2))
print("\nTraining complete. Models saved in models/; metrics in reports/metrics.json.")
