"""Cached resources + persisted analysis history shared by all UI pages."""
import json
import os
from pathlib import Path

import joblib
import streamlit as st

from src.preprocessing import load_dataco, load_delay_meta, load_m5

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
HISTORY_PATH = REPORTS / "analysis_history.json"
UPLOAD_DIR = Path(os.environ.get("TEMP", "/tmp")) / "supplychain_ai_uploads"

M5_FILES = ("sales_train_validation.csv", "calendar.csv", "sell_prices.csv")
DATACO_FILE = "DataCoSupplyChainDataset.csv"


def ui_max_series():
    """Sample size for UI analysis (deterministic). 0/'all' = full dataset."""
    raw = os.environ.get("M5_MAX_SERIES", "1000").strip().lower()
    return None if raw in ("", "0", "all", "none") else int(raw)


# --------------------------------------------------------------------------- #
# Model / data caches (loaded once per process — never retrained in the UI)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_demand_model():
    return joblib.load(MODELS / "demand_model.pkl")


@st.cache_resource(show_spinner=False)
def get_delay_model():
    from src.delay_prediction import load_delay_model
    return load_delay_model(MODELS / "delay_model.cbm")


@st.cache_resource(show_spinner=False)
def get_delay_meta():
    return load_delay_meta(MODELS / "delay_model_meta.json")


@st.cache_data(show_spinner=False)
def load_m5_cached(path_str, max_series):
    return load_m5(Path(path_str), max_series=max_series)


@st.cache_data(show_spinner=False)
def load_dataco_cached(path_str, nrows=None):
    return load_dataco(Path(path_str), nrows=nrows)


def models_status():
    return {name: (MODELS / name).exists() and (MODELS / name).stat().st_size > 0
            for name in ("demand_model.pkl", "delay_model.cbm", "delay_model_meta.json")}


def get_metrics():
    """Real evaluation metrics written by `python train.py` (or None)."""
    p = REPORTS / "metrics.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


# --------------------------------------------------------------------------- #
# Analysis history (persisted, real runs only)
# --------------------------------------------------------------------------- #
def get_history():
    if not HISTORY_PATH.exists():
        return []
    try:
        data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def append_history(entry, keep=20):
    history = get_history()
    history.insert(0, entry)
    REPORTS.mkdir(exist_ok=True)
    HISTORY_PATH.write_text(json.dumps(history[:keep], indent=2), encoding="utf-8")


def latest_analysis():
    history = get_history()
    return history[0] if history else None


def dataset_source_paths():
    """Paths currently selected for the workflow (local data/ files if present)."""
    return {
        "m5": [DATA / f for f in M5_FILES],
        "dataco": DATA / DATACO_FILE,
    }


def files_available(source_mode, files_present=None):
    if source_mode == "data/ folder":
        return all(p.exists() for p in dataset_source_paths()["m5"])
    return bool(files_present)
