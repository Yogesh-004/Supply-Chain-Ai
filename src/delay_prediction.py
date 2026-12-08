"""Shipment delay classification (DataCo Smart Supply Chain).

Target: ``late`` (from the raw ``Late_delivery_risk`` column), 1 = delayed.
Input features come from src.preprocessing and are known at order time only:
outcome-revealing columns (real shipping days, delivery status, actual
shipping date, order status) and personal information are excluded there.
"""
import json
from pathlib import Path

from catboost import CatBoostClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from src.preprocessing import DATACO_CATEGORICAL, DATACO_FEATURES

FEATURES = DATACO_FEATURES
CATEGORICAL = DATACO_CATEGORICAL


def train_delay(df, model_path, meta_path=None):
    """Train the CatBoost delay classifier, save it (and feature metadata)."""
    missing = (set(FEATURES) | {"late"}) - set(df.columns)
    if missing:
        raise ValueError(f"shipment data missing columns: {sorted(missing)}")

    X = df[FEATURES].copy()
    y = df["late"].astype(int)
    if y.nunique() < 2:
        raise ValueError("delay target must contain both classes")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.2, random_state=42, stratify=y)

    model = CatBoostClassifier(iterations=350, depth=6, learning_rate=.05,
                               loss_function="Logloss", eval_metric="AUC",
                               verbose=False, random_seed=42,
                               auto_class_weights="Balanced")
    model.fit(X_train, y_train, cat_features=CATEGORICAL)

    pred = model.predict(X_test).astype(int).ravel()
    prob = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, prob)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate": float(y.mean()),
    }

    model.save_model(str(model_path))
    if meta_path is None:
        meta_path = Path(model_path).with_suffix(".meta.json")
    meta = {
        "features": FEATURES,
        "categorical": CATEGORICAL,
        "levels": {c: sorted(df[c].astype(str).unique().tolist()) for c in CATEGORICAL},
    }
    Path(meta_path).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return metrics


def load_delay_model(path):
    model = CatBoostClassifier()
    model.load_model(str(path))
    return model
