"""Delay model: training metrics, serialization, probability inference."""
import json

import numpy as np
import pytest
from catboost import CatBoostClassifier

from src.delay_prediction import FEATURES, load_delay_model, train_delay
from src.preprocessing import load_dataco


@pytest.fixture(scope="module")
def shipments(data_dir):
    return load_dataco(data_dir / "DataCoSupplyChainDataset.csv", nrows=8000)


@pytest.fixture(scope="module")
def trained(tmp_path_factory, shipments):
    folder = tmp_path_factory.mktemp("models")
    model_path = folder / "delay_model.cbm"
    meta_path = folder / "delay_model_meta.json"
    metrics = train_delay(shipments, model_path, meta_path)
    return metrics, model_path, meta_path, shipments


def test_train_delay_metrics(trained):
    metrics, model_path, meta_path, _ = trained
    assert set(metrics) >= {"accuracy", "precision", "recall", "f1", "roc_auc",
                            "confusion_matrix", "test_rows", "train_rows"}
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert 0.0 <= metrics[key] <= 1.0, key
    cm = metrics["confusion_matrix"]
    assert set(cm) == {"tn", "fp", "fn", "tp"}
    assert sum(cm.values()) == metrics["test_rows"]
    assert metrics["train_rows"] + metrics["test_rows"] == 8000
    assert model_path.exists() and model_path.stat().st_size > 0
    assert meta_path.exists()


def test_delay_serialization_roundtrip(trained):
    _, model_path, meta_path, shipments = trained
    model = load_delay_model(model_path)
    assert isinstance(model, CatBoostClassifier)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["features"] == FEATURES
    for col in meta["categorical"]:
        assert meta["levels"][col], f"no levels stored for {col}"

    sample = shipments[FEATURES].head(50)
    prob = model.predict_proba(sample)
    assert prob.shape == (50, 2)
    assert np.all((prob >= 0) & (prob <= 1))
    assert np.allclose(prob.sum(axis=1), 1.0)
    assert set(np.unique(model.predict(sample).astype(int))) <= {0, 1}
