from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"

# Runtime assets that are NOT in git by design (see .gitignore / README).
REQUIRED_DATA = (
    "sales_train_validation.csv",
    "calendar.csv",
    "sell_prices.csv",
    "DataCoSupplyChainDataset.csv",
)
REQUIRED_MODELS = (
    "demand_model.pkl",
    "delay_model.cbm",
    "delay_model_meta.json",
)

# Test modules that need the real datasets and/or trained model artifacts.
# Inventory and recommendation tests are pure logic and always run.
ASSET_DEPENDENT_MODULES = frozenset({
    "test_datasets.py",
    "test_demand.py",
    "test_delay.py",
    "test_validation.py",
    "test_analysis.py",
    "test_app.py",
    "test_upload_retention.py",
})


def assets_missing():
    """True when the datasets or trained artifacts are absent (fresh clone / CI)."""
    data_ok = all((DATA / f).is_file() and (DATA / f).stat().st_size > 0
                  for f in REQUIRED_DATA)
    models_ok = all((MODELS / f).is_file() and (MODELS / f).stat().st_size > 0
                    for f in REQUIRED_MODELS)
    return not (data_ok and models_ok)


@pytest.fixture(scope="session")
def root():
    return ROOT


@pytest.fixture(scope="session")
def data_dir():
    return DATA


@pytest.fixture(scope="session")
def models_dir():
    return MODELS


def pytest_collection_modifyitems(config, items):
    """Skip dataset/model-dependent tests on a fresh clone or in CI.

    Datasets (400 MB) and model binaries are deliberately never committed, so a
    clean checkout cannot run these tests. Everything else still runs, which is
    what lets CI stay secret-free. When the assets ARE present nothing is
    skipped — the local suite still runs all 60 tests.
    """
    if not assets_missing():
        return
    skip = pytest.mark.skip(
        reason="requires data/ + models/ (never committed) — see README "
               "'Datasets' to download, then `python train.py` to train"
    )
    for item in items:
        if item.path.name in ASSET_DEPENDENT_MODULES:
            item.add_marker(skip)
