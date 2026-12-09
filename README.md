# SupplyChain AI

A two-dataset, two-model assessment prototype for supply-chain analytics:

1. **LightGBM Regressor** — forecasts daily product demand from the M5 Walmart sales dataset.
2. **CatBoost Classifier** — predicts shipment delay probability from the DataCo Smart Supply Chain dataset.
3. **Inventory risk calculator** — transparent Python business logic (reorder point / safety stock). This is *not* a third ML model.

> Status: working, reproducible **assessment prototype**. It is not production-ready: see [Limitations](#limitations).

## Architecture

```
data/       raw datasets (never committed — see .gitignore)
src/
  preprocessing.py        raw M5 (wide) -> long features; raw DataCo -> clean feature table
  demand_forecasting.py   feature lags/rollings, LightGBM training, recursive 7-day forecast
  delay_prediction.py     CatBoost training/inference, feature metadata for the UI
  inventory_risk.py       rule-based reorder logic (no ML)
  recommendations.py      rule-based action suggestions (no ML)
  analysis.py             runs both trained models + rule engine (pure backend, unit-tested)
  validation.py           dataset/model checks that gate the guided workflow
  ui/
    theme.py              design system (CSS, step indicator, cards, pills)
    resources.py          cached model/data loaders + persisted analysis history
    dashboard.py          landing dashboard (only real, completed analyses)
    workflow.py           5-step guided analysis workflow
    technical.py          datasets, architectures, metrics, limitations
app.py                    sidebar router: Dashboard / New Analysis / Technical Details
train.py                  trains both models, writes models/ + reports/metrics.json
tests/                    pytest smoke tests (36)
reports/                  metrics.json, TEST_REPORT.md (+ ignored analysis_history.json)
```

Three connected experiences (single `streamlit run app.py`):

1. **📊 Dashboard** — status, latest analysis summary, demand / delay / inventory summaries,
   recent history. Shows nothing but real results; before any analysis it presents a clean
   empty state with **Start Analysis**.
2. **▶ New Analysis** — guided workflow: Welcome → Upload Datasets → Validate Data →
   Run AI Analysis → Results, with a progress indicator, Back/Next navigation and
   preserved state. Validation or analysis failure blocks progression.
3. **🔧 Technical Details** — dataset/preprocessing docs, both model architectures,
   the inventory rule engine, measured metrics and limitations.

| Component | Dataset | Model | Artifact |
|---|---|---|---|
| Demand forecasting | M5 (`sales_train_validation.csv`, `calendar.csv`, `sell_prices.csv`) | LightGBM Regressor | `models/demand_model.pkl` |
| Shipment delay | DataCo (`DataCoSupplyChainDataset.csv`) | CatBoost Classifier | `models/delay_model.cbm` (+ `delay_model_meta.json`) |
| Inventory risk | — (rule engine) | none | — |

## Dataset download

Datasets are **not** included in this repository.

1. **M5 Walmart sales forecasting** — Kaggle competition ["M5 Forecasting - Accuracy"](https://www.kaggle.com/c/m5-forecasting-accuracy/data). Download and place in `data/`:
   - `sales_train_validation.csv` (wide daily sales, `d_1`…`d_1913`)
   - `calendar.csv`
   - `sell_prices.csv`
   - (`sales_train_evaluation.csv`, `sample_submission.csv` are optional and unused)
2. **DataCo Smart Supply Chain** — Kaggle dataset ["DataCo Smart Supply Chain for Big Data Analysis"](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis). Place in `data/`:
   - `DataCoSupplyChainDataset.csv`
   - `DescriptionDataCoSupplyChain.csv` (optional, data dictionary)

Only the files listed above are used; any other file in `data/` is ignored by the pipeline and by git.

## Installation (Windows PowerShell / Linux / macOS)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Requires Python 3.9+ (verified on 3.9.13).

## Model training

```powershell
python train.py
```

This loads both raw datasets, builds features, trains both models and writes:

- `models/demand_model.pkl`, `models/delay_model.cbm`, `models/delay_model_meta.json`
- `reports/metrics.json`

By default the M5 data is loaded as a deterministic sample of **5000 of 30490** product/store series (reproducible, bounded RAM). To train on every series (several GB of RAM):

```powershell
$env:M5_MAX_SERIES=0    # 0/"all" = full dataset; Linux/macOS: export M5_MAX_SERIES=0
python train.py
```

## Dashboard & guided workflow

```powershell
streamlit run app.py
```

Use the sidebar to move between **Dashboard**, **New Analysis** and **Technical Details**.

- **Dashboard** — after a run it shows total analyses, latest-run summary, demand forecast,
  delay risk, inventory risk and recent history (all read from real outputs stored in
  `reports/analysis_history.json`, which is git-ignored). With no history it shows an empty
  state and **Start Analysis**.
- **New Analysis** — upload (or reuse `data/`) M5 + DataCo files → validation checks
  (format, columns, missing values, leakage/PII exclusions, model compatibility) → run the
  existing LightGBM/CatBoost models with your scenario inputs (stock, lead time, safety
  days) → results: forecasts, delay probabilities, inventory risks and recommendations.
  Progress, inputs and results are preserved between steps; a failed validation or analysis
  blocks the next step. Models are loaded once (cached) — never retrained by the UI.
- **Technical Details** — datasets, preprocessing, both model architectures, the inventory
  rule engine, measured metrics and limitations.

`M5_MAX_SERIES` (default 1000 in the UI) controls the analysis sample size.

## Smoke tests

```powershell
python -m compileall -q src app.py train.py tests   # syntax check
python -m pytest -q                                  # full suite (~2 min)
```

The suite (36 tests) covers: dataset loading, cleaning/leakage guards, demand training,
delay training, serialization round-trips, demand prediction, delay probability prediction,
inventory risk, recommendations, workflow validation gating, the analysis backend, the
dashboard (empty state + navigation + technical page), a full end-to-end workflow run
(upload → validate → run → results → dashboard update), and a headless `streamlit run`
HTTP check.

## Evaluation results

From the run recorded in `reports/metrics.json` (M5: 5000-series sample, chronological 80/20 date split, 1,885,000 test rows; DataCo: full 180,519 rows, stratified 80/20 split, 36,104 test rows):

**Demand forecasting (LightGBM)**

| MAE | RMSE | WAPE |
|---|---|---|
| 0.940 | 2.045 | 0.712 (71.2%) |

**Shipment delay (CatBoost)**

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.698 | 0.850 | 0.545 | 0.664 | 0.754 |

Confusion matrix (test set): TN 14,404 · FP 1,904 · FN 9,005 · TP 10,791.

## Limitations

- **Not production-ready.** Smoke tests passing only means the pipeline runs end to end.
- **M5 subset**: default training uses 5000/30490 series for runtime/RAM; metrics are representative of that sample, not the full benchmark. Prices for weeks before an item's first sale are back-filled with the first known price.
- **WAPE is high (71%)** — M5 demand is intermittent/spiky; the model predicts the conditional mean. No calendar-event or SNAP features are used yet.
- **Delay split**: a stratified *random* split is used; rows from the same order can appear in both train and test, which can slightly inflate metrics. A time-based split on `order date (DateOrders)` is preferable for a production evaluation.
- **Recall is moderate (0.55)**: about half of the truly-late shipments are missed at the default 0.5 threshold; tune the threshold for the business cost of missed delays.
- **Leakage guards**: columns that reveal the outcome (`Days for shipping (real)`, `Delivery Status`, `shipping date (DateOrders)`, `Order Status`) and personal information (names, e-mail, password, addresses, IDs) are excluded — enforced by tests, but re-verify if the schema changes.
- **Inventory logic** is a transparent rule engine (reorder point = demand × (lead time + safety days)), not a learned model.
- **Datasets are public research data**, not real company data; do not use for real operational decisions without validation on licensed, representative data.

## Repository hygiene

- Raw datasets and trained model binaries are git-ignored (`data/*`, `models/*`); `.gitkeep` files preserve the folder structure.
- Never commit credentials, API keys, virtual environments or confidential business data.

## Troubleshooting

- PowerShell blocks venv activation: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again.
- `AttributeError: module 'pandas.core.strings' has no attribute 'StringMethods'` on `import lightgbm`: a stale `dask` (< 2024.2) incompatible with pandas 2.x is installed — run `pip install -U "dask>=2024.2"` or `pip uninstall dask`.
- Training fails with `Missing M5 file` / `missing columns`: verify the raw CSVs are in `data/` with the exact names listed above.
