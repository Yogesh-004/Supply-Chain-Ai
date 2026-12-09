# SupplyChain AI

**An AI-powered supply-chain prediction prototype** that turns two public research
datasets into three operational answers: *how much will we sell*, *how likely is this
shipment to be late*, and *what should we do about it*.

Two machine-learning models do the predicting; a transparent rule engine does the
prescribing. Nothing in the interface is estimated, mocked or fabricated — every number
shown comes from a real model output or a real recorded run.

| | |
|---|---|
| **Type** | AI/ML engineering assessment prototype |
| **Domain** | Demand forecasting · shipment-delay risk · inventory control |
| **Models** | LightGBM (regression) · CatBoost (classification) — exactly two |
| **Rules** | Inventory risk + recommendations — plain Python, *not* a third model |
| **Datasets** | M5 Walmart sales · DataCo Smart Supply Chain — both public, both git-ignored |
| **Tests** | **42 passing** (full suite, exit 0) |
| **Status** | Working and reproducible. **Not** production-ready — see [Limitations](#limitations) |

### Key features

- **📈 7-day demand forecast** per product/store from raw M5 wide-format sales, with a
  chronological split and lag/rolling features that never peek into the future.
- **🚚 Shipment-delay probability** for every shipment from raw DataCo records, with
  outcome-leaking columns and all 24 PII columns excluded *before* training.
- **📦 Inventory-risk engine** — reorder point, safety stock and a HEALTHY / REORDER /
  HIGH RISK verdict computed from transparent arithmetic you can read in the source.
- **✅ Actionable recommendations** derived from the forecast, the delay probability and
  the current stock position.
- **🧭 5-step guided workflow** (Welcome → Upload → Validate → Run → Results) with
  Back/Next, preserved state, and hard gating: a failed validation or analysis blocks
  progression.
- **🔒 Privacy by construction** — personal data is dropped at load time and enforced by
  tests, not by convention.

### 🌐 Live demo

> **⏳ Pending — no permanent URL has been provisioned yet.**
>
> This project has no stable public host. The only URL ever produced was a Cloudflare
> *Quick Tunnel*, whose hostname is random per process and dies with it — so it is
> deliberately **not** published here as a demo link. See
> [Deployment plan](#deployment-plan) for the intended path to a permanent URL.
>
> Until then the app runs locally (see [Run the application](#run-the-application)).

---

## Table of contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Datasets](#datasets)
- [Setup](#setup)
- [Train the models](#train-the-models)
- [Run the application](#run-the-application)
- [Tests](#tests)
- [Model evaluation](#model-evaluation)
- [Limitations](#limitations)
- [Deployment plan](#deployment-plan)
- [Security and privacy](#security-and-privacy)
- [Repository hygiene](#repository-hygiene)
- [Troubleshooting](#troubleshooting)
- [License](#license)
- [Reports](#reports)

---

## Overview

Supply-chain teams face three recurring questions. This prototype answers all three from
raw, un-cleaned public data:

| Question | Answered by | Technique |
|---|---|---|
| *What will we sell over the next 7 days?* | Demand forecasting | **LightGBM** regressor on M5 Walmart daily sales |
| *Will this shipment arrive late?* | Shipment-delay risk | **CatBoost** classifier on DataCo supply-chain records |
| *What should we reorder, and when?* | Inventory risk + recommendations | **Rule engine** — reorder point / safety stock, explicit Python |

**Why the third answer is not a model.** Inventory risk and recommendations are
deliberately implemented as readable business logic
(`reorder point = expected demand × (lead time + safety days)`). A stakeholder can audit
the decision line by line. Presenting it as ML would be less honest and less useful.

**What the UI does with them.** The application loads both trained models once (cached),
runs them against your chosen dataset slice and scenario inputs, feeds the results into
the rule engine, and renders the outcome. **The UI never trains or rewrites a model** —
retraining happens only via `python train.py`.

---

## Architecture

```
┌─────────────────────────── UI layer (Streamlit) ───────────────────────────┐
│  app.py ── sidebar router                                                  │
│    ├─ 📊 Dashboard          src/ui/dashboard.py                            │
│    ├─ ▶ New Analysis        src/ui/workflow.py    (5-step guided wizard)   │
│    └─ 🔧 Technical Details  src/ui/technical.py                            │
│  shared:  src/ui/theme.py      design system (CSS, cards, pills, stepper)  │
│           src/ui/resources.py  cached loaders + persisted analysis history │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌─────────────────────────── Backend (pure Python) ─────────────────────────┐
│  src/validation.py   20 checks that gate the workflow                     │
│  src/analysis.py     run_analysis() — both models + rule engine, no UI    │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌─────────────────────────── Models + rules layer ──────────────────────────┐
│  src/demand_forecasting.py  LightGBM  ──► models/demand_model.pkl         │
│  src/delay_prediction.py    CatBoost  ──► models/delay_model.cbm (+meta)  │
│  src/inventory_risk.py      rule engine — NOT an ML model                 │
│  src/recommendations.py     rule engine — NOT an ML model                 │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌─────────────────────────────── Data layer ────────────────────────────────┐
│  src/preprocessing.py   raw M5 (wide→long) + raw DataCo (53 cols → clean) │
│  data/                  raw CSVs (~400 MB) — git-ignored, user-supplied   │
└────────────────────────────────────────────────────────────────────────────┘

  train.py ──► models/ + reports/metrics.json        (the only training entry point)
  tests/    ──► 42 pytest checks across 9 test files
```

**Design rules this structure enforces**

- The backend (`src/analysis.py`, `src/validation.py`) imports **no** Streamlit code, so
  it is unit-testable headlessly.
- Models are loaded through `@st.cache_resource` — once per process, never retrained.
- Training is isolated in `train.py`; the UI has no code path that writes to `models/`.

### Component ↔ model ↔ artifact

| Component | Dataset | Model | Artifact |
|---|---|---|---|
| Demand forecasting | M5 — `sales_train_validation.csv`, `calendar.csv`, `sell_prices.csv` | LightGBM Regressor | `models/demand_model.pkl` |
| Shipment delay | DataCo — `DataCoSupplyChainDataset.csv` | CatBoost Classifier | `models/delay_model.cbm` + `delay_model_meta.json` |
| Inventory risk | — (rule engine) | none | — |
| Recommendations | — (rule engine) | none | — |

---

## Technology stack

| Layer | Technology | Verified version |
|---|---|---|
| Language | Python (3.9+) | 3.9.13 |
| Web UI | Streamlit | 1.47.1 |
| Gradient boosting — regression | LightGBM | 4.6.0 |
| Gradient boosting — classification | CatBoost | 1.2.10 |
| Data handling | pandas · NumPy | 2.2.2 · 1.26.4 |
| Metrics & splitting | scikit-learn | 1.5.0 |
| Model serialization | joblib | 1.5.2 |
| Charts | Plotly | 6.2.0 |
| Testing | pytest | 8.4.2 |
| Local HTTPS preview | Cloudflare `cloudflared` (optional) | — |

`requirements.txt` states lower bounds (`pandas>=2.0`, …) rather than exact pins; the
versions above are the ones this project was actually developed and tested against.

---

## Repository structure

```
Supply-Chain-Ai/
├── app.py                    entry point — sidebar router (3 pages)
├── train.py                  trains BOTH models, writes models/ + reports/metrics.json
├── requirements.txt          9 dependencies
├── pytest.ini                testpaths + pythonpath
├── .streamlit/config.toml    production-friendly server settings
├── data/                     raw datasets (git-ignored; only .gitkeep is tracked)
├── models/                   trained artifacts (git-ignored; only .gitkeep is tracked)
├── deploy/
│   ├── start.ps1             Windows: start Streamlit + tunnel if not running
│   ├── healthcheck.ps1       Windows: read-only 11-point health check
│   ├── start.sh              POSIX equivalent of start.ps1
│   └── healthcheck.sh        POSIX equivalent of healthcheck.ps1
├── notebooks/                training walkthroughs (demand / disruption)
├── reports/
│   ├── metrics.json          real holdout metrics written by train.py
│   ├── TEST_REPORT.md        audit + verification log
│   ├── REVAMP_PLAN.md        audit findings and revamp roadmap
│   └── analysis_history.json real UI runs (git-ignored)
├── src/
│   ├── preprocessing.py      raw M5 → long features; raw DataCo → clean table
│   ├── demand_forecasting.py lags/rollings, LightGBM training, 7-day forecast
│   ├── delay_prediction.py   CatBoost training/inference + categorical metadata
│   ├── inventory_risk.py     rule-based reorder logic (no ML)
│   ├── recommendations.py    rule-based action suggestions (no ML)
│   ├── analysis.py           run_analysis() — pure backend, unit-tested
│   ├── validation.py         dataset/model checks that gate the workflow
│   └── ui/                   theme, resources, dashboard, workflow, technical
└── tests/                    42 pytest checks across 9 test files
```

---

## Datasets

Datasets are **not** included in this repository and never will be — see
[Repository hygiene](#repository-hygiene).

### Required at runtime — 400.0 MB total

| File | Size | Used for |
|---|---|---|
| `sell_prices.csv` | 194.0 MB | price feature for demand modelling |
| `sales_train_validation.csv` | 114.4 MB | daily sales target (`d_1`…`d_1913`) |
| `DataCoSupplyChainDataset.csv` | 91.5 MB | delay target + shipment features |
| `calendar.csv` | 0.1 MB | date features |

### Where to get them

1. **M5 Forecasting — Accuracy** (Kaggle):
   <https://www.kaggle.com/c/m5-forecasting-accuracy/data>
   → `sales_train_validation.csv`, `calendar.csv`, `sell_prices.csv`

2. **DataCo Smart Supply Chain for Big Data Analysis** (Kaggle):
   <https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis>
   → `DataCoSupplyChainDataset.csv`

Place all four in `data/` using those exact filenames.

### Optional / unused

`sales_train_evaluation.csv` (116.1 MB), `sample_submission.csv` (5.0 MB),
`DescriptionDataCoSupplyChain.csv` (data dictionary) and `tokenized_access_logs.csv`
(91.0 MB, an unrelated third dataset) may be present locally. The pipeline ignores them,
and `.gitignore` covers everything under `data/*` so none of them can ever be committed.

> **Note on uploads:** `sell_prices.csv` is 194 MB, just under Streamlit's 200 MB default
> upload limit. `.streamlit/config.toml` raises `maxUploadSize` to 250 MB to leave
> headroom. Using the local `data/` folder mode remains the most reliable path.

---

## Setup

```powershell
# Windows (PowerShell)
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Requires **Python 3.9+** (verified on 3.9.13).

Then supply the four datasets in `data/` (see [Datasets](#datasets)).

---

## Train the models

```powershell
python train.py
```

Loads both raw datasets, builds features, trains both models and writes:

- `models/demand_model.pkl`
- `models/delay_model.cbm`
- `models/delay_model_meta.json`
- `reports/metrics.json`

By default M5 is sampled to a **deterministic 5,000 of 30,490** product/store series so
training is reproducible and bounded in RAM. To train on every series (several GB of
RAM):

```powershell
$env:M5_MAX_SERIES=0      # 0 / "all" = full dataset
python train.py            # Linux/macOS: export M5_MAX_SERIES=0
```

**The UI never runs this.** It only loads the artifacts listed above.

---

## Run the application

```powershell
streamlit run app.py
```

Then open the local URL printed in the terminal (default `http://localhost:8501`).

The sidebar switches between three connected experiences:

**📊 Dashboard**
Shows total analyses, the latest-run summary, demand forecast, delay-risk distribution,
inventory-risk breakdown and recent history — all read from real completed runs stored
in `reports/analysis_history.json`. Before any run it shows a clean empty state with
**Start Analysis**. It never invents data to fill the page.

**▶ New Analysis**
A five-step wizard: *Welcome → Upload Datasets → Validate Data → Run AI Analysis →
Results*.

- Upload M5 + DataCo files, or reuse the local `data/` folder.
- Validation runs 20 checks (format, required columns, missing values, leakage/PII
  exclusions, model compatibility) and **blocks progression** if any fail.
- The existing LightGBM/CatBoost models run against your scenario inputs (current
  stock, lead time, safety-stock days).
- Results: 7-day forecast, per-shipment delay probabilities, inventory verdicts and
  recommendations.
- Progress, inputs and results survive Back/Next navigation and page switches. Models
  are loaded once and cached — never retrained.

**🔧 Technical Details**
Datasets and preprocessing, both model architectures, the inventory rule engine, the
measured metrics and the limitations — the engineering story behind the numbers.

`M5_MAX_SERIES` controls the UI analysis sample size (default `1000`; `0`/`all` for the
full dataset).

---

## Tests

```powershell
python -m compileall -q src app.py train.py tests    # syntax check
python -m pytest -q                                   # full suite, 42 tests (~3-5 min)
```

**Last full run: 42 passed, 0 failed (exit 0).**

| Test file | Covers |
|---|---|
| `test_datasets.py` | raw M5 loading, raw DataCo cleaning, leakage + PII guards |
| `test_demand.py` | feature correctness (no future leakage), training, serialization, inference |
| `test_delay.py` | CatBoost training, stratified split, probability output, round-trip |
| `test_inventory.py` | reorder point / safety-stock arithmetic and verdicts |
| `test_recommendations.py` | rule-based action suggestions |
| `test_validation.py` | the 20 gating checks, pass and fail paths, loader injection |
| `test_analysis.py` | `run_analysis()` backend, JSON-serializable output, error paths |
| `test_app.py` | dashboard empty state, navigation, technical page, full end-to-end run, headless startup |
| `test_upload_retention.py` | staged uploads persist across navigation, gating, staging outside the repo |

> A cosmetic `PermissionError` from an ACL-locked legacy pytest temp directory may appear
> during interpreter shutdown. It does not affect results — the exit code stays `0`.

---

## Model evaluation

All figures come from **`reports/metrics.json`, written by `python train.py`** during
holdout evaluation. The UI reads that file; it does not compute or invent metrics.

**Evaluation setup**

- **M5:** deterministic 5,000-series sample, chronological 80/20 date split →
  **1,885,000 test rows** (7,540,000 train rows).
- **DataCo:** all 180,519 rows, stratified 80/20 split → **36,104 test rows**
  (144,415 train rows), positive rate 0.548.

### Demand forecasting — LightGBM

| MAE | RMSE | WAPE | Test rows |
|---|---|---|---|
| 0.940 | 2.045 | 0.712 (71.2%) | 1,885,000 |

### Shipment delay — CatBoost

| Accuracy | Precision | Recall | F1 | ROC-AUC | Test rows |
|---|---|---|---|---|---|
| 0.698 | 0.850 | 0.545 | 0.664 | 0.754 | 36,104 |

Confusion matrix (test set): **TN 14,404 · FP 1,904 · FN 9,005 · TP 10,791**

**Reading these honestly**

- Delay **precision is high (0.850)** — when the model flags a shipment as likely late,
  it usually is. **Recall is moderate (0.545)** — roughly half of the genuinely late
  shipments are missed at the default 0.5 threshold. Tune the threshold to the business
  cost of a missed delay.
- **WAPE of 71% is high**, not a typo. M5 demand is intermittent and spiky; the model
  predicts the conditional mean. See [Limitations](#limitations).

---

## Limitations

This is a **reproducible assessment prototype, not a production system.** Passing tests
means the pipeline runs end to end — it does not mean the models are deployable.

- **M5 subset.** Default training uses 5,000 of 30,490 series to bound RAM and runtime.
  Metrics are representative of that sample, not of the full M5 benchmark. Prices for
  weeks before an item's first sale are back-filled with the first known price.
- **WAPE 71% is high.** M5 demand is intermittent; no calendar-event or SNAP features
  are used yet, which are the usual biggest wins on this dataset.
- **Delay split is stratified-random, not temporal.** Rows from the same order can land
  in both train and test, which can slightly inflate metrics. A time-based split on
  `order date (DateOrders)` is the right production evaluation.
- **Recall 0.545.** About half of truly-late shipments are missed at threshold 0.5.
- **Leakage guards are schema-dependent.** Outcome-revealing columns
  (`Days for shipping (real)`, `Delivery Status`, `shipping date (DateOrders)`,
  `Order Status`) and 24 personal-information columns are excluded and enforced by
  tests — but must be re-verified if the source schema changes.
- **Inventory logic is arithmetic, not learning.** Reorder point = expected demand ×
  (lead time + safety days). It has no notion of supplier reliability, seasonality or
  working-capital cost.
- **Public research data only.** Neither dataset is real company data. Do not use the
  outputs for operational decisions without validation on licensed, representative data.
- **Python 3.9** is the verified runtime; 3.11/3.12 are untested here.
- **No persistent storage.** Analysis history lives in a local JSON file with no
  concurrency control — two simultaneous users would overwrite each other.

---

## Deployment plan

**Status: ⏳ pending — no permanent URL is live.** Nothing below is deployed yet.

### Why the current setup is not a deployment

The only public URL ever produced came from a Cloudflare **Quick Tunnel**, which assigns
a random hostname per process. When the process stops, the hostname is released and can
never be recovered — which is exactly what happened to the first URL. A Quick Tunnel is
a *preview*, not a deployment.

### Options under consideration

| Option | Permanent URL? | Cost | Main consideration |
|---|---|---|---|
| **A. Streamlit Community Cloud** | ✅ | Free | Native Streamlit hosting from GitHub; needs a build step that provisions the 400 MB of datasets |
| **B. Hugging Face Spaces** | ✅ | Free | `sdk: streamlit`; needs external artifact storage for datasets/models |
| **C. Docker + PaaS** (Render / Railway / Fly.io) | ✅ | Free tier → paid | Most production-like; needs a persistent volume for `data/` + `models/` |
| **D. Cloudflare Named Tunnel** | ✅ fixed hostname | Free | Fixes the URL problem but still runs on a local machine |

**Leading candidate: C (Docker) + D (named tunnel)**, with **A** as the zero-cost
fallback.

### Provisioning contract (the real blocker)

Datasets and model binaries are git-ignored by design, so **a fresh clone cannot start
on its own**. Any host must satisfy:

```
first boot:   data/*.csv (400 MB, 4 files) + models/* (3 files, 1.7 MB) must exist
bootstrap:    python train.py            # if models are absent (~2-4 min)
health check: GET /_stcore/health  →  "ok"
```

This contract is documented but **not yet automated** — it is the first task of the
deployment phase.

### Local recovery (current, Windows)

```powershell
powershell -ExecutionPolicy Bypass -File deploy\healthcheck.ps1   # read-only check
powershell -ExecutionPolicy Bypass -File deploy\start.ps1         # start what's missing
```

POSIX equivalents: `deploy/healthcheck.sh`, `deploy/start.sh`.

---

## Security and privacy

- **No credentials in the repository.** No API keys, tokens, passwords or private keys
  in any tracked file, verified across the full git history.
- **Datasets were never committed** — only `data/.gitkeep` has ever been added under
  `data/`.
- **Model binaries were never committed** — only `models/.gitkeep`.
- **24 PII columns excluded at load time**: customer e-mail, first/last name, password,
  customer ID, order ID, street, zip, latitude/longitude and related fields.
- **5 outcome-leaking columns excluded**: `Late_delivery_risk`, `Days for shipping
  (real)`, `Delivery Status`, `shipping date (DateOrders)`, `Order Status`.
- Both exclusions are **enforced by `tests/test_datasets.py`**, not by convention.
- Rendered output exposes only Shipping Mode / Region / Category / scheduled days — no
  personal fields reach the UI or the stored analysis history.
- `.streamlit/secrets.toml` is git-ignored and does not exist in this working copy.

---

## Repository hygiene

- Raw datasets and trained model binaries are git-ignored (`data/*`, `models/*`);
  `.gitkeep` files preserve the folder structure.
- Uploads are staged to the system temp directory (`%TEMP%/supplychain_ai_uploads`),
  **outside** the repository, so they can never be committed.
- `reports/analysis_history.json`, `*.zip`, virtual environments, caches and
  `deploy/*.log` are all ignored.
- Never commit credentials, API keys, virtual environments or confidential business
  data.

---

## Troubleshooting

- **PowerShell blocks venv activation** —
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again.
- **`AttributeError: module 'pandas.core.strings' has no attribute 'StringMethods'` on
  `import lightgbm`** — a stale `dask` (< 2024.2) incompatible with pandas 2.x is
  installed. Run `pip install -U "dask>=2024.2"` or `pip uninstall dask`.
- **Training fails with `Missing M5 file` / `missing columns`** — verify the raw CSVs
  are in `data/` with the exact names listed under [Datasets](#datasets).
- **Upload rejected as too large** — `sell_prices.csv` is 194 MB; confirm
  `maxUploadSize = 250` in `.streamlit/config.toml`, or use `data/` folder mode.
- **Dashboard shows an empty state** — that is correct before the first run. Analysis
  history is local and git-ignored, so it starts empty on every fresh clone.

---

## License

**No license has been granted.** All rights are reserved by the author. This repository
is published for review purposes; reuse, redistribution or modification require explicit
permission from the author. No license file is included, and none should be inferred
from the project's public availability.

---

## Reports

- [`reports/TEST_REPORT.md`](reports/TEST_REPORT.md) — audit log, issues found and
  fixed, commands executed, verification evidence.
- [`reports/REVAMP_PLAN.md`](reports/REVAMP_PLAN.md) — Phase 0 audit findings, problem
  register and phased revamp roadmap.
