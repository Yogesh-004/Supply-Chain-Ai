# TEST REPORT — SupplyChain-AI

Date: 2026-12-08 · Environment: Windows 10/11, Python 3.9.13, pandas 2.2.2, scikit-learn 1.5.0, lightgbm 4.6.0, catboost 1.2.10, streamlit 1.47.1

All results below are from commands actually executed in this session. No metrics are estimated or invented.

---

## 1. Files inspected

| File | What was checked |
|---|---|
| `app.py` | Streamlit logic, file paths, model loading, form/features |
| `train.py` | Training pipeline, output paths |
| `src/preprocessing.py` | Dataset loaders, column contracts |
| `src/demand_forecasting.py` | Feature generation, leakage, metrics, forecast loop |
| `src/delay_prediction.py` | Target definition, leakage, metrics, serialization |
| `src/inventory_risk.py` | Rule logic (correct as-is) |
| `src/recommendations.py` | Rule logic (correct as-is) |
| `tests/test_inventory.py` | Existing tests (kept, still passing) |
| `notebooks/*.ipynb` | Training snippets |
| `README.md`, `requirements.txt`, `.gitignore` | Docs/deps/hygiene |
| `data/sales_train_validation.csv` (schema) | 30,490 rows × 1,919 cols, wide `d_1…d_1913` |
| `data/calendar.csv` (schema) | 1,969 rows, `date`/`wm_yr_wk`/`d` mapping |
| `data/sell_prices.csv` (schema) | 6,841,121 rows, `store_id,item_id,wm_yr_wk,sell_price` |
| `data/DataCoSupplyChainDataset.csv` (schema) | 180,519 rows × 53 cols, `Late_delivery_risk` target |
| `data/DescriptionDataCoSupplyChain.csv` | data dictionary (target semantics confirmed) |
| `data/tokenized_access_logs.csv` | unrelated 3rd dataset (web logs) — not part of the project |

## 2. Files changed

| File | Change |
|---|---|
| `src/preprocessing.py` | Rewritten: `load_m5()` (wide→long, calendar/price merge, no leakage) and `load_dataco()` (target `late`, PII + outcome columns dropped) |
| `src/delay_prediction.py` | DataCo feature set, confusion matrix + row counts in metrics, writes categorical-level metadata for the UI |
| `src/demand_forecasting.py` | Added WAPE metric; top-level `joblib` import; forecast-loop robustness guards |
| `train.py` | Loads raw datasets (M5/DataCo) instead of non-existent simplified CSVs; `M5_MAX_SERIES` env control |
| `app.py` | Uses raw M5 loader (cached), DataCo-based delay form driven by saved feature metadata, real file checks |
| `tests/test_datasets.py` | **new** — loading, cleaning, leakage/PII guards, error paths |
| `tests/test_demand.py` | **new** — lag/rolling leakage test, training metrics, serialization, inference |
| `tests/test_delay.py` | **new** — training metrics, serialization round-trip, probability inference |
| `tests/test_recommendations.py` | **new** — rule-engine coverage |
| `tests/test_app.py` | **new** — Streamlit AppTest execution + headless HTTP startup |
| `tests/conftest.py`, `pytest.ini` | **new** — path setup, test config |
| `notebooks/demand_training.ipynb`, `notebooks/disruption_training.ipynb` | updated to new loader API |
| `README.md` | rewritten: architecture, download/install/train/run/test instructions, real results, limitations |
| `requirements.txt` | added `pytest>=8.0` |
| `.gitignore` | ignores `data/*`, `models/*`, venvs, caches, secrets |
| `data/.gitkeep`, `models/.gitkeep` | **new** — preserve folder structure |
| `reports/TEST_REPORT.md` | this file |

Unchanged: `src/inventory_risk.py`, `src/recommendations.py`, `tests/test_inventory.py` (worked correctly).

## 3. Issues found → 4. Issues fixed

1. **Pipeline targeted non-existent files** — code expected simplified `data/sales.csv` / `data/shipments.csv`; only raw M5 and DataCo files exist. → Rewrote preprocessing to convert the raw datasets into model features (validated column contracts, hard errors on missing columns).
2. **Target leakage in shipment prediction (risk)** — raw DataCo contains `Days for shipping (real)`, `Delivery Status`, `shipping date (DateOrders)`, `Order Status`, all of which reveal the delivery outcome. → Explicitly excluded (documented as `DATACO_LEAKY`), enforced by `test_load_dataco_no_leakage_or_pii`.
3. **Personal information in raw data** — customer e-mail, first/last name, password, street, zip, IDs, lat/long. → Excluded from all model features (`DATACO_PII`).
4. **Missing dependencies** — `lightgbm`, `catboost` not installed. → Installed; `pytest` added to requirements.
5. **Broken environment dependency** — stale `dask 2022.10.2` crashed LightGBM's optional dask import under pandas 2.2 (`AttributeError: pandas.core.strings.StringMethods`). → Upgraded to `dask 2024.8.0`; documented in README troubleshooting.
6. **Missing metrics** — no WAPE for demand, no confusion matrix for delay. → Added to `train.py` output (`reports/metrics.json`).
7. **App/Notebooks referenced removed loaders** — updated to `load_m5` / `load_dataco`.
8. **Test issues (3 initially failing)** — sort-order assertion mismatched loader contract; missing-file fixture incomplete; pandas boolean-mask index alignment in leakage test. → Tests corrected; all pass.
9. **Unrelated 95 MB `data/tokenized_access_logs.csv`** — a third dataset not part of the project. → Not deleted (left in place), but covered by `data/*` ignore rule so it can never be committed.

## 5. Commands executed

```text
python -m pip install "lightgbm>=4.0" "catboost>=1.2"
python -m pip install "dask==2024.8.0"
python -m compileall -q src app.py train.py tests          # exit 0
python train.py                                            # both models trained
python -m pytest -q                                        # 22 passed, exit 0
streamlit run app.py --server.headless true --server.port <free>   # HTTP 200 in 2 s, no stderr
git init / git add / git status                            # see section 10
```

## 6. Tests passed / failed

**Final run: 22 passed, 0 failed (exit code 0).** Suite duration ≈ 2 min.

| Test area | Tests | Result |
|---|---|---|
| Dataset loading (M5 + DataCo, error paths) | 9 | pass |
| Preprocessing / leakage & PII guards | (included above) | pass |
| Demand training + serialization + inference | 3 | pass |
| Delay training + serialization + inference | 3 | pass |
| Inventory risk | 2 | pass |
| Recommendations | 4 | pass |
| Streamlit app (in-process AppTest + headless HTTP) | 2 | pass |

Notes:
- Earlier run: 3 test failures (all test-fixture/assertion issues, not product defects) — fixed and re-run to green; one intermediate run had 19 passed / 3 failed.
- Cosmetic environment noise at exit: `PermissionError … pytest-of-Lenovo\pytest-195` from pytest's temp-dir cleanup scanning a pre-existing ACL-locked folder dated 2026-11-10 (not created by this project, cannot be deleted). Exit code remains 0; it does not affect results.

## 7. Model training status

Both models trained successfully from the raw datasets (`reports/metrics.json`):

- **M5 → LightGBM Regressor**: 5,000-series deterministic sample → 9,565,000 rows; chronological 80/20 date split; test = 1,885,000 rows.
  - **MAE 0.940 · RMSE 2.045 · WAPE 0.712**
- **DataCo → CatBoost Classifier**: all 180,519 rows (late rate 54.8%); stratified 80/20 split; test = 36,104 rows.
  - **Accuracy 0.698 · Precision 0.850 · Recall 0.545 · F1 0.664 · ROC-AUC 0.754**
  - Confusion matrix: TN 14,404 · FP 1,904 · FN 9,005 · TP 10,791

Artifacts: `models/demand_model.pkl`, `models/delay_model.cbm`, `models/delay_model_meta.json` (not committed).

## 8. Dashboard startup status

- `streamlit run app.py --server.headless true` → **HTTP 200 within 2 s**, no errors on stderr, standard startup banner.
- In-process `streamlit.testing.v1.AppTest` executes the full script with **no exception**; all three sections render (forecast selectbox + chart, delay form with 15 inputs, inventory metrics).

## 9. Remaining limitations

- Assessment prototype only — **not production-ready**; smoke tests prove the pipeline runs, not that it is deployable.
- Demand model trained on 5,000 / 30,490 M5 series by default (RAM/runtime bound); WAPE 71% reflects M5's intermittent demand — no event/SNAP features yet.
- Delay model uses a stratified *random* split; same-order rows may leak across the split (slightly optimistic). Prefer a time-based split for production evaluation.
- Delay recall 0.545 at the 0.5 threshold — tune the threshold to the business cost of missed delays.
- Pre-launch M5 prices are back-filled with the first known price.
- DataCo/M5 are public research datasets — validate on licensed business data before operational use.

## 10. Exact Git commands to publish

The repository was initialized locally; before publishing verify what is staged (no datasets, no model binaries, no secrets):

```powershell
git status                          # confirm only source/docs/tests are staged
git diff --cached --stat            # confirm no large files

# if not yet committed:
git add .
git status                          # REVIEW: data/*.csv, models/*.pkl, models/*.cbm must NOT appear
git commit -m "SupplyChain-AI: raw M5/DataCo preprocessing, two-model training, Streamlit dashboard, smoke tests"

# publish to GitHub (create the empty repo on github.com first):
git remote add origin https://github.com/<your-username>/SupplyChain-AI.git
git branch -M main
git push -u origin main
```

Staged/committed content is limited to source, tests, docs and `.gitkeep` files; datasets (`data/*`), trained binaries (`models/*`), virtual environments and credentials are ignored by `.gitignore`.
