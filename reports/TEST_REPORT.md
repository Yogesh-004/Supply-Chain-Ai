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

**Initial audit run: 22 passed, 0 failed (exit code 0).** After the dashboard/workflow
update (2026-12-09) the suite grew to **36 passed, 0 failed** — see the update section
at the end of this report. Suite duration ≈ 1–2 min.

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

---

# UPDATE 2026-12-09 — Dashboard + Guided Analysis Workflow

## A. Files added
| File | Purpose |
|---|---|
| `src/analysis.py` | Pure backend: runs both trained models + rule engine (`run_analysis`), unit-tested |
| `src/validation.py` | Dataset/model validation checks that gate the workflow |
| `src/ui/theme.py` | Design system: CSS, step indicator, cards, status pills, check rows |
| `src/ui/resources.py` | Cached model/data loaders, metrics + persisted analysis history |
| `src/ui/dashboard.py` | Landing dashboard (real results only; empty state before first run) |
| `src/ui/workflow.py` | 5-step workflow: Welcome → Upload → Validate → Run → Results |
| `src/ui/technical.py` | Datasets, architectures, metrics, limitations documentation page |
| `src/ui/__init__.py` | package marker |
| `tests/test_validation.py` | 6 tests for validation checks (pass/fail paths, loader injection) |
| `tests/test_analysis.py` | 5 tests for the analysis backend (real outputs, serialization, error paths) |

## B. Files changed
| File | Change |
|---|---|
| `app.py` | Rewritten as a sidebar router (Dashboard / New Analysis / Technical Details); old page content moved into the workflow |
| `tests/test_app.py` | Rewritten for the new UI: empty-state dashboard, navigation + technical page, validation gating, full end-to-end workflow, headless startup |
| `src/ui/*` fixes | see issues below |
| `README.md`, `reports/TEST_REPORT.md`, `.gitignore` | docs + `reports/analysis_history.json` ignored |

## C. Issues found → fixed
1. **`theme.card(body=…)` required `title`** → `TypeError` crashed the *populated* dashboard (empty state masked it). Fixed signature (`title=""` default).
2. **Unkeyed `st.number_input`s in the run step** + an in-run `st.rerun()` after analysis → Streamlit cleaned their state while AppTest still held the nodes → `KeyError: $$ID-…-None`. Fixed: explicit widget keys for every input (`wf_*`, `dt_*`) and removed the post-run `st.rerun()` (result view now renders in the same run). Same for the validation step.
3. **Injected validation loader called with `max_series=` keyword** but the lambda took positional args → validation always failed inside the app (silent in earlier manual walks that only counted checks). Fixed: positional call; e2e test now asserts zero failed checks.
4. **Rounding inconsistency** between displayed `daily_demand` and the rule engine's `reorder_point` → `run_analysis` now rounds once, before both.
5. Widget-key rule: navigation to another page from a button must use `on_click` callbacks (setting the nav radio's key inside the button body raises `StreamlitAPIException`) — applied to all page jumps.

## D. Commands executed
```text
python -m compileall -q src app.py train.py tests     # exit 0
python -m pytest -v                                    # 36 passed, exit 0
streamlit run app.py --server.headless true            # HTTP 200, no tracebacks (existing server auto-reloaded)
```

## E. Tests: **36 passed, 0 failed** (exit 0, ≈107 s)
| Area | Tests | Result |
|---|---|---|
| Dataset loading / cleaning / leakage guards (pre-existing) | 9 | pass |
| Demand training + serialization + inference (pre-existing) | 3 | pass |
| Delay training + serialization + inference (pre-existing) | 3 | pass |
| Inventory risk + recommendations (pre-existing) | 6 | pass |
| Validation checks (new) | 6 | pass |
| Analysis backend (new) | 5 | pass |
| Dashboard empty state, navigation, technical page (new) | 3 | pass |
| Validation gating of the run step (new) | 1 | pass |
| Full workflow end-to-end: upload → validate → run → results → dashboard update (new) | 1 | pass |
| Streamlit headless startup (HTTP 200, no traceback) | 1 | pass |

## F. Behavior verified against the requirements
- Dashboard shows **no metrics before an analysis** (asserted: `len(at.metric) == 0`) and updates after a successful run (asserted: `Total analyses` appears).
- Every displayed number comes from a real run: metrics come from `reports/metrics.json`, summaries from `reports/analysis_history.json` (persisted real records, JSON-serializable — asserted).
- Validation failure blocks progression (asserted: `Run AI Analysis` absent when `validation.passed` is False).
- Exactly two ML models; inventory/recommendations remain rule-based; the UI never trains (models are `st.cache_resource`-loaded only).
- No datasets, model binaries or secrets added to git; `reports/analysis_history.json` and `*.zip` are ignored.

## G. Remaining limitations (unchanged + new)
- All prior limitations still apply (M5 subset, stratified-random delay split, recall 0.55, WAPE 71%).
- The workflow's M5 upload mode requires all three CSVs at once; uploads are staged in `%TEMP%/supplychain_ai_uploads` and are not persisted across browser sessions.
- `M5_MAX_SERIES` (UI default 1000) bounds analysis size — results are labelled with their sample sizes.
- Scenario inputs (stock/lead/safety) are assumptions, not measured inventory.
- Workflow e2e runs with a 40-series sample for speed; production-size runs take longer (first M5 load ≈ 15 s, then cached).

---

# UPDATE 2026-12-10 - Phase 2: reproducibility and deployment preparation

> This section supersedes the test counts above. Earlier sections are kept
> unchanged as a chronological record: **22 passed** (initial audit) →
> **36 passed** (workflow update) → **42 passed** (Phase 1) → **60 passed**
> (Phase 2, current).

## A. Files added
- `Dockerfile` - python:3.11-slim, port 8501, 0.0.0.0, non-root, HEALTHCHECK
- `.dockerignore` - excludes datasets, model binaries, venvs, caches, git, logs, secrets
- `requirements.lock` - 60 pinned packages from the tested environment
- `.github/workflows/ci.yml` - locked install, hygiene gate, compileall, pytest
- `deploy/provision.py` - env-configured asset bootstrap with size/SHA-256 verification
- `deploy/docker_entrypoint.py` - fail-fast asset validation before Streamlit starts
- `tests/test_provision.py` - 13 bootstrap/entrypoint tests
- `tests/test_pii_message.py` - 5 regression tests for the PII count

## B. Files changed
- `src/validation.py` - PII message now derives from `len(DATACO_PII)` (was a hard-coded, incorrect **22**; the list holds **24**). Filtering behaviour unchanged.
- `tests/conftest.py` - skips asset-dependent modules only when `data/`/`models/` are absent (fresh clone / CI); nothing is skipped locally.
- `README.md` - Docker, lockfile, provisioning, CI and deployment-prerequisite sections.
- `reports/REVAMP_PLAN.md` - header note marking it a point-in-time Phase 0 document.
- `.gitattributes` - `Dockerfile`, `.dockerignore`, `requirements.lock` forced to LF.

## C. Verification (all executed, not assumed)

| Check | Result |
|---|---|
| `python -m pytest -q` (local, assets present) | **60 passed, 0 failed, exit 0** |
| `python -m pytest -q` (fresh venv from `requirements.lock`) | **60 passed, exit 0** |
| `python -m pytest -q` (container: Linux, Python 3.11, no assets) | **23 passed, 37 skipped, exit 0** |
| `python -m pip check` (lock env) | `No broken requirements found`, exit 0 |
| `docker build -t supplychain-ai:phase2 .` | exit 0 |
| Container with assets missing | refuses to start, **exit 1**, prints provisioning steps |
| Container with assets mounted | validates all 7 assets, Streamlit up, `/_stcore/health` → `200 ok`, `docker ps` → `healthy` |
| Image contents | no CSV > 1 MB, no `.pkl`/`.cbm`, `data/` and `models/` empty |
| CI hygiene step (exact script, run under bash) | exit 0, only `.gitkeep` tracked |
| GitHub Actions run `48478373385` (commit `47a0612`) | **success** - all 12 steps green |
| GitHub Actions run `48478789536` (commit `91343e5`) | **success** |

The 37 skips are the dataset/model-dependent tests; each reports why it
skipped. The 42 pre-existing tests are all still present and still pass.

## D. Issues found and fixed during Phase 2
1. **Entrypoint swallowed explicit commands.** `docker run <image> python
   deploy/provision.py` would have run the startup check instead of
   provisioning - breaking the documented bootstrap path. Fixed with a
   passthrough branch; regression tests added (`test_provision.py`).
2. **CRLF exposure for `Dockerfile` / `requirements.lock`.** On a Windows
   checkout git would have converted them to CRLF, which can inject stray `\r`
   into shell-form `RUN` lines. Added `.gitattributes` rules forcing LF.
3. **Unpinned locale in the image.** `provision.py` and the entrypoint print
   `—`/`…`; `PYTHONUTF8=1` now makes UTF-8 output explicit instead of relying
   on locale coercion.

## E. Limitations reported (not worked around)
- **No public artifact source exists** for the 400 MB of datasets or the model
  binaries, and none was invented. `deploy/provision.py` therefore ships with a
  documented manual route (Kaggle + `python train.py`) as the default path.
- **GitHub Actions job logs require authentication** (API returned 403), so the
  raw pytest line was read from the API status, not the log body. The identical
  condition was reproduced locally in the container: `23 passed, 37 skipped`.
- **Python 3.13 is not supported by the lock** (`numpy 1.26.4` has no 3.13
  wheels); resolving there pulls `numpy 2.x` / `pandas 3.x`, which were not
  tested. CI and the image target **3.11**.
- **Nothing is deployed.** No registry push, no cloud host, no permanent URL;
  the local Streamlit preview and Quick Tunnel are not running.
