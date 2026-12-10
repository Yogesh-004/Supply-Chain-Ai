# SupplyChain-AI — Revamp Plan (Phase 0: Protection & Audit)

> **Status:** Phase 0 complete — AUDIT ONLY. No application behavior changed.
> **Branch:** `revamp/permanent-deployment` @ `47747d6`
> **Backup tag:** `backup/pre-revamp-47747d6` → `47747d6`
> **Date:** 2026-12-09
> **Awaiting approval before Phase 1.**
>
> **This is a point-in-time Phase 0 document.** The figures below describe the
> repository as it stood at `47747d6` and the roadmap *as originally proposed*.
> Some proposals were later changed or dropped (for example: **no badges were
> added**, and the test suite has since grown from **42 to 60**). For the
> current state of the project, see [`README.md`](../README.md).

---

## 1. Current architecture

```
Entry point
  app.py ── sidebar radio router (3 pages)
              ├─ 📊 Dashboard          src/ui/dashboard.py
              ├─ ▶ New Analysis        src/ui/workflow.py   (5-step wizard)
              └─ 🔧 Technical Details  src/ui/technical.py
                   shared: src/ui/theme.py (CSS/design system)
                           src/ui/resources.py (cached loaders + history)

Pure backend (no Streamlit imports, unit-testable)
  src/analysis.py        run_analysis()   — runs both models + rule engine
  src/validation.py      21 checks that gate the workflow
  src/preprocessing.py   raw M5 (wide→long) + raw DataCo (53 cols → clean)
  src/demand_forecasting.py   LightGBM features, train, recursive 7-day forecast
  src/delay_prediction.py     CatBoost train/inference, categorical metadata
  src/inventory_risk.py       rule engine  (10 lines, NOT a model)
  src/recommendations.py      rule engine  (12 lines, NOT a model)

Training
  train.py ──► models/ + reports/metrics.json

Tests: tests/  (10 files) · Config: pytest.ini · Deps: requirements.txt
Deploy: deploy/start.ps1, deploy/healthcheck.ps1 (Windows, local)
```

**Data flow (single analysis run):**
`raw CSVs → load_m5/load_dataco → LightGBM forecast (7d) + CatBoost predict_proba →
assess_inventory() + make_recommendation() → JSON history → dashboard render`

---

## 2. Features that work (verified in Phase 0)

| # | Feature | Evidence |
|---|---|---|
| 1 | Raw M5 preprocessing (wide `d_1…d_1913` → long, calendar + price merge, price f/b-fill) | `tests/test_datasets.py` |
| 2 | Raw DataCo cleaning (target `late`, leakage + PII dropped, 7 cat + 6 num + 2 derived) | `tests/test_datasets.py::test_load_dataco_no_leakage_or_pii` |
| 3 | LightGBM demand training, chronological 80/20 date split | `tests/test_demand.py` |
| 4 | Recursive 7-day forecast, no future leakage | `tests/test_demand.py` (lag/rolling past-only test) |
| 5 | CatBoost delay training, stratified split, `auto_class_weights=Balanced` | `tests/test_delay.py` |
| 6 | Serialization round-trips (`.pkl`, `.cbm`, meta `.json`) | `test_demand` / `test_delay` |
| 7 | Rule-based inventory risk (reorder point / safety stock) | `tests/test_inventory.py` |
| 8 | Rule-based recommendations | `tests/test_recommendations.py` |
| 9 | 21-check validation that **gates** workflow progression | `tests/test_validation.py`, `test_app.py::test_run_step_blocked_without_validation` |
| 10 | `run_analysis()` backend (pure, JSON-serializable, error paths) | `tests/test_analysis.py` |
| 11 | Dashboard: empty state → real metrics after a run, no fabricated data | `tests/test_app.py` |
| 12 | 5-step workflow with Back/Next, preserved state, gating | `tests/test_app.py::test_full_workflow_end_to_end` |
| 13 | Technical Details page (datasets, architectures, real metrics, limits) | `tests/test_app.py::test_dashboard_navigation_and_technical_page` |
| 14 | Upload retention across navigation + staging outside repo | `tests/test_upload_retention.py` |
| 15 | Headless `streamlit run` HTTP 200 | `tests/test_app.py::test_streamlit_headless_startup` |

**AI implementation is intact and must stay intact:** exactly **two** ML models
(LightGBM + CatBoost); inventory/recommendations remain transparent rule engines.

---

## 3. Model loading & inference paths (do not break)

| Concern | Location | Mechanism |
|---|---|---|
| Demand model load | `src/ui/resources.py:31-33` | `@st.cache_resource` → `joblib.load(models/demand_model.pkl)` |
| Delay model load | `src/ui/resources.py:36-39` | `@st.cache_resource` → `load_delay_model(models/delay_model.cbm)` |
| Categorical levels | `src/ui/resources.py:42-44` | `load_delay_meta(models/delay_model_meta.json)` |
| Data load (cached) | `src/ui/resources.py:47-54` | `@st.cache_data` → `load_m5`, `load_dataco` |
| Demand inference | `src/analysis.py:47` | `forecast_next_days(sales, model, days=7)` |
| Delay inference | `src/analysis.py:68` | `delay_model.predict_proba(X)[:, 1]` |
| Single-shipment inference | `src/ui/workflow.py:447` | `predict_proba(x)[0, 1]` |
| Training (never called by UI) | `train.py:35-37` | `train_demand`, `train_delay` |

**Invariant:** the UI only *loads and caches* models. It never trains or rewrites them.

---

## 4. Dataset requirements & sizes

**Required at runtime — 400.0 MB total (NOT in repo, by design):**

| File | Size | Used by |
|---|---|---|
| `sell_prices.csv` | 194.0 MB | demand features (price) |
| `sales_train_validation.csv` | 114.4 MB | demand target |
| `DataCoSupplyChainDataset.csv` | 91.5 MB | delay target/features |
| `calendar.csv` | 0.1 MB | date features |

**Present but unused by the pipeline (212.2 MB):** `sales_train_evaluation.csv` (116.1),
`tokenized_access_logs.csv` (91.0, unrelated 3rd dataset), `sample_submission.csv` (5.0),
`DescriptionDataCoSupplyChain.csv` (0.0, data dictionary).

> ⚠️ `sell_prices.csv` at **194 MB sits just under Streamlit's 200 MB default upload
> limit** — upload-mode UI for M5 is fragile; `data/` folder mode is the reliable path.

**Model artifacts (also NOT in repo) — 1.7 MB:** `demand_model.pkl` (680,598 B),
`delay_model.cbm` (1,083,972 B), `delay_model_meta.json` (2,975 B).

---

## 5. Metrics and their actual sources

All metrics come from **`reports/metrics.json`, written by `train.py`** (commit
`9cea965`). The UI reads it — it never computes or invents numbers.

| Source of truth | Produced by |
|---|---|
| `reports/metrics.json` | `python train.py` (holdout evaluation) |
| `reports/analysis_history.json` | real UI runs (git-ignored, per-user) |
| `reports/TEST_REPORT.md` | audit/manual verification |

**Recorded metrics (M5 5000-series sample, 1,885,000 test rows; DataCo 36,104 test rows):**

- Demand (LightGBM): **MAE 0.940 · RMSE 2.045 · WAPE 0.712 (71.2%)**
- Delay (CatBoost): **Accuracy 0.698 · Precision 0.850 · Recall 0.545 · F1 0.664 · ROC-AUC 0.754**
- Confusion matrix: TN 14,404 · FP 1,904 · FN 9,005 · TP 10,791

---

## 6. UI architecture

- Single `streamlit run app.py`; `st.radio(key="nav")` in the sidebar routes to
  `PAGES = ["📊 Dashboard", "▶ New Analysis", "🔧 Technical Details"]`.
- Workflow state in `st.session_state["wf"]`; navigation via `on_click` callbacks
  (widget-key rule: never set a widget key inside a button body).
- Design system: `src/ui/theme.py` (deep-navy sidebar, cards, metrics, pills, stepper).
- Persisted history: `reports/analysis_history.json` (git-ignored).
- Page-jump buttons use `on_click`; every input has an explicit `key`.

---

## 7. Security & privacy audit — CLEAN

| Check | Result |
|---|---|
| Secrets/keys/tokens in tracked files | **None** (matches are docs + exclusion lists only) |
| Datasets ever committed | **Never** — only `data/.gitkeep` |
| Model binaries ever committed | **Never** — only `models/.gitkeep` |
| `.streamlit/secrets.toml` | absent, and git-ignored |
| PII columns excluded | **24** (`Customer Email/Fname/Lname/Password/Id`, addresses, zip, lat/long, `Order Id`…) |
| Outcome-leaking columns excluded | **5** (`Late_delivery_risk`, `Days for shipping (real)`, `Delivery Status`, `shipping date (DateOrders)`, `Order Status`) |
| Enforcement | `tests/test_datasets.py` asserts both sets are absent from the loaded frame |
| PII in rendered output | none — risk tables expose only Shipping Mode / Region / Category / scheduled days |
| PII in analysis history | none — 6 entries, zero personal keys |
| Git working tree | clean; 38 tracked files; `.git` = 0.2 MB |

---

## 8. Problems that need fixing

### P1 — Deployment blockers (highest priority)

| ID | Problem | Impact |
|---|---|---|
| **D1** | **Submitted URL is dead** — `indexed-madonna-transform-informal.trycloudflare.com` returns **NXDOMAIN**. Quick-Tunnel URLs are random per process and unrecoverable. | Cynbit reviewers see nothing. |
| **D2** | **No permanent hosting.** Only a local process + ephemeral tunnel. Machine sleep/网络 kills it. | Link dies at the worst time. |
| **D3** | **No containerization** — no `Dockerfile`, no `.dockerignore`, no CI workflow, no `.streamlit/config.toml`. | Cannot deploy reproducibly anywhere. |
| **D4** | **Data/model provisioning undefined for cloud** — 400 MB datasets + 1.7 MB models are excluded from git, so a fresh clone **cannot start** without a documented bootstrap step. | Any PaaS deploy fails on first boot. |
| **D5** | **Windows-only deploy scripts** (`deploy/*.ps1`). | Non-portable to Linux hosts. |

### P2 — Correctness / robustness

| ID | Problem | Impact |
|---|---|---|
| **R1** | **README says "36 tests"; actual is 42.** Also `README:31` says `pytest smoke tests (36)`. | Documentation drift — reviewer catches it. |
| **R2** | **Global Python env is polluted** — `pip check` reports conflicts from unrelated pre-installed packages (`rasa`, `langchain`, `google-adk`, `rasa→dask==2022.10.2` vs installed `2024.8.0`). Not caused by our `requirements.txt`, but it can silently break a fresh run. | Reproducibility risk; the known stale-`dask` LightGBM failure. |
| **R3** | **`requirements.txt` has no upper pins and no lockfile.** | Future `pip install` may pull breaking versions. |
| **R4** | **Python 3.9.13** (3.9 EOL Oct 2025). | Security/support risk; some hosts default to 3.11/3.12 — untested there. |
| **R5** | **ACL-locked `pytest-195` temp dir** causes a cosmetic `atexit` `PermissionError` (exit code still 0). | Noisy output; can confuse an automated grader. |
| **R6** | **Disk-fill recurrence risk**: any test that copies the 400 MB datasets per-test will refill C:. Mitigated in Phase 0 (module-scoped fixture → 0.39 GB), but no guardrail exists. | CI/local runs could fail with `os error 112`. |

### P3 — Product / presentation

| ID | Problem | Impact |
|---|---|---|
| **G1** | GitHub repo has no topic/description polish, no live badge, no screenshots, no GIF of the workflow. | First impression is thin for an assessment. |
| **G2** | README has no "Results at a glance" hero, no architecture diagram image, no CI status badge. | Hard to scan quickly. |
| **G3** | Dashboard is empty on a fresh deploy (`analysis_history.json` is git-ignored) — a reviewer sees the empty state first. | Looks unfinished unless primed. |
| **G4** | No `LICENSE`, no `CONTRIBUTING`, no issue/PR templates. | Missing open-source hygiene. |
| **G5** | Notebooks (`notebooks/*.ipynb`) duplicate training logic but are not referenced in README. | Orphaned-looking artifacts. |

---

## 9. Proposed UI improvements (Phase 1+, do NOT apply yet)

1. **Prime the empty state** — one-click "Load sample analysis" that runs a real
   analysis on the bundled `data/` (still real metrics, never fabricated) so a
   fresh reviewer immediately sees populated dashboards.
2. **Add a `LICENSE` + README hero** — badges (tests, Python version, Streamlit),
   architecture diagram, 2–3 screenshots/GIF.
3. **README corrections** — fix test count (42), add "Results at a glance" table,
   add "Deploy in 5 minutes", reference notebooks.
4. **`.streamlit/config.toml`** — pinned theme, `gatherUsageStats=false`, headless,
   max upload size raised above 200 MB (or document `data/` mode as canonical).
5. **Responsive polish** — verify sidebar/stepper at 1280 px (assessment screenshots).
6. **Accessibility pass** — contrast on pills, focus states, keyboard nav through stepper.
7. **Consistent empty/loading/error states** across all three pages.

*Constraint: no redesign of information architecture; no removal of existing features.*

---

## 10. Proposed deployment architecture (Phase 2+)

### Option A — Streamlit Community Cloud (recommended, free)
- Connects to the GitHub repo; native Streamlit support; free HTTPS URL.
- **Requires:** a build-time bootstrap that fetches/provisions the 400 MB datasets
  and either fetches or re-trains the 1.7 MB models.
- **Constraint:** datasets cannot be committed. Options: Kaggle API download at
  build, or a documented one-time `python train.py` on a persistent disk.
- **Risk:** build timeout on 400 MB download; cold-start latency.

### Option B — Hugging Face Spaces (free)
- `sdk: streamlit`, supports Git-LFS for large files and persistent storage.
- **Constraint:** same dataset/model provisioning problem; committing datasets
  violates the "never commit datasets" rule unless stored as external link.
- **Benefit:** can host the model artifacts as a versioned artifact instead of git.

### Option C — Docker + PaaS (Render / Railway / Fly.io) — *most production-like*
- `Dockerfile` (python:3.11-slim + `pip install -r requirements.txt`).
- **Persistent volume** mounted at `data/` + `models/` so provisioning happens once.
- `healthcheck` endpoint already exists in `deploy/healthcheck.ps1` logic → port to
  a `/ _stcore/health` HTTP probe in the platform's health check config.
- **Cost:** paid after free tier; **Benefit:** full control, reproducible, portable.

### Option D — Stable URL without PaaS: Cloudflare **Named** Tunnel
- Requires a Cloudflare account + a domain (or `trycloudflare` named tunnel).
- Gives a **fixed** hostname that survives restarts — directly fixes D1/D2.
- **Does not** solve D3/D4 (still runs on your machine).

### Recommended target state
**Option C (Docker) + Option D (named tunnel)** for a permanent, verifiable URL,
with **Option A** as the zero-cost fallback. Provisioning contract:

```
first boot:  data/*.csv (400 MB) + models/* (1.7 MB) must exist
bootstrap:   python train.py        # if models absent (~2-4 min)
health:      GET /_stcore/health -> "ok"
```

---

## 11. GitHub presentation improvements (Phase 3)

1. README hero: badges (`tests: 42 passing`, `python 3.9+`, `streamlit`),
   one-paragraph pitch, architecture diagram, screenshots/GIF of the 5-step workflow.
2. Fix test count 36 → 42; add "Results at a glance" table.
3. Add `LICENSE` (MIT/Apache-2.0), `.github/` issue + PR templates.
4. Add CI workflow: `pytest` on push/PR (Linux, Python 3.9 + 3.11 matrix).
5. Repo settings: description, topics (`streamlit`, `lightgbm`, `catboost`,
   `supply-chain`, `demand-forecasting`), enable Pages if screenshots are added.
6. Ensure `reports/TEST_REPORT.md` and `reports/REVAMP_PLAN.md` are linked from README.
7. **Never** enable auto-deletion of branches; keep `backup/pre-revamp-47747d6`.

---

## 12. Risks & rollback

### Risks
| Risk | Likelihood | Mitigation |
|---|---|---|
| Revamp breaks a passing test | Medium | 42-test baseline captured in Phase 0; run `python -m pytest -q` before **and** after every change; require green before merge. |
| Accidental commit of datasets/models | Low | `.gitignore` verified; pre-commit check of `git diff --cached --name-only` (already used in Phase 0). |
| Loss of working state | Low | Backup tag + branch both pinned at `47747d6`; `main` untouched. |
| Model retraining triggered unintentionally | Low | UI never calls `train.py`; invariant documented in §3. |
| Disk refill (400 MB copies) | Medium | Module-scoped fixtures only; never per-test copies of full datasets. |
| Deployment URL changes again | High (Quick Tunnel) | Use a **named** tunnel or PaaS (§10) before re-submitting any link. |
| Dependency drift on fresh install | Medium | Add upper pins / lockfile (R3); CI matrix (§11.4). |

### Rollback instructions
```powershell
# 1. See where you are
git status; git log --oneline -3; git branch --show-current

# 2. Abandon revamp work entirely → return to known-good state
git checkout main                       # main still points at 47747d6 (untouched)
# main is identical to the backup tag; no reset needed.

# 3. If revamp commits were made on the revamp branch and you want them archived:
git branch backup/revamp-wip            # keep a pointer before discarding anything

# 4. HARD FALLBACK (only if main was ever moved — it should not be):
git checkout main
git reset --hard backup/pre-revamp-47747d6    # restores exact 47747d6
# ⚠ NEVER use --force on push. NEVER rewrite history. NEVER `git clean -fdx`
#    (it would delete data/ and models/, which are git-ignored and unrecoverable).

# 5. Verify restoration
git rev-parse HEAD                      # expect 47747d633a4a873af651e9047318af90816f5fb0
python -m pytest -q                     # expect 42 passed
```

**Guardrails (Phase 0 decisions, binding on later phases):**
- No `git push --force`, no history rewrite, no `git reset --hard` outside rollback.
- Never `git clean` — `data/` and `models/` are untracked and **irreplaceable**.
- Never delete `backup/pre-revamp-47747d6` or `main`.
- Never commit datasets, model binaries, venvs, secrets or `*.zip`.
- Never retrain models unless explicitly approved; never alter LightGBM/CatBoost.
- Never fabricate metrics or predictions.
- Never remove preprocessing, validation, inventory-risk or recommendation logic.

---

## 13. Proposed implementation sequence (awaiting approval)

**Phase 1 — Documentation & hygiene (low risk, no behavior change)**
1. Fix README test count 36 → 42; add results-at-a-glance; link new reports.
2. Add `LICENSE`, `.streamlit/config.toml`, architecture diagram + screenshots.
3. Port `deploy/*.ps1` logic to a portable `deploy/healthcheck.sh` + `start.sh`.
4. Verify: `python -m pytest -q` → 42 passing.

**Phase 2 — Reproducibility (low–medium risk)**
5. Pin/lock dependencies (`requirements.lock`), add `Dockerfile` + `.dockerignore`.
6. Add CI workflow running the 42 tests on push/PR.
7. Add dataset/model bootstrap script (documented provisioning contract).
8. Verify: tests green locally **and** in CI; container builds.

**Phase 3 — Permanent deployment (the actual goal)**
9. Choose Option C (Docker+PaaS) or A (Streamlit Community Cloud).
10. Provision `data/` + `models/` on the host; confirm `/_stcore/health` = `ok`.
11. Verify the public URL from outside the machine (HTTP 200 + rendered pages).
12. Update README with the permanent URL; keep old URL noted as retired.

**Phase 4 — Presentation polish**
13. README hero/badges/screenshots, repo settings, PR/issue templates.
14. Prime the dashboard empty state for first-time reviewers.
15. Final full verification: 42 tests + live URL + no PII/secrets in git.

**Stop condition:** run `python -m pytest -q` after every phase; any red test
blocks progression until fixed.

---

*Generated by Phase 0 (audit only). No application code, models, metrics or
deployment state were modified during this phase.*
