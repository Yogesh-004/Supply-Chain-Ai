# Phase 3 — Permanent deployment evaluation

> **Status: PRE-FLIGHT ONLY. Nothing has been deployed. No URL is live.**
> Branch `revamp/permanent-deployment`. Compiled 2026-12-10 from primary sources
> (vendor documentation and APIs fetched on that date). Every number below is
> either *verified* (source cited) or explicitly marked *not verified* — nothing
> is assumed.

---

## 1. Scope and constraints applied

- Two datasets, two ML models. Inventory risk stays Python rules — **no third
  model**. The permanent demo URL stays marked ⏳ pending until externally
  verified.
- No retraining, no ML-logic changes, no UI redesign. `main` and the backup tag
  `backup/pre-revamp-47747d6` are untouched.
- **No paid resource is created in this phase.** §7 cost gate applies: cost is
  reported and approval is requested before anything is provisioned.
- No fabricated metrics, no fake screenshots, no invented download URLs.

---

## 2. Hosting evaluation (option A / B / C)

### 2.1 Measured requirement the host must satisfy

The application's own data-loading path was measured on the **deployment
platform** (Linux, Python 3.11, the pinned `pandas==2.2.2` / `numpy==1.26.4`),
running the project's real `src.preprocessing.load_m5` + `load_dataco`:

| Scenario | Rows loaded | Peak RSS |
|---|---|---|
| `max_series=1000` (the UI default, `M5_MAX_SERIES`) | 1,913,000 | **721 MB** |
| `max_series=250` (deliberately reduced) | 478,250 | **677 MB** |
| Windows reference run, `max_series=1000` | 1,913,000 | 650 MB |

Two consequences, both verified rather than assumed:

1. **≈721 MB is the real memory floor**, not an estimate.
2. Lowering `M5_MAX_SERIES` does **not** rescue a small host (677 MB at 250
   series). The peak is dominated by parsing `sales_train_validation.csv` /
   `sell_prices.csv`, which happens before sampling. **The sample-size setting
   cannot be used to fit a 512 MB host.**

Asset payload the host must be able to obtain: **401.7 MB** across 7 files
(4 datasets + 3 model artifacts), see §3.

### 2.2 Option A — Streamlit Community Cloud

| Criterion | Finding | Source |
|---|---|---|
| Free/paid | **Free** (no paid tier required to run) | docs.streamlit.io — *Manage your app* |
| Memory | 690 MB min – **2.7 GB max** → 721 MB fits with ~2.0 GB headroom | same (docs state "limits as of February 2024") |
| CPU / storage | 0.078–2 cores; **≤50 GB** storage | same |
| Sleep / cold start | **Hibernates after 12 h without traffic**; any viewer can wake it | same |
| URL stability | Stable `*.streamlit.app` URL across hibernation | same |
| Python | Debian 11; only non-EOL Python releases supported | *Status and limitations* |
| Secrets | `secrets.toml` UI (kept out of Git) | *Secrets management* |
| Docker | **Not supported.** Accepted inputs are `requirements.txt`, `packages.txt`, `conda` only — no Dockerfile, no custom start command, no build hook | *App dependencies* (page text) |

**Verdict: NOT VIABLE — hard blocker, not a preference.**
The container image and the fail-fast entrypoint cannot be used at all, and
there is **no pre-start hook** in which to run `deploy/provision.py`. The only
remaining way to get assets onto the host is to commit them, which is
impossible:

> "GitHub blocks files larger than 100 MiB." — docs.github.com, *About large
> files on GitHub*

Our files `data/sell_prices.csv` (**194 MiB**) and
`data/sales_train_validation.csv` (**114 MiB**) both exceed that hard limit.
(Git LFS would be required, and LFS bandwidth quotas make a 400 MB app
impractical.) Committing the datasets would also violate this project's own
rule that datasets/models are never tracked.

### 2.3 Option B — Docker on a PaaS

**Render** (docs fetched 2026-12-10, `render.com/pricing` + `render.com/docs/free`):

| Plan | Price | RAM | Fits 721 MB? |
|---|---|---|---|
| Free | **$0/mo** | **512 MB**, <1 CPU | **No** |
| Starter | $7/mo | **512 MB**, 1 CPU | **No** |
| Standard | **$25/mo** | **2 GB**, 1–2 CPU | Yes |

- Free tier **spins down after 15 minutes idle**; **no persistent disk** is
  available on Free (SSDs are billed at $0.25/GB/mo on paid instances).
- Native Dockerfile support, stable `*.onrender.com` URL.
- **Important:** paying the first $7 does **not** solve the memory problem —
  Render's first viable plan is **$25/mo**.

**Hugging Face Spaces** (`huggingface.co/docs/hub/spaces-overview`, `huggingface.co/pricing`, fetched 2026-12-10):

| Criterion | Finding |
|---|---|
| Hardware | Default **16 GB RAM, 2 CPU cores, 50 GB disk (non-persistent)** |
| CPU Basic | 2 vCPU / 16 GB — **free hourly cost** |
| Docker | **"creating a Space that runs on compute (Gradio or Docker) requires a paid plan"** → **PRO at $9/mo** |
| URL | Stable `*.hf.space` |

**Verdict for option B: viable on both, but both are paid.**

### 2.4 Option C — alternatives with a clear advantage

**Oracle Cloud Always Free** (`docs.oracle.com` — *Always Free Resources*, fetched 2026-12-10):

- Always Free Ampere A1: first **1,500 OCPU-hours + 9,000 GB-hours per month**,
  documented as equivalent to **2 OCPUs and 12 GB memory** for Always Free
  tenancies.
- **200 GB Always Free block volume** storage (min 47 GB boot volume) →
  the 401.7 MB of assets can be provisioned **once** and persist across restarts.
- "Always Free services are available for an unlimited period of time."
- Requires a credit/debit card with a verification hold; one account per person;
  **"Accounts left idle for 30 days or more may be deemed abandoned."**
- Cost: **$0**. Disadvantage: it is a raw VM — HTTPS/reverse proxy, firewall
  rules, updates and uptime are all ours to operate, and there is **no free
  stable hostname** (a domain or tunnel is needed for a clean URL).

**Verdict for option C: genuine clear advantage on RAM, persistent storage and
$0 cost, at the price of operations work and a heavier account setup.**

### 2.5 Rejected options

- **Render Free / Render Starter** — 512 MB < 721 MB measured peak, and the
  sample-size knob cannot close the gap (§2.1). Rejected with evidence.
- **Streamlit Community Cloud** — §2.2 hard blocker.
- **Serverless / scale-to-zero hosts (Cloud Run, Container Apps)** — every cold
  start would have to re-download 401.7 MB before the app can serve, inside the
  platform's startup timeout. Not evaluated further; rejected on design grounds.
- **Quick Tunnel / local machine** — dies with the PC; fails the requirement
  that the URL works when the user's machine is off.

---

## 3. Asset storage and provisioning

### 3.1 Redistribution terms — checked before any upload

| Asset | Terms found | Action |
|---|---|---|
| `DataCoSupplyChainDataset.csv` (91.5 MB) | **`CC0: Public Domain`** — read from the Kaggle dataset API (`licenseName`), source dataset also published on Mendeley | **Eligible for redistribution**; may be uploaded to private object storage |
| M5 files: `sales_train_validation.csv`, `calendar.csv`, `sell_prices.csv` (308 MB) | **No redistribution grant verified.** The Kaggle *competition* rules endpoint returned an empty document; competition datasets are governed by competition rules, which are not the same as an open license | **BLOCKER — not uploaded, not redistributed.** Per §3 this limitation is reported instead of guessing |

**Exact blocker:** until the M5 competition's redistribution terms are read and
confirmed (requires a Kaggle account and acceptance of the competition rules),
the three M5 files must not be placed on any third-party storage. No download
URL for them has been invented anywhere in this repo.

**Consequence for §5:** a fully external demo cannot be verified until either
(a) the M5 terms are confirmed to permit hosting, or (b) the operator supplies
the M5 files from their own Kaggle account into private storage under their own
terms.

### 3.2 Storage target

**Cloudflare R2** — `developers.cloudflare.com/r2/pricing` (page dated
2026-12-08): **10 GB free storage, no egress charges for any storage class.**

- Our 401.7 MB = **4.0% of the free tier → $0**, including downloads by the app.
- Private bucket; access via an R2 API token held **only** in the hosting
  platform's secret store. Nothing secret is written to Git.
- SHA-256 verification is already implemented and now exercised (§3.3).

### 3.3 SHA-256 verification — implemented and proven

`deploy/artifacts.manifest.json` (new) records `size` + `sha256` for all seven
assets, generated from the real local files:

```
data/sales_train_validation.csv   120,007,726   f368e66ed1dbecb4…
data/calendar.csv                    103,469   d12b5914ef03e666…
data/sell_prices.csv              203,395,785   9da3ad1f8b8ccacd…
data/DataCoSupplyChainDataset.csv  95,910,149   fa6d022ed437155e…
models/demand_model.pkl              680,598   77d77bea30fb274f…
models/delay_model.cbm             1,083,972   ba11f6a110b09f7f…
models/delay_model_meta.json           2,975   29d6fc61daa13526…
```

Three verifications were run:

1. `python deploy/provision.py --check --manifest deploy/artifacts.manifest.json`
   → `All 7 runtime assets present and valid`, exit 0.
2. **Same-size tamper test:** one byte flipped in `delay_model_meta.json`
   (size still 2,975) → `INVALID (sha256 804702f5c48e… != expected 29d6fc61daa…)`,
   exit 1. The hash check, not just the size check, catches corruption.
3. **Full pipeline against a stand-in artifact host** (local HTTP server, no
   cloud account): all 7 assets downloaded over HTTP, each reported
   `downloaded and verified`, container booted through the real
   `deploy/docker_entrypoint.py`, `GET /_stcore/health` → **`200` / `ok`**, and
   the downloaded CSVs were then loaded through the project's own
   `load_m5` / `load_dataco` successfully.

**The provisioning workflow is proven end-to-end.** What remains missing is
only a real artifact host and a real compute host — both require operator
accounts.

---

## 4. What was implemented in this phase (credential-free only)

§4 permits implementation only after a viable host is confirmed. A host is
**not yet confirmed** (it needs operator accounts and, for options B/C, paid
approval), so only host-independent preparation was done:

| Change | Why it was safe to do now |
|---|---|
| `requirements.txt` now installs `-r requirements.lock` first | Any GitHub-connected host installs from `requirements.txt`. Left as open ranges it resolved on Python 3.11 to **untested majors — measured: pandas 3.1.2, numpy 2.4.6, scikit-learn 1.9.1, streamlit 1.68.0, plotly 7.2.0, pytest 9.2.0**. With the pin, a dry-run on `python:3.11-slim` resolves to exactly the tested set (pandas 2.2.2, numpy 1.26.4, scikit-learn 1.5.0, streamlit 1.47.1, lightgbm 4.6.0, catboost 1.2.10, plotly 6.2.0, pytest 8.4.2, joblib 1.5.2) |
| `deploy/artifacts.manifest.json` | Host-independent, contains only public hashes, no secrets; consumed by the existing `provision.py` |

**Not yet implemented (blocked on §7 approval / operator accounts):**

1. A provision-then-boot mode for the entrypoint. Today provisioning is a
   deliberate separate step and the entrypoint only validates; a PaaS has no
   place to run that step, so a container-start provisioning path gated by an
   explicit env var (e.g. `SCAI_PROVISION_ON_BOOT=1`) is required.
2. Platform-side secret configuration (`SCAI_ARTIFACT_BASE_URL`,
   `SCAI_ARTIFACT_MANIFEST`, storage credentials) — platform secret store only,
   never Git.
3. Health-check configuration on the host against `/_stcore/health` (already
   implemented for Docker: `HEALTHCHECK` in `Dockerfile`).

---

## 5. Verification status — honest ledger

| §5 requirement | Status |
|---|---|
| Host builds and starts | **Not verified** — no host exists yet |
| All 7 assets validated | **Verified locally** (§3.3, incl. end-to-end HTTP download) |
| Health endpoint returns 200 | **Verified in-container** (`200` / `ok`, §3.3) — *not* verified from the public internet |
| Dashboard loads externally | **Not verified** |
| User completes a real analysis workflow | **Not verified** on any host |
| No fabricated metrics / default predictions | **Preserved** — no metrics or predictions were created or altered in this phase |
| URL works with the user's PC off | **Not verified** |
| Survives a restart | **Not verified** |

Nothing in this table has been reported as passing when it has not.

---

## 6. README / public artifacts

The README live-demo section remains **⏳ pending**. No URL, badge or
screenshot has been published, because §6 allows publication only *after*
external verification. Quick Tunnel URLs remain previews and are never listed as
demo links.

---

## 7. Cost gate — STOPPING FOR APPROVAL

No paid resource has been created. The options, with verified pricing:

| Path | Monthly cost | Billing model | Notes |
|---|---|---|---|
| **Oracle Cloud Always Free** | **$0** | Always Free allowance, unlimited time | Needs operator account + card; heaviest operations burden; no free stable hostname |
| **Hugging Face PRO** (Docker Space) | **$9** | Per month, per account | Cheapest paid path; 16 GB RAM / 50 GB disk; stable `*.hf.space` URL |
| **Render Standard** | **$25** | Per month, per instance | Native Dockerfile; first Render plan with enough RAM (Free and $7 Starter are both 512 MB) |
| Cloudflare R2 (assets) | **$0** | 10 GB free, no egress fees | 401.7 MB = 4% of free tier |
| Streamlit Community Cloud | $0 | — | **Rejected** (§2.2), so not a cost option |

**Alternatives to paying:** the Oracle Always Free path is the only verified
$0 option that satisfies the memory and persistent-storage requirements.

**Approval requested:** explicit choice of (a) the $0 Oracle path, (b) HF PRO at
$9/mo, or (c) Render at $25/mo — plus confirmation to create the associated
account.

---

## 8. Recommended next steps (exact, for the operator)

1. **Choose a host** from §7 and confirm approval for any paid cost.
2. **Create the account** for that host (plus a Cloudflare account if R2 is
   used for assets). For Oracle: register, complete the card verification, and
   note the 30-day-idle reclamation risk.
3. **Decide the M5 question** — read the M5 competition rules in your Kaggle
   account and confirm whether the three M5 files may be hosted. If not, the
   demo can only be provisioned with the CC0 DataCo dataset, and the M5-based
   demand workflow will be blocked on a public host. This is the one open
   blocker that cannot be resolved without you.
4. **Upload the CC0 DataCo dataset** to the private bucket (permitted), and the
   M5 files only once step 3 is confirmed.
5. **Provide the artifact base URL + manifest** to the host as secrets.
6. I then implement §4 (provision-on-boot, health check, secret wiring) and run
   the §5 checklist externally, publishing the README link only after it passes.

**No UI redesign is proposed or performed at any point in this plan.**
