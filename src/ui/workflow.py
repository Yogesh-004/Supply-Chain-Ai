"""Guided analysis workflow: 5 sequential steps with gating and preserved state."""
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analysis import run_analysis
from src.delay_prediction import CATEGORICAL, FEATURES
from src.demand_forecasting import forecast_next_days
from src.inventory_risk import assess_inventory
from src.recommendations import make_recommendation
from src.ui import resources as res
from src.ui import theme

STATE_KEY = "wf"

NUMERIC_INPUTS = {
    "Days for shipment (scheduled)": dict(min_value=1, max_value=30, value=4, step=1),
    "Order Item Discount Rate": dict(min_value=0.0, max_value=0.5, value=0.05, step=0.01),
    "Order Item Discount": dict(min_value=0.0, max_value=500.0, value=10.0, step=1.0),
    "Order Item Quantity": dict(min_value=1, max_value=20, value=1, step=1),
    "Order Item Product Price": dict(min_value=0.0, max_value=2000.0, value=99.0, step=1.0),
    "Order Item Total": dict(min_value=0.0, max_value=10000.0, value=150.0, step=1.0),
}
DOW_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# --------------------------------------------------------------------------- #
# State helpers
# --------------------------------------------------------------------------- #
def fresh_state():
    return {"step": 1, "validation": None, "results": None,
            "status": "idle", "error": None, "m5_dir": str(res.DATA),
            "dataco_path": str(res.DATA / res.DATACO_FILE)}


def get_state():
    if STATE_KEY not in st.session_state:
        st.session_state[STATE_KEY] = fresh_state()
    return st.session_state[STATE_KEY]


def start_new_analysis():
    """Reset the workflow (use as an on_click callback — may set widget keys)."""
    st.session_state[STATE_KEY] = fresh_state()
    st.session_state["nav"] = "▶ New Analysis"


def go_dashboard():
    """on_click callback: widget keys may be set before the script body runs."""
    st.session_state["nav"] = "📊 Dashboard"


def goto(step):
    st.session_state[STATE_KEY]["step"] = step
    st.rerun()


def build_history_entry(result):
    """Persist a compact record of a real analysis run."""
    d, dl, inv = result["demand"], result["delay"], result["inventory"]
    daily = [[row.date.strftime("%Y-%m-%d"), float(row.forecast_units)]
             for row in d["daily"].itertuples()]
    by_mode = json.loads(dl["by_mode"].to_json(orient="records"))
    return {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "status": "completed",
        "sample": result["sample"],
        "assumptions": result["assumptions"],
        "series": d["series"],
        "forecast_total_7d": d["total_7d"],
        "daily_avg": d["daily_avg"],
        "daily": daily,
        "top_product": d["top_product"],
        "delay_mean": dl["mean_probability"],
        "delay_high_share": dl["high_risk_share"],
        "delay_buckets": dl["buckets"],
        "delay_bucket_labels": dl["bucket_labels"],
        "delay_by_mode": by_mode,
        "inventory_counts": inv["status_counts"],
        "recommendations": inv["recommendations"][:5],
    }


# --------------------------------------------------------------------------- #
# Page entry
# --------------------------------------------------------------------------- #
def render():
    wf = get_state()
    st.title("Guided Analysis")
    st.caption("One purpose per step — upload, validate, run the models, then read the results. "
               "Your inputs and results are preserved while you move between steps.")
    theme.stepper(wf["step"])

    steps = {1: _step_welcome, 2: _step_upload, 3: _step_validate,
             4: _step_run, 5: _step_results}
    steps[wf["step"]](wf)


def _back_next(back_to, next_label=None, on_next=None, next_on_click=None,
               next_enabled=True, next_key="next"):
    left, right = st.columns([1, 3])
    if back_to is not None and left.button("← Back", key=f"back_{back_to}"):
        goto(back_to)
    if next_label:
        kwargs = dict(type="primary", key=next_key, disabled=not next_enabled,
                      use_container_width=True)
        if on_next is not None:
            if right.button(next_label, **kwargs):
                on_next()
        else:
            right.button(next_label, on_click=next_on_click, **kwargs)


# --------------------------------------------------------------------------- #
# Step 1 — Welcome
# --------------------------------------------------------------------------- #
def _step_welcome(wf):
    theme.card("Purpose of this workflow",
               body="Run the two trained supply-chain models on real data and turn their output "
                    "into demand forecasts, shipment-delay probabilities, inventory risk and "
                    "recommended actions — in five guided steps.")
    c1, c2, c3 = st.columns(3)
    with c1:
        theme.card("1 · Datasets", sub="M5 Walmart sales + DataCo Smart Supply Chain. "
                                       "Used from data/ or uploaded by you.")
    with c2:
        theme.card("2 · Validation", sub="Formats, required columns, missing values and "
                                         "model compatibility are checked before anything runs.")
    with c3:
        theme.card("3 · AI analysis", sub="LightGBM demand forecast, CatBoost delay "
                                          "probability, rule-based inventory risk.")
    st.markdown('<div class="sc-callout">You cannot continue until validation passes, and results '
                'only appear after the models have actually run.</div>',
                unsafe_allow_html=True)
    if st.button("Get Started →", type="primary", key="get_started"):
        goto(2)


# --------------------------------------------------------------------------- #
# Step 2 — Upload datasets
# --------------------------------------------------------------------------- #
def _file_status_table(files):
    rows = "".join(
        f"| `{f}` | {'✅ present' if p.exists() else '❌ missing'} |"
        for f, p in files)
    st.markdown("| File | Status |\n|---|---|" + rows)


def _step_upload(wf):
    theme.card("Upload datasets", sub="Point the workflow at the two required datasets. "
                                      "Files stay on this machine — nothing is sent anywhere.")
    m5_mode = st.radio("M5 sales dataset (demand forecasting)",
                       ["Use files in data/ folder", "Upload files"], key="m5_src",
                       horizontal=True)
    m5_ok, m5_dir = False, str(res.DATA)
    if m5_mode == "Use files in data/ folder":
        _file_status_table([(f, res.DATA / f) for f in res.M5_FILES])
        m5_ok = all((res.DATA / f).exists() for f in res.M5_FILES)
    else:
        cols = st.columns(3)
        uploads = [cols[i].file_uploader(f, type="csv", key=f"up_m5_{i}")
                   for i, f in enumerate(res.M5_FILES)]
        m5_ok = all(uploads)
        if m5_ok:
            m5_dir = str(res.UPLOAD_DIR / "m5")

    st.markdown("**DataCo shipment dataset (delay prediction)**")
    dc_mode = st.radio("DataCo shipment dataset",
                       ["Use file in data/ folder", "Upload file"], key="dc_src",
                       horizontal=True)
    dc_ok, dc_path = False, str(res.DATA / res.DATACO_FILE)
    if dc_mode == "Use files in data/ folder":
        _file_status_table([(res.DATACO_FILE, res.DATA / res.DATACO_FILE)])
        dc_ok = (res.DATA / res.DATACO_FILE).exists()
    else:
        dc_upload = st.file_uploader(res.DATACO_FILE, type="csv", key="up_dc")
        dc_ok = bool(dc_upload)
        if dc_ok:
            dc_path = str(res.UPLOAD_DIR / res.DATACO_FILE)

    ready = m5_ok and dc_ok
    if not ready:
        st.markdown('<div class="sc-pill bad">All required files must be available before '
                    'validation can run.</div>', unsafe_allow_html=True)

    def continue_next():
        if m5_mode == "Upload files" and m5_ok:
            dst = res.UPLOAD_DIR / "m5"
            dst.mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(res.M5_FILES):
                (dst / f).write_bytes(st.session_state[f"up_m5_{i}"].getvalue())
        if dc_mode == "Upload file" and dc_ok:
            res.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            (res.UPLOAD_DIR / res.DATACO_FILE).write_bytes(
                st.session_state["up_dc"].getvalue())
        wf["m5_dir"], wf["dataco_path"] = m5_dir, dc_path
        wf["validation"] = None  # sources changed → must re-validate
        goto(3)

    _back_next(back_to=1, next_label="Continue to validation →",
               on_next=continue_next, next_enabled=ready, next_key="to_validate")


# --------------------------------------------------------------------------- #
# Step 3 — Validate data
# --------------------------------------------------------------------------- #
def _step_validate(wf):
    if wf.get("validation") is None:
        theme.card("Validating datasets", sub="Reading schemas and checking quality…")
        with st.spinner("Validating M5, DataCo and model artifacts…"):
            from src.validation import validate_dataco, validate_m5, validate_models
            m5_loader = lambda p, ms: res.load_m5_cached(str(p), ms)  # noqa: E731
            dc_loader = lambda p: res.load_dataco_cached(str(p))  # noqa: E731
            m5_res = validate_m5(wf["m5_dir"], max_series=res.ui_max_series(),
                                 loader=m5_loader)
            dc_res = validate_dataco(wf["dataco_path"], model_features=FEATURES,
                                     loader=dc_loader)
            md_res = validate_models(res.MODELS)
            wf["validation"] = {
                "passed": m5_res["passed"] and dc_res["passed"] and md_res["passed"],
                "sections": [("M5 sales dataset", m5_res),
                             ("DataCo shipment dataset", dc_res),
                             ("Trained model artifacts", md_res)],
            }

    v = wf["validation"]
    total = sum(len(s[1]["checks"]) for s in v["sections"])
    passed = sum(1 for s in v["sections"] for c in s[1]["checks"] if c["passed"])
    if v["passed"]:
        st.markdown(theme.pill(f"All {total} checks passed", "ok"), unsafe_allow_html=True)
    else:
        st.markdown(theme.pill(f"{total - passed} of {total} checks failed", "bad"),
                    unsafe_allow_html=True)
        st.error("Validation failed — fix the reported issues (or re-select sources) "
                 "before running the analysis.")

    for title, res_doc in v["sections"]:
        st.markdown(f"**{title}**")
        theme.check_rows(res_doc["checks"])
        st.write("")

    def revalidate():
        wf["validation"] = None
        goto(3)

    def to_run():
        goto(4)

    if not v["passed"] and st.button("Re-run validation", key="revalidate"):
        revalidate()
    _back_next(back_to=2, next_label="Continue to analysis →", on_next=to_run,
               next_enabled=bool(v["passed"]), next_key="to_run")


# --------------------------------------------------------------------------- #
# Step 4 — Run AI analysis
# --------------------------------------------------------------------------- #
def _step_run(wf):
    if not wf.get("validation", {}).get("passed"):
        st.error("Validation has not passed yet.")
        if st.button("← Back to validation", key="guard_back"):
            goto(3)
        return

    results = wf.get("results")
    if results is None:
        theme.card("Ready to run",
                   body="LightGBM demand model + CatBoost delay model are loaded from `models/` "
                        "(no retraining). Inventory risk is computed by the rule engine below.")
        metrics = res.get_metrics()
        if metrics:
            st.caption(f"Last recorded evaluation — demand MAE "
                       f"{metrics['demand_forecasting']['MAE']:.3f} · delay ROC-AUC "
                       f"{metrics['shipment_delay']['roc_auc']:.3f}")

        st.markdown("**Analysis assumptions (scenario inputs)**")
        a1, a2, a3 = st.columns(3)
        stock = a1.number_input("Current stock per product (units)",
                                min_value=0, value=0, step=10, key="wf_stock",
                                help="Scenario input — enter your actual stock position; "
                                     "0 marks every product as needing stock.")
        lead_in = a2.number_input("Supplier lead time (days)",
                                  min_value=0, value=0, step=1, key="wf_lead",
                                  help="0 = use the median scheduled shipping days from "
                                       "the DataCo dataset (a real value).")
        safety = a3.number_input("Safety-stock days", min_value=0, value=3, step=1,
                                 key="wf_safety",
                                 help="Business rule: reorder point = demand × "
                                      "(lead time + safety days).")

        status_box = st.empty()

        def progress(msg):
            status_box.markdown(f'<div class="sc-callout">⏳ {msg}</div>',
                                unsafe_allow_html=True)

        if st.button("Run AI Analysis", type="primary", key="run_analysis",
                     use_container_width=True):
            wf["error"] = None
            try:
                sales = res.load_m5_cached(wf["m5_dir"], res.ui_max_series())
                shipments = res.load_dataco_cached(wf["dataco_path"])
                lead = int(shipments["Days for shipment (scheduled)"].median()) if lead_in == 0 \
                    else int(lead_in)
                result = run_analysis(
                    sales, shipments, res.get_demand_model(), res.get_delay_model(),
                    current_stock=stock, lead_time_days=lead, safety_days=safety,
                    progress=progress)
                result["assumptions"]["lead_time_used"] = lead
                wf["results"] = result
                wf["status"] = "done"
                res.append_history(build_history_entry(result))
                results = result  # render the result view in this same run
            except Exception as exc:  # noqa: BLE001 - surfaced to the user, blocks progress
                wf["status"] = "failed"
                wf["error"] = repr(exc)

    if wf.get("error"):
        st.error("Analysis failed — the workflow cannot continue.")
        st.code(wf["error"])
        if st.button("← Back to validation", key="err_back"):
            goto(3)
        return

    if results is not None:
        st.success(f"Analysis completed at {results['generated_at']} — "
                   f"{results['demand']['series']} product/store series forecast, "
                   f"{results['delay']['rows']:,} shipments scored.")
        _back_next(back_to=3, next_label="View results →", on_next=lambda: goto(5),
                   next_key="to_results")
    else:
        _back_next(back_to=3)


# --------------------------------------------------------------------------- #
# Step 5 — Results
# --------------------------------------------------------------------------- #
def _step_results(wf):
    r = wf.get("results")
    if r is None:
        st.warning("No results yet — run the analysis first.")
        if st.button("← Back to run step", key="no_results"):
            goto(4)
        return

    d, dl, inv = r["demand"], r["delay"], r["inventory"]
    metrics = res.get_metrics()
    st.markdown(theme.status_pill("Completed"), unsafe_allow_html=True)
    st.caption(f"Generated {r['generated_at']} · scenario: stock "
               f"{r['assumptions']['current_stock']:.0f} units/product · lead "
               f"{r['assumptions']['lead_time_days']} d · safety "
               f"{r['assumptions']['safety_days']} d")

    # --- demand ------------------------------------------------------------
    st.subheader("Demand forecast — next 7 days (LightGBM)")
    m1, m2, m3 = st.columns(3)
    m1.metric("Total forecast units", f"{d['total_7d']:,.0f}")
    m2.metric("Average per day", f"{d['daily_avg']:,.1f}")
    m3.metric("Top product", d["top_product"])
    chart = d["daily"].copy()
    st.plotly_chart(px.line(chart, x="date", y="forecast_units", markers=True,
                            title="Aggregate forecast, analysis sample"),
                    use_container_width=True)
    top = d["by_product"].head(10).rename(columns={"forecast_units": "forecast_7d"})
    st.dataframe(top, use_container_width=True, hide_index=True, width=None)
    if metrics:
        dm = metrics["demand_forecasting"]
        st.caption(f"Model evaluation (chronological holdout): MAE {dm['MAE']:.3f} · "
                   f"RMSE {dm['RMSE']:.3f} · WAPE {dm['WAPE']:.1%} · {dm['test_rows']:,} test rows")

    # --- delay -------------------------------------------------------------
    st.subheader("Shipment delay risk (CatBoost)")
    k1, k2, k3 = st.columns(3)
    k1.metric("Mean delay probability", f"{dl['mean_probability']:.1%}")
    k2.metric("High-risk share (≥50%)", f"{dl['high_risk_share']:.1%}")
    k3.metric("Shipments scored", f"{dl['rows']:,}")
    c1, c2 = st.columns(2)
    with c1:
        buckets = pd.DataFrame({"risk band": dl["bucket_labels"], "shipments": dl["buckets"]})
        st.plotly_chart(px.bar(buckets, x="risk band", y="shipments",
                               title="Predicted probability distribution"),
                        use_container_width=True)
    with c2:
        st.plotly_chart(px.bar(dl["by_mode"], x="mode", y="mean_probability",
                               title="Mean delay probability by shipping mode"),
                        use_container_width=True)
    with st.expander("10 highest-risk shipments in this sample"):
        st.dataframe(dl["top_risk"], use_container_width=True, hide_index=True)
    if metrics:
        sm = metrics["shipment_delay"]
        st.caption(f"Model evaluation (stratified holdout): precision {sm['precision']:.3f} · "
                   f"recall {sm['recall']:.3f} · F1 {sm['f1']:.3f} · ROC-AUC {sm['roc_auc']:.3f} · "
                   f"confusion matrix TN {sm['confusion_matrix']['tn']:,} / "
                   f"FP {sm['confusion_matrix']['fp']:,} / FN {sm['confusion_matrix']['fn']:,} / "
                   f"TP {sm['confusion_matrix']['tp']:,}")

    # --- inventory ---------------------------------------------------------
    st.subheader("Inventory risk & recommendations (rule engine)")
    s1, s2, s3 = st.columns(3)
    s1.metric("Healthy", inv["status_counts"].get("HEALTHY", 0))
    s2.metric("Reorder", inv["status_counts"].get("REORDER", 0))
    s3.metric("High risk", inv["status_counts"].get("HIGH RISK", 0))
    table = pd.DataFrame([{k: v for k, v in it.items() if k != "recommendations"}
                           for it in inv["items"]])
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.markdown("**Recommended actions**")
    for rec in inv["recommendations"]:
        st.markdown(f"- {rec}")

    # --- interactive follow-ups (previous dashboard tools) -----------------
    with st.expander("Interactive follow-up tools (original dashboard widgets)"):
        _interactive_tools(d["forecast"], dl["mean_probability"])

    _back_next(back_to=4, next_label="Finish — back to Dashboard",
               next_on_click=go_dashboard, next_key="finish")


def _interactive_tools(forecast, delay_probability):
    st.markdown("**Per-product forecast (from this analysis)**")
    products = sorted(forecast["product_id"].unique())
    sel = st.selectbox("Product", products, key="res_product")
    f = (forecast[forecast.product_id == sel]
         .groupby("date", as_index=False).forecast_units.sum())
    st.plotly_chart(px.line(f, x="date", y="forecast_units", markers=True,
                            title=f"7-day forecast — {sel}"),
                    use_container_width=True)

    st.markdown("**Predict a single shipment**")
    meta = res.get_delay_meta()
    levels = meta.get("levels", {})
    with st.form("shipment_form"):
        cols = st.columns(4)
        values = {}
        for i, feature in enumerate(FEATURES):
            with cols[i % 4]:
                if feature in NUMERIC_INPUTS:
                    values[feature] = st.number_input(feature, key=f"dt_{feature}",
                                                      **NUMERIC_INPUTS[feature])
                elif feature == "order_month":
                    values[feature] = st.selectbox("Order month", list(range(1, 13)),
                                                  index=5, key="dt_month")
                elif feature == "order_dow":
                    values[feature] = st.selectbox("Order weekday", DOW_LABELS,
                                                   index=0, key="dt_dow")
                elif feature in CATEGORICAL:
                    values[feature] = st.selectbox(
                        feature, levels.get(feature) or ["Unknown"], index=0,
                        key=f"dt_{feature}")
                else:  # pragma: no cover - defensive
                    values[feature] = st.number_input(feature, value=0.0,
                                                       key=f"dt_{feature}")
        submitted = st.form_submit_button("Predict shipment risk")
    if submitted:
        x = pd.DataFrame([values], columns=FEATURES)
        p = float(res.get_delay_model().predict_proba(x)[0, 1])
        st.metric("Predicted delay probability", f"{p:.1%}")
        st.warning("Higher risk — investigate shipment." if p >= .5
                   else "Lower predicted delay risk.")
        st.caption(f"Batch result for this analysis: mean probability "
                   f"{delay_probability:.1%}.")

    st.markdown("**Inventory calculator**")
    a, b, c = st.columns(3)
    stock = a.number_input("Current stock (units)", min_value=0, value=100, key="ic_stock")
    daily = b.number_input("Expected daily demand (units)", min_value=0.0, value=25.0,
                           key="ic_demand")
    lead = c.number_input("Supplier lead time (days)", min_value=0, value=4, key="ic_lead")
    inv = assess_inventory(stock, daily, lead)
    d1, d2, d3 = st.columns(3)
    d1.metric("Inventory status", inv["status"])
    d2.metric("Reorder point", inv["reorder_point"])
    d3.metric("Suggested replenishment", inv["suggested_replenishment"])
    for item in make_recommendation(inv, delay_probability):
        st.markdown(f"- {item}")
