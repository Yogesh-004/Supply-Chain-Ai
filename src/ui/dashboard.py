"""Landing dashboard: shows only real, previously-computed analysis results."""
import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui import resources as res
from src.ui import theme
from src.ui.workflow import start_new_analysis


def render():
    st.title("Dashboard")
    st.caption("Supply-chain intelligence · demand forecasting · shipment delay risk · "
               "inventory recommendations")

    latest = res.latest_analysis()
    history = res.get_history()

    # ------------------------------------------------------------------ empty
    if latest is None:
        theme.card("No analyses yet",
                   body="Nothing has been analysed on this machine, so there are no metrics "
                        "to show — this dashboard only displays real results.")
        st.markdown("")
        st.button("Start Analysis", type="primary", key="start_analysis",
                  use_container_width=False, on_click=start_new_analysis)
        st.caption("The guided workflow takes about a minute: upload → validate → run → results.")
        return

    # ------------------------------------------------------------- status row
    n_models = sum(res.models_status()[k]
                   for k in ("demand_model.pkl", "delay_model.cbm"))
    s1, s2, s3 = st.columns(3)
    s1.metric("Total analyses", f"{len(history)}", delta="all completed")
    ts = latest["ts"].replace("T", " ")
    s2.metric("Last analysis", ts, delta=latest["status"], delta_color="normal")
    s3.metric("Trained models", f"{n_models}/2")

    st.markdown("**Latest analysis summary**")
    theme.card(body=f"Completed {ts} — {latest['series']} product/store series forecast "
                    f"({latest['sample']['m5_rows']:,} M5 rows) and "
                    f"{latest['sample']['dataco_rows']:,} shipments scored. Scenario: stock "
                    f"{latest['assumptions']['current_stock']:.0f} units/product, lead time "
                    f"{latest['assumptions']['lead_time_days']} d, safety "
                    f"{latest['assumptions']['safety_days']} d.")

    metrics = res.get_metrics()

    # ------------------------------------------------------ demand summary
    st.subheader("Demand forecasting summary")
    m1, m2, m3 = st.columns(3)
    m1.metric("Forecast, next 7 days", f"{latest['forecast_total_7d']:,.0f}")
    m2.metric("Average daily units", f"{latest['daily_avg']:,.1f}")
    m3.metric("Top product", latest["top_product"])
    daily = pd.DataFrame(latest["daily"], columns=["date", "forecast_units"])
    daily["date"] = pd.to_datetime(daily["date"])
    st.plotly_chart(px.line(daily, x="date", y="forecast_units", markers=True,
                            title="Aggregate demand forecast (last analysis)"),
                    use_container_width=True)
    if metrics and "demand_forecasting" in metrics:
        dm = metrics["demand_forecasting"]
        st.caption(f"LightGBM holdout evaluation: MAE {dm['MAE']:.3f} · "
                   f"RMSE {dm['RMSE']:.3f} · WAPE {dm['WAPE']:.1%}")

    # --------------------------------------------------------- delay summary
    st.subheader("Shipment delay risk summary")
    k1, k2, k3 = st.columns(3)
    k1.metric("Mean delay probability", f"{latest['delay_mean']:.1%}")
    k2.metric("High-risk share (≥50%)", f"{latest['delay_high_share']:.1%}")
    k3.metric("Shipments scored", f"{latest['sample']['dataco_rows']:,}")
    buckets = pd.DataFrame({"risk band": latest["delay_bucket_labels"],
                            "shipments": latest["delay_buckets"]})
    st.plotly_chart(px.bar(buckets, x="risk band", y="shipments",
                           title="Predicted delay risk distribution (last analysis)"),
                    use_container_width=True)
    if metrics and "shipment_delay" in metrics:
        sm = metrics["shipment_delay"]
        st.caption(f"CatBoost holdout evaluation: precision {sm['precision']:.3f} · "
                   f"recall {sm['recall']:.3f} · F1 {sm['f1']:.3f} · "
                   f"ROC-AUC {sm['roc_auc']:.3f}")

    # ------------------------------------------------------ inventory summary
    st.subheader("Inventory risk summary")
    counts = latest["inventory_counts"]
    i1, i2, i3 = st.columns(3)
    i1.metric("Healthy", counts.get("HEALTHY", 0))
    i2.metric("Reorder", counts.get("REORDER", 0))
    i3.metric("High risk", counts.get("HIGH RISK", 0))
    if latest["recommendations"]:
        st.markdown("**Recommended actions**")
        for rec in latest["recommendations"]:
            st.markdown(f"- {rec}")

    # ------------------------------------------------------------ history
    st.subheader("Recent analyses")
    cols = ["ts", "status", "series", "forecast_total_7d", "delay_mean", "delay_high_share"]
    hist = pd.DataFrame(history)[cols].head(5).rename(columns={
        "ts": "Completed at", "status": "Status", "series": "Series",
        "forecast_total_7d": "7-day forecast", "delay_mean": "Mean delay prob.",
        "delay_high_share": "High-risk share"})
    st.dataframe(hist, use_container_width=True, hide_index=True)

    st.markdown("")
    st.button("▶ Start New Analysis", type="primary", key="start_new_analysis",
              use_container_width=True, on_click=start_new_analysis)
