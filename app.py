"""SupplyChain AI — entry point: sidebar navigation across three experiences.

1. 📊 Dashboard          — landing overview showing only real, completed analyses
2. ▶ New Analysis        — 5-step guided workflow (upload → validate → run → results)
3. 🔧 Technical Details  — datasets, architectures, metrics, limitations

ML backend lives in src/ (unchanged): LightGBM demand, CatBoost delay,
rule-based inventory risk. Nothing here trains or rewrites models.
"""
import streamlit as st

from src.ui import dashboard, technical, theme, workflow

st.set_page_config(page_title="SupplyChain AI", page_icon="📦", layout="wide",
                   initial_sidebar_state="expanded")
theme.apply_css()

PAGES = ["📊 Dashboard", "▶ New Analysis", "🔧 Technical Details"]

with st.sidebar:
    st.markdown('<div class="sc-brand">📦 SupplyChain AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sc-brand-sub">Supply-chain intelligence suite</div>',
                unsafe_allow_html=True)
    st.radio("Navigation", PAGES, key="nav", label_visibility="collapsed")
    st.markdown(
        '<div class="sc-side-note"><span style="color:#B9C9DA;font-size:.78rem">'
        'Datasets and model binaries stay on this machine and are never committed. '
        'Inventory risk is transparent business logic — not a third model.</span></div>',
        unsafe_allow_html=True)

page = st.session_state.get("nav", PAGES[0])
if page == "📊 Dashboard":
    dashboard.render()
elif page == "▶ New Analysis":
    workflow.render()
else:
    technical.render()
