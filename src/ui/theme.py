"""Shared enterprise design system: CSS + small UI helpers (no business logic)."""
import streamlit as st

CSS = """
:root{
  --sc-primary:#12457B; --sc-primary-dark:#0E3762; --sc-bg:#F4F6F9;
  --sc-card:#FFFFFF; --sc-border:#E1E6ED; --sc-text:#1F2A37; --sc-muted:#66788A;
  --sc-ok:#147D64; --sc-ok-bg:#E7F4EF; --sc-warn:#B45309; --sc-warn-bg:#FDF3E3;
  --sc-bad:#B42318; --sc-bad-bg:#FCECEA;
}
html, body, [class*="css"]{ font-family:"Inter","Segoe UI",Roboto,Helvetica,Arial,sans-serif; }
.stApp{ background:var(--sc-bg); color:var(--sc-text); }
#MainMenu, footer{ visibility:hidden; }
header[data-testid="stHeader"]{ background:transparent; }

h1,h2,h3{ color:var(--sc-primary); font-weight:700; letter-spacing:-.015em; }
h1{ font-size:1.9rem !important; } h2{ font-size:1.35rem !important; } h3{ font-size:1.08rem !important; }
p,li,label,input{ font-size:.95rem !important; color:var(--sc-text); }

/* sidebar */
[data-testid="stSidebar"]{
  background:var(--sc-primary-dark) !important; border-right:1px solid #0A2C4D;
}
[data-testid="stSidebar"] label{ color:#E8EEF5 !important; font-weight:600; font-size:.95rem; }
[data-testid="stSidebar"] [data-testid="stRadio"] > div{ gap:.35rem; }
[data-testid="stSidebar"] [data-testid="stRadio"] input:checked + div{
  background:rgba(255,255,255,.16) !important; color:#FFFFFF !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] input:checked + div p{ color:#FFFFFF !important; }
[data-testid="stSidebar"] p{ color:#B9C9DA !important; font-size:.8rem !important; }
.sc-brand{ color:#fff; font-size:1.25rem; font-weight:800; letter-spacing:-.01em; }
.sc-brand-sub{ color:#9FB6CC; font-size:.78rem; margin-bottom:1.1rem; }
.sc-side-note{ border-top:1px solid rgba(255,255,255,.14); margin-top:1rem; padding-top:.8rem; }

/* cards */
.sc-card{
  background:var(--sc-card); border:1px solid var(--sc-border);
  border-radius:12px; padding:18px 20px; margin:.35rem 0 1rem 0;
  box-shadow:0 1px 2px rgba(16,24,40,.04);
}
.sc-card-title{ font-weight:700; color:var(--sc-primary); font-size:1.02rem; margin-bottom:.35rem; }
.sc-card-sub{ color:var(--sc-muted); font-size:.86rem; line-height:1.45; }
.sc-grid{ display:flex; gap:14px; flex-wrap:wrap; }
.sc-grid > div{ flex:1; min-width:220px; }

/* metric cards (st.metric) */
[data-testid="stMetric"]{
  background:var(--sc-card); border:1px solid var(--sc-border);
  border-radius:12px; padding:14px 16px; box-shadow:0 1px 2px rgba(16,24,40,.04);
}
[data-testid="stMetricLabel"]{ color:var(--sc-muted); font-size:.8rem; text-transform:uppercase;
  letter-spacing:.04em; font-weight:600; }
[data-testid="stMetricValue"]{ color:var(--sc-primary); font-size:1.55rem; font-weight:700; }
[data-testid="stMetricDelta"]{ font-size:.82rem; }

/* pills */
.sc-pill{ display:inline-block; padding:3px 11px; border-radius:999px;
  font-size:.76rem; font-weight:700; letter-spacing:.02em; }
.sc-pill.ok{ background:var(--sc-ok-bg); color:var(--sc-ok); }
.sc-pill.warn{ background:var(--sc-warn-bg); color:var(--sc-warn); }
.sc-pill.bad{ background:var(--sc-bad-bg); color:var(--sc-bad); }
.sc-pill.neutral{ background:#EAF0F6; color:var(--sc-primary); }

/* step indicator */
.sc-steps{ display:flex; align-items:center; margin:.4rem 0 1.3rem 0; }
.sc-step{ display:flex; align-items:center; gap:7px; }
.sc-dot{ width:26px; height:26px; border-radius:50%; display:flex; align-items:center;
  justify-content:center; font-size:.76rem; font-weight:700;
  background:#E4E9F0; color:var(--sc-muted); }
.sc-step.active .sc-dot{ background:var(--sc-primary); color:#fff; }
.sc-step.done .sc-dot{ background:var(--sc-ok); color:#fff; }
.sc-lbl{ font-size:.8rem; color:var(--sc-muted); font-weight:600; white-space:nowrap; }
.sc-step.active .sc-lbl{ color:var(--sc-primary); }
.sc-step.done .sc-lbl{ color:var(--sc-ok); }
.sc-line{ flex:1; height:2px; background:#E4E9F0; margin:0 10px; min-width:14px; }
.sc-step.done + .sc-line{ background:var(--sc-ok); }

/* buttons */
div[data-testid="stButton"] button{
  border-radius:9px; font-weight:600; border:1px solid var(--sc-border);
  transition:filter .15s ease; }
div[data-testid="stButton"] button:hover{ filter:brightness(.97);
  border-color:var(--sc-primary); color:var(--sc-primary); }
div[data-testid="stButton"] button[kind="primary"], button[kind="primary"]{
  background:var(--sc-primary) !important; border-color:var(--sc-primary) !important;
  color:#fff !important; }
div[data-testid="stButton"] button[kind="primary"]:hover{ background:var(--sc-primary-dark) !important;
  color:#fff !important; }

/* validation check rows */
.sc-check{ display:flex; gap:10px; align-items:flex-start; padding:9px 12px;
  border:1px solid var(--sc-border); border-radius:9px; background:#fff; margin-bottom:7px; }
.sc-check .sc-mark{ font-weight:800; font-size:.95rem; line-height:1.4; }
.sc-check .sc-name{ font-weight:650; font-size:.88rem; }
.sc-check .sc-detail{ color:var(--sc-muted); font-size:.8rem; }
.sc-check.pass{ border-left:4px solid var(--sc-ok); }
.sc-check.fail{ border-left:4px solid var(--sc-bad); }
.sc-mark.pass{ color:var(--sc-ok); } .sc-mark.fail{ color:var(--sc-bad); }

/* dataframes */
[data-testid="stDataFrame"]{ border-radius:10px; }
.sc-caption{ color:var(--sc-muted); font-size:.8rem; }
.sc-callout{ background:#EAF0F6; border:1px solid #D3DFEC; border-radius:10px;
  padding:12px 14px; font-size:.9rem; color:var(--sc-primary); margin:.4rem 0 1rem 0; }
"""

STEPS = ["Welcome", "Upload Datasets", "Validate Data", "Run AI Analysis", "Results"]


def apply_css():
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def stepper(current):
    """Sequential progress indicator; `current` is 1-based."""
    parts = ['<div class="sc-steps">']
    for i, name in enumerate(STEPS, 1):
        cls = "done" if i < current else ("active" if i == current else "pending")
        mark = "✓" if i < current else str(i)
        parts.append(f'<div class="sc-step {cls}"><span class="sc-dot">{mark}</span>'
                     f'<span class="sc-lbl">{name}</span></div>')
        if i < len(STEPS):
            parts.append('<div class="sc-line"></div>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def card(title="", body="", sub=""):
    html = ['<div class="sc-card">']
    if title:
        html.append(f'<div class="sc-card-title">{title}</div>')
    if sub:
        html.append(f'<div class="sc-card-sub">{sub}</div>')
    if body:
        html.append(f'<div class="sc-card-sub" style="margin-top:6px">{body}</div>')
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def check_rows(checks):
    for c in checks:
        state = "pass" if c["passed"] else "fail"
        mark = "✓" if c["passed"] else "✕"
        st.markdown(
            f'<div class="sc-check {state}">'
            f'<span class="sc-mark {state}">{mark}</span>'
            f'<span><span class="sc-name">{c["name"]}</span><br>'
            f'<span class="sc-detail">{c["detail"]}</span></span></div>',
            unsafe_allow_html=True)


def pill(text, kind="neutral"):
    return f'<span class="sc-pill {kind}">{text}</span>'


def status_pill(text):
    t = (text or "").lower()
    if "complete" in t or "success" in t or "pass" in t:
        kind = "ok"
    elif "fail" in t or "error" in t:
        kind = "bad"
    elif "run" in t:
        kind = "warn"
    else:
        kind = "neutral"
    return pill(text, kind)
