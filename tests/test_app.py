"""Streamlit UI smoke tests: dashboard, navigation, full workflow, headless startup.

The UI only ever displays real results, so these tests patch the analysis-history
file to a temp location and walk the actual workflow (no fabricated data).
"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = ["demand_model.pkl", "delay_model.cbm", "delay_model_meta.json"]


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _click(at, label):
    matches = [b for b in at.button if b.label == label]
    assert matches, f"button {label!r} not found; have {[b.label for b in at.button]}"
    matches[0].click()
    at.run()
    assert not at.exception, f"app crashed after clicking {label!r}: {at.exception}"


def _skip_if_untrained(models_dir):
    missing = [f for f in MODEL_FILES if not (models_dir / f).exists()]
    if missing:
        pytest.skip(f"models not trained yet (missing {missing}); run: python train.py")


@pytest.fixture()
def history_path(tmp_path, monkeypatch):
    """Isolate the persisted analysis history for this test."""
    from src.ui import resources
    p = tmp_path / "analysis_history.json"
    monkeypatch.setattr(resources, "HISTORY_PATH", p)
    return p


def _app(monkeypatch, timeout=600):
    monkeypatch.setenv("M5_MAX_SERIES", "40")  # small deterministic sample
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=timeout)


def test_dashboard_empty_state_without_history(root, history_path, monkeypatch):
    """Before any analysis: empty state + Start Analysis, zero fabricated metrics."""
    at = _app(monkeypatch)
    at.run()
    assert not at.exception, at.exception
    assert [b.label for b in at.button] == ["Start Analysis"]
    assert len(at.metric) == 0, "no metrics may be shown before an analysis exists"
    assert not history_path.exists()


def test_dashboard_navigation_and_technical_page(root, history_path, monkeypatch):
    at = _app(monkeypatch)
    at.run()
    assert not at.exception, at.exception
    at.radio[0].set_value("🔧 Technical Details")
    at.run()
    assert not at.exception, at.exception
    labels = [e.label for e in at.expander]
    assert any("Datasets" in l for l in labels)
    assert any("LightGBM" in l for l in labels)
    assert any("CatBoost" in l for l in labels)
    assert any("Inventory" in l for l in labels)
    assert any("metrics" in l for l in labels)
    assert any("Limitations" in l for l in labels)
    # real metrics rendered from reports/metrics.json
    assert any(m.label == "ROC-AUC" for m in at.metric)


def test_run_step_blocked_without_validation(root, history_path, monkeypatch):
    """Gating: the run step refuses to render its action when validation failed."""
    at = _app(monkeypatch)
    at.session_state["nav"] = "▶ New Analysis"
    at.session_state["wf"] = {
        "step": 4, "validation": {"passed": False, "sections": []},
        "results": None, "status": "idle", "error": None,
        "m5_dir": str(root / "data"), "dataco_path": str(root / "data" / "x.csv"),
    }
    at.run()
    assert not at.exception, at.exception
    labels = [b.label for b in at.button]
    assert "Run AI Analysis" not in labels
    assert any("Back to validation" in l for l in labels)


def test_full_workflow_end_to_end(root, models_dir, history_path, monkeypatch):
    """Upload → validate → run models → results → dashboard, with real outputs."""
    _skip_if_untrained(models_dir)
    at = _app(monkeypatch)

    # 0. dashboard (empty, because history is patched away)
    at.run()
    assert not at.exception, at.exception
    assert len(at.metric) == 0

    # 1. open workflow
    at.radio[0].set_value("▶ New Analysis")
    at.run()
    assert not at.exception, at.exception
    assert any("Get Started" in b.label for b in at.button)

    # 2. welcome → upload
    _click(at, "Get Started →")
    assert any(b.label == "Continue to validation →" for b in at.button)

    # 3. upload (data/ folder mode) → validation
    _click(at, "Continue to validation →")
    checks = [m.value for m in at.markdown if "sc-check" in (m.value or "")]
    assert len(checks) >= 15, "validation checks were not rendered"
    assert not any("sc-mark fail" in c for c in checks), "validation failed unexpectedly"

    # 4. validation → run step
    _click(at, "Continue to analysis →")
    assert any(b.label == "Run AI Analysis" for b in at.button)

    # 5. run the analysis (LightGBM + CatBoost inference)
    _click(at, "Run AI Analysis")
    assert any(s.value.startswith("Analysis completed") for s in at.success), \
        "analysis did not complete"

    # 6. results
    _click(at, "View results →")
    subheaders = [s.value for s in at.subheader]
    assert any("Demand forecast" in s for s in subheaders)
    assert any("delay risk" in s for s in subheaders)
    assert any("Inventory risk" in s for s in subheaders)
    metric_labels = [m.label for m in at.metric]
    assert "Total forecast units" in metric_labels
    assert "Mean delay probability" in metric_labels

    # 7. finish → dashboard now shows the real analysis
    _click(at, "Finish — back to Dashboard")
    dash_labels = [m.label for m in at.metric]
    assert "Total analyses" in dash_labels, "dashboard did not update after analysis"
    assert "Forecast, next 7 days" in dash_labels

    # history persisted on disk (real record, JSON-serializable)
    history = json.loads(history_path.read_text(encoding="utf-8"))
    assert len(history) == 1
    assert history[0]["status"] == "completed"
    assert len(history[0]["daily"]) == 7


def test_streamlit_headless_startup(root):
    port = _free_port()
    env = os.environ.copy()
    env["M5_MAX_SERIES"] = "40"
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(root / "app.py"),
         "--server.headless", "true", "--server.port", str(port),
         "--browser.gatherUsageStats", "false"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        cwd=str(root), env=env)
    try:
        url = f"http://127.0.0.1:{port}/"
        reachable = False
        deadline = time.time() + 60
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(url, timeout=2) as resp:
                    if resp.status == 200:
                        reachable = True
                        break
            except Exception:
                time.sleep(1)
        assert reachable, "streamlit did not answer HTTP 200 within 60s"
        time.sleep(5)
    finally:
        proc.terminate()
        try:
            out, _ = proc.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
    assert "Traceback (most recent call last)" not in (out or ""), \
        f"streamlit logged a traceback:\n{out}"
