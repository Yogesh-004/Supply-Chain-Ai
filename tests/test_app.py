"""Streamlit application smoke tests.

- AppTest executes app.py end-to-end (requires trained models).
- headless startup check verifies `streamlit run` serves HTTP 200.
"""
import os
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

MODEL_FILES = ["demand_model.pkl", "delay_model.cbm", "delay_model_meta.json"]


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_app_renders_without_exception(root, models_dir, monkeypatch):
    missing = [f for f in MODEL_FILES if not (models_dir / f).exists()]
    if missing:
        pytest.skip(f"models not trained yet (missing {missing}); run: python train.py")
    monkeypatch.setenv("M5_MAX_SERIES", "40")  # keep the melt small and fast

    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(root / "app.py"), default_timeout=300)
    at.run()

    assert not at.exception, f"app crashed: {at.exception}"
    # page rendered its three sections
    titles = [s.value for s in at.subheader]
    assert any("demand" in t.lower() for t in titles)
    assert any("delay" in t.lower() for t in titles)
    assert any("inventory" in t.lower() for t in titles)
    assert len(at.selectbox) >= 2          # product + delay form dropdowns
    assert len(at.metric) >= 4             # header metrics + inventory metrics
    assert len(at.button) >= 1             # delay prediction submit button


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
        time.sleep(5)  # let the script body run so errors would surface in logs
    finally:
        proc.terminate()
        try:
            out, _ = proc.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
    assert "Traceback (most recent call last)" not in (out or ""), (
        f"streamlit logged a traceback:\n{out}")
