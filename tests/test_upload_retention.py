"""Deployment health: upload retention across workflow navigation.

AppTest cannot drive st.file_uploader, so this test stages files into the
upload directory exactly the way src/ui/workflow.py::continue_next() does, then
walks the workflow asserting:

  * staged files survive navigation (nothing deletes them),
  * the selected source paths survive Back/Next across steps 3-4-5,
  * validation and the analysis actually run against the STAGED sources,
  * step 2 gating refuses to proceed with an empty upload (no silent fallback),
  * staging never happens inside the git repository.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

from src.ui import resources as res

MODEL_FILES = ["demand_model.pkl", "delay_model.cbm", "delay_model_meta.json"]
ROOT = Path(__file__).resolve().parents[1]


def _app(monkeypatch, timeout=600):
    monkeypatch.setenv("M5_MAX_SERIES", "40")
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=timeout)


def _click(at, label):
    matches = [b for b in at.button if b.label == label]
    assert matches, f"button {label!r} not found; have {[b.label for b in at.button]}"
    matches[0].click()
    at.run()
    assert not at.exception, f"crash after {label!r}: {at.exception}"


def _disabled(at, label):
    """Assert a button exists but is disabled (gating must not be bypassable)."""
    matches = [b for b in at.button if b.label == label]
    assert matches, f"button {label!r} not found; have {[b.label for b in at.button]}"
    return matches[0].disabled


@pytest.fixture(scope="module")
def staged_uploads(tmp_path_factory):
    """Stage M5 + DataCo into the upload dir the way continue_next() does.

    Module-scoped on purpose: the four source CSVs total ~400 MB, so copying
    them once per session instead of once per test keeps the pytest temp dir
    (on C:) from filling the disk.
    """
    upload_root = tmp_path_factory.mktemp("supplychain_ai_uploads")
    m5_dir = upload_root / "m5"
    m5_dir.mkdir(parents=True, exist_ok=True)
    for name in res.M5_FILES:
        shutil.copy2(res.DATA / name, m5_dir / name)
    shutil.copy2(res.DATA / res.DATACO_FILE, upload_root / res.DATACO_FILE)

    # module-scoped monkeypatch (function-scoped monkeypatch cannot be used here)
    mp = pytest.MonkeyPatch()
    mp.setattr(res, "UPLOAD_DIR", upload_root)
    mp.setattr(res, "HISTORY_PATH", upload_root / "history.json")
    yield {"m5_dir": str(m5_dir),
           "dataco_path": str(upload_root / res.DATACO_FILE),
           "upload_root": upload_root}
    mp.undo()


def _state_for(staged, step=3):
    """Workflow state as it looks just after a successful upload+continue."""
    return {"step": step, "validation": None, "results": None,
            "status": "idle", "error": None,
            "m5_dir": staged["m5_dir"], "dataco_path": staged["dataco_path"]}


def test_staged_upload_files_exist(staged_uploads):
    """Files written to the staging dir are real and complete."""
    for name in res.M5_FILES:
        p = Path(staged_uploads["m5_dir"]) / name
        assert p.exists() and p.stat().st_size > 0, f"missing staged {name}"
    dc = Path(staged_uploads["dataco_path"])
    assert dc.exists() and dc.stat().st_size > 0
    assert dc.name == res.DATACO_FILE


def test_validation_and_analysis_use_staged_sources(staged_uploads, monkeypatch):
    """The staged (uploaded) files, not data/, must back validation + analysis."""
    if any(not (ROOT / "models" / f).exists() for f in MODEL_FILES):
        pytest.skip("models not trained")

    at = _app(monkeypatch)
    at.session_state["nav"] = "▶ New Analysis"
    at.session_state["wf"] = _state_for(staged_uploads, step=3)
    at.run()
    assert not at.exception, at.exception

    # validation ran against the staged M5 dir (it is NOT the repo data/ dir)
    wf = at.session_state["wf"]
    assert wf["m5_dir"] != str(res.DATA), "test did not use staged sources"
    assert Path(wf["m5_dir"]).exists()
    checks = [m.value for m in at.markdown if "sc-check" in (m.value or "")]
    assert len(checks) >= 15, "validation did not run"
    assert not any("sc-mark fail" in c for c in checks), \
        f"staged uploads failed validation: {[c for c in checks if 'fail' in c]}"
    assert wf["validation"]["passed"] is True
    assert wf["m5_dir"] == staged_uploads["m5_dir"]
    assert wf["dataco_path"] == staged_uploads["dataco_path"]

    # 3 -> 4 -> 3 -> 4: Back/Next must not clobber the chosen sources
    _click(at, "Continue to analysis →")
    assert at.session_state["wf"]["step"] == 4
    _click(at, "← Back")
    assert at.session_state["wf"]["step"] == 3
    assert at.session_state["wf"]["validation"]["passed"] is True, \
        "validation results lost on Back navigation"
    _click(at, "Continue to analysis →")
    wf = at.session_state["wf"]
    assert wf["m5_dir"] == staged_uploads["m5_dir"], "M5 source path lost"
    assert wf["dataco_path"] == staged_uploads["dataco_path"], "DataCo source lost"

    # the analysis really runs from those staged files
    _click(at, "Run AI Analysis")
    assert any(s.value.startswith("Analysis completed") for s in at.success), \
        "analysis did not complete from staged uploads"
    assert at.session_state["wf"]["results"] is not None
    assert at.session_state["wf"]["m5_dir"] == staged_uploads["m5_dir"], \
        "source path lost after the run"

    # staged files still on disk after all navigation
    for name in res.M5_FILES:
        p = Path(staged_uploads["m5_dir"]) / name
        assert p.exists() and p.stat().st_size > 0, f"staged {name} disappeared"


def test_results_survive_navigation_to_dashboard_and_back(staged_uploads, monkeypatch):
    """Completed results persist across page switches (no retraining on return)."""
    if any(not (ROOT / "models" / f).exists() for f in MODEL_FILES):
        pytest.skip("models not trained")

    at = _app(monkeypatch)
    at.session_state["nav"] = "▶ New Analysis"
    at.session_state["wf"] = _state_for(staged_uploads, step=3)
    at.run()
    assert not at.exception, at.exception

    # validate first — step 4 is gated on a passing validation
    _click(at, "Continue to analysis →")
    assert at.session_state["wf"]["validation"]["passed"] is True
    _click(at, "Run AI Analysis")
    assert at.session_state["wf"]["results"] is not None

    # switch to Dashboard, then straight back to the workflow
    at.radio[0].set_value("📊 Dashboard")
    at.run()
    assert not at.exception, at.exception
    at.radio[0].set_value("▶ New Analysis")
    at.run()
    assert not at.exception, at.exception

    wf = at.session_state["wf"]
    assert wf["results"] is not None, "results lost after page navigation"
    assert wf["m5_dir"] == staged_uploads["m5_dir"], "source path lost on return"
    # step 4 now shows the completed state, not a fresh run prompt
    assert any(s.value.startswith("Analysis completed") for s in at.success), \
        "completed state not restored after navigation"


def test_step2_blocks_proceeding_with_empty_upload(staged_uploads, monkeypatch):
    """Upload mode with no files must disable Continue (no silent data/ fallback)."""
    at = _app(monkeypatch)
    at.session_state["nav"] = "▶ New Analysis"
    at.session_state["wf"] = _state_for(staged_uploads, step=2)
    at.session_state["m5_src"] = "Upload files"
    at.session_state["dc_src"] = "Upload file"
    at.run()
    assert not at.exception, at.exception

    assert _disabled(at, "Continue to validation →") is True, \
        "Continue was enabled despite no uploaded files being present"
    # and the source paths were NOT silently rewritten to data/
    assert at.session_state["wf"]["m5_dir"] == staged_uploads["m5_dir"]


def test_step4_with_null_validation_does_not_crash(staged_uploads, monkeypatch):
    """Regression: wf['validation'] is None (not missing) until validation runs.

    `wf.get("validation", {})` returns None when the key exists with a None
    value, so `.get("passed")` used to raise AttributeError and white-screen the
    whole workflow page. Step 4 must show the gate instead of crashing.
    """
    at = _app(monkeypatch)
    at.session_state["nav"] = "▶ New Analysis"
    at.session_state["wf"] = _state_for(staged_uploads, step=4)  # validation None
    at.run()
    assert not at.exception, f"workflow crashed: {at.exception}"
    assert any(b.label == "← Back to validation" for b in at.button), \
        "validation gate not shown"
    assert not any(b.label == "Run AI Analysis" for b in at.button), \
        "run action exposed without passing validation"


def test_uploads_are_staged_outside_the_repository(staged_uploads):
    """Staged uploads must never land inside the project (nor get committed)."""
    upload_root = res.UPLOAD_DIR.resolve()
    repo = ROOT.resolve()
    assert upload_root != repo and repo not in upload_root.parents, \
        f"uploads stage inside the repo: {upload_root}"

    out = subprocess.run(["git", "status", "--porcelain"], cwd=str(ROOT),
                         capture_output=True, text=True, encoding="utf-8")
    assert "supplychain_ai_uploads" not in out.stdout, \
        "staged uploads appear as untracked git content"
    assert "supplychain_ai_uploads" not in subprocess.run(
        ["git", "ls-files"], cwd=str(ROOT), capture_output=True,
        text=True, encoding="utf-8").stdout, "staged uploads are tracked by git"
