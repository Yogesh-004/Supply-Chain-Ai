"""Validation tests for deploy/provision.py (asset bootstrap).

These run WITHOUT the datasets or model binaries: they exercise the bootstrap
logic itself against temporary directories and a local HTTP server, so they are
safe to run in CI and never touch the real data/ or models/ directories.
"""
import hashlib
import json
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import deploy.provision as provision

ASSETS = provision.ASSETS


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
@pytest.fixture()
def isolated_dirs(tmp_path, monkeypatch):
    """Redirect the real data/ and models/ dirs into a temp sandbox."""
    data = tmp_path / "data"
    models = tmp_path / "models"
    data.mkdir()
    models.mkdir()
    monkeypatch.setenv("SCAI_DATA_DIR", str(data))
    monkeypatch.setenv("SCAI_MODELS_DIR", str(models))
    monkeypatch.delenv("SCAI_ARTIFACT_BASE_URL", raising=False)
    monkeypatch.delenv("SCAI_ARTIFACT_MANIFEST", raising=False)
    return {"data": data, "models": models, "root": tmp_path}


def _fill(directories: dict, content: bytes = b"x") -> None:
    """Create every required asset with placeholder bytes."""
    for rel in ASSETS:
        dest = provision.dest_for(rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture()
def artifact_server(tmp_path):
    """Serve a fake artifact tree over HTTP on 127.0.0.1 (no internet used)."""
    tree = tmp_path / "artifacts"
    tree.mkdir(exist_ok=True)

    handler = partial(SimpleHTTPRequestHandler, directory=str(tree))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield {"base": base, "tree": tree}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _publish(tree: Path, payload: bytes) -> dict:
    """Write every asset into the served tree and return its manifest."""
    manifest = {}
    for rel in ASSETS:
        p = tree / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(payload)
        manifest[rel] = {"size": len(payload), "sha256": _sha(payload)}
    return manifest


# --------------------------------------------------------------------------- #
# 1. clear failure when nothing is available
# --------------------------------------------------------------------------- #
def test_check_fails_clearly_when_assets_missing(isolated_dirs, capsys):
    rc = provision.main(["--check"])
    out = capsys.readouterr()

    assert rc == 1, "unsatisfied assets must be a failing exit code"
    assert "SCAI_ARTIFACT_BASE_URL" in out.err, "must name the missing configuration"
    assert "kaggle.com" in out.err.lower(), "must offer the manual provisioning route"
    assert "train.py" in out.err, "must explain how to produce the models"
    assert "runtime assets are not satisfied" in out.err


def test_no_base_url_reports_actionable_error(isolated_dirs, capsys):
    """With assets absent and no source configured, never fail silently."""
    rc = provision.main([])
    out = capsys.readouterr()
    assert rc == 1
    assert "not set" in out.err or "SCAI_ARTIFACT_BASE_URL" in out.err


# --------------------------------------------------------------------------- #
# 2. valid local assets pass without any network
# --------------------------------------------------------------------------- #
def test_check_passes_when_all_assets_present(isolated_dirs, capsys):
    _fill(isolated_dirs)
    rc = provision.main(["--check"])
    out = capsys.readouterr()
    assert rc == 0, f"expected success, stderr was:\n{out.err}"
    assert "present and valid" in out.out


# --------------------------------------------------------------------------- #
# 3. download + checksum verification
# --------------------------------------------------------------------------- #
def test_downloads_and_verifies_checksums(isolated_dirs, artifact_server, capsys):
    payload = b"supplychain-ai artifact bytes"
    manifest = _publish(artifact_server["tree"], payload)

    import os
    os.environ["SCAI_ARTIFACT_BASE_URL"] = artifact_server["base"]
    os.environ["SCAI_ARTIFACT_MANIFEST"] = json.dumps(manifest)
    try:
        rc = provision.main([])
    finally:
        os.environ.pop("SCAI_ARTIFACT_BASE_URL", None)
        os.environ.pop("SCAI_ARTIFACT_MANIFEST", None)
    out = capsys.readouterr()

    assert rc == 0, f"provisioning failed:\n{out.err}"
    for rel in ASSETS:
        dest = provision.dest_for(rel)
        assert dest.is_file(), f"{rel} was not installed"
        assert dest.read_bytes() == payload
        assert not dest.with_suffix(dest.suffix + ".part").exists(), \
            "partial download must not be left behind"


def test_checksum_mismatch_rejects_and_removes_asset(isolated_dirs,
                                                      artifact_server, capsys):
    payload = b"actual bytes"
    manifest = _publish(artifact_server["tree"], payload)
    # Corrupt the expectation for one asset only.
    bad = ASSETS[0]
    manifest[bad]["sha256"] = "0" * 64

    import os
    os.environ["SCAI_ARTIFACT_BASE_URL"] = artifact_server["base"]
    os.environ["SCAI_ARTIFACT_MANIFEST"] = json.dumps(manifest)
    try:
        rc = provision.main([])
    finally:
        os.environ.pop("SCAI_ARTIFACT_BASE_URL", None)
        os.environ.pop("SCAI_ARTIFACT_MANIFEST", None)
    out = capsys.readouterr()

    assert rc == 1, "a checksum mismatch must fail the run"
    assert "sha256" in out.err
    assert not provision.dest_for(bad).exists(), \
        "an unverified asset must never be left in place"
    # the remaining assets are still fine and were installed
    assert provision.dest_for(ASSETS[1]).is_file()


def test_size_mismatch_is_detected(isolated_dirs, capsys):
    """A present file whose size disagrees with the manifest must fail."""
    payload = b"12345"                      # 5 bytes on disk
    _fill(isolated_dirs, content=payload)   # every asset present locally

    manifest = {rel: {"size": len(payload), "sha256": _sha(payload)}
                for rel in ASSETS}
    manifest[ASSETS[0]]["size"] = 999_999    # expectation that cannot match

    import os
    os.environ["SCAI_ARTIFACT_MANIFEST"] = json.dumps(manifest)
    try:
        rc = provision.main(["--check"])
    finally:
        os.environ.pop("SCAI_ARTIFACT_MANIFEST", None)
    out = capsys.readouterr()

    assert rc == 1, "a size mismatch must fail --check"
    assert "size" in out.err
    assert "999,999" in out.err or "999999" in out.err


# --------------------------------------------------------------------------- #
# 4. never overwrite a valid local asset
# --------------------------------------------------------------------------- #
def test_valid_local_asset_is_not_overwritten(isolated_dirs, artifact_server, capsys):
    local_payload = b"ORIGINAL LOCAL ASSET"
    _fill(isolated_dirs, content=local_payload)

    # The remote tree holds different bytes and a manifest matching the REMOTE.
    remote_payload = b"REMOTE DIFFERENT BYTES"
    manifest = _publish(artifact_server["tree"], remote_payload)
    local_sha = _sha(local_payload)
    manifest_local = {rel: {"size": len(local_payload), "sha256": local_sha}
                      for rel in ASSETS}

    import os
    os.environ["SCAI_ARTIFACT_BASE_URL"] = artifact_server["base"]
    os.environ["SCAI_ARTIFACT_MANIFEST"] = json.dumps(manifest_local)
    try:
        rc = provision.main([])
    finally:
        os.environ.pop("SCAI_ARTIFACT_BASE_URL", None)
        os.environ.pop("SCAI_ARTIFACT_MANIFEST", None)
    out = capsys.readouterr()

    assert rc == 0
    assert "already present" in out.out, "valid assets must be skipped, not refetched"
    for rel in ASSETS:
        assert provision.dest_for(rel).read_bytes() == local_payload, \
            f"{rel} was overwritten despite being valid"


def test_check_never_writes_files(isolated_dirs, capsys):
    """--check must be read-only: no downloads, no directory creation."""
    rc = provision.main(["--check"])
    assert rc == 1
    assert list(isolated_dirs["data"].iterdir()) == []
    assert list(isolated_dirs["models"].iterdir()) == []


# --------------------------------------------------------------------------- #
# 5. configuration errors
# --------------------------------------------------------------------------- #
def test_unreadable_manifest_fails_with_code_2(isolated_dirs, tmp_path, capsys):
    bad = tmp_path / "bad-manifest.json"
    bad.write_text("{ not json", encoding="utf-8")

    rc = provision.main(["--check", "--manifest", str(bad)])
    out = capsys.readouterr()
    assert rc == 2, "a broken manifest is a configuration error"
    assert "JSON" in out.err


def test_assets_constant_covers_both_directories():
    """Guard against someone adding an asset outside data/ or models/."""
    assert all(a.startswith(("data/", "models/")) for a in ASSETS)
    assert sum(1 for a in ASSETS if a.startswith("data/")) == 4
    assert sum(1 for a in ASSETS if a.startswith("models/")) == 3


# --------------------------------------------------------------------------- #
# 6. container entrypoint
# --------------------------------------------------------------------------- #
def _load_entrypoint():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "deploy" / "docker_entrypoint.py"
    spec = importlib.util.spec_from_file_location("scai_entrypoint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_entrypoint_runs_explicit_commands_instead_of_checking(monkeypatch):
    """`docker run <image> python deploy/provision.py` must run provision.py.

    Regression: the entrypoint originally swallowed all arguments, so the
    documented provisioning command could never execute.
    """
    ep = _load_entrypoint()
    seen = {}

    def fake_execvp(cmd, argv):
        seen["cmd"] = cmd
        seen["argv"] = list(argv)
        raise SystemExit(0)  # exec never returns

    monkeypatch.setattr(ep.os, "execvp", fake_execvp)

    with pytest.raises(SystemExit):
        ep.main(["python", "deploy/provision.py", "--check"])

    assert seen["cmd"] == "python"
    assert seen["argv"] == ["python", "deploy/provision.py", "--check"]


def test_entrypoint_default_validates_when_no_args(isolated_dirs, monkeypatch, capsys):
    """With no arguments it must run the asset check, not exec anything."""
    ep = _load_entrypoint()

    def boom(*a, **k):
        raise AssertionError("default invocation must not exec a command")

    monkeypatch.setattr(ep.os, "execvp", boom)

    rc = ep.main([])
    out = capsys.readouterr()

    assert rc == 1, "missing assets must make the default entrypoint fail"
    assert "FATAL" in out.err
    assert "runtime assets" in out.err


def test_entrypoint_passes_through_when_assets_present(isolated_dirs, monkeypatch):
    """Default invocation with valid assets execs Streamlit, not a check failure."""
    ep = _load_entrypoint()
    _fill(isolated_dirs)
    captured = {}

    def fake_execv(exe, cmd):
        captured["exe"] = exe
        captured["cmd"] = list(cmd)
        raise SystemExit(0)

    monkeypatch.setattr(ep.os, "execv", fake_execv)

    with pytest.raises(SystemExit):
        ep.main([])

    assert "streamlit" in captured["cmd"], f"expected streamlit, got {captured}"
    assert "--server.address=0.0.0.0" in captured["cmd"], \
        "container must bind 0.0.0.0 (not localhost) so it is reachable"
    assert "--server.port=8501" in captured["cmd"]
