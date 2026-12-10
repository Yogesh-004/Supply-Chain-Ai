#!/usr/bin/env python3
"""Container entrypoint: verify runtime assets, then start Streamlit.

Why this exists
---------------
Datasets (~400 MB) and trained model binaries are intentionally excluded from
the image. Starting the UI without them would produce a dashboard full of
errors. Instead the container refuses to boot and prints exactly what is
missing and how to supply it.

Provisioning is a SEPARATE, explicit step:

    docker run --rm -v scai-data:/app/data -v scai-models:/app/models \\
        supplychain-ai python deploy/provision.py

With no arguments this entrypoint only VALIDATES (it never downloads), then
execs Streamlit. With arguments it runs them verbatim, so `provision.py`,
`pytest`, `sh` and friends all work as expected.
"""
from __future__ import annotations

import importlib.util
import os
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _passthrough(argv: list[str]) -> int:
    """Run the operator's command unchanged.

    `docker run <image> python deploy/provision.py` must execute that command,
    not the asset check — provisioning is how you SATISFY the check. Standard
    entrypoint convention: any explicit arguments replace the default action.
    """
    print(f"[i] explicit command given, skipping the startup check: "
          f"{shlex.join(argv)}", flush=True)
    os.execvp(argv[0], argv)
    return 0  # unreachable


def _load_provision():
    """Load deploy/provision.py directly from disk (deploy/ is not a package)."""
    spec = importlib.util.spec_from_file_location("scai_provision",
                                                  HERE / "provision.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("deploy/provision.py could not be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    # An explicit command (e.g. `python deploy/provision.py`, `pytest`) is run
    # as-is. Only the DEFAULT invocation validates assets and starts Streamlit.
    if argv:
        return _passthrough(argv)

    provision = _load_provision()

    print("=" * 72)
    print("SupplyChain-AI container starting")
    print("=" * 72)

    rc = provision.main(["--check"])
    if rc != 0:
        print("", file=sys.stderr)
        print("FATAL: the container cannot start because required runtime", file=sys.stderr)
        print("assets are missing (datasets and/or trained models).", file=sys.stderr)
        print("", file=sys.stderr)
        print("Fix by provisioning them into the mounted volumes:", file=sys.stderr)
        print("    docker run --rm \\", file=sys.stderr)
        print("        -v scai-data:/app/data -v scai-models:/app/models \\", file=sys.stderr)
        print("        <image> python deploy/provision.py", file=sys.stderr)
        print("", file=sys.stderr)
        print("or bind-mount an existing data/ and models/ directory:", file=sys.stderr)
        print("    docker run -p 8501:8501 \\", file=sys.stderr)
        print("        -v /path/to/data:/app/data:ro \\", file=sys.stderr)
        print("        -v /path/to/models:/app/models:ro \\", file=sys.stderr)
        print("        <image>", file=sys.stderr)
        print("", file=sys.stderr)
        print("Manual download links are printed above.", file=sys.stderr)
        return rc if rc in (1, 2) else 1

    port = os.environ.get("STREAMLIT_SERVER_PORT", "8501")
    address = os.environ.get("STREAMLIT_SERVER_ADDRESS", "0.0.0.0")
    print(f"\n[ok] runtime assets present — starting Streamlit on {address}:{port}\n",
          flush=True)

    cmd = [
        sys.executable, "-m", "streamlit", "run", "app.py",
        f"--server.port={port}",
        f"--server.address={address}",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
    ]
    # exec replaces this process so Streamlit owns PID 1 signals (SIGTERM).
    os.execv(sys.executable, cmd)
    return 0  # unreachable


if __name__ == "__main__":
    sys.exit(main())
