#!/usr/bin/env python3
"""Provision the runtime assets SupplyChain-AI needs but never commits.

The raw datasets (~400 MB) and the trained model binaries (~1.7 MB) are
deliberately git-ignored, so a fresh clone cannot run until they are provided.
This script is the single, explicit place where that happens.

It is a COMMAND-LINE step. It is deliberately NOT wired into the Streamlit app:
assets must never be downloaded on a page load.

--------------------------------------------------------------------------------
Configuring an artifact source
--------------------------------------------------------------------------------

    SCAI_ARTIFACT_BASE_URL    Base URL serving the assets, e.g.
                              https://artifacts.example.com/supplychain-ai
                              Must expose files at <base>/<repo-relative-path>,
                              e.g. .../data/sales_train_validation.csv

    SCAI_ARTIFACT_MANIFEST    Optional manifest giving a size and SHA-256 for
                              each asset. Accepted in three forms:
                                * inline JSON (starts with `{`), handy when the
                                  manifest is injected as an env var
                                * a local file path
                                * an http(s) URL (relative URLs are resolved
                                  against SCAI_ARTIFACT_BASE_URL)

                              Example content:

                                {
                                  "data/calendar.csv": {
                                      "size": 12345,
                                      "sha256": "<64 hex chars>"
                                  }
                                }

                              When a manifest is supplied, downloads are
                              verified and refused on mismatch.

No credential, token or private URL is hard-coded anywhere in this file: the
source is supplied by the operator through the environment.

--------------------------------------------------------------------------------
Usage
--------------------------------------------------------------------------------

    python deploy/provision.py             # download whatever is missing
    python deploy/provision.py --check     # validate only; exit 1 if unsatisfied
    python deploy/provision.py --force     # re-download assets that fail validation

Exit codes:  0 = all assets present and valid
             1 = one or more assets missing or invalid
             2 = bad invocation / unusable configuration
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Every asset the application needs at runtime, by repo-relative path.
ASSETS = (
    "data/sales_train_validation.csv",
    "data/calendar.csv",
    "data/sell_prices.csv",
    "data/DataCoSupplyChainDataset.csv",
    "models/demand_model.pkl",
    "models/delay_model.cbm",
    "models/delay_model_meta.json",
)

CHUNK = 1024 * 1024
MANIFEST_NAME = "manifest.json"


class ProvisionError(Exception):
    """Configuration or verification failure worth a non-zero exit."""


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def resolve_dirs() -> dict:
    """Map each asset's parent directory name to its on-disk directory."""
    return {
        "data": Path(env("SCAI_DATA_DIR", str(ROOT / "data"))),
        "models": Path(env("SCAI_MODELS_DIR", str(ROOT / "models"))),
    }


def dest_for(rel: str) -> Path:
    head = rel.split("/", 1)[0]
    dirs = resolve_dirs()
    if head not in dirs:
        raise ProvisionError(f"unexpected asset directory {head!r} in {rel!r}")
    return dirs[head] / rel.split("/", 1)[1]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(base_url: str, manifest_arg: str) -> dict:
    """Return {relpath: {"size": int?, "sha256": str?}} or {} when unavailable."""
    source = manifest_arg or env("SCAI_ARTIFACT_MANIFEST")
    if not source:
        return {}

    stripped = source.strip()

    # 1. Inline JSON — handy for containers where the manifest is injected as
    #    an environment variable rather than mounted as a file.
    if stripped.startswith("{"):
        raw = stripped
    # 2. Local path wins as-is.
    elif Path(source).expanduser().is_file():
        raw = Path(source).expanduser().read_text(encoding="utf-8")
    # 3. Otherwise treat it as a URL (relative ones resolve against the base).
    elif urllib.parse.urlparse(source).scheme in ("http", "https"):
        url = source
        if not urllib.parse.urlparse(source).netloc and base_url:
            url = base_url.rstrip("/") + "/" + source.lstrip("/")
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                raw = resp.read().decode("utf-8")
        except (urllib.error.URLError, OSError) as exc:
            raise ProvisionError(f"could not read manifest {url}: {exc}") from exc
    else:
        raise ProvisionError(
            "SCAI_ARTIFACT_MANIFEST must be inline JSON (starts with '{'), "
            f"a readable file, or an http(s) URL; got: {source[:80]!r}"
        )

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ProvisionError(f"manifest is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ProvisionError("manifest must be a JSON object keyed by asset path")
    return data


def expected(manifest: dict, rel: str) -> dict:
    """Manifest entry for an asset, tolerating a basename-only key."""
    entry = manifest.get(rel) or manifest.get(Path(rel).name) or {}
    return entry if isinstance(entry, dict) else {}


def is_valid(path: Path, entry: dict) -> tuple[bool, str]:
    """A file is valid when it exists and matches every expectation we have.

    With no manifest we can only check that the file is non-empty, so validity
    is deliberately conservative rather than a claim of correctness.
    """
    if not path.is_file():
        return False, "absent"
    size = path.stat().st_size
    if size == 0:
        return False, "empty"
    want_size = entry.get("size")
    if want_size is not None and int(want_size) != size:
        return False, f"size {size:,} != expected {int(want_size):,}"
    want_sha = entry.get("sha256")
    if want_sha:
        got = sha256_of(path)
        if got.lower() != str(want_sha).lower():
            return False, f"sha256 {got[:12]}… != expected {str(want_sha)[:12]}…"
    return True, f"{size:,} bytes"


def download(url: str, dest: Path) -> None:
    """Stream to a .part file, then atomically move into place.

    A previous partial download is discarded and restarted rather than resumed
    byte-wise, so a .part file is never mistaken for a usable asset.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "supplychain-ai-provision/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as out:
            while True:
                chunk = resp.read(CHUNK)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(part, dest)
    except (urllib.error.URLError, OSError) as exc:
        if part.exists():
            part.unlink()
        raise ProvisionError(f"download failed for {url}: {exc}") from exc


def manual_route() -> str:
    return (
        "Manual provisioning (no artifact source required):\n"
        "  1. M5:      https://www.kaggle.com/c/m5-forecasting-accuracy/data\n"
        "              -> data/sales_train_validation.csv, data/calendar.csv,\n"
        "                 data/sell_prices.csv\n"
        "  2. DataCo:  https://www.kaggle.com/datasets/shashwatwork/"
        "dataco-smart-supply-chain-for-big-data-analysis\n"
        "              -> data/DataCoSupplyChainDataset.csv\n"
        "  3. Models:  python train.py\n"
        "              -> models/demand_model.pkl, models/delay_model.cbm,\n"
        "                 models/delay_model_meta.json"
    )


def provision(check_only: bool, force: bool, manifest_arg: str) -> int:
    base_url = env("SCAI_ARTIFACT_BASE_URL")

    if not base_url and not check_only:
        # Not fatal by itself: assets may already be on disk.
        print("[i] SCAI_ARTIFACT_BASE_URL is not set — no remote source configured.",
              file=sys.stderr)

    try:
        manifest = load_manifest(base_url, manifest_arg)
    except ProvisionError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 2

    if base_url and not manifest:
        print(f"[i] no manifest configured; only non-empty size checks will be applied.")

    problems: list[str] = []
    fetched = 0

    for rel in ASSETS:
        dest = dest_for(rel)
        entry = expected(manifest, rel)

        ok, why = is_valid(dest, entry)
        if ok and not force:
            print(f"[ok]   {rel} already present ({why})")
            continue
        if ok and force:
            print(f"[..]   {rel} re-downloading (--force)")

        if check_only:
            state = "INVALID" if dest.exists() else "MISSING"
            problems.append(f"{rel}: {state} ({why})")
            continue

        if not base_url:
            problems.append(f"{rel}: {why}, and SCAI_ARTIFACT_BASE_URL is not set")
            continue

        url = base_url.rstrip("/") + "/" + urllib.parse.quote(rel)
        print(f"[..]   {rel} <- {url}")
        try:
            download(url, dest)
        except ProvisionError as exc:
            problems.append(str(exc))
            continue

        ok, why = is_valid(dest, entry)
        if not ok:
            # Never leave an unverified asset in place.
            dest.unlink()
            problems.append(f"{rel}: failed verification after download ({why})")
            continue
        fetched += 1
        print(f"[ok]   {rel} downloaded and verified ({why})")

    if problems:
        print("\n[FAIL] runtime assets are not satisfied:\n", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        print("\nConfigure an artifact source:\n"
              "  SCAI_ARTIFACT_BASE_URL   base URL exposing <base>/<repo-relative-path>\n"
              "  SCAI_ARTIFACT_MANIFEST   optional JSON with size + sha256 per asset\n",
              file=sys.stderr)
        print(manual_route(), file=sys.stderr)
        return 1

    verb = "would be" if check_only else "were"
    print(f"\nAll {len(ASSETS)} runtime assets present and valid"
          + (f" ({fetched} {verb} fetched)." if fetched else "."))
    return 0


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="provision.py",
        description="Download and verify the datasets and model artifacts that "
                    "are intentionally excluded from git.",
    )
    parser.add_argument("--check", action="store_true",
                        help="validate existing assets only; download nothing")
    parser.add_argument("--force", action="store_true",
                        help="re-download assets even if they look valid")
    parser.add_argument("--manifest", default="",
                        help="manifest URL or local path (overrides the environment)")
    args = parser.parse_args(argv)

    try:
        return provision(check_only=args.check, force=args.force,
                         manifest_arg=args.manifest)
    except ProvisionError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
