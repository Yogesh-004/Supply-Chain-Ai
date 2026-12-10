"""Regression tests for the user-facing PII exclusion message.

`src/validation.py` used to display a hard-coded "0 of 22 PII/identifier
columns" while DATACO_PII actually held 24 entries. The count is now derived
from the collection; these tests prove it can never drift again.

None of these tests need the datasets or model artifacts, so they run in CI.
"""
import re

from src.preprocessing import DATACO_PII, DATACO_LEAKY
from src.validation import PII_EXCLUSION_DETAIL, validate_dataco

PII_COUNT_RE = re.compile(r"0 of (\d+) PII/identifier columns")


def test_message_count_equals_actual_exclusion_list():
    """The displayed number must equal len(DATACO_PII) exactly."""
    match = PII_COUNT_RE.search(PII_EXCLUSION_DETAIL)
    assert match, f"unexpected message format: {PII_EXCLUSION_DETAIL!r}"
    assert int(match.group(1)) == len(DATACO_PII), (
        f"message says {match.group(1)} PII columns but DATACO_PII has "
        f"{len(DATACO_PII)}"
    )


def test_documented_pii_count_is_still_24():
    """Guards the documented figure in README and the audit reports."""
    assert len(DATACO_PII) == 24
    assert "24" in PII_EXCLUSION_DETAIL


def test_no_hardcoded_pii_count_in_validation_source():
    """A literal count must not creep back into the module source."""
    from pathlib import Path

    import src.validation as v

    source = Path(v.__file__).read_text(encoding="utf-8")
    literals = re.findall(r"['\"]0 of \d+ PII", source)
    assert literals == [], (
        f"hard-coded PII count found in validation.py: {literals}; "
        "derive it from len(DATACO_PII) instead"
    )


def test_leakage_and_pii_lists_are_distinct_and_used():
    """The privacy filters themselves must stay intact (behaviour unchanged)."""
    assert len(DATACO_LEAKY) == 5
    assert not set(DATACO_PII) & set(DATACO_LEAKY), \
        "a column must not be counted as both PII and outcome-leaking"
    assert "Late_delivery_risk" in DATACO_LEAKY
    assert "Customer Email" in DATACO_PII


def test_live_validation_reports_the_same_count(data_dir):
    """End-to-end: the check actually rendered by the UI matches the list."""
    path = data_dir / "DataCoSupplyChainDataset.csv"
    if not path.exists():
        import pytest
        pytest.skip("DataCo dataset not present (never committed) — see README")

    result = validate_dataco(path, model_features=None)
    pii_checks = [c for c in result["checks"]
                  if c["name"] == "Personal information excluded"]
    assert pii_checks, "the PII check was not produced"
    detail = pii_checks[0]["detail"]

    match = PII_COUNT_RE.search(detail)
    assert match, f"unexpected detail: {detail!r}"
    assert int(match.group(1)) == len(DATACO_PII)
