"""Recommendation engine smoke tests (rule-based, no model)."""
from src.recommendations import make_recommendation


def test_high_delay_triggers_supplier_action():
    actions = make_recommendation({"status": "HEALTHY"}, 0.8)
    assert any("supplier" in a.lower() for a in actions)


def test_high_inventory_risk_triggers_replenishment():
    actions = make_recommendation({"status": "HIGH RISK"}, 0.1)
    assert any("replenish" in a.lower() or "transfer" in a.lower() for a in actions)


def test_reorder_state():
    actions = make_recommendation({"status": "REORDER"}, 0.5)
    assert any("replenishment order" in a.lower() for a in actions)
    assert any("monitor" in a.lower() for a in actions)


def test_healthy_low_delay_defaults_to_monitoring():
    actions = make_recommendation({"status": "HEALTHY"}, 0.1)
    assert len(actions) == 1
    assert "routine monitoring" in actions[0].lower()
