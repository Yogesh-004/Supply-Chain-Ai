from src.inventory_risk import assess_inventory

def test_inventory_high_risk():
    result=assess_inventory(current_stock=20,forecast_daily_demand=10,lead_time_days=5)
    assert result["status"] == "HIGH RISK"
    assert result["suggested_replenishment"] > 0

def test_inventory_healthy():
    result=assess_inventory(current_stock=200,forecast_daily_demand=10,lead_time_days=5)
    assert result["status"] == "HEALTHY"
