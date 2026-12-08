def assess_inventory(current_stock, forecast_daily_demand, lead_time_days, safety_stock_days=3):
    """Rule-based inventory check; not a third ML model."""
    demand=max(0.0,float(forecast_daily_demand))
    lead=max(0,int(lead_time_days))
    safety=max(0,int(safety_stock_days))
    reorder_point=demand*(lead+safety)
    shortage=max(0.0,reorder_point-float(current_stock))
    status="HIGH RISK" if current_stock < demand*lead else ("REORDER" if shortage>0 else "HEALTHY")
    return {"status":status,"reorder_point":round(reorder_point,2),
            "suggested_replenishment":round(shortage,2)}
