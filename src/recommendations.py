def make_recommendation(inventory_result, delay_probability):
    actions=[]
    if delay_probability >= 0.65:
        actions.append("Contact the supplier and prepare an alternate delivery plan.")
    elif delay_probability >= 0.40:
        actions.append("Monitor shipment milestones and confirm the estimated arrival.")
    if inventory_result["status"] == "HIGH RISK":
        actions.append("Prioritize replenishment or transfer stock from another location.")
    elif inventory_result["status"] == "REORDER":
        actions.append("Create a replenishment order to restore the safety buffer.")
    if not actions: actions.append("Continue routine monitoring; no immediate action indicated.")
    return actions
