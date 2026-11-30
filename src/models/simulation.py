import pandas as pd
import numpy as np

REDUCTIONS = {
    'Discount 10%': 0.10,
    'Discount 20%': 0.18,
    'Free Upgrade': 0.15,
    'Loyalty Bonus': 0.12,
    'Contract Extension (1yr)': 0.20,
    'Contract Extension (2yr)': 0.25,
    'Bundle Services': 0.17,
}

OFFERS = list(REDUCTIONS.keys())


def simulate_retention_offer(base_prob: float, offer_type: str, tenure: int, monthly_charges: float) -> float:
    reduction = REDUCTIONS.get(offer_type, 0)
    tenure_factor = min(tenure / 24, 1.0) * 0.05
    bill_factor = min(monthly_charges / 1500, 1.0) * 0.03
    adjusted_prob = max(base_prob * (1 - reduction - tenure_factor - bill_factor), 0.01)
    return adjusted_prob


def get_risk_factors(customer_data: dict) -> list:
    factors = []
    if customer_data.get('contract') == 'Month-to-month':
        factors.append("Month-to-month contract")
    if customer_data.get('tenure', 0) < 12:
        factors.append("Low tenure (< 12 months)")
    if customer_data.get('monthly_charges', 0) > 800:
        factors.append("High monthly charges")
    if customer_data.get('internet_service') == 'Fiber optic':
        factors.append("Fiber optic internet")
    if customer_data.get('payment_method') == 'Electronic check':
        factors.append("Electronic check payment")
    if customer_data.get('tech_support') == 'No':
        factors.append("No tech support")
    if customer_data.get('senior_citizen') == 1:
        factors.append("Senior citizen")
    return factors