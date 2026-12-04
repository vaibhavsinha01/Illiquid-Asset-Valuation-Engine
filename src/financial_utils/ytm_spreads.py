
import numpy as np
from scipy.optimize import brentq
from src.financial_utils.cash_flow_discounting import bond_price

def price_from_ytm(bond, ytm):
    times, cashflows = bond.generate_cashflows()
    m = bond.frequency

    discount_factors = (
        1 + ytm / m
    ) ** (-m * times)

    return float(np.sum(cashflows * discount_factors))


def calculate_ytm(bond, market_price):
    if market_price <= 0:
        raise ValueError("Market price must be positive.")

    def objective(ytm):
        return price_from_ytm(bond, ytm) - market_price

    lower, upper = -0.99 * bond.frequency, 2.0

    if objective(lower) * objective(upper) > 0:
        raise ValueError("YTM root not bracketed.")

    return brentq(objective, lower, upper)


def calculate_z_spread(bond, market_price, curve):
    def objective(spread):
        return bond_price(bond, curve, spread) - market_price

    lower, upper = -0.20, 2.0

    if objective(lower) * objective(upper) > 0:
        raise ValueError("Spread root not bracketed.")

    return brentq(objective, lower, upper)
