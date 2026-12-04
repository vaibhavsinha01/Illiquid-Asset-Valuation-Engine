
import numpy as np

from src.financial_utils.zero_curve import ZeroCurve
from src.financial_utils.cash_flow_discounting import Bond
from src.financial_utils.cash_flow_discounting import bond_price


def stress_test_bond(bond, curve, scenarios):
    """
    scenarios example:
    {
        "Base": (0.00, 0.00),
        "Rate Shock": (0.01, 0.00),
        "Credit Stress": (0.00, 0.02),
        "Combined Stress": (0.01, 0.02)
    }

    Values are rate shock and credit spread shock.
    """

    base_price = bond_price(bond, curve)

    results = {}

    for name, (rate_shock, spread_shock) in scenarios.items():

        shocked_curve = ZeroCurve(
            curve.tenors,
            curve.zero_rates + rate_shock + spread_shock
        )

        shocked_price = bond_price(bond, shocked_curve)

        results[name] = {
            "price": shocked_price,
            "change": shocked_price - base_price,
            "percentage_change": (
                shocked_price / base_price - 1
            ) * 100
        }

    return results


def monte_carlo_bond_valuation(
    bond,
    curve,
    simulation_results
):
    """
    Reprices a bond using simulated terminal rate
    and credit spread changes.

    This is a terminal scenario valuation,
    not a full path-dependent bond valuation.
    """

    rates = simulation_results["rates"]
    spreads = simulation_results["spreads"]

    terminal_rates = rates[:, -1]
    terminal_spreads = spreads[:, -1]

    base_rate = rates[0, 0]
    base_spread = spreads[0, 0]

    prices = []

    for rate, spread in zip(
        terminal_rates,
        terminal_spreads
    ):
        rate_shock = rate - base_rate
        spread_shock = spread - base_spread

        shocked_curve = ZeroCurve(
            curve.tenors,
            curve.zero_rates + rate_shock + spread_shock
        )

        prices.append(bond_price(bond, shocked_curve))

    prices = np.asarray(prices)

    return {
        "mean_price": float(np.mean(prices)),
        "median_price": float(np.median(prices)),
        "std_price": float(np.std(prices)),
        "p05": float(np.percentile(prices, 5)),
        "p50": float(np.percentile(prices, 50)),
        "p95": float(np.percentile(prices, 95)),
        "prices": prices
    }
