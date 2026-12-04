
"""CLI entry: `python -m src.main` runs the demo pipeline; web UI is `uvicorn src.app:app --reload`."""
from pathlib import Path

from src.financial_utils.cash_flow_discounting import Bond, bond_price
from src.financial_utils.zero_curve import ZeroCurve
from src.risks.bond_sensitivity import calculate_dv01, convexity, modified_duration
from src.stress_simulation.monte_carlo import MonteCarloRegimeSimulator
from src.tests.scenario import monte_carlo_bond_valuation, stress_test_bond
from src.visualization.plots import plot_market_regimes, plot_price_distribution, plot_scenario_comparison


def main():
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    curve = ZeroCurve([0.25, 0.5, 1, 2, 5, 10], [0.035, 0.037, 0.04, 0.042, 0.045, 0.047])
    bond = Bond(1000, 0.06, 5, 2)
    base_price = bond_price(bond, curve)
    dv01, duration, conv = calculate_dv01(bond, curve), modified_duration(bond, curve), convexity(bond, curve)
    scenarios = {"Base": (0, 0), "Rate Shock": (0.01, 0), "Credit Stress": (0, 0.02), "Combined Stress": (0.01, 0.02)}
    stress_results = stress_test_bond(bond, curve, scenarios)
    simulation = MonteCarloRegimeSimulator(
        [[0.90, 0.09, 0.01], [0.20, 0.70, 0.10], [0.10, 0.30, 0.60]], seed=42
    ).simulate_market_paths(n_simulations=1000, steps=252)
    valuation = monte_carlo_bond_valuation(bond, curve, simulation)
    plot_price_distribution(valuation["prices"], output_dir / "price_distribution.png")
    plot_market_regimes(simulation["regimes"], output_dir / "market_regimes.png")
    plot_scenario_comparison(stress_results, output_dir / "stress_comparison.png")
    print("Bond Price:", round(base_price, 4))
    print("DV01:", round(dv01, 4), "Duration:", round(duration, 4), "Convexity:", round(conv, 4))
    for k in ("mean_price", "std_price", "p05", "p50", "p95"):
        print(k, round(valuation[k], 4))
    for name, r in stress_results.items():
        print(name, round(r["price"], 4), round(r["percentage_change"], 3))


if __name__ == "__main__":
    main()
