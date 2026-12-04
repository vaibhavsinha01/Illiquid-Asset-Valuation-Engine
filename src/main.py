
from pathlib import Path

from src.financial_utils.zero_curve import ZeroCurve
from src.financial_utils.cash_flow_discounting import Bond, bond_price
from src.stress_simulation.monte_carlo import MonteCarloRegimeSimulator
from src.tests.scenario import (
    stress_test_bond,
    monte_carlo_bond_valuation
)
from src.risks.bond_sensitivity import (
    calculate_dv01,
    modified_duration,
    convexity
)
from src.visualization.plots import (
    plot_price_distribution,
    plot_market_regimes,
    plot_scenario_comparison
)

def main():

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    # 1. Create a zero curve
    curve = ZeroCurve(
        tenors=[0.25, 0.5, 1, 2, 5, 10],
        zero_rates=[
            0.035, 0.037, 0.040,
            0.042, 0.045, 0.047
        ]
    )

    # 2. Define a bond
    bond = Bond(
        face_value=1000,
        coupon_rate=0.06,
        maturity=5,
        frequency=2
    )

    # 3. Calculate base price
    base_price = bond_price(bond, curve)

    # 4. Calculate risk measures
    dv01 = calculate_dv01(bond, curve)
    duration = modified_duration(bond, curve)
    convexity_value = convexity(bond, curve)

    # 5. Stress testing
    scenarios = {
        "Base": (0.00, 0.00),
        "Rate Shock": (0.01, 0.00),
        "Credit Stress": (0.00, 0.02),
        "Combined Stress": (0.01, 0.02)
    }

    stress_results = stress_test_bond(
        bond, curve, scenarios
    )

    # 6. Monte Carlo simulation
    transition_matrix = [
        [0.90, 0.09, 0.01],
        [0.20, 0.70, 0.10],
        [0.10, 0.30, 0.60]
    ]

    simulator = MonteCarloRegimeSimulator(
        transition_matrix,
        seed=42
    )

    simulation = simulator.simulate_market_paths(
        n_simulations=1000,
        steps=252
    )

    # 7. Monte Carlo valuation
    valuation = monte_carlo_bond_valuation(
        bond, curve, simulation
    )

    # 8. Generate plots
    plot_price_distribution(
        valuation["prices"],
        output_dir / "price_distribution.png"
    )

    plot_market_regimes(
        simulation["regimes"],
        output_dir / "market_regimes.png"
    )

    plot_scenario_comparison(
        stress_results,
        output_dir / "stress_comparison.png"
    )

    # 9. Print results
    print("\nBASE VALUATION")
    print("Bond Price:", round(base_price, 4))

    print("\nRISK MEASURES")
    print("DV01:", round(dv01, 4))
    print("Modified Duration:", round(duration, 4))
    print("Convexity:", round(convexity_value, 4))

    print("\nMONTE CARLO RESULTS")
    for key in [
        "mean_price", "std_price",
        "p05", "p50", "p95"
    ]:
        print(key, round(valuation[key], 4))

    print("\nSTRESS TEST")
    for name, result in stress_results.items():
        print(
            name,
            round(result["price"], 4),
            round(result["percentage_change"], 3)
        )


if __name__ == "__main__":
    main()
