
import matplotlib.pyplot as plt
import numpy as np


def plot_price_distribution(prices, output_path):
    plt.figure(figsize=(10, 6))

    plt.hist(
        prices,
        bins=50,
        density=True,
        alpha=0.75
    )

    plt.axvline(
        np.mean(prices),
        linestyle="--",
        label="Mean Price"
    )

    plt.axvline(
        np.percentile(prices, 5),
        linestyle=":",
        label="5th Percentile"
    )

    plt.axvline(
        np.percentile(prices, 95),
        linestyle=":",
        label="95th Percentile"
    )

    plt.title("Monte Carlo Bond Price Distribution")
    plt.xlabel("Bond Price")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()

    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_market_regimes(regimes, output_path):
    plt.figure(figsize=(11, 5))

    plt.imshow(
        regimes[:20],
        aspect="auto",
        interpolation="nearest"
    )

    plt.title("Simulated Market Regimes")
    plt.xlabel("Time Step")
    plt.ylabel("Simulation")
    plt.colorbar(label="Regime")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_scenario_comparison(results, output_path):
    names = list(results.keys())
    changes = [
        results[name]["percentage_change"]
        for name in names
    ]

    plt.figure(figsize=(10, 5))
    plt.bar(names, changes)

    plt.title("Bond Price Stress Sensitivity")
    plt.ylabel("Price Change (%)")
    plt.xticks(rotation=20)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
