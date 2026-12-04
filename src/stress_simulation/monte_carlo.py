
import numpy as np


class MonteCarloRegimeSimulator:

    def __init__(self, transition_matrix, seed=42):
        self.transition_matrix = np.asarray(
            transition_matrix,
            dtype=float
        )

        if self.transition_matrix.ndim != 2:
            raise ValueError("Transition matrix must be 2D.")

        if self.transition_matrix.shape[0] != self.transition_matrix.shape[1]:
            raise ValueError("Transition matrix must be square.")

        if np.any(self.transition_matrix < 0):
            raise ValueError("Probabilities cannot be negative.")

        if not np.allclose(self.transition_matrix.sum(axis=1), 1):
            raise ValueError("Each transition row must sum to 1.")

        self.rng = np.random.default_rng(seed)

    def simulate_regimes(self, steps, initial_regime=0):
        if steps < 1:
            raise ValueError("Steps must be positive.")

        n_regimes = len(self.transition_matrix)

        if not 0 <= initial_regime < n_regimes:
            raise ValueError("Invalid initial regime.")

        regimes = np.zeros(steps, dtype=int)
        regimes[0] = initial_regime

        for t in range(1, steps):
            current = regimes[t - 1]

            regimes[t] = self.rng.choice(
                n_regimes,
                p=self.transition_matrix[current]
            )

        return regimes

    def simulate_market_paths(
        self,
        n_simulations=1000,
        steps=252,
        initial_rate=0.04,
        initial_spread=0.015
    ):
        regimes = np.zeros(
            (n_simulations, steps),
            dtype=int
        )

        rates = np.zeros((n_simulations, steps))
        spreads = np.zeros((n_simulations, steps))

        # Per-regime annual drift and volatility
        rate_drift = np.array([0.00, 0.01, 0.02])
        rate_vol = np.array([0.005, 0.015, 0.035])

        spread_drift = np.array([0.00, 0.05, 0.15])
        spread_vol = np.array([0.01, 0.04, 0.10])

        dt = 1 / 252

        for sim in range(n_simulations):

            regimes[sim] = self.simulate_regimes(steps)

            rates[sim, 0] = initial_rate
            spreads[sim, 0] = initial_spread

            for t in range(1, steps):

                regime = regimes[sim, t]

                rates[sim, t] = max(
                    0.0001,
                    rates[sim, t - 1]
                    + rate_drift[regime] * dt
                    + rate_vol[regime] * np.sqrt(dt)
                    * self.rng.normal()
                )

                spreads[sim, t] = max(
                    0.0001,
                    spreads[sim, t - 1]
                    + spread_drift[regime] * dt
                    + spread_vol[regime] * np.sqrt(dt)
                    * self.rng.normal()
                )

        return {
            "regimes": regimes,
            "rates": rates,
            "spreads": spreads
        }

if __name__ == "__main__":
    transition_matrix = [
        [0.90, 0.09, 0.01],
        [0.20, 0.70, 0.10],
        [0.10, 0.30, 0.60],
    ]
    simulator = MonteCarloRegimeSimulator(transition_matrix, seed=42)
    results = simulator.simulate_market_paths(n_simulations=1000, steps=252)
    print(results["rates"].shape)
    print(results["spreads"].shape)