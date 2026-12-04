
import numpy as np
from dataclasses import dataclass
from scipy.interpolate import interp1d


@dataclass
class ZeroCurve:
    tenors: np.ndarray
    zero_rates: np.ndarray
    interpolation: str = "linear"

    def __post_init__(self):
        self.tenors = np.asarray(self.tenors, dtype=float)
        self.zero_rates = np.asarray(self.zero_rates, dtype=float)

        if len(self.tenors) != len(self.zero_rates):
            raise ValueError("Tenors and rates must have equal length.")

        if len(self.tenors) < 2 or np.any(np.diff(self.tenors) <= 0):
            raise ValueError("Tenors must be strictly increasing.")

        if self.tenors[0] < 0:
            raise ValueError("Tenors cannot be negative.")

        if not np.all(np.isfinite(self.zero_rates)):
            raise ValueError("Rates must be finite.")

        if self.interpolation not in ("linear",):
            raise ValueError("Unsupported interpolation method.")

        self._interpolator = interp1d(
            self.tenors,
            self.zero_rates,
            kind=self.interpolation,
            bounds_error=False,
            fill_value=(self.zero_rates[0], self.zero_rates[-1])
        )

    def zero_rate(self, maturity):
        return float(self._interpolator(maturity))

    def discount_factor(self, maturity):
        rate = self.zero_rate(maturity)
        return np.exp(-rate * maturity)

    def discount_factors(self, maturities):
        maturities = np.asarray(maturities, dtype=float)
        rates = self._interpolator(maturities)
        return np.exp(-rates * maturities)

    def forward_rate(self, t1, t2):
        if t2 <= t1:
            raise ValueError("t2 must be greater than t1.")

        df1 = self.discount_factor(t1)
        df2 = self.discount_factor(t2)

        return -np.log(df2 / df1) / (t2 - t1)

    def parallel_shift(self, shock):
        return ZeroCurve(
            self.tenors.copy(),
            self.zero_rates + shock
        )

if __name__ == "__main__":
    curve = ZeroCurve(
    tenors=[0.25, 0.5, 1, 2, 5, 10],
    zero_rates=[0.035, 0.037, 0.04, 0.042, 0.045, 0.047]
)

    print(curve.discount_factor(5))
    print(curve.forward_rate(1, 5))