import numpy as np
from dataclasses import dataclass
from src.financial_utils.zero_curve import ZeroCurve

@dataclass
class Bond:
    face_value: float
    coupon_rate: float
    maturity: float
    frequency: int = 2

    def __post_init__(self):
        if self.face_value <= 0:
            raise ValueError("Face value must be positive.")

        if self.maturity <= 0:
            raise ValueError("Maturity must be positive.")

        if self.frequency <= 0:
            raise ValueError("Frequency must be positive.")

        if self.coupon_rate < 0:
            raise ValueError("Coupon rate cannot be negative.")

    @property
    def coupon_payment(self):
        return self.face_value * self.coupon_rate / self.frequency

    def generate_cashflows(self):
        periods = int(round(self.maturity * self.frequency))

        times = np.arange(1, periods + 1) / self.frequency

        cashflows = np.full(
            periods,
            self.coupon_payment,
            dtype=float
        )

        cashflows[-1] += self.face_value

        return times, cashflows


def discount_cashflows(times, cashflows, curve):
    times = np.asarray(times, dtype=float)
    cashflows = np.asarray(cashflows, dtype=float)

    if times.shape != cashflows.shape:
        raise ValueError("Times and cashflows must have equal shapes.")

    if np.any(times < 0):
        raise ValueError("Cashflow times cannot be negative.")

    if np.any(~np.isfinite(cashflows)):
        raise ValueError("Cashflows must be finite.")

    discount_factors = curve.discount_factors(times)

    return float(np.sum(cashflows * discount_factors))


def bond_price(bond, curve, spread=0.0):
    times, cashflows = bond.generate_cashflows()

    adjusted_curve = ZeroCurve(
        curve.tenors,
        curve.zero_rates + spread
    )

    return discount_cashflows(
        times,
        cashflows,
        adjusted_curve
    )

if __name__ == "__main__":

    # Risk-free zero curve
    curve = ZeroCurve(
        tenors=np.array([0.25, 0.5, 1, 2, 5, 10]),
        zero_rates=np.array([
            0.035, 0.037, 0.040,
            0.042, 0.045, 0.047
        ])
    )

    # Bond definition
    bond = Bond(
        face_value=1000,
        coupon_rate=0.06,
        maturity=5,
        frequency=2
    )

    # Price with 150 bps credit spread
    price = bond_price(
        bond,
        curve,
        spread=0.015
    )

    print("Bond Price:", price)