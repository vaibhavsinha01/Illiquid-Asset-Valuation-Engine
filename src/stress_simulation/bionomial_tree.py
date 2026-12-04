
import numpy as np


class CallableBondTree:

    def __init__(
        self,
        face_value,
        coupon_rate,
        maturity,
        frequency=2,
        initial_rate=0.04,
        rate_volatility=0.01,
        risk_neutral_probability=0.5
    ):
        self.face = face_value
        self.coupon_rate = coupon_rate
        self.maturity = maturity
        self.frequency = frequency
        self.initial_rate = initial_rate
        self.volatility = rate_volatility
        self.p = risk_neutral_probability

        if face_value <= 0 or maturity <= 0:
            raise ValueError("Face value and maturity must be positive.")

        if frequency <= 0 or rate_volatility < 0:
            raise ValueError("Invalid frequency or volatility.")

        if not 0 <= self.p <= 1:
            raise ValueError("Probability must be between 0 and 1.")

    def short_rate(self, step, node):
        dt = 1 / self.frequency

        return (
            self.initial_rate
            + (2 * node - step)
            * self.volatility
            * np.sqrt(dt)
        )

    def price(self, call_schedule=None):
        """
        call_schedule:
            Dictionary mapping coupon period to call redemption price.
            Example: {4: 1000, 6: 1000}
        """

        if call_schedule is None:
            call_schedule = {}

        n = int(round(self.maturity * self.frequency))

        if any(k < 0 or k > n for k in call_schedule):
            raise ValueError("Invalid call period.")

        dt = 1 / self.frequency
        coupon = self.face * self.coupon_rate / self.frequency

        # Terminal bond values
        values = np.full(n + 1, self.face + coupon)

        # Backward induction
        for step in range(n - 1, -1, -1):

            next_values = values.copy()
            current_values = np.zeros(step + 1)

            for node in range(step + 1):

                rate = self.short_rate(step, node)

                expected_value = (
                    self.p * next_values[node + 1]
                    + (1 - self.p) * next_values[node]
                )

                continuation = (
                    np.exp(-rate * dt) * expected_value
                    + coupon
                )

                if step in call_schedule:
                    redemption = call_schedule[step] + coupon

                    current_values[node] = min(
                        continuation,
                        redemption
                    )
                else:
                    current_values[node] = continuation

            values = current_values

        return float(values[0])

if __name__ == "__main__":
    tree = CallableBondTree(
    face_value=1000,
    coupon_rate=0.07,
    maturity=5,
    frequency=2,
    initial_rate=0.04,
    rate_volatility=0.01
)

non_callable_price = tree.price()

callable_price = tree.price(
    call_schedule={
        6: 1000,
        8: 1000
    }
)

print("Non-callable:", non_callable_price)
print("Callable:", callable_price)