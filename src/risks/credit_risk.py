
import numpy as np


def expected_loss(pd, lgd, ead):
    if not 0 <= pd <= 1:
        raise ValueError("PD must be between 0 and 1.")

    if not 0 <= lgd <= 1:
        raise ValueError("LGD must be between 0 and 1.")

    if ead < 0:
        raise ValueError("EAD cannot be negative.")

    return pd * lgd * ead


def hazard_rate_to_pd(hazard_rate, maturity):
    if hazard_rate < 0 or maturity < 0:
        raise ValueError("Invalid hazard rate or maturity.")

    return 1 - np.exp(-hazard_rate * maturity)


def spread_implied_pd(spread, recovery_rate):
    """
    Approximation under constant hazard and spread,
    ignoring risk premium and liquidity premium.
    """

    if spread < 0:
        raise ValueError("Spread cannot be negative.")

    if not 0 <= recovery_rate < 1:
        raise ValueError("Invalid recovery rate.")

    return spread / (1 - recovery_rate)


def credit_adjusted_cashflows(
    cashflows,
    survival_probabilities,
    recovery_rate,
    face_value
):
    cashflows = np.asarray(cashflows, dtype=float)
    survival = np.asarray(survival_probabilities, dtype=float)

    if cashflows.shape != survival.shape:
        raise ValueError("Input arrays must have equal lengths.")

    if np.any(np.diff(survival) > 1e-12):
        raise ValueError("Survival probabilities must be non-increasing.")

    if np.any((survival < 0) | (survival > 1)):
        raise ValueError("Invalid survival probabilities.")

    default_probability = np.zeros_like(survival)
    default_probability[0] = 1 - survival[0]

    if len(survival) > 1:
        default_probability[1:] = (
            survival[:-1] - survival[1:]
        )

    expected_cashflows = (
        cashflows * survival
        + recovery_rate * face_value * default_probability
    )

    return expected_cashflows
