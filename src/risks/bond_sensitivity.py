
import numpy as np
from src.financial_utils.cash_flow_discounting import bond_price


def calculate_dv01(bond, curve, bump=0.0001):
    base_price = bond_price(bond, curve)

    up_curve = curve.parallel_shift(bump)
    down_curve = curve.parallel_shift(-bump)

    price_up = bond_price(bond, up_curve)
    price_down = bond_price(bond, down_curve)

    return (price_down - price_up) / 2


def modified_duration(bond, curve, bump=0.0001):
    base = bond_price(bond, curve)

    up = bond_price(
        bond,
        curve.parallel_shift(bump)
    )

    down = bond_price(
        bond,
        curve.parallel_shift(-bump)
    )

    return (down - up) / (2 * base * bump)


def convexity(bond, curve, bump=0.0001):
    base = bond_price(bond, curve)

    up = bond_price(
        bond,
        curve.parallel_shift(bump)
    )

    down = bond_price(
        bond,
        curve.parallel_shift(-bump)
    )

    return (up + down - 2 * base) / (
        base * bump ** 2
    )


def price_sensitivity(bond, curve, shocks):
    base_price = bond_price(bond, curve)

    results = []

    for shock in shocks:
        shocked_price = bond_price(
            bond,
            curve.parallel_shift(shock)
        )

        results.append({
            "shock_bps": shock * 10000,
            "price": shocked_price,
            "price_change": shocked_price - base_price,
            "percentage_change": (
                shocked_price / base_price - 1
            ) * 100
        })

    return results
