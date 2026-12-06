"""Offline synthetic WDM-like bonds/trades (seed schema; no Screener)."""
from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, List, Tuple

import numpy as np

from src.financial_utils.cash_flow_discounting import Bond, bond_price
from src.financial_utils.zero_curve import ZeroCurve

RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "BBB+"]
SECTORS = ["nbfc", "bank", "infra", "corp"]


def default_curve() -> ZeroCurve:
    return ZeroCurve([0.25, 0.5, 1, 2, 5, 10, 30],
                     [0.035, 0.037, 0.04, 0.042, 0.045, 0.047, 0.049])


def synthetic_price(coupon_pct: float, maturity_date: date, trade_date: date,
                    spread: float, curve: ZeroCurve) -> float:
    """Create a clean synthetic quote from the same cash-flow pricer used by valuation."""
    years = (maturity_date - trade_date).days / 365.25
    return bond_price(Bond(100.0, coupon_pct / 100.0, years, 2), curve, spread)


def make_universe(n_bonds: int = 24, days: int = 120, seed: int = 42,
                  asof: date = date(2026, 12, 1)) -> Tuple[List[dict], List[dict], ZeroCurve, dict]:
    rng = np.random.default_rng(seed)
    curve = default_curve()
    bonds, trades = [], []
    for i in range(n_bonds):
        issuer = f"ISS{i % 8}"
        rating = RATINGS[i % len(RATINGS)]
        sector = SECTORS[i % len(SECTORS)]
        ttm = float(rng.uniform(1.5, 8.0))
        coup = float(rng.uniform(6.5, 10.5))
        mat = asof + timedelta(days=int(ttm * 365))
        bid = f"B{i:03d}"
        bonds.append({
            "bond_id": bid, "isin": f"INE{i:08d}", "issuer_id": issuer,
            "sector": sector, "country": "in", "currency": "INR", "rating": rating,
            "seniority": "senior", "secured": bool(i % 2), "coupon_rate": coup,
            "coupon_type": "fixed", "coupon_frequency": 2, "issue_size": float(1e8 * (1 + i % 5)),
            "maturity_date": mat.isoformat(), "issue_date": (asof - timedelta(days=400)).isoformat(),
            "modified_duration": max(ttm * 0.85, 0.5),
        })
        # liquid vs stale: first 2/3 trade often; last 1/3 only trade >90 days ago
        n_tr = int(rng.integers(8, 20)) if i < (2 * n_bonds) // 3 else int(rng.integers(0, 3))
        for _ in range(n_tr):
            age = int(rng.integers(1, days) if i < (2 * n_bonds) // 3
                       else rng.integers(91, max(days, 100)))
            td = asof - timedelta(days=age)
            spread = 0.008 + 0.002 * (RATINGS.index(rating)) + float(rng.normal(0, 0.0015))
            px = synthetic_price(coup, mat, td, spread, curve)
            trades.append({
                "bond_id": bid, "trade_date": td.isoformat(), "clean_price": float(px),
                "dirty_price": None, "yield": float(curve.zero_rate(ttm) + spread),
                "spread_bps": spread * 1e4, "trade_volume": float(rng.uniform(1e6, 8e6)),
                "trade_currency": "INR",
            })

    # cold-start: brand-new NCD, no trades, sparse fundamentals
    cold = {
        "bond_id": "COLD001", "isin": "INECOLD001", "issuer_id": "NEWCO",
        "sector": None, "country": "in", "currency": "INR", "rating": "A",
        "seniority": "senior", "secured": False, "coupon_rate": 9.0,
        "coupon_type": "fixed", "coupon_frequency": 2, "issue_size": 2e8,
        "maturity_date": (asof + timedelta(days=5 * 365)).isoformat(),
        "issue_date": asof.isoformat(), "modified_duration": 4.2,
    }
    bonds.append(cold)
    # A few first-ever trades in the final test period exercise true cold-start backtests.
    for j, age in enumerate((30, 20, 10), 1):
        bid = f"FIRST{j:02d}"
        mat = asof + timedelta(days=6 * 365)
        coupon = 8.5 + j * 0.2
        bonds.append({**cold, "bond_id": bid, "isin": f"INEFIRST{j:02d}",
                      "issuer_id": f"NEWISS{j}", "sector": SECTORS[j % len(SECTORS)],
                      "rating": "A", "coupon_rate": coupon,
                      "maturity_date": mat.isoformat(),
                      "issue_date": (asof - timedelta(days=365)).isoformat()})
        td = asof - timedelta(days=age)
        spread = 0.012 + j * 0.001
        trades.append({"bond_id": bid, "trade_date": td.isoformat(),
                       "clean_price": synthetic_price(coupon, mat, td, spread, curve),
                       "dirty_price": None, "yield": curve.zero_rate(6) + spread,
                       "spread_bps": spread * 1e4, "trade_volume": 2e6,
                       "trade_currency": "INR"})
    meta = {"asof": asof.isoformat(), "n_bonds": len(bonds), "n_trades": len(trades),
            "cold_start_id": "COLD001", "stale_bond_ids": [f"B{i:03d}" for i in range((2 * n_bonds) // 3, n_bonds)]}
    return bonds, trades, curve, meta
