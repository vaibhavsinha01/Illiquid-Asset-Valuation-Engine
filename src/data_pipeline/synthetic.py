"""Offline synthetic WDM-like bonds/trades (seed schema; no Screener)."""
from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, List, Tuple

import numpy as np

from src.financial_utils.zero_curve import ZeroCurve

RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "BBB+"]
SECTORS = ["nbfc", "bank", "infra", "corp"]


def default_curve() -> ZeroCurve:
    return ZeroCurve([0.25, 0.5, 1, 2, 5, 10, 30],
                     [0.035, 0.037, 0.04, 0.042, 0.045, 0.047, 0.049])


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
            px = 100 * np.exp(-(curve.zero_rate(ttm) + spread) * ttm) + float(rng.normal(0, 0.15))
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
    meta = {"asof": asof.isoformat(), "n_bonds": len(bonds), "n_trades": len(trades),
            "cold_start_id": "COLD001", "stale_bond_ids": [f"B{i:03d}" for i in range((2 * n_bonds) // 3, n_bonds)]}
    return bonds, trades, curve, meta
