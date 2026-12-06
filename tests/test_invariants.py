"""Invariant / edge-case tests for Problem 2 valuation engine."""
from datetime import date, timedelta

import numpy as np
import pytest

from src.data_pipeline.synthetic import default_curve, make_universe
from src.financial_utils.cash_flow_discounting import Bond, bond_price
from src.financial_utils.zero_curve import ZeroCurve
from src.matching_engine.engine import BondMatchingEngine, MatchConfig
from src.valuation.engine import ValuationEngine
from src.valuation.backtest import _partition_by_date
from src.valuation.uncertainty import staleness_multiplier


def test_staleness_monotone():
    xs = [staleness_multiplier(d) for d in (0, 30, 60, 90, 180)]
    assert all(xs[i] <= xs[i + 1] + 1e-12 for i in range(len(xs) - 1))
    assert staleness_multiplier(None, True) >= 2.0


def test_curve_beyond_last_tenor_stable():
    c = ZeroCurve([0.25, 1, 5, 10], [0.03, 0.04, 0.045, 0.047])
    df = c.discount_factor(30)  # beyond curve → flat extrapolation
    assert np.isfinite(df) and 0 < df < 1


def test_credit_shock_300bps_lowers_price():
    curve = default_curve()
    bond = Bond(100, 0.08, 5, 2)
    base = bond_price(bond, curve, 0.0)
    shocked = bond_price(bond, curve, 0.03)
    assert shocked < base


def test_cold_start_widens_and_runs_offline():
    bonds, trades, curve, meta = make_universe(n_bonds=16, seed=1)
    cold = next(b for b in bonds if b["bond_id"] == meta["cold_start_id"])
    out = ValuationEngine(curve).value_bond(cold, bonds, trades, meta["asof"], top_k=5)
    assert out["status"] in ("success", "insufficient_comparables")
    if out["status"] == "success":
        assert out["interval"]["cold_start"] is True
        assert out["interval"]["staleness_multiplier"] >= 2.0


def test_sparse_fundamentals_matching():
    bonds, trades, _, meta = make_universe(n_bonds=12, seed=2)
    tgt = {**bonds[0], "bond_id": "X", "sector": None, "issuer_id": "ZZ"}
    m = BondMatchingEngine(MatchConfig(require_trades=False, min_feature_coverage=0.25))
    r = m.find_comparable_bonds(tgt, bonds, trades, meta["asof"], top_k=3)
    assert r["status"] in ("success", "insufficient_comparables")
    assert isinstance(r["matches"], list)


def test_matching_without_candidate_trades_is_safe():
    bonds, _, _, meta = make_universe(n_bonds=12, seed=3)
    target = {**bonds[0], "bond_id": "NO_TRADES"}
    m = BondMatchingEngine(MatchConfig(require_trades=False, min_feature_coverage=0.25))
    r = m.find_comparable_bonds(target, bonds[1:], [], meta["asof"], top_k=3)
    assert r["status"] in ("success", "insufficient_comparables")
    assert all(x["latest_trade"] is None for x in r["matches"])


def test_backtest_partitions_keep_dates_disjoint():
    start = date(2026, 1, 1)
    events = [{"date": start + timedelta(days=i), "bond_id": str(j)}
              for i in range(12) for j in range(2)]
    train, calibration, test = _partition_by_date(events, 0.5, 0.25)
    dates = [{e["date"] for e in group} for group in (train, calibration, test)]
    assert dates[0].isdisjoint(dates[1]) and dates[1].isdisjoint(dates[2])
    assert dates[0].isdisjoint(dates[2])
    assert len(train) + len(calibration) + len(test) == len(events)
