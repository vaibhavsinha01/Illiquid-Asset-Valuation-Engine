"""Invariant / edge-case tests for Problem 2 valuation engine."""
from datetime import date, timedelta

import numpy as np
import pytest

from src.data_pipeline.synthetic import default_curve, make_universe
from src.financial_utils.cash_flow_discounting import Bond, bond_price
from src.financial_utils.ytm_spreads import calculate_z_spread
from src.financial_utils.zero_curve import ZeroCurve
from src.matching_engine.engine import BondMatchingEngine, MatchConfig
from src.valuation.engine import ValuationEngine
from src.valuation.backtest import _partition_by_date, build_events
from src.valuation.uncertainty import staleness_multiplier
from src.data_pipeline.synthetic import synthetic_price
from src.eval.market_validation import validate_peer_sample, validate_sample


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


def test_synthetic_price_roundtrips_known_z_spread():
    curve = default_curve()
    td, maturity, spread = date(2026, 1, 1), date(2031, 1, 1), 0.0175
    price = synthetic_price(8.25, maturity, td, spread, curve)
    recovered = calculate_z_spread(Bond(100, 0.0825, (maturity - td).days / 365.25, 2),
                                   price, curve)
    assert recovered == pytest.approx(spread, abs=1e-9)


def test_synthetic_first_trade_is_a_cold_start_backtest_event():
    bonds, trades, curve, _ = make_universe(n_bonds=12, seed=7)
    events = build_events(bonds, trades, curve, MatchConfig(require_trades=True))
    cold_events = [e for e in events if e["bond_id"].startswith("FIRST")]
    assert len(cold_events) == 3
    assert all(e["cold_start"] and len(e["comps"]) >= 2 for e in cold_events)


def test_no_peer_and_unknown_currency_return_clear_status():
    bonds, _, _, meta = make_universe(n_bonds=8, seed=8)
    engine = BondMatchingEngine()
    no_peer = engine.find_comparable_bonds(bonds[0], [], [], meta["asof"])
    assert no_peer["status"] == "insufficient_comparables"
    assert "no historical bonds supplied" in no_peer["warnings"]
    unknown = {**bonds[0], "currency": None}
    result = engine.find_comparable_bonds(unknown, bonds[1:], [], meta["asof"])
    assert result["status"] == "insufficient_comparables"
    assert any("currency missing" in w for w in result["warnings"])


def test_currency_mismatch_and_future_trade_are_rejected():
    bonds, trades, _, meta = make_universe(n_bonds=8, seed=9)
    target, candidate = bonds[0], bonds[1]
    m = BondMatchingEngine(MatchConfig(require_trades=True))
    wrong_ccy = {**candidate, "currency": "USD"}
    result = m.find_comparable_bonds(target, [wrong_ccy], trades, meta["asof"])
    assert "currency_mismatch" in str(result["warnings"])
    future = [{"bond_id": candidate["bond_id"],
               "trade_date": (date.fromisoformat(meta["asof"]) + timedelta(days=1)).isoformat(),
               "clean_price": 100, "trade_currency": "INR"}]
    result = m.find_comparable_bonds(target, [candidate], future, meta["asof"])
    assert "no_usable_trades" in str(result["warnings"])

    wrong_structure = {**candidate, "coupon_type": "floating"}
    result = m.find_comparable_bonds(target, [wrong_structure], trades, meta["asof"])
    assert "coupon_structure_incompatible" in str(result["warnings"])


def test_missing_coupon_or_maturity_returns_status_instead_of_crashing():
    bonds, trades, curve, meta = make_universe(n_bonds=12, seed=10)
    malformed = {**bonds[0], "coupon_rate": None, "maturity_date": None}
    result = ValuationEngine(curve).value_bond(malformed, bonds[1:], trades, meta["asof"])
    assert result["status"] == "insufficient_comparables"
    assert any("coupon/maturity missing" in w for w in result["warnings"])


def test_user_supplied_market_sample_runs_lagged_markout():
    result = validate_sample()
    assert result["status"] == "ok"
    assert result["usable_rows"] == 33 and result["n_isins"] == 3
    assert result["price_markout"]["n"] == 30
    assert np.isfinite(result["price_markout"]["carry_mae_points"])


def test_combined_market_sample_runs_asof_peer_backtest():
    result = validate_peer_sample()
    assert result["status"] == "ok"
    assert result["n_isins"] == 3 and result["n_observations"] == 33
    assert result["n_test_events"] > 0
    assert result["mae_bps"] < result["baseline_mae_bps"]
