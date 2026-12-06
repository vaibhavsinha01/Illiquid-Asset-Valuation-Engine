"""Historical price and peer mark-outs for the supplied combined bond sample."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.financial_utils.cash_flow_discounting import Bond, bond_price
from src.financial_utils.ytm_spreads import calculate_z_spread
from src.financial_utils.zero_curve import ZeroCurve
from src.matching_engine.engine import MatchConfig
from src.valuation.backtest import build_events, evaluate

DATA = Path(__file__).parents[1] / "data_pipeline" / "data" / "combined_bonds_with_benchmark_clean.csv"
REQUIRED = ("date", "isin", "issuer", "coupon_rate", "maturity_date", "rating",
            "remaining_years", "benchmark_yield", "weighted_avg_price", "weighted_avg_ytm")


def _bond(row):
    return Bond(100.0, float(row.coupon_rate) / 100.0, float(row.remaining_years), 2)


def _curve(rate_pct):
    rate = float(rate_pct) / 100.0
    return ZeroCurve([0.01, 30.0], [rate, rate])


def _load(path):
    df = pd.read_csv(path)
    missing = sorted(set(REQUIRED) - set(df.columns))
    if missing:
        raise ValueError(f"market sample missing required columns: {missing}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for col in REQUIRED[6:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=list(REQUIRED)).sort_values(["isin", "date"]).reset_index(drop=True)


def validate_sample(path=DATA) -> dict:
    """Measure within-ISIN spread-carry price errors and price-persistence baseline."""
    df = _load(path)
    if len(df) < 2:
        raise ValueError("market sample needs at least two valid observations")
    by_isin, z_values, carry_errors, baseline_errors, marks = {}, [], [], [], []
    for isin, group in df.groupby("isin", sort=True):
        group = group.sort_values("date").reset_index(drop=True)
        z = [calculate_z_spread(_bond(r), float(r.weighted_avg_price), _curve(r.benchmark_yield))
             for r in group.itertuples()]
        z_values.extend(z)
        c_err, b_err = [], []
        for i in range(1, len(group)):
            prev, row = group.iloc[i - 1], group.iloc[i]
            predicted = bond_price(_bond(row), _curve(row.benchmark_yield), z[i - 1])
            actual, prior = float(row.weighted_avg_price), float(prev.weighted_avg_price)
            c_err.append(predicted - actual)
            b_err.append(prior - actual)
            marks.append({"isin": str(isin), "date": row.date.date().isoformat(),
                          "actual_price": actual, "carry_price": predicted,
                          "prior_price_baseline": prior, "prior_zspread_bps": z[i - 1] * 1e4})
        carry_errors.extend(c_err)
        baseline_errors.extend(b_err)
        by_isin[str(isin)] = {"n_observations": len(group), "n_markouts": len(c_err),
                              "carry_mae_points": float(np.mean(np.abs(c_err))) if c_err else None,
                              "prior_price_mae_points": float(np.mean(np.abs(b_err))) if b_err else None}
    spread = (df.weighted_avg_ytm - df.benchmark_yield) * 100
    spread_diff = (spread - df.credit_spread_bps) if "credit_spread_bps" in df else None
    return {
        "status": "ok", "source_file": Path(path).name,
        "source_attribution": "user-provided combined NSE and CCIL dataset",
        "sources": {"NSE": "https://www.nseindia.com/report-detail/cbm-trades-archives",
                    "CCIL": "https://www.ccilindia.com/"},
        "input_rows": int(len(pd.read_csv(path))), "usable_rows": int(len(df)),
        "n_isins": int(df["isin"].nunique()), "isins": sorted(df["isin"].astype(str).unique().tolist()),
        "date_from": df.date.min().date().isoformat(), "date_to": df.date.max().date().isoformat(),
        "benchmark_source_counts": df.benchmark_source.value_counts().to_dict()
        if "benchmark_source" in df else {},
        "reported_yield_spread_mean_bps": float(spread.mean()),
        "reported_spread_field_mean_abs_difference_bps": float(np.mean(np.abs(spread_diff)))
        if spread_diff is not None else None,
        "price_implied_zspread_mean_bps": float(np.mean(z_values) * 1e4), "by_isin": by_isin,
        "price_markout": {"n": len(carry_errors),
                          "carry_mae_points": float(np.mean(np.abs(carry_errors))),
                          "prior_price_baseline_mae_points": float(np.mean(np.abs(baseline_errors))),
                          "carry_rmse_points": float(np.sqrt(np.mean(np.square(carry_errors)))),
                          "rows": marks},
        "assumptions": ["semiannual coupon frequency", "flat curve from supplied benchmark tenor",
                        "weighted average price used as clean price"],
    }


def validate_peer_sample(path=DATA) -> dict:
    """Run the engine on real dated trades with strict as-of peer history."""
    df = _load(path)
    curve_points = df.groupby("date").benchmark_yield.mean().sort_index()
    curve_dates = list(curve_points.index)

    def curve_at(value):
        day = pd.Timestamp(value)
        prior = [d for d in curve_dates if d <= day]
        if not prior:
            raise ValueError(f"no benchmark curve available by {day.date()}")
        return _curve(curve_points.loc[prior[-1]])

    bonds, trades = [], []
    for isin, group in df.groupby("isin", sort=True):
        first = group.iloc[0]
        bonds.append({"bond_id": str(isin), "isin": str(isin), "issuer_id": str(first.issuer),
                      "currency": "INR", "country": "IN", "rating": first.rating,
                      "coupon_rate": float(first.coupon_rate), "coupon_type": "fixed",
                      "coupon_frequency": 2, "modified_duration": float(first.remaining_years),
                      "maturity_date": str(first.maturity_date)})
        for row in group.itertuples():
            trades.append({"bond_id": str(isin), "trade_date": row.date.date().isoformat(),
                           "clean_price": float(row.weighted_avg_price), "dirty_price": None,
                           "yield": float(row.weighted_avg_ytm),
                           "trade_volume": float(row.total_trade_value_lakhs) * 100000
                           if hasattr(row, "total_trade_value_lakhs") and pd.notna(row.total_trade_value_lakhs) else None,
                           "trade_currency": "INR"})
    events = build_events(bonds, trades, curve_at,
                          MatchConfig(require_trades=True, min_feature_coverage=0.45,
                                      max_weighted_distance=0.75))
    report = evaluate(events, train_frac=0.3, calib_frac=0.35)
    level = (report.get("levels") or {}).get(0.9)
    return {"status": report.get("status"),
            "source_attribution": "user-provided combined NSE and CCIL dataset",
            "n_isins": len(bonds), "n_observations": len(trades),
            "n_events": len(events), "n_test_events": report.get("n_test"),
            "train_end": report.get("train_end"), "calibration_end": report.get("calibration_end"),
            "test_start": report.get("test_start"), "mae_bps": report.get("mae_bps"),
            "baseline_mae_bps": report.get("baseline_mae_bps"),
            "coverage_90": level.get("coverage") if level else None,
            "mean_width_90_bps": level.get("mean_width_bps") if level else None,
            "winkler_90_bps": level.get("interval_score_bps") if level else None,
            "coverage_by_group": report.get("coverage_by_group", {}),
            "approach": "date-grouped train/calibration/test; peers use trades available before each target date",
            "assumptions": ["semiannual coupon frequency", "flat curve from same-date mean benchmark tenor",
                            "weighted average price used as clean price"]}
