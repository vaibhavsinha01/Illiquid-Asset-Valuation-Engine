import random
from datetime import timedelta
from typing import Dict, List, Optional

import numpy as np

from src.matching_engine.engine import BondMatchingEngine, MatchConfig, _date, extract_features
from src.utils.logger import get_logger
from src.valuation.engine import (ValuationConfig, comparable_spreads, conformal_quantile,
                                  estimate, fit_betas, trade_spread)
from src.valuation.uncertainty import staleness_multiplier

logger = get_logger(__name__)
LEVELS = (0.5, 0.8, 0.9, 0.95)


def _rows(x):
    return x.to_dict("records") if hasattr(x, "to_dict") else list(x)


def build_events(bonds, trades, curve, match_cfg: Optional[MatchConfig] = None,
                 cfg: Optional[ValuationConfig] = None, max_events: Optional[int] = None) -> List[dict]:
    """One event per (bond, trade day): value the bond the day before, truth = its traded spread.
    Only information up to the day before the trade is used (no look-ahead)."""
    cfg = cfg or ValuationConfig()
    matcher = BondMatchingEngine(match_cfg)
    brow, trows = _rows(bonds), _rows(trades)
    seen, events = set(), []
    for tr in sorted(trows, key=lambda r: (str(r["trade_date"]), str(r["bond_id"]))):
        d, bid = _date(tr["trade_date"]), tr["bond_id"]
        if (bid, d) in seen:
            continue
        seen.add((bid, d))
        target = next((b for b in brow if b["bond_id"] == bid), None)
        if target is None:
            continue
        v = d - timedelta(days=1)
        tf = extract_features(target, v)
        truth = trade_spread(tf, {"dirty_price": tr.get("dirty_price"), "clean_price": tr.get("clean_price")},
                             d, curve, cfg)
        if truth is None:
            continue
        pool = [b for b in brow if b["bond_id"] != bid]
        m = matcher.find_comparable_bonds(target, pool, trows, v)
        hist = {f["bond_id"]: f for f in (extract_features(b, v) for b in pool)}
        comps = comparable_spreads(tf, m["matches"], hist, curve, cfg, [])
        events.append({"date": d, "bond_id": bid, "truth": truth, "comps": comps,
                       "baseline": _baseline(tf, pool, trows, v, curve, cfg),
                       "mean_comp_age_days": float(np.mean([c["age_days"] for c in comps])) if comps else None,
                       "cold_start": not any(str(x["bond_id"]) == str(bid) and _date(x["trade_date"]) <= v
                                             for x in trows if _date(x.get("trade_date")) is not None)})
        if max_events and len(events) >= max_events:
            break
    return events


def _baseline(tf, pool, trows, v, curve, cfg) -> Optional[float]:
    """Naive benchmark: mean latest spread of same-sector, same-rating bonds (else same rating)."""
    latest: Dict[str, dict] = {}
    for tr in trows:
        d = _date(tr["trade_date"])
        if d <= v and (tr["bond_id"] not in latest or d > latest[tr["bond_id"]]["d"]):
            latest[tr["bond_id"]] = {"d": d, "tr": tr}
    same_r, same_rs = [], []
    for b in pool:
        f, l = extract_features(b, v), latest.get(b["bond_id"])
        if l is None or f["rating"] != tf["rating"] or tf["rating"] is None:
            continue
        s = trade_spread(f, l["tr"], l["d"], curve, cfg)
        if s is not None:
            same_r.append(s)
            if f["sector"] == tf["sector"]:
                same_rs.append(s)
    pick = same_rs or same_r
    return float(np.mean(pick)) if pick else None


def fit_event_betas(events, alpha: float = 1.0) -> Optional[np.ndarray]:
    X = [c["deltas"] for e in events for c in e["comps"]]
    y = [e["truth"] - c["spread"] for e in events for c in e["comps"]]
    return fit_betas(X, y, alpha) if len(X) >= 3 else None


def _scores(events, betas, cfg):
    out = []
    for e in events:
        est = estimate(e["comps"], betas, cfg)
        if est and len(e["comps"]) >= cfg.min_comparables:
            out.append((e, est))
    return out


def _partition_by_date(events, train_frac: float, calib_frac: float):
    dates = sorted({e["date"] for e in events})
    if not 0 < train_frac < 1 or not 0 < calib_frac < 1 or train_frac + calib_frac >= 1:
        raise ValueError("train_frac and calib_frac must be positive and sum to less than one")
    n_train = int(len(dates) * train_frac)
    n_cal = int(len(dates) * calib_frac)
    if n_train < 1 or n_cal < 1 or n_train + n_cal >= len(dates):
        raise ValueError("not enough distinct event dates for train/calibration/test partitions")
    train_end, cal_end = dates[n_train - 1], dates[n_train + n_cal - 1]
    train = [e for e in events if e["date"] <= train_end]
    cal = [e for e in events if train_end < e["date"] <= cal_end]
    test = [e for e in events if e["date"] > cal_end]
    return train, cal, test


def evaluate(events, cfg: Optional[ValuationConfig] = None, train_frac: float = 0.5,
             calib_frac: float = 0.25,
             levels=LEVELS, adjust: bool = True, alpha: float = 1.0) -> dict:
    """Date-grouped train/calibration/test split with no shared event dates."""
    cfg = cfg or ValuationConfig()
    events = sorted(events, key=lambda e: (e["date"], e["bond_id"]))
    train, cal, test = _partition_by_date(events, train_frac, calib_frac)
    betas = fit_event_betas(train, alpha) if adjust else None
    def widen(e):
        return staleness_multiplier(e.get("mean_comp_age_days"), e.get("cold_start", False))

    cal_s = [abs(e["truth"] - est["spread"]) / (est["sigma"] * widen(e))
             for e, est in _scores(cal, betas, cfg)]
    scored = _scores(test, betas, cfg)
    rep = {"n_train_events": len(train), "n_calibration": len(cal_s), "n_test": len(scored),
           "train_end": train[-1]["date"].isoformat(), "calibration_end": cal[-1]["date"].isoformat(),
           "test_start": test[0]["date"].isoformat(), "betas": None if betas is None else betas.tolist()}
    if not scored:
        return {**rep, "status": "insufficient_events"}
    err = np.array([abs(e["truth"] - est["spread"]) for e, est in scored]) * 1e4
    base = [abs(e["truth"] - e["baseline"]) * 1e4 for e, _ in scored if e["baseline"] is not None]
    rep.update({"status": "ok", "mae_bps": float(err.mean()),
                "baseline_mae_bps": float(np.mean(base)) if base else None, "n_baseline": len(base),
                "levels": {}, "qhat": {}})
    for lv in levels:
        q = conformal_quantile(cal_s, lv)
        if q is None:
            rep["levels"][lv] = None
            continue
        rep["qhat"][lv] = q
        hw = np.array([q * est["sigma"] * widen(e) for e, est in scored]) * 1e4
        miss = err - hw
        a = 1 - lv
        rep["levels"][lv] = {"coverage": float(np.mean(err <= hw)), "mean_width_bps": float(2 * hw.mean()),
                             "interval_score_bps": float(np.mean(2 * hw + (2 / a) * np.maximum(miss, 0)))}
        if lv == 0.9:
            strata = {"cold_start": [], "stale": [], "fresh": []}
            for (e, _), error, width in zip(scored, err, hw):
                group = "cold_start" if e.get("cold_start") else \
                        "stale" if (e.get("mean_comp_age_days") or 0) > 30 else "fresh"
                strata[group].append((error, width))
            rep["coverage_by_group"] = {
                name: {"n": len(rows), "coverage": float(np.mean([x <= w for x, w in rows]))}
                for name, rows in strata.items() if rows
            }
    logger.info("backtest: %s", {k: v for k, v in rep.items() if k != "levels"})
    return rep


def tune_weights(bonds, trades, curve, base: Optional[MatchConfig] = None, cfg=None,
                 n_iter: int = 20, seed: int = 0, calib_frac: float = 0.5, max_events: int = 200):
    """Random-perturbation search of matcher weights on the earlier (calibration) events only."""
    base = base or MatchConfig()
    rng, best_w = random.Random(seed), dict(base.weights)

    def mae(w):
        ev = build_events(bonds, trades, curve, MatchConfig(weights=w), cfg, max_events)
        ev = sorted(ev, key=lambda e: e["date"])[: max(1, int(len(ev) * calib_frac))]
        sc = _scores(ev, None, cfg or ValuationConfig())
        return float(np.mean([abs(e["truth"] - est["spread"]) for e, est in sc])) if sc else float("inf")

    best = mae(best_w)
    for _ in range(n_iter):
        w = {k: max(v * rng.uniform(0.5, 1.5), 1e-3) for k, v in best_w.items()}
        tot = sum(w.values())
        w = {k: v / tot for k, v in w.items()}
        m = mae(w)
        if m < best:
            best, best_w = m, w
    return best_w, best
