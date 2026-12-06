import math
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.stats import norm

from src.financial_utils.cash_flow_discounting import Bond, bond_price
from src.financial_utils.ytm_spreads import calculate_ytm, calculate_z_spread
from src.matching_engine.engine import (BondMatchingEngine, MatchConfig, _date,
                                        _structure_class, extract_features)
from src.valuation.uncertainty import staleness_multiplier

DELTA_FEATURES = ("rating", "duration", "secured")


@dataclass
class ValuationConfig:
    coupon_in_percent: bool = True
    default_frequency: int = 2
    face: float = 100.0
    rel_floor: float = 0.1
    prior_sigma_bps: float = 100.0
    daily_vol_bps: float = 0.5
    distance_bps_per_unit: float = 100.0
    floor_bps: float = 10.0
    min_comparables: int = 2
    stress_shifts_bps: tuple = (-100, 100)


def curve_at(curve, d):
    return curve(d) if callable(curve) else curve


def make_bond(f: Dict[str, Any], on, cfg: ValuationConfig) -> Optional[Bond]:
    if f["coupon_rate"] is None or f["maturity_date"] is None:
        return None
    years = (f["maturity_date"] - on).days / 365.25
    if years <= 0:
        return None
    c = f["coupon_rate"] / 100 if cfg.coupon_in_percent else f["coupon_rate"]
    freq = int(f["coupon_frequency"] or cfg.default_frequency)
    try:
        return Bond(cfg.face, c, years, freq)
    except ValueError:
        return None


def trade_spread(bond_feats, trade: dict, trade_date, curve, cfg: ValuationConfig):
    """Z-spread (decimal) implied by a trade, or None. Prefers dirty price."""
    bond = make_bond(bond_feats, trade_date, cfg)
    price = trade.get("dirty_price") or trade.get("clean_price")
    if bond is None or not price or price <= 0:
        return None
    try:
        return calculate_z_spread(bond, price, curve_at(curve, trade_date))
    except ValueError:
        return None


def deltas(t: dict, c: dict) -> np.ndarray:
    out = []
    for k in DELTA_FEATURES:
        a, b = t[k], c[k]
        out.append(0.0 if a is None or b is None else float(a) - float(b))
    return np.array(out)


def comparable_spreads(target_feats, matches, hist_feats, curve, cfg, warnings) -> List[dict]:
    comps = []
    for m in matches:
        lt = m["latest_trade"]
        if not lt:
            warnings.append(f"{m['bond_id']}: no trade history; usable for ranking only")
            continue
        d = _date(lt["date"])
        s = trade_spread(hist_feats[m["bond_id"]], lt, d, curve, cfg)
        if s is None:
            warnings.append(f"{m['bond_id']}: spread not derivable from latest trade")
            continue
        if not lt.get("dirty_price"):
            warnings.append("clean price used where dirty price missing: accrued interest ignored")
        comps.append({"bond_id": m["bond_id"], "spread": s, "age_days": lt["age_days"],
                      "similarity": m["structural_similarity"], "distance": m["weighted_distance"],
                      "reliability": m["trade_reliability"],
                      "deltas": deltas(target_feats, hist_feats[m["bond_id"]])})
    return comps


def estimate(comps: List[dict], betas: Optional[np.ndarray], cfg: ValuationConfig) -> Optional[dict]:
    """Weighted adjusted-spread estimate with additive uncertainty components (decimal units)."""
    if not comps:
        return None
    b = np.zeros(len(DELTA_FEATURES)) if betas is None else np.asarray(betas)
    adj = np.array([c["spread"] + b @ c["deltas"] for c in comps])
    w = np.array([max(c["similarity"] / 100, 1e-6) * max(c["reliability"], cfg.rel_floor) for c in comps])
    w = w / w.sum()
    mean = float(w @ adj)
    n_eff = float(1 / np.sum(w ** 2))
    bps = 1e-4
    if n_eff >= 2:
        var = float(w @ (adj - mean) ** 2) * n_eff / (n_eff - 1)
        s_disp = math.sqrt(var * (1 + 1 / n_eff))
    else:
        s_disp = cfg.prior_sigma_bps * bps
    s_stale = cfg.daily_vol_bps * bps * math.sqrt(float(w @ [c["age_days"] for c in comps]))
    s_match = cfg.distance_bps_per_unit * bps * float(w @ [c["distance"] for c in comps])
    parts = {"dispersion": s_disp, "staleness": s_stale, "match_quality": s_match,
             "floor": cfg.floor_bps * bps}
    return {"spread": mean, "sigma": math.sqrt(sum(v * v for v in parts.values())),
            "sigma_components": parts, "n_eff": n_eff, "weights": w.tolist()}


def conformal_quantile(scores, level: float) -> Optional[float]:
    s = np.sort(np.asarray(scores, dtype=float))
    k = math.ceil((len(s) + 1) * level)
    return float(s[k - 1]) if 0 < k <= len(s) else None


def fit_betas(deltas_list, y, alpha: float = 1.0) -> np.ndarray:
    """Ridge fit of (target spread - comparable spread) on feature deltas, no intercept."""
    X, y = np.asarray(deltas_list, dtype=float), np.asarray(y, dtype=float)
    return np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ y)


def blend_weights(n_eff: float, sigma_bps: float, n_comps: int, min_comps: int) -> Dict[str, float]:
    """Peer weight rises with effective comps / low uncertainty; else lean on DCF."""
    cov = min(n_eff / max(min_comps, 1), 1.0) * min(n_comps / max(min_comps, 1), 1.0)
    conf = 1.0 / (1.0 + max(sigma_bps, 0.0) / 100.0)
    w_peer = float(np.clip(0.5 * cov + 0.5 * conf, 0.15, 0.85))
    return {"peer": w_peer, "dcf": 1.0 - w_peer, "coverage": cov, "confidence": conf}


class ValuationEngine:
    def __init__(self, curve, cfg: Optional[ValuationConfig] = None,
                 match_cfg: Optional[MatchConfig] = None,
                 betas: Optional[np.ndarray] = None, qhat: Optional[Dict[float, float]] = None):
        self.curve, self.cfg, self.betas = curve, cfg or ValuationConfig(), betas
        self.matcher = BondMatchingEngine(match_cfg)
        self.qhat = qhat or {}

    def value_bond(self, target, historical_bonds, trade_history, valuation_date,
                   level: float = 0.9, top_k: int = 5) -> Dict[str, Any]:
        cfg, vdate = self.cfg, _date(valuation_date)
        m = self.matcher.find_comparable_bonds(target, historical_bonds, trade_history, vdate, top_k)
        out = {"target_bond_id": m["target_bond_id"], "valuation_date": vdate.isoformat(),
               "status": "insufficient_comparables", "level": level, "point": None,
               "interval": None, "uncertainty": None, "comparables": [],
               "warnings": list(m["warnings"])}
        t = extract_features(target, vdate)
        if _structure_class(t["coupon_type"]) == "floating":
            out["status"] = "unsupported_structure"
            out["warnings"].append("floating-rate bonds are not supported by the spread pricer")
            return out
        rows = historical_bonds.to_dict("records") if hasattr(historical_bonds, "to_dict") else historical_bonds
        hist = {f["bond_id"]: f for f in (extract_features(r, vdate) for r in rows)}
        comps = comparable_spreads(t, m["matches"], hist, self.curve, cfg, out["warnings"])
        out["warnings"] = sorted(set(out["warnings"]))
        est = estimate(comps, self.betas, cfg)
        bond = make_bond(t, vdate, cfg)
        if est is None or len(comps) < cfg.min_comparables or bond is None:
            if bond is None:
                out["warnings"].append("target coupon/maturity missing: cannot price")
            return out

        q = self.qhat.get(level)
        calibrated = q is not None
        q = q if calibrated else float(norm.ppf((1 + level) / 2))
        s, half = est["spread"], q * est["sigma"]
        curve = curve_at(self.curve, vdate)
        price = lambda sp: bond_price(bond, curve, sp)
        peer_px, dcf_px = price(s), price(0.0)  # peer + DCF; core formulas unchanged
        w = blend_weights(est["n_eff"], est["sigma"] * 1e4, len(comps), cfg.min_comparables)
        try:
            ytm = calculate_ytm(bond, peer_px) * 100
        except ValueError:
            ytm = None
        # cold-start / staleness: widen bands only (point estimate math stays locked)
        ages = [c["age_days"] for c in comps]
        mean_age = float(np.mean(ages)) if ages else None
        rows_tr = trade_history.to_dict("records") if hasattr(trade_history, "to_dict") else (trade_history or [])
        tid = str(t.get("bond_id"))
        cold = not any(
            str(tr.get("bond_id")) == tid and (d := _date(tr.get("trade_date"))) is not None and d <= vdate
            for tr in rows_tr
        )
        stale_m = staleness_multiplier(mean_age, cold_start=cold)
        half_w = half * stale_m
        out.update({
            "status": "success",
            "point": {"spread_bps": s * 1e4, "price": peer_px, "ytm_pct": ytm},
            "blend": {**w, "peer_price": peer_px, "dcf_price": dcf_px,
                      "blended_price": w["peer"] * peer_px + w["dcf"] * dcf_px},
            "interval": {"spread_bps": [(s - half_w) * 1e4, (s + half_w) * 1e4],
                         "price": [price(s + half_w), price(s - half_w)],
                         "calibrated": calibrated, "multiplier": q,
                         "staleness_multiplier": stale_m, "mean_comp_age_days": mean_age,
                         "cold_start": cold},
            "uncertainty": {"sigma_bps": est["sigma"] * 1e4, "n_eff": est["n_eff"],
                            "components_bps": {k: v * 1e4 for k, v in est["sigma_components"].items()}},
            "stress": {f"{b:+d}bps": bond_price(bond, curve.parallel_shift(b / 1e4), s)
                       for b in cfg.stress_shifts_bps},
            "comparables": [{"bond_id": c["bond_id"], "spread_bps": c["spread"] * 1e4,
                             "age_days": c["age_days"], "weight": wt}
                            for c, wt in zip(comps, est["weights"])],
        })
        if not calibrated:
            out["warnings"].append("interval uses a normal quantile, not conformal calibration")
        if cold:
            out["warnings"].append("cold-start target: interval widened; no own trade history")
        return out
