import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

try:
    from src.financials.financial_metrics import to_number
except ImportError:
    def to_number(v):
        try:
            x = float(v)
            return x if math.isfinite(x) else None
        except (TypeError, ValueError):
            return None

# ---------------------------------------------------------------- config
DEFAULT_WEIGHTS = {
    "rating": .15, "duration": .15, "seniority_security": .12, "currency": .10,
    "issuer_relationship": .10, "coupon_structure": .08, "sector": .07,
    "liquidity": .08, "coupon_rate": .05, "issue_size": .04,
    "jurisdiction": .03, "optionality": .03,
}
RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-",
           "BB+", "BB", "BB-", "B+", "B", "B-", "CCC", "CC", "C", "D"]
RATING_IDX = {r: i for i, r in enumerate(RATINGS)}
SENIORITY = {"senior secured": 0, "senior": 1, "senior unsecured": 1,
             "subordinated": 2, "tier 2": 2, "junior": 2, "tier 1": 3, "at1": 3}
LEVELS = ["exact_issuer", "related_issuer", "sector_rating", "broad_market"]


@dataclass
class MatchConfig:
    weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    min_feature_coverage: float = 0.6     # share of weight with data on both sides
    max_weighted_distance: float = 0.5
    rating_scale_notches: float = 9.0     # distance 1.0 at this many notches
    sector_rating_max_notches: int = 2    # level-3 rating tolerance
    duration_scale_years: float = 5.0
    coupon_scale_pct: float = 5.0
    size_scale_log: float = math.log(10)  # 10x size ratio => distance 1
    require_trades: bool = True           # eligible only with usable trades <= valuation date
    max_trade_age_days: int = 365         # older trades are ignored (stale)
    recency_half_life_days: float = 30.0
    frequency_window_days: int = 180
    target_trade_count: int = 6           # placeholders: set from your market data
    target_volume: float = 1e7
    reliability_weights: Tuple[float, float, float] = (.4, .3, .3)  # recency, freq, volume
    negative_distance: float = .5
    positive_distance: float = .1


# ---------------------------------------------------------------- extraction
def _clean(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, str) and v.strip().upper() in ("", "N/A", "NA", "NONE", "NULL", "-"):
        return None
    return v


def _get(obj, key):
    return _clean(obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None))


def _str(v):
    v = _clean(v)
    return str(v).strip().lower() if v is not None else None


def _bool(v):
    v = _clean(v)
    if v is None:
        return None
    if isinstance(v, str):
        return {"true": True, "yes": True, "y": True, "1": True,
                "false": False, "no": False, "n": False, "0": False}.get(v.strip().lower())
    return bool(v)


def _date(v) -> Optional[date]:
    v = _clean(v)
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    try:
        return datetime.fromisoformat(str(v)[:10]).date()
    except ValueError:
        return None


def parse_rating(v) -> Optional[int]:
    """'CRISIL AA+/Stable' -> notch index; unknown/short-term -> None."""
    v = _clean(v)
    if v is None:
        return None
    m = re.search(r"(?<![A-Z])(AAA|AA|A|BBB|BB|B|CCC|CC|C|D)([+-]?)(?![A-Z0-9])", str(v).upper())
    return RATING_IDX.get(m.group(1) + m.group(2)) if m else None


def extract_features(bond, valuation_date: date) -> Dict[str, Any]:
    """Normalise a bond (dict/object) into comparable features; missing -> None."""
    g = lambda k: _get(bond, k)
    mat, iss = _date(g("maturity_date")), _date(g("issue_date"))
    ttm = (mat - valuation_date).days / 365.25 if mat else None
    sen = _str(g("seniority"))
    return {
        "bond_id": str(g("bond_id")) if g("bond_id") is not None else None,
        "isin": g("isin"),
        "issuer_id": _str(g("issuer_id")), "parent_issuer_id": _str(g("parent_issuer_id")),
        "guarantor_id": _str(g("guarantor_id")),
        "sector": _str(g("sector")), "country": _str(g("country")),
        "currency": (str(g("currency")).strip().upper() if g("currency") else None),
        "rating": parse_rating(g("rating")),
        "seniority": SENIORITY.get(sen) if sen else None, "secured": _bool(g("secured")),
        "coupon_rate": to_number(g("coupon_rate")), "coupon_type": _str(g("coupon_type")),
        "coupon_frequency": to_number(g("coupon_frequency")),
        "issue_size": to_number(g("issue_size")), "face_value": to_number(g("face_value")),
        "issue_date": iss, "maturity_date": mat, "ttm": ttm,
        "duration": to_number(g("modified_duration")) if g("modified_duration") is not None else ttm,
        "callable": _bool(g("callable")), "puttable": _bool(g("puttable")),
        "convertible": _bool(g("convertible")),
    }


# ---------------------------------------------------------------- trades
def prepare_trades(trade_history, valuation_date: date, currency, cfg: MatchConfig) -> Dict[str, List[dict]]:
    """Group trades by bond_id; drop future, stale, wrong-currency or undated trades."""
    out: Dict[str, List[dict]] = {}
    rows = trade_history.to_dict("records") if hasattr(trade_history, "to_dict") else (trade_history or [])
    for t in rows:
        bid, d = _get(t, "bond_id"), _date(_get(t, "trade_date"))
        if bid is None or d is None or d > valuation_date:
            continue
        if (valuation_date - d).days > cfg.max_trade_age_days:
            continue
        out.setdefault(str(bid), []).append({
            "date": d, "age_days": (valuation_date - d).days,
            "clean_price": to_number(_get(t, "clean_price")), "dirty_price": to_number(_get(t, "dirty_price")),
            "yield": to_number(_get(t, "yield")), "spread_bps": to_number(_get(t, "spread_bps")),
            "volume": to_number(_get(t, "trade_volume")),
            "currency": (str(_get(t, "trade_currency")).upper() if _get(t, "trade_currency") else None),
        })
    for v in out.values():
        v.sort(key=lambda x: x["date"], reverse=True)
    return out


def liquidity_profile(trades: List[dict], cfg: MatchConfig) -> Dict[str, Any]:
    win = [t for t in trades if t["age_days"] <= cfg.frequency_window_days]
    vol = sum(t["volume"] for t in win if t["volume"] is not None)
    freq_s = min(len(win) / cfg.target_trade_count, 1.0)
    vol_s = min(vol / cfg.target_volume, 1.0)
    rec_s = math.exp(-math.log(2) * trades[0]["age_days"] / cfg.recency_half_life_days) if trades else 0.0
    w = cfg.reliability_weights
    rel = (w[0] * rec_s + w[1] * freq_s + w[2] * vol_s) / sum(w) if trades else 0.0
    return {"trades_in_window": len(win), "window_days": cfg.frequency_window_days,
            "volume_in_window": vol, "recency_score": round(rec_s, 4),
            "frequency_score": round(freq_s, 4), "volume_score": round(vol_s, 4),
            "liquidity_score": 0.5 * freq_s + 0.5 * vol_s, "trade_reliability": round(rel, 4)}


# ---------------------------------------------------------------- filters
def _structure_class(ct):
    if ct is None:
        return None
    return "floating" if ct.startswith(("float", "frn", "variable")) else \
           "zero" if ct.startswith("zero") else "fixed"


def hard_reject(t: dict, c: dict, valuation_date: date) -> Optional[str]:
    """Reason a candidate is ineligible, else None. Missing data never passes currency."""
    if c["bond_id"] == t["bond_id"]:
        return "same_bond"
    if not t["currency"] or not c["currency"]:
        return "currency_unknown"
    if t["currency"] != c["currency"]:
        return "currency_mismatch"
    if c["maturity_date"] and c["maturity_date"] <= valuation_date:
        return "matured"
    if c["issue_date"] and c["issue_date"] > valuation_date:
        return "not_yet_issued"
    if None not in (t["convertible"], c["convertible"]) and t["convertible"] != c["convertible"]:
        return "convertible_mismatch"
    a, b = _structure_class(t["coupon_type"]), _structure_class(c["coupon_type"])
    if a and b and a != b:
        return "coupon_structure_incompatible"
    return None


def _related(t, c) -> bool:
    ids = lambda f: {f["issuer_id"], f["parent_issuer_id"], f["guarantor_id"]} - {None}
    if t["issuer_id"] and t["issuer_id"] == c["issuer_id"]:
        return False
    return bool(ids(t) & ids(c))


def matching_level(t, c, cfg: MatchConfig) -> Optional[str]:
    if t["issuer_id"] and t["issuer_id"] == c["issuer_id"]:
        return "exact_issuer"
    if _related(t, c):
        return "related_issuer"
    if t["sector"] and t["sector"] == c["sector"] and None not in (t["rating"], c["rating"]) \
            and abs(t["rating"] - c["rating"]) <= cfg.sector_rating_max_notches:
        return "sector_rating"
    return "broad_market"


# ---------------------------------------------------------------- distances (each in [0,1] or None)
def _cat(a, b):
    return None if a is None or b is None else float(a != b)


def _num(a, b, scale):
    return None if a is None or b is None else min(abs(a - b) / scale, 1.0)


def _avg(parts):
    p = [x for x in parts if x is not None]
    return sum(p) / len(p) if p else None


def feature_distances(t, c, liq_t, liq_c, cfg: MatchConfig) -> Dict[str, Optional[float]]:
    if t["issuer_id"] is None or c["issuer_id"] is None:
        rel = None
    elif t["issuer_id"] == c["issuer_id"]:
        rel = 0.0
    else:
        rel = 0.5 if _related(t, c) else 1.0
    size = None
    if t["issue_size"] and c["issue_size"] and t["issue_size"] > 0 and c["issue_size"] > 0:
        size = min(abs(math.log(t["issue_size"] / c["issue_size"])) / cfg.size_scale_log, 1.0)
    return {
        "rating": _num(t["rating"], c["rating"], cfg.rating_scale_notches),
        "duration": _num(t["duration"], c["duration"], cfg.duration_scale_years),
        "seniority_security": _avg([_num(t["seniority"], c["seniority"], 3.0),
                                    _cat(t["secured"], c["secured"])]),
        "currency": _cat(t["currency"], c["currency"]),
        "issuer_relationship": rel,
        "coupon_structure": _avg([_cat(t["coupon_type"], c["coupon_type"]),
                                  _cat(t["coupon_frequency"], c["coupon_frequency"])]),
        "sector": _cat(t["sector"], c["sector"]),
        "liquidity": _num(liq_t, liq_c, 1.0),
        "coupon_rate": _num(t["coupon_rate"], c["coupon_rate"], cfg.coupon_scale_pct),
        "issue_size": size,
        "jurisdiction": _cat(t["country"], c["country"]),
        "optionality": _avg([_cat(t[k], c[k]) for k in ("callable", "puttable", "convertible")]),
    }


def weighted_gower(dists: Dict[str, Optional[float]], weights: Dict[str, float]) -> Tuple[Optional[float], float]:
    """Return (weighted distance over available features, feature coverage).
    Missing features are excluded from the distance and reduce coverage; never counted as matches."""
    total = sum(weights.values())
    avail = sum(w for k, w in weights.items() if dists.get(k) is not None)
    if avail <= 0 or total <= 0:
        return None, 0.0
    d = sum(w * dists[k] for k, w in weights.items() if dists.get(k) is not None) / avail
    return d, avail / total


# ---------------------------------------------------------------- explainer
def explain(t, c, dists, coverage, trades, cfg: MatchConfig) -> Dict[str, List[str]]:
    pos, neg, miss, warn = [], [], [], []
    for k, d in dists.items():
        if d is None:
            miss.append(k)
        elif d <= cfg.positive_distance:
            pos.append(f"{k}: close match (distance {d:.2f})")
        elif d >= cfg.negative_distance:
            neg.append(f"{k}: differs (distance {d:.2f})")
    if t["rating"] is not None and c["rating"] is not None and t["rating"] != c["rating"]:
        neg.append(f"rating differs by {abs(t['rating'] - c['rating'])} notch(es)")
    if coverage < 0.8:
        warn.append(f"low feature coverage {coverage:.0%}")
    if trades and trades[0]["age_days"] > 90:
        warn.append(f"latest trade is {trades[0]['age_days']} days old")
    if trades and trades[0]["volume"] is None:
        warn.append("latest trade has no volume")
    if None not in (t["callable"], c["callable"]) and t["callable"] != c["callable"]:
        warn.append("callable status differs")
    return {"positive_factors": pos, "negative_factors": neg,
            "missing_features": miss, "warnings": warn}


# ---------------------------------------------------------------- engine
class BondMatchingEngine:
    def __init__(self, config: Optional[MatchConfig] = None):
        self.cfg = config or MatchConfig()

    def find_comparable_bonds(self, target_bond, historical_bonds, trade_history,
                              valuation_date, top_k: int = 5) -> Dict[str, Any]:
        cfg = self.cfg
        vdate = _date(valuation_date)
        if vdate is None:
            raise ValueError("valuation_date must be a valid date")
        t = extract_features(target_bond, vdate)
        rows = historical_bonds.to_dict("records") if hasattr(historical_bonds, "to_dict") \
            else list(historical_bonds or [])
        result = {"target_bond_id": t["bond_id"], "valuation_date": vdate.isoformat(),
                  "status": "insufficient_comparables", "total_candidates_considered": len(rows),
                  "eligible_candidates": 0, "matches": [], "warnings": []}
        if not rows:
            result["warnings"].append("no historical bonds supplied")
            return result
        if not t["currency"]:
            result["warnings"].append("target currency missing: cannot verify any candidate")
            return result

        trades = prepare_trades(trade_history, vdate, t["currency"], cfg)
        liq_t = liquidity_profile(trades.get(t["bond_id"], []), cfg)["liquidity_score"] \
            if trades.get(t["bond_id"]) else None
        if liq_t is None:
            result["warnings"].append("target has no usable trades: liquidity distance unavailable")

        scored, rejects = [], {}
        for r in rows:
            c = extract_features(r, vdate)
            reason = hard_reject(t, c, vdate)
            # keep only trades in the bond's own currency
            ctr = [x for x in trades.get(c["bond_id"], []) if x["currency"] in (None, c["currency"])]
            if reason is None and cfg.require_trades and not ctr:
                reason = "no_usable_trades"
            if reason:
                rejects[reason] = rejects.get(reason, 0) + 1
                continue
            liq = liquidity_profile(ctr, cfg)
            dists = feature_distances(t, c, liq_t, liq["liquidity_score"] if ctr else None, cfg)
            dist, cov = weighted_gower(dists, cfg.weights)
            if dist is None or cov < cfg.min_feature_coverage or dist > cfg.max_weighted_distance:
                rejects["below_threshold"] = rejects.get("below_threshold", 0) + 1
                continue
            level = matching_level(t, c, cfg)
            scored.append((LEVELS.index(level), dist, -liq["trade_reliability"], c["bond_id"] or "",
                           c, level, dists, cov, ctr, liq))

        result["eligible_candidates"] = len(scored)
        if rejects:
            result["warnings"].append(f"rejected candidates: {dict(sorted(rejects.items()))}")
        if not scored:
            return result

        scored.sort(key=lambda s: s[:4])  # hierarchy level, distance, reliability, id (deterministic)
        for _, dist, _, _, c, level, dists, cov, ctr, liq in scored[:top_k]:
            lt = ctr[0] if ctr else None
            result["matches"].append({
                "bond_id": c["bond_id"], "isin": c["isin"], "matching_level": level,
                "structural_similarity": round(100 * (1 - dist), 2),
                "weighted_distance": round(dist, 4), "feature_coverage": round(cov, 4),
                "trade_reliability": liq["trade_reliability"],
                "latest_trade": ({**lt, "date": lt["date"].isoformat()} if lt else None),
                "liquidity": liq,
                "feature_distances": {k: (None if v is None else round(v, 4)) for k, v in dists.items()},
                "explanation": explain(t, c, dists, cov, ctr, cfg),
            })
        result["status"] = "success"
        return result


if __name__ == "__main__":
    import json
    target = {"bond_id": "T", "isin": "INE000T", "issuer_id": "A", "sector": "NBFC", "country": "IN",
              "currency": "INR", "rating": "AA", "seniority": "senior", "secured": True,
              "coupon_rate": 9.5, "coupon_type": "fixed", "coupon_frequency": 2,
              "issue_size": 5e8, "maturity_date": "2029-06-30", "modified_duration": 2.2}
    hist = [{**target, "bond_id": "H1", "isin": "INE000H1", "rating": "AA-", "coupon_rate": 9.8,
             "maturity_date": "2028-12-31", "modified_duration": 1.8},
            {**target, "bond_id": "H2", "isin": "INE000H2", "issuer_id": "B", "rating": "A+"},
            {**target, "bond_id": "H3", "currency": "USD"}]
    trades = [{"bond_id": b, "trade_date": d, "clean_price": 99.1, "yield": 9.9, "trade_volume": 2e6,
               "trade_currency": "INR"} for b, d in [("H1", "2026-11-20"), ("H1", "2026-12-01"),
                                                    ("H2", "2026-10-15"), ("H1", "2027-01-05"),
                                                    ("T", "2026-11-25")]]
    print(json.dumps(BondMatchingEngine().find_comparable_bonds(target, hist, trades, "2026-12-04"),
                     indent=2, default=str))
