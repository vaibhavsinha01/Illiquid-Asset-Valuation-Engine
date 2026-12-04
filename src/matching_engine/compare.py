"""Alternate bond similarity metrics for side-by-side comparison."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from src.matching_engine.engine import BondMatchingEngine, MatchConfig, extract_features, _date

# numeric feature pack used by euclidean / cosine / mahalanobis
KEYS = ("rating", "duration", "coupon_rate", "seniority")
SCALES = np.array([9.0, 5.0, 5.0, 3.0])  # notches, years, %, seniority levels


def _vec(f: dict) -> np.ndarray:
    return np.array([0.0 if f.get(k) is None else float(f[k]) for k in KEYS])


def _universe(target, hist, vdate):
    t = extract_features(target, vdate)
    rows = hist.to_dict("records") if hasattr(hist, "to_dict") else list(hist or [])
    feats = [extract_features(r, vdate) for r in rows]
    feats = [f for f in feats if f["bond_id"] != t["bond_id"] and f.get("currency") == t.get("currency")]
    return t, feats


def _rank(t, feats, dist_fn, top_k: int) -> List[dict]:
    scored = []
    for f in feats:
        d = dist_fn(t, f)
        if d is None or not np.isfinite(d):
            continue
        scored.append((d, f["bond_id"], f))
    scored.sort(key=lambda x: (x[0], x[1] or ""))
    out = []
    for d, bid, f in scored[:top_k]:
        out.append({
            "bond_id": bid,
            "distance": round(float(d), 4),
            "similarity": round(100 * max(0.0, 1 - float(d)), 2),
            "rating": f.get("rating"),
            "duration": None if f.get("duration") is None else round(float(f["duration"]), 3),
        })
    return out


def euclidean(t, f):
    return float(np.linalg.norm((_vec(t) - _vec(f)) / SCALES))


def cosine(t, f):
    a, b = _vec(t) / SCALES, _vec(f) / SCALES
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return None
    return float(1 - np.dot(a, b) / (na * nb))  # distance = 1 - cosine sim


def mahalanobis_factory(feats):
    X = np.vstack([_vec(f) / SCALES for f in feats]) if feats else np.eye(len(KEYS))
    if len(X) < 2:
        cov = np.eye(len(KEYS))
    else:
        cov = np.cov(X, rowvar=False)
        cov = cov + 1e-6 * np.eye(len(KEYS))
    inv = np.linalg.pinv(cov)

    def dist(t, f):
        d = (_vec(t) - _vec(f)) / SCALES
        return float(np.sqrt(max(d @ inv @ d, 0.0)))
    return dist


def compare_matchers(target, historical_bonds, trade_history, valuation_date, top_k: int = 3) -> Dict[str, Any]:
    """Run Gower (engine), Euclidean, Cosine, Mahalanobis and report overlap."""
    vdate = _date(valuation_date)
    t, feats = _universe(target, historical_bonds, vdate)
    gower = BondMatchingEngine(MatchConfig(require_trades=False)).find_comparable_bonds(
        target, historical_bonds, trade_history or [], vdate, top_k
    )
    gower_rows = [{
        "bond_id": m["bond_id"],
        "distance": m["weighted_distance"],
        "similarity": m["structural_similarity"],
        "rating": None,
        "duration": None,
    } for m in gower.get("matches", [])]

    results = {
        "gower_weighted": gower_rows,
        "euclidean": _rank(t, feats, euclidean, top_k),
        "cosine": _rank(t, feats, cosine, top_k),
        "mahalanobis": _rank(t, feats, mahalanobis_factory(feats), top_k),
    }
    # Jaccard overlap of top-k bond sets vs Gower
    base = {r["bond_id"] for r in gower_rows}
    overlap = {}
    for name, rows in results.items():
        s = {r["bond_id"] for r in rows}
        overlap[name] = round(len(base & s) / len(base | s), 3) if (base or s) else 1.0
    return {"methods": results, "jaccard_vs_gower": overlap, "target_bond_id": t.get("bond_id")}
