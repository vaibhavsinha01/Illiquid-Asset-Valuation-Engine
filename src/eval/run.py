"""One-command offline eval: synthetic universe → date-grouped backtest → benchmarks."""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from src.data_pipeline.synthetic import make_universe
from src.eval.market_validation import validate_peer_sample, validate_sample
from src.matching_engine.engine import BondMatchingEngine, MatchConfig
from src.valuation.backtest import build_events, evaluate
from src.valuation.engine import ValuationEngine
from src.valuation.uncertainty import staleness_multiplier

OUT = Path("outputs")


def main():
    started = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    seeds = tuple(range(42, 52))
    runs = []
    for seed in seeds:
        bonds, trades, curve, meta = make_universe(n_bonds=40, seed=seed)
        events = build_events(bonds, trades, curve, MatchConfig(require_trades=True), max_events=500)
        runs.append((bonds, trades, curve, meta, events, evaluate(events)))
    bonds, trades, curve, meta, events, rep = runs[0]
    market = validate_sample()
    market_peer = validate_peer_sample()
    seed_reports = [r[5] for r in runs]
    summary = {}
    for metric in ("mae_bps", "baseline_mae_bps"):
        vals = [x[metric] for x in seed_reports if x.get(metric) is not None]
        if vals:
            summary[metric] = {"mean": statistics.mean(vals),
                               "std": statistics.pstdev(vals), "per_seed": vals}
    level_reports = [x["levels"][0.9] for x in seed_reports if x.get("levels", {}).get(0.9)]
    def metric_summary(key):
        vals = [x[key] for x in level_reports]
        weights = [x["n_test"] for x in seed_reports if x.get("levels", {}).get(0.9)]
        return {"mean": statistics.mean(vals), "std": statistics.pstdev(vals),
                "pooled": sum(v * n for v, n in zip(vals, weights)) / sum(weights),
                "per_seed": vals}

    summary["coverage_90"] = metric_summary("coverage")
    summary["mean_width_90_bps"] = metric_summary("mean_width_bps")
    summary["winkler_90_bps"] = metric_summary("interval_score_bps")
    group_names = sorted({g for report in seed_reports for g in report.get("coverage_by_group", {})})
    summary["coverage_by_group"] = {}
    for group in group_names:
        rows = [x["coverage_by_group"][group] for x in seed_reports if group in x.get("coverage_by_group", {})]
        n = sum(x["n"] for x in rows)
        summary["coverage_by_group"][group] = {
            "n": n, "pooled": sum(x["coverage"] * x["n"] for x in rows) / n,
            "per_seed": [x["coverage"] for x in rows],
        }
    # empirical PICP / Winkler on conformal 90% if available
    extras = {"staleness_demo": {
        "d30": staleness_multiplier(30), "d60": staleness_multiplier(60),
        "d90": staleness_multiplier(90), "d180": staleness_multiplier(180),
        "cold": staleness_multiplier(None, True),
    }}
    lv = (rep.get("levels") or {}).get(0.9) or {}
    if lv:
        extras["level_90"] = lv
        extras["picp_proxy"] = lv.get("coverage")
        extras["winkler_proxy_bps"] = lv.get("interval_score_bps")

    # cold-start valuation (no Screener, zero own trades)
    cold = next(b for b in bonds if b["bond_id"] == meta["cold_start_id"])
    qhat = {float(k): v for k, v in (rep.get("qhat") or {}).items()}
    betas = rep.get("betas")
    eng = ValuationEngine(curve, betas=betas, qhat=qhat)
    cold_out = eng.value_bond(cold, bonds, trades, meta["asof"], top_k=5)
    extras["cold_start"] = {
        "status": cold_out["status"],
        "cold_flag": (cold_out.get("interval") or {}).get("cold_start"),
        "staleness_multiplier": (cold_out.get("interval") or {}).get("staleness_multiplier"),
        "n_comps": len(cold_out.get("comparables") or []),
        "warnings": cold_out.get("warnings", [])[:3],
    }

    # matcher without fundamentals-heavy fields still works
    sparse = {**cold, "sector": None, "rating": "A+", "issuer_id": "NEWCO2", "bond_id": "SPARSE1"}
    m = BondMatchingEngine(MatchConfig(require_trades=False, min_feature_coverage=0.3))
    match = m.find_comparable_bonds(sparse, bonds, trades, meta["asof"], top_k=3)
    extras["sparse_match_status"] = match["status"]
    extras["sparse_n"] = len(match.get("matches") or [])

    bench = {"meta": {**meta, "seed": seeds[0], "evaluation_seeds": list(seeds)},
             "backtest": {k: v for k, v in rep.items() if k != "betas"},
             "seed_summary": summary,
             "seed_runs": [{"seed": seed, **{k: v for k, v in report.items() if k != "betas"}}
                           for seed, report in zip(seeds, seed_reports)],
             "market_sample_validation": market,
             "market_peer_validation": market_peer,
             "extras": extras, "n_events": len(events),
             "runtime_seconds": round(time.perf_counter() - started, 3)}
    path = OUT / "benchmarks.json"
    path.write_text(json.dumps(bench, indent=2, default=str), encoding="utf-8")
    print(json.dumps({
        "status": rep.get("status"), "n_events": len(events),
        "mae_bps": rep.get("mae_bps"), "coverage_90": extras.get("picp_proxy"),
        "mean_coverage_90_across_seeds": summary["coverage_90"]["mean"],
        "pooled_coverage_90": summary["coverage_90"]["pooled"],
        "runtime_seconds": bench["runtime_seconds"],
        "cold_start": extras["cold_start"]["status"],
        "market_markout_mae": market["price_markout"]["carry_mae_points"],
        "market_peer_mae_bps": market_peer.get("mae_bps"),
        "wrote": str(path),
    }, indent=2))
    return bench


if __name__ == "__main__":
    main()
