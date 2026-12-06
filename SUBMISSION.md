# Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration

**Candidate:** [Full name]  
**Institution / roll identifier:** [College | roll number]  
**Repository:** [GitHub URL]  
**Target commit:** [Final 7–40 character SHA, created before the deadline]

## 1. Problem definition

Estimate fair value for fixed-income instruments without active trading, and report uncertainty that reflects peer dispersion, match quality, stale observations, and cold starts.

## 2. Approach and use case

The caller supplies a bond, comparable bond records, trade history, valuation date, and a discount curve. Hard eligibility filters remove incompatible currency, maturity, issue date, and structure. Candidates are ranked by issuer hierarchy and weighted Gower-style feature distance. The engine derives peer z-spreads, adjusts for feature deltas when calibration data is available, prices the target, and returns intervals, comparables, warnings, and rate stress prices. Offline evaluation uses deterministic synthetic WDM-like records; the bundled WDM CSV is retained as a real schema/source example. Missing fundamentals and no-history targets are supported.

## 3. User interface

The FastAPI interface is optional. The primary interface is the Python valuation API and the one-command offline evaluation (`make run`).

## 4. Architecture and technical approach

`src/matching_engine` filters and ranks peers. `src/valuation` converts prices to spreads, estimates peer spread and uncertainty, and prices cash flows against a zero curve. `src/valuation/backtest.py` fits ridge feature adjustments and conformal interval multipliers from an earlier chronological partition, then reports later out-of-sample MAE, coverage, width, and interval score. `src/data_pipeline/synthetic.py` creates repeatable liquid, stale, and cold-start records. `src/eval/run.py` writes machine-readable results to `outputs/benchmarks.json`. Monte Carlo and tree models remain optional stress modules, not the primary estimate.

## 5. Invariants and edge conditions

Tests cover a +300 bps spread shock lowering price, curve extrapolation beyond the final tenor, monotone staleness widening, offline cold-start valuation, sparse fundamentals, and matching with no candidate trades. The matcher rejects unknown/mismatched currency and incompatible structures. Walk-forward event construction uses only observations available before each target trade. Floating-rate pricing is explicitly unsupported.

## 6. Empirical results

Verified with Python 3.13 on 2026-12-06: 180 events (87 calibration, 90 scored test events), peer MAE 84.25 bps versus baseline MAE 191.44 bps; nominal 90% interval coverage 85.56%, mean width 375.98 bps, Winkler score 494.38 bps; cold-start status `success` with five comparables and 2.0 widening. Environment: deterministic synthetic seed 42; 24 regular bonds plus one cold-start bond; 120-day synthetic horizon. Coverage is below nominal on this chronological holdout; repeated/market-representative validation is needed before claiming calibrated live-market coverage. Results are synthetic, not evidence of live-market performance.

## 7. Trade-offs and limits

This prototype favors transparent ranking and deterministic evaluation over a learned model or external fundamentals dependency. The bundled WDM sample is short and has limited bond metadata, so it cannot prove production calibration by itself. The curve inputs and clean-price accrued-interest approximation are limitations. At 10× scale, event construction and repeated candidate scans are the main bottlenecks; pre-index bonds/trades by date and currency, cache features, and batch spread calculations.

## 8. AI assistance audit log

AI development tools used: Cursor and OpenAI Codex. During review, the no-trade matching path was found to index the first trade of an empty list when `require_trades=False`. The path was corrected to return a ranked match with `latest_trade: null`; spread valuation now skips such ranking-only matches. Record any additional AI-generated defects and their fixes during final review.
