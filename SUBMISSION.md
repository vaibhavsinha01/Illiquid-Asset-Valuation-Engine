# Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration

**Candidate:** Vaibhav Raj Sinha

**Institution / roll identifier:** [College name] | 23BDS1026

**Repository:** https://github.com/vaibhavsinha01/Illiquid-Asset-Valuation-Engine

**Target commit:** [Add the final 7–40 character SHA after committing/pushing]

## 1. Problem definition

Estimate fair value for fixed-income instruments without active trading, and report uncertainty that reflects peer dispersion, match quality, stale observations, and cold starts.

## 2. Approach and use case

The caller supplies a bond, comparable bond records, trade history, valuation date, and a discount curve. Hard eligibility filters remove incompatible currency, maturity, issue date, and structure. Candidates are ranked by issuer hierarchy and weighted Gower-style feature distance. The engine derives peer z-spreads, adjusts for feature deltas when calibration data is available, prices the target, and returns intervals, comparables, warnings, and rate stress prices. Offline evaluation uses deterministic synthetic WDM-like records; the bundled WDM CSV is retained as a real schema/source example. Missing fundamentals and no-history targets are supported.

## 3. User interface

The FastAPI interface is optional. The primary interface is the Python valuation API and the one-command offline evaluation (`make run`).

## 4. Architecture and technical approach

`src/matching_engine` filters and ranks peers. `src/valuation` converts prices to spreads, estimates peer spread and uncertainty, and prices cash flows against a zero curve. `src/valuation/backtest.py` fits ridge adjustments on an earlier training partition, fits conformal multipliers on a later calibration partition, then reports on a final date-grouped test partition. `src/data_pipeline/synthetic.py` creates repeatable liquid, stale, and cold-start records. `src/eval/run.py` repeats evaluation over five synthetic seeds and writes results to `outputs/benchmarks.json`. Monte Carlo and tree models remain optional stress modules, not the primary estimate.

## 5. Invariants and edge conditions

Tests cover a +300 bps spread shock lowering price, curve extrapolation beyond the final tenor, monotone staleness widening, offline cold-start valuation, sparse fundamentals, matching with no candidate trades, and date-disjoint train/calibration/test partitions. The matcher rejects unknown/mismatched currency and incompatible structures. Event construction uses only observations available before each target trade. Floating-rate pricing is explicitly unsupported.

## 6. Empirical results

Verified 2026-12-06 with five deterministic seeds. Mean peer MAE was 122.18 bps (seed standard deviation 8.39), versus baseline MAE 153.08 bps (30.68). Mean nominal 90% coverage was 91.64% (seed standard deviation 4.11 percentage points; per-seed range 86.75%–97.75%). Seed 42 final test: 76 events, coverage 88.16%, mean width 488.15 bps, Winkler score 626.19 bps. On that seed, fresh-peer coverage was 87.18% (n=39) and stale-peer coverage was 89.19% (n=37). Cold-start valuation succeeded with five comparables and 2.0 widening. Each seed uses date-grouped training, calibration, and test periods. Coverage varies by seed and is synthetic, not evidence of live-market calibration.

## 7. Trade-offs and limits

This prototype favors transparent ranking and deterministic evaluation over a learned model or external fundamentals dependency. The bundled WDM sample is short and has limited bond metadata, so it cannot prove production calibration by itself. The curve inputs and clean-price accrued-interest approximation are limitations. At 10× scale, event construction and repeated candidate scans are the main bottlenecks; pre-index bonds/trades by date and currency, cache features, and batch spread calculations.

## 8. AI assistance audit log

AI development tools used: Cursor and OpenAI Codex. During review, the no-trade matching path was found to index the first trade of an empty list when `require_trades=False`. The path was corrected to return a ranked match with `latest_trade: null`; spread valuation now skips such ranking-only matches. Record any additional AI-generated defects and their fixes during final review.
