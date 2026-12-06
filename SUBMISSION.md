# Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration

**Candidate:** Vaibhav Raj Sinha

**Institution / roll identifier:** Vellore Institute of Technology, Chennai | 23BDS1026

**Repository:** https://github.com/vaibhavsinha01/Illiquid-Asset-Valuation-Engine

**Target commit:** cc1d4589dc373d081bf31d75662d2b6c1c8ed064

## 1. Problem definition

Estimate fair value for fixed-income instruments without active trading, and report uncertainty that reflects peer dispersion, match quality, stale observations, and cold starts.

## 2. Approach and use case

The caller supplies a bond, comparable bond records, trade history, valuation date, and a discount curve. Hard eligibility filters remove incompatible currency, maturity, issue date, and structure. Candidates are ranked by issuer hierarchy and weighted Gower-style feature distance. The engine derives peer z-spreads, adjusts for feature deltas when calibration data is available, prices the target, and returns intervals, comparables, warnings, and rate stress prices. Offline evaluation uses deterministic synthetic WDM-like records; the bundled WDM CSV is retained as a real schema/source example. Missing fundamentals and no-history targets are supported.

## 3. User interface

The FastAPI interface is optional. Run the UI with `python -m uvicorn src.app:app --host 127.0.0.1 --port 8000`; run evaluation with `python -m src.eval.run`.

## 4. Architecture and technical approach

`src/matching_engine` filters and ranks peers. `src/valuation` converts prices to spreads, estimates peer spread and uncertainty, and prices cash flows against a zero curve. `src/valuation/backtest.py` fits ridge adjustments on an earlier training partition, fits conformal multipliers on a later calibration partition, then reports on a final date-grouped test partition. `src/data_pipeline/synthetic.py` creates cash-flow-priced trades with known z-spreads, including liquid, stale, and first-trade cold-start cases. `src/eval/run.py` repeats evaluation over ten synthetic seeds and runs price mark-outs plus a date-grouped peer backtest on the supplied three-ISIN market sample. Results are written to `outputs/benchmarks.json`.

## 5. Invariants and edge conditions

Tests cover a +300 bps spread shock lowering price, curve extrapolation beyond the final tenor, monotone staleness widening, offline cold-start valuation, sparse fundamentals, matching with no candidate trades, and date-disjoint train/calibration/test partitions. The matcher rejects unknown/mismatched currency and incompatible structures. Event construction uses as-of observations available before each target trade. The pricing path supports fixed-rate bonds and returns an explicit status for floating-rate instruments.

## 6. Empirical results

Verified 2026-12-06 on Python 3.13 with ten deterministic seeds. Mean peer MAE was 14.07 bps (seed SD 1.07), versus baseline MAE 16.32 bps (1.28). Mean nominal 90% coverage was 92.27% (seed SD 3.19 percentage points; pooled coverage 92.39%; per-seed range 85.56%–98.96%). Pooled fresh/stale/cold-start coverage was 90.35% (n=425), 93.83% (n=454), and 100% (n=28). Seed 42 had 74 test events, 90.54% coverage, mean width 64.33 bps, and Winkler score 74.75 bps. The ten-seed run took 34.1 seconds.

Historical market validation: the cleaned sample combines user-provided [NSE corporate-bond trade data](https://www.nseindia.com/report-detail/cbm-trades-archives) and [CCIL benchmark data](https://www.ccilindia.com/). It contains **33 observations across 3 ISINs**, dated 2026-11-04 to 2026-12-01. The date-grouped peer backtest scored 13 held-out events: peer MAE **25.65 bps** versus **29.04 bps** for the baseline, with 90% interval coverage **92.31%**, mean width **67.64 bps**, and Winkler score **85.22 bps**. Within-ISIN spread-carry mark-out MAE was **0.2834 price points** across 30 pairs; the prior-price baseline was **0.2747 points**. The supplied `credit_spread_bps` agrees with weighted-average YTM minus benchmark yield to rounding; price-derived z-spread averaged **91.70 bps**. The evaluation uses semiannual coupons, weighted-average price as clean price, and a flat curve built from supplied benchmark yields.

## 7. Trade-offs and scalability

Design choices: transparent peer ranking, date-safe evaluation, and a local data path with no external fundamentals dependency. The supplied market validation records its benchmark-source categories and uses a flat-curve approximation from the provided benchmark tenor, semiannual coupon frequency, and weighted-average clean prices. At 10× scale, event construction and repeated candidate scans are the main optimization targets; pre-index bonds/trades by date and currency, cache features, and batch spread calculations.

## 8. AI assistance audit log

AI development tools used: Cursor and OpenAI Codex. During review, the no-trade matching path was found to index the first trade of an empty list when `require_trades=False`. The path was corrected to return a ranked match with `latest_trade: null`; spread valuation now skips such ranking-only matches. Record any additional AI-generated defects and their fixes during final review.
