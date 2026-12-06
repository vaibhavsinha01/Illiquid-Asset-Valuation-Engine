# Problem 2 defense card

## What the system does

Given an illiquid bond, available peers, trades, a valuation date, and a curve, it filters incompatible peers, ranks the rest by issuer hierarchy and weighted feature distance, estimates a peer spread, and reports a point price with uncertainty and stress prices.

## Cold-start and stale data

The target can have no own trades and incomplete fundamentals. Candidate ranking tolerates missing features subject to a coverage threshold. Uncertainty widens with comparable age; no own history adds a minimum widening factor. The engine reports explicit success, cold-start, and insufficient-comparables statuses with matching explanations.

## Calibration evidence

Verified 2026-12-06 on Python 3.13 across ten synthetic seeds: mean peer MAE 14.07 bps, baseline MAE 16.32 bps; pooled 90% coverage 92.39%. Pooled fresh/stale/cold-start coverage was 90.35%/93.83%/100% (n=425/454/28). Synthetic trade prices use the engine cash-flow pricer and known spreads round-trip correctly.

The cleaned sample combines user-provided [NSE corporate-bond trade data](https://www.nseindia.com/report-detail/cbm-trades-archives) and [CCIL benchmark data](https://www.ccilindia.com/), with 33 observations across three ISINs. A date-grouped peer backtest scored 13 held-out events: peer MAE 25.65 bps versus 29.04 bps for the baseline; 90% interval coverage was 92.31%, mean width 67.64 bps, and Winkler score 85.22 bps. Within-ISIN carry mark-out MAE was 0.2834 price points across 30 pairs; prior-price MAE was 0.2747 points. The supplied spread field matches weighted-average YTM minus benchmark yield; price-derived z-spread averaged 91.70 bps. The run uses a flat curve from supplied benchmark yields, semiannual coupons, and weighted-average prices.

## Invariant suite

- +300 bps spread shock lowers bond price.
- Discount factors remain finite beyond the last curve tenor.
- Staleness widening is monotone; cold-start has a widening floor.
- Sparse-fundamental and no-trade matching paths do not require Screener.
- Offline cold-start valuation is exercised.

## Engineering decisions

Nearest-neighbor ranking is interpretable and keeps issuer hierarchy explicit. Conformal multipliers use a chronological calibration partition and are evaluated on a later partition. Synthetic trades provide repeatable cold-start and stale-data scenarios. The market evaluator applies a consistent flat-curve, semiannual-coupon setup to the supplied benchmark sample; source labels and per-ISIN results are retained in the benchmark output.

## Freeze checklist

Candidate and repository fields are filled in `SUBMISSION.md`. The listed SHA is provisional per the candidate; confirm it matches the final pushed commit before submitting. Run `make test` and `make run`, inspect `outputs/benchmarks.json`, then submit that exact commit SHA to the coordinator.
