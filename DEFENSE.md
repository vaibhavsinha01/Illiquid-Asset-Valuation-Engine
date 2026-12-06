# Problem 2 defense card

## What the system does

Given an illiquid bond, available peers, trades, a valuation date, and a curve, it filters incompatible peers, ranks the rest by issuer hierarchy and weighted feature distance, estimates a peer spread, and reports a point price with uncertainty and stress prices.

## Cold-start and stale data

The target can have no own trades and incomplete fundamentals. Candidate ranking tolerates missing features subject to a coverage threshold. Uncertainty widens with comparable age; no own history adds a minimum widening factor. If too few usable peers remain, the engine returns `insufficient_comparables` rather than inventing a price.

## Calibration evidence

Verified 2026-12-06 on Python 3.13: 180 total events (87 calibration, 90 scored test), peer MAE 84.25 bps vs baseline 191.44 bps, nominal 90% coverage 85.56%, mean width 375.98 bps, Winkler score 494.38 bps; cold-start returned success with five peers. The 90% interval undercovers on this synthetic holdout, so do not present it as calibrated to live markets. Synthetic seed 42; 24 regular bonds plus one cold-start bond; 120-day horizon.

## Invariant suite

- +300 bps spread shock lowers bond price.
- Discount factors remain finite beyond the last curve tenor.
- Staleness widening is monotone; cold-start has a widening floor.
- Sparse-fundamental and no-trade matching paths do not require Screener.
- Offline cold-start valuation is exercised.

## Decisions and limits

Nearest-neighbor ranking is interpretable and keeps issuer hierarchy explicit. Conformal multipliers use a chronological calibration partition and are evaluated on a later partition. Synthetic trades allow repeatable cold-start and stale-data scenarios; the WDM CSV is a source/schema example, not a claim of representative market coverage. Clean prices may omit accrued interest; curve construction is an approximation; floating-rate instruments are unsupported.

## Freeze checklist

Fill candidate and repository fields in `SUBMISSION.md`, run `make test` and `make run`, inspect `outputs/benchmarks.json`, commit before the challenge cutoff, and enter that exact commit SHA in `SUBMISSION.md` and the coordinator submission.
