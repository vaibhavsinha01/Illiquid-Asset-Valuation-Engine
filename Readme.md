# Yubi — Illiquid Asset Valuation Engine (Problem 2)

Inference engine for non-actively traded fixed-income: **peer z-spread pricing**, calibrated intervals, and stress prices. DCF is retained as a separate composition reference; Monte Carlo / binomial tree remain optional stress tools. The bundled WDM CSV is a real source/schema example; deterministic synthetic records provide the wider liquid, stale, sparse, and cold-start evaluation universe.

## Architecture

```mermaid
flowchart LR
  SYN[synthetic / WDM sample] --> MATCH[matching_engine]
  MATCH --> PEER[peer z-spread]
  CURVE[zero_curve] --> DCF[DCF / bond_price]
  PEER --> VAL[valuation_engine]
  DCF --> VAL
  VAL --> BLEND[quality blend]
  VAL --> BANDS[staleness / cold-start bands]
  BT[chronological holdout backtest] --> CAL[conformal q-hat / PICP]
  CAL --> BANDS
  VAL --> EVAL[src.eval.run]
  BT --> EVAL
```

## Install and evaluate

```bash
python -m pip install -r requirements.txt
python -m src.eval.run
```

Writes `outputs/benchmarks.json` with ten-seed synthetic results and the combined three-ISIN market validation.

The report also validates `src/data_pipeline/data/combined_bonds_with_benchmark_clean.csv`, combining the user-provided [NSE corporate-bond trade data](https://www.nseindia.com/report-detail/cbm-trades-archives) and [CCIL](https://www.ccilindia.com/) benchmark data. It runs within-ISIN next-observation price mark-outs and a date-grouped peer backtest across three ISINs, with peer history available before each target date. The benchmark file records actual/interpolated curve sources; the evaluator uses a flat curve from each supplied benchmark tenor.

Optional container run:

```bash
docker build -t yubi-illiquid .
docker run --rm yubi-illiquid
```

## Tests

```bash
python -m pytest -q tests/
```

Invariants include monotone staleness widening, +300bps shock, tenor beyond curve, cold-start offline, sparse fundamentals, and matching when candidates have no trades.

## Web UI (optional)

```bash
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000 --reload
```

## Problem framing

- **Point estimate:** peer spread pricer (`point.price`); DCF reference and blend are reported separately.
- **Uncertainty:** peer residual components, calibration multiplier, and monotonic staleness/cold-start widening.
- **No Screener required** for offline evaluation or sparse-fundamental matching.

## Submission and defense

See [SUBMISSION.md](SUBMISSION.md) for the required write-up and [DEFENSE.md](DEFENSE.md) for the one-page defense card. Fill the candidate/repository fields and final commit SHA after the final commit.
