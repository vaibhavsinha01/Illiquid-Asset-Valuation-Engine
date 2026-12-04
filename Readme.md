# Yubi — Illiquid Asset Valuation Engine

Multi-model bond valuation: curve + DCF, peer matching, credit, stress, Monte Carlo, and binomial tree. Peer and DCF prices are blended by data quality.

## Architecture

```mermaid
flowchart LR
  WDM[WDM / trades CSV] --> PP[data_pipeline]
  SCR[Screener fundamentals] --> FIN[financials]
  PP --> CURVE[zero_curve]
  PP --> MATCH[matching_engine]
  FIN --> MATCH
  CURVE --> DCF[cash_flow_discounting]
  CURVE --> VAL[valuation_engine]
  MATCH --> VAL
  DCF --> VAL
  VAL --> BLEND[quality-weighted blend]
  MC[monte_carlo] --> STRESS[scenario / risk]
  TREE[binomial_tree] --> STRESS
  BLEND --> APP[FastAPI UI]
  STRESS --> APP
```

## Run

```bash
pip install -r requirements.txt
uvicorn src.app:app --reload
```

Open http://127.0.0.1:8000
