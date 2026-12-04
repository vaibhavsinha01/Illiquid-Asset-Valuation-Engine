"""Yubi — bond analytics web app."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.financial_utils.cash_flow_discounting import Bond, bond_price
from src.financial_utils.zero_curve import ZeroCurve
from src.financial_utils.ytm_spreads import calculate_ytm, calculate_z_spread
from src.matching_engine.engine import BondMatchingEngine
from src.risks.bond_sensitivity import calculate_dv01, convexity, modified_duration
from src.risks.credit_risk import expected_loss, hazard_rate_to_pd, spread_implied_pd
from src.stress_simulation.monte_carlo import MonteCarloRegimeSimulator
from src.tests.scenario import monte_carlo_bond_valuation, stress_test_bond
from src.valuation.engine import ValuationEngine

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Yubi", version="1.0")
STATIC = ROOT / "web" / "static"
STATIC.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

DEFAULT_CURVE = ZeroCurve([0.25, 0.5, 1, 2, 5, 10], [0.035, 0.037, 0.04, 0.042, 0.045, 0.047])
TRANS = [[0.90, 0.09, 0.01], [0.20, 0.70, 0.10], [0.10, 0.30, 0.60]]


class BondIn(BaseModel):
    face_value: float = 1000
    coupon_rate: float = 0.06
    maturity: float = 5
    frequency: int = 2
    spread: float = 0.0


class CurveIn(BaseModel):
    tenors: List[float] = Field(default_factory=lambda: [0.25, 0.5, 1, 2, 5, 10])
    zero_rates: List[float] = Field(default_factory=lambda: [0.035, 0.037, 0.04, 0.042, 0.045, 0.047])


class AnalyzeIn(BaseModel):
    bond: BondIn = Field(default_factory=BondIn)
    curve: CurveIn = Field(default_factory=CurveIn)
    market_price: Optional[float] = None
    n_sims: int = 400
    steps: int = 63
    pd: float = 0.02
    lgd: float = 0.45
    ead: Optional[float] = None


def _bond(b: BondIn) -> Bond:
    return Bond(b.face_value, b.coupon_rate, b.maturity, b.frequency)


def _curve(c: CurveIn) -> ZeroCurve:
    return ZeroCurve(c.tenors, c.zero_rates)


def _fig_b64(draw) -> str:
    fig = plt.figure(figsize=(7.2, 3.6))
    draw(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


@app.get("/", response_class=HTMLResponse)
def home():
    return (ROOT / "web" / "index.html").read_text(encoding="utf-8")


@app.post("/api/analyze")
def analyze(payload: AnalyzeIn):
    bond, curve = _bond(payload.bond), _curve(payload.curve)
    price = bond_price(bond, curve, payload.bond.spread)
    risk = {
        "dv01": calculate_dv01(bond, curve),
        "modified_duration": modified_duration(bond, curve),
        "convexity": convexity(bond, curve),
    }
    scenarios = {
        "Base": (0.0, 0.0),
        "Rate +100bps": (0.01, 0.0),
        "Credit +200bps": (0.0, 0.02),
        "Combined": (0.01, 0.02),
    }
    stress = stress_test_bond(bond, curve, scenarios)
    sim = MonteCarloRegimeSimulator(TRANS, seed=42).simulate_market_paths(
        n_simulations=payload.n_sims, steps=payload.steps
    )
    mc = monte_carlo_bond_valuation(bond, curve, sim)
    ytm = zspr = None
    if payload.market_price:
        try:
            ytm = calculate_ytm(bond, payload.market_price)
            zspr = calculate_z_spread(bond, payload.market_price, curve)
        except ValueError:
            pass
    ead = payload.ead if payload.ead is not None else bond.face_value
    credit = {
        "expected_loss": expected_loss(payload.pd, payload.lgd, ead),
        "hazard_pd_5y": float(hazard_rate_to_pd(payload.pd / max(bond.maturity, 1e-6), bond.maturity)),
        "spread_implied_pd": float(spread_implied_pd(max(payload.bond.spread, 0), 1 - payload.lgd)),
    }

    def draw_dist(fig):
        ax = fig.add_subplot(111)
        ax.set_facecolor("#0f1419")
        fig.patch.set_facecolor("#0f1419")
        ax.hist(mc["prices"], bins=40, color="#2dd4bf", alpha=0.85, density=True)
        for v, ls in [(mc["mean_price"], "--"), (mc["p05"], ":"), (mc["p95"], ":")]:
            ax.axvline(v, color="#f8fafc", linestyle=ls, linewidth=1.2)
        ax.set_title("Monte Carlo price distribution", color="#e2e8f0", fontsize=11)
        ax.tick_params(colors="#94a3b8")
        for s in ax.spines.values():
            s.set_color("#334155")

    def draw_stress(fig):
        ax = fig.add_subplot(111)
        ax.set_facecolor("#0f1419")
        fig.patch.set_facecolor("#0f1419")
        names = list(stress.keys())
        vals = [stress[n]["percentage_change"] for n in names]
        ax.bar(names, vals, color=["#64748b", "#f59e0b", "#f43f5e", "#a78bfa"])
        ax.set_title("Stress price change (%)", color="#e2e8f0", fontsize=11)
        ax.tick_params(colors="#94a3b8")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=12, ha="right")
        for s in ax.spines.values():
            s.set_color("#334155")

    # demo matching / valuation with synthetic comps
    target = {
        "bond_id": "TARGET", "issuer_id": "ACME", "sector": "nbfc", "country": "in",
        "currency": "INR", "rating": "AA", "seniority": "senior", "secured": True,
        "coupon_rate": payload.bond.coupon_rate * 100, "coupon_type": "fixed",
        "coupon_frequency": payload.bond.frequency, "issue_size": 5e8,
        "maturity_date": "2030-06-30", "modified_duration": risk["modified_duration"],
    }
    hist = [
        {**target, "bond_id": "C1", "rating": "AA-", "coupon_rate": payload.bond.coupon_rate * 100 + 0.3,
         "maturity_date": "2029-12-31", "modified_duration": max(risk["modified_duration"] - 0.4, 0.5)},
        {**target, "bond_id": "C2", "issuer_id": "BETA", "rating": "A+", "coupon_rate": payload.bond.coupon_rate * 100 + 0.8},
        {**target, "bond_id": "C3", "issuer_id": "ACME", "rating": "AA", "coupon_rate": payload.bond.coupon_rate * 100 - 0.2,
         "maturity_date": "2031-03-15"},
    ]
    trades = [
        {"bond_id": b, "trade_date": d, "clean_price": p, "yield": 0.07, "trade_volume": 2e6, "trade_currency": "INR"}
        for b, d, p in [("C1", "2026-11-20", 99.2), ("C1", "2026-12-01", 99.0), ("C2", "2026-10-15", 97.5),
                        ("C3", "2026-11-28", 100.1), ("TARGET", "2026-11-25", price)]
    ]
    match = BondMatchingEngine().find_comparable_bonds(target, hist, trades, "2026-12-04", top_k=3)
    val = ValuationEngine(curve).value_bond(target, hist, trades, "2026-12-04", top_k=3)

    return {
        "price": price,
        "risk": risk,
        "stress": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in stress.items()},
        "monte_carlo": {k: (float(v) if k != "prices" else None) for k, v in mc.items() if k != "prices"},
        "ytm": ytm,
        "z_spread": zspr,
        "credit": credit,
        "matching": match,
        "valuation": {k: val[k] for k in ("status", "point", "interval", "uncertainty", "comparables", "warnings", "stress") if k in val},
        "charts": {"distribution": _fig_b64(draw_dist), "stress": _fig_b64(draw_stress)},
    }


@app.get("/api/health")
def health():
    return {"ok": True, "modules": ["curve", "pricing", "risk", "stress", "monte_carlo", "credit", "matching", "valuation"]}
