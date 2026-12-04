"""Yubi — bond analytics web app."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.financial_utils.cash_flow_discounting import Bond, bond_price
from src.financial_utils.ytm_spreads import calculate_ytm, calculate_z_spread
from src.financial_utils.zero_curve import ZeroCurve
from src.matching_engine.compare import compare_matchers
from src.matching_engine.engine import BondMatchingEngine
from src.risks.bond_sensitivity import calculate_dv01, convexity, modified_duration, price_sensitivity
from src.risks.credit_risk import credit_adjusted_cashflows, expected_loss, hazard_rate_to_pd, spread_implied_pd
from src.stress_simulation.bionomial_tree import CallableBondTree
from src.stress_simulation.monte_carlo import MonteCarloRegimeSimulator
from src.tests.scenario import monte_carlo_bond_valuation, stress_test_bond
from src.valuation.engine import ValuationEngine

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Yubi", version="1.1")
STATIC = ROOT / "web" / "static"
STATIC.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
TRANS = [[0.90, 0.09, 0.01], [0.20, 0.70, 0.10], [0.10, 0.30, 0.60]]
STYLE = dict(facecolor="#0f1419", title_c="#e2e8f0", tick="#94a3b8", spine="#334155")


class BondIn(BaseModel):
    face_value: float = 1000
    coupon_rate: float = 0.06
    maturity: float = 5
    frequency: int = 2
    spread: float = 0.015


class CurveIn(BaseModel):
    tenors: List[float] = Field(default_factory=lambda: [0.25, 0.5, 1.0, 2.0, 5.0, 10.0])
    zero_rates: List[float] = Field(default_factory=lambda: [0.035, 0.037, 0.04, 0.042, 0.045, 0.047])


class AnalyzeIn(BaseModel):
    bond: BondIn = Field(default_factory=BondIn)
    curve: CurveIn = Field(default_factory=CurveIn)
    market_price: Optional[float] = None
    n_sims: int = 400
    steps: int = 63
    pd: float = 0.02
    lgd: float = 0.45
    tree_p: float = 0.5
    tree_vol: float = 0.01
    ead: Optional[float] = None


def _bond(b: BondIn) -> Bond:
    return Bond(b.face_value, b.coupon_rate, b.maturity, b.frequency)


def _curve(c: CurveIn) -> ZeroCurve:
    return ZeroCurve(c.tenors, c.zero_rates)


def _theme(ax, fig, title: str):
    ax.set_facecolor(STYLE["facecolor"]); fig.patch.set_facecolor(STYLE["facecolor"])
    ax.set_title(title, color=STYLE["title_c"], fontsize=11)
    ax.tick_params(colors=STYLE["tick"])
    for s in ax.spines.values():
        s.set_color(STYLE["spine"])


def _fig_b64(draw, size=(7.0, 3.4)) -> str:
    fig = plt.figure(figsize=size)
    draw(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _demo_universe(bond: BondIn, duration: float, price: float):
    target = {
        "bond_id": "TARGET", "issuer_id": "ACME", "sector": "nbfc", "country": "in",
        "currency": "INR", "rating": "AA", "seniority": "senior", "secured": True,
        "coupon_rate": bond.coupon_rate * 100, "coupon_type": "fixed",
        "coupon_frequency": bond.frequency, "issue_size": 5e8,
        "maturity_date": "2030-06-30", "modified_duration": duration,
    }
    hist = [
        {**target, "bond_id": "C1", "rating": "AA-", "coupon_rate": bond.coupon_rate * 100 + 0.3,
         "maturity_date": "2029-12-31", "modified_duration": max(duration - 0.4, 0.5)},
        {**target, "bond_id": "C2", "issuer_id": "BETA", "rating": "A+", "coupon_rate": bond.coupon_rate * 100 + 0.8,
         "modified_duration": duration + 0.6},
        {**target, "bond_id": "C3", "issuer_id": "ACME", "rating": "AA", "coupon_rate": bond.coupon_rate * 100 - 0.2,
         "maturity_date": "2031-03-15", "modified_duration": duration + 0.2},
        {**target, "bond_id": "C4", "issuer_id": "GAMMA", "sector": "bank", "rating": "AAA",
         "coupon_rate": bond.coupon_rate * 100 - 0.5, "modified_duration": duration - 1.0},
        {**target, "bond_id": "C5", "issuer_id": "DELTA", "rating": "BBB+", "coupon_rate": bond.coupon_rate * 100 + 1.5,
         "modified_duration": duration + 1.2},
    ]
    trades = [
        {"bond_id": b, "trade_date": d, "clean_price": p, "yield": 0.07, "trade_volume": 2e6, "trade_currency": "INR"}
        for b, d, p in [
            ("C1", "2026-11-20", 99.2), ("C1", "2026-12-01", 99.0), ("C2", "2026-10-15", 97.5),
            ("C3", "2026-11-28", 100.1), ("C4", "2026-11-10", 101.2), ("C5", "2026-09-01", 96.0),
            ("TARGET", "2026-11-25", price),
        ]
    ]
    return target, hist, trades


@app.get("/", response_class=HTMLResponse)
def home():
    return (ROOT / "web" / "index.html").read_text(encoding="utf-8")


@app.get("/favicon.ico")
def favicon():
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="8" fill="#0b1016"/><text x="16" y="22" text-anchor="middle" font-size="16" fill="#2dd4bf" font-family="sans-serif">Y</text></svg>'
    return Response(svg, media_type="image/svg+xml")


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/analyze")
def analyze(payload: AnalyzeIn):
    bond, curve = _bond(payload.bond), _curve(payload.curve)
    price = bond_price(bond, curve, payload.bond.spread)
    risk = {
        "dv01": calculate_dv01(bond, curve),
        "modified_duration": modified_duration(bond, curve),
        "convexity": convexity(bond, curve),
    }
    shocks = [-0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02]
    sens = price_sensitivity(bond, curve, shocks)
    scenarios = {"Base": (0, 0), "Rate +100bps": (0.01, 0), "Credit +200bps": (0, 0.02), "Combined": (0.01, 0.02)}
    stress = stress_test_bond(bond, curve, scenarios)
    sim = MonteCarloRegimeSimulator(TRANS, seed=42).simulate_market_paths(payload.n_sims, payload.steps)
    mc = monte_carlo_bond_valuation(bond, curve, sim)

    tree = CallableBondTree(
        bond.face_value, bond.coupon_rate, bond.maturity, bond.frequency,
        initial_rate=float(curve.zero_rate(1.0)), rate_volatility=payload.tree_vol,
        risk_neutral_probability=payload.tree_p,
    )
    tree_plain = tree.price()
    call_n = max(int(round(bond.maturity * bond.frequency * 0.6)), 1)
    tree_call = tree.price(call_schedule={call_n: bond.face_value, call_n + bond.frequency: bond.face_value})

    # rate lattice sample for viz (first 6 steps)
    steps_show = min(6, int(round(bond.maturity * bond.frequency)))
    lattice = [[tree.short_rate(s, n) for n in range(s + 1)] for s in range(steps_show + 1)]

    ytm = zspr = None
    if payload.market_price:
        try:
            ytm = calculate_ytm(bond, payload.market_price)
            zspr = calculate_z_spread(bond, payload.market_price, curve)
        except ValueError:
            pass

    times, cfs = bond.generate_cashflows()
    surv = np.exp(-payload.pd * times / max(bond.maturity, 1e-9) * bond.maturity)
    credit_cfs = credit_adjusted_cashflows(cfs, surv, 1 - payload.lgd, bond.face_value)
    ead = payload.ead if payload.ead is not None else bond.face_value
    credit = {
        "expected_loss": expected_loss(payload.pd, payload.lgd, ead),
        "hazard_pd": float(hazard_rate_to_pd(payload.pd / max(bond.maturity, 1e-6), bond.maturity)),
        "spread_implied_pd": float(spread_implied_pd(max(payload.bond.spread, 0), 1 - payload.lgd)),
        "credit_adj_pv_proxy": float(np.sum(credit_cfs * curve.discount_factors(times))),
    }

    target, hist, trades = _demo_universe(payload.bond, risk["modified_duration"], price)
    match = BondMatchingEngine().find_comparable_bonds(target, hist, trades, "2026-12-04", top_k=3)
    val = ValuationEngine(curve).value_bond(target, hist, trades, "2026-12-04", top_k=3)
    match_cmp = compare_matchers(target, hist, trades, "2026-12-04", top_k=3)

    # —— charts ——
    def draw_curve(fig):
        ax = fig.add_subplot(111); _theme(ax, fig, "Zero curve")
        ax.plot(curve.tenors, curve.zero_rates * 100, "o-", color="#2dd4bf", lw=2)
        grid = np.linspace(curve.tenors[0], curve.tenors[-1], 40)
        ax.plot(grid, [curve.zero_rate(t) * 100 for t in grid], color="#64748b", ls="--", lw=1)
        ax.set_xlabel("Tenor (y)", color=STYLE["tick"]); ax.set_ylabel("%", color=STYLE["tick"])

    def draw_sens(fig):
        ax = fig.add_subplot(111); _theme(ax, fig, "Rate shock sensitivity")
        ax.plot([r["shock_bps"] for r in sens], [r["percentage_change"] for r in sens],
                "o-", color="#f59e0b", lw=2)
        ax.axhline(0, color="#475569", lw=1); ax.set_xlabel("Shock (bps)", color=STYLE["tick"])

    def draw_dist(fig):
        ax = fig.add_subplot(111); _theme(ax, fig, "Monte Carlo price distribution")
        ax.hist(mc["prices"], bins=40, color="#2dd4bf", alpha=0.85, density=True)
        for v, ls in [(mc["mean_price"], "--"), (mc["p05"], ":"), (mc["p95"], ":")]:
            ax.axvline(v, color="#f8fafc", ls=ls, lw=1.2)

    def draw_stress(fig):
        ax = fig.add_subplot(111); _theme(ax, fig, "Stress price change (%)")
        names = list(stress); vals = [stress[n]["percentage_change"] for n in names]
        ax.bar(names, vals, color=["#64748b", "#f59e0b", "#f43f5e", "#a78bfa"])
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=12, ha="right")

    def draw_regimes(fig):
        ax = fig.add_subplot(111); _theme(ax, fig, "Market regimes (first 20 paths)")
        im = ax.imshow(sim["regimes"][:20], aspect="auto", cmap="viridis", interpolation="nearest")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    def draw_tree(fig):
        ax = fig.add_subplot(111); _theme(ax, fig, f"Binomial short-rate lattice (p↑={payload.tree_p:.2f})")
        for s, row in enumerate(lattice):
            for n, r in enumerate(row):
                ax.scatter(s, r * 100, c="#2dd4bf", s=36, zorder=3)
                ax.text(s, r * 100 + 0.05, f"{r*100:.2f}", color="#94a3b8", fontsize=7, ha="center")
                if s < len(lattice) - 1:
                    ax.plot([s, s + 1], [r * 100, lattice[s + 1][n] * 100], color="#334155", lw=1)
                    ax.plot([s, s + 1], [r * 100, lattice[s + 1][n + 1] * 100], color="#475569", lw=1)
        ax.set_xlabel("Step", color=STYLE["tick"]); ax.set_ylabel("Rate %", color=STYLE["tick"])

    def draw_cf(fig):
        ax = fig.add_subplot(111); _theme(ax, fig, "Cashflows vs credit-adjusted")
        w = 0.35
        ax.bar(times - w / 2, cfs, width=w, color="#64748b", label="Contractual")
        ax.bar(times + w / 2, credit_cfs, width=w, color="#fb7185", label="Credit-adj")
        ax.legend(facecolor="#0f1419", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    def draw_overlap(fig):
        ax = fig.add_subplot(111); _theme(ax, fig, "Matcher overlap vs Gower (Jaccard)")
        names = list(match_cmp["jaccard_vs_gower"]); vals = [match_cmp["jaccard_vs_gower"][n] for n in names]
        ax.barh(names, vals, color="#38bdf8")
        ax.set_xlim(0, 1.05)

    charts = {
        "curve": _fig_b64(draw_curve),
        "sensitivity": _fig_b64(draw_sens),
        "distribution": _fig_b64(draw_dist),
        "stress": _fig_b64(draw_stress),
        "regimes": _fig_b64(draw_regimes),
        "tree": _fig_b64(draw_tree, size=(7.2, 4.0)),
        "cashflows": _fig_b64(draw_cf),
        "match_overlap": _fig_b64(draw_overlap, size=(6.5, 3.0)),
    }

    return {
        "price": price,
        "risk": risk,
        "sensitivity": sens,
        "stress": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in stress.items()},
        "monte_carlo": {k: float(v) for k, v in mc.items() if k != "prices"},
        "tree": {"plain": tree_plain, "callable": tree_call, "option_value": tree_plain - tree_call,
                 "p_up": payload.tree_p, "p_down": 1 - payload.tree_p, "vol": payload.tree_vol},
        "ytm": ytm, "z_spread": zspr, "credit": credit,
        "matching": match, "match_compare": match_cmp,
        "valuation": {k: val[k] for k in ("status", "point", "interval", "uncertainty", "comparables", "warnings", "stress") if k in val},
        "charts": charts,
    }
