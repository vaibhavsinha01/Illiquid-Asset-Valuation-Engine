"""Staleness / cold-start interval widening + empirical coverage helpers (composition only)."""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np


def staleness_multiplier(age_days: Optional[float], cold_start: bool = False) -> float:
    """Monotone widening: 1.0 (<=30d) → ~2.0 (90d) → higher; cold-start floor 2.0."""
    if cold_start:
        return max(2.0, 1.0 if age_days is None else 1.0 + max(age_days, 0) / 60.0)
    if age_days is None:
        return 1.5
    a = max(float(age_days), 0.0)
    if a <= 30:
        return 1.0
    if a <= 90:
        return 1.0 + (a - 30) / 60.0
    return 2.0 + (a - 90) / 90.0


def picp(y: Iterable[float], lo: Iterable[float], hi: Iterable[float]) -> float:
    y, lo, hi = map(np.asarray, (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi))) if len(y) else float("nan")


def winkler(y: Iterable[float], lo: Iterable[float], hi: Iterable[float], level: float) -> float:
    """Winkler interval score (lower better). y/lo/hi in same units."""
    y, lo, hi = map(lambda x: np.asarray(x, dtype=float), (y, lo, hi))
    a = 1.0 - level
    width = hi - lo
    score = width.copy()
    score += np.where(y < lo, (2 / a) * (lo - y), 0.0)
    score += np.where(y > hi, (2 / a) * (y - hi), 0.0)
    return float(np.mean(score)) if len(y) else float("nan")
