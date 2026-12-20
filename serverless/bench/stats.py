"""Descriptive statistics for latency samples.

Percentiles use the nearest-rank method: the reported value is always one that was
actually observed, never an interpolation. A percentile is reported only when the
sample is large enough for it to mean something; otherwise it is ``None``.
"""

from __future__ import annotations

import math
from fractions import Fraction
from statistics import fmean
from typing import Iterable

# Smallest sample for which each percentile is reported. With nearest rank, p95 of 20
# samples is the 19th value and p99 of 100 samples the 99th, so each needs at least one
# observation above it.
MIN_SAMPLES = {"p50": 1, "p95": 20, "p99": 100}
PERCENTILES = (("p50", 50), ("p95", 95), ("p99", 99))


def percentile(values: Iterable[float], q: float) -> float:
    """Nearest-rank percentile: the smallest value with at least q% of the sample at or below it."""
    ordered = sorted(float(v) for v in values)
    if not ordered:
        raise ValueError("percentile of an empty sample")
    if not 0 < q <= 100:
        raise ValueError(f"q must be in (0, 100], got {q}")
    rank = math.ceil(Fraction(str(q)) * len(ordered) / 100)  # exact: no float rounding at the boundary
    return ordered[max(rank, 1) - 1]


def summarize(values: Iterable[float | None], *, digits: int = 3) -> dict:
    """n, mean, min, max and p50/p95/p99 (``None`` where the sample is too small)."""
    sample = [float(v) for v in values if v is not None]
    out: dict = {"n": len(sample)}
    if not sample:
        out.update({"mean": None, "min": None, "max": None, **{name: None for name, _ in PERCENTILES}})
        return out
    out["mean"] = round(fmean(sample), digits)
    out["min"] = round(min(sample), digits)
    out["max"] = round(max(sample), digits)
    for name, q in PERCENTILES:
        out[name] = round(percentile(sample, q), digits) if len(sample) >= MIN_SAMPLES[name] else None
    return out


def ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator
