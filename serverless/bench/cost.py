"""On-demand cost arithmetic, from measured billed durations and list prices.

All figures are gross: before the Free Tier's always-free allowances and before
credits. Lambda bills memory in GB as MB / 1024 and duration in 1 ms increments, so
the GB-seconds of an invocation are ``billed_ms / 1000 * memory_mb / 1024``.
"""

from __future__ import annotations

from statistics import fmean
from typing import Iterable

GIB = 1024**3


def gb_seconds(billed_ms: float, memory_mb: int) -> float:
    return billed_ms / 1000 * memory_mb / 1024


def per_thousand(billed_ms: Iterable[float], memory_mb: int, price: dict[str, float]) -> dict:
    """Cost of 1,000 predictions like the measured ones, by component.

    ``price`` needs ``lambda_gb_s``, ``lambda_req`` and ``http_api_req`` (USD per unit).
    """
    sample = [float(v) for v in billed_ms]
    if not sample:
        raise ValueError("no billed durations")
    mean_ms = fmean(sample)
    compute = 1000 * gb_seconds(mean_ms, memory_mb) * price["lambda_gb_s"]
    requests = 1000 * price["lambda_req"]
    api = 1000 * price["http_api_req"]
    return {
        "n": len(sample),
        "mean_billed_ms": mean_ms,
        "lambda_compute": compute,
        "lambda_requests": requests,
        "api_gateway": api,
        "total": compute + requests + api,
    }


def per_invocation_compute(billed_ms: float, memory_mb: int, price_gb_s: float) -> float:
    return gb_seconds(billed_ms, memory_mb) * price_gb_s


def storage_month(size_bytes: float, price_per_gb_month: float) -> float:
    return size_bytes / GIB * price_per_gb_month


def per_gb(size_bytes: float, price_per_gb: float) -> float:
    return size_bytes / GIB * price_per_gb
