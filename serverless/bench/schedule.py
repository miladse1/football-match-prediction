"""Request ordering and pacing."""

from __future__ import annotations

import random
from typing import Sequence, TypeVar

T = TypeVar("T")


def constant_rate_offsets(rate_rps: float, duration_s: float) -> list[float]:
    """Send times, in seconds from the start of a step, for an open-loop constant rate.

    Arrivals are evenly spaced, so the offered load never bursts above the rate (a
    Poisson process would, and could trip the API's token bucket by chance).
    """
    if rate_rps <= 0 or duration_s <= 0:
        raise ValueError("rate and duration must be positive")
    count = round(rate_rps * duration_s)
    return [i / rate_rps for i in range(count)]


def interleaved(items: Sequence[T], rounds: int, seed: int) -> list[T]:
    """``rounds`` rounds, each containing every item once, in a seeded random order.

    Interleaving spreads slow drifts in network conditions evenly over the configurations.
    """
    rng = random.Random(seed)  # noqa: S311 - reproducible ordering, not security
    order: list[T] = []
    for _ in range(rounds):
        batch = list(items)
        rng.shuffle(batch)
        order.extend(batch)
    return order
