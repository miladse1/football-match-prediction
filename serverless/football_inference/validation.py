"""Validate a prediction request and turn it into a feature matrix.

Accepted bodies:

    {"features": {<name>: <number or null>, ...}}           one match
    {"instances": [{<name>: <number or null>, ...}, ...]}   up to MAX_INSTANCES matches

Every feature the model was trained on must be present, by name, so a client can
never shift columns by sending them in a different order. Unknown names are
rejected so a misspelt feature is not silently imputed. ``null`` is allowed and
is handled exactly as the training pipeline handles a missing value: head-to-head
rates become 0.5 (no prior meeting), anything else becomes the training median.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

MAX_INSTANCES = 1000

# Value ranges that hold by construction in football_pipeline.spark_features
# (rolling windows of at most five prior matches). Features not listed, such as
# goal-difference sums, are unbounded and only need to be finite.
_RATE = (0.0, 1.0)
_NON_NEGATIVE = (0.0, math.inf)
FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "home_win_rate_l5": _RATE,
    "away_win_rate_l5": _RATE,
    "home_goals_scored_avg_l5": _NON_NEGATIVE,
    "away_goals_scored_avg_l5": _NON_NEGATIVE,
    "home_goals_conceded_avg_l5": _NON_NEGATIVE,
    "away_goals_conceded_avg_l5": _NON_NEGATIVE,
    "home_points_l5": (0.0, 15.0),
    "away_points_l5": (0.0, 15.0),
    "home_gd_l5": (-math.inf, math.inf),
    "away_gd_l5": (-math.inf, math.inf),
    "home_home_win_rate_l5": _RATE,
    "away_away_win_rate_l5": _RATE,
    "h2h_home_win_rate_n": _RATE,
    "home_elo": (0.0, math.inf),
    "away_elo": (0.0, math.inf),
    "home_draw_rate_l5": _RATE,
    "away_draw_rate_l5": _RATE,
    "home_home_draw_rate_l5": _RATE,
    "away_away_draw_rate_l5": _RATE,
    "h2h_draw_rate_n": _RATE,
    "elo_abs_diff": _NON_NEGATIVE,
    "ppg_diff_l5": (-3.0, 3.0),
    "gf_diff_l5": (-math.inf, math.inf),
    "ga_diff_l5": (-math.inf, math.inf),
    "recent_total_goals_avg_l5": _NON_NEGATIVE,
}


class RequestError(ValueError):
    """The request is malformed. ``details`` lists every problem found, not just the first."""

    def __init__(self, message: str, details: list[str] | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or []


@dataclass(frozen=True)
class ParsedRequest:
    matrix: np.ndarray  # (n, n_features) float64, NaN where the client sent null
    missing: list[list[str]]  # per row, the features sent as null
    batch: bool


def _check_row(row: Any, features: Sequence[str], where: str, errors: list[str]) -> tuple[list[float], list[str]]:
    if not isinstance(row, dict):
        errors.append(f"{where}: must be an object mapping feature name to value")
        return [], []
    expected = set(features)
    for name in sorted(expected - row.keys()):
        errors.append(f"{where}.{name}: required (send null if unknown)")
    for name in sorted(row.keys() - expected):
        errors.append(f"{where}.{name}: unknown feature")
    values: list[float] = []
    missing: list[str] = []
    for name in features:
        value = row.get(name)
        if value is None:
            missing.append(name)
            values.append(math.nan)
            continue
        # bool is an int subclass; true/false is never a valid feature value.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{where}.{name}: must be a number or null")
            values.append(math.nan)
            continue
        number = float(value)
        if not math.isfinite(number):
            errors.append(f"{where}.{name}: must be finite")
        else:
            low, high = FEATURE_BOUNDS.get(name, (-math.inf, math.inf))
            if not low <= number <= high:
                errors.append(f"{where}.{name}: {number:g} outside [{low:g}, {high:g}]")
        values.append(number)
    return values, missing


def parse_request(body: Any, features: Sequence[str]) -> ParsedRequest:
    if not isinstance(body, dict):
        raise RequestError("request body must be a JSON object")
    has_single, has_batch = "features" in body, "instances" in body
    if has_single == has_batch:
        raise RequestError('send exactly one of "features" (one match) or "instances" (a list of matches)')
    extra = sorted(body.keys() - {"features", "instances"})
    if extra:
        raise RequestError(f"unknown top-level fields: {extra}")

    if has_single:
        rows, labels = [body["features"]], ["features"]
    else:
        rows = body["instances"]
        if not isinstance(rows, list) or not rows:
            raise RequestError('"instances" must be a non-empty list')
        if len(rows) > MAX_INSTANCES:
            raise RequestError(f'"instances" has {len(rows)} items; the maximum is {MAX_INSTANCES}')
        labels = [f"instances[{i}]" for i in range(len(rows))]

    errors: list[str] = []
    matrix: list[list[float]] = []
    missing: list[list[str]] = []
    for row, where in zip(rows, labels, strict=True):
        values, row_missing = _check_row(row, features, where, errors)
        matrix.append(values)
        missing.append(row_missing)
    if errors:
        shown = errors[:50]
        if len(errors) > len(shown):
            shown.append(f"... and {len(errors) - len(shown)} more")
        raise RequestError("invalid feature values", shown)
    return ParsedRequest(matrix=np.array(matrix, dtype=np.float64), missing=missing, batch=has_batch)
