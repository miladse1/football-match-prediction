"""Load an exported model file and score feature rows with NumPy only.

The export (serverless/export_model.py) writes the fitted scikit-learn pipeline as
plain parameters. Scoring here reproduces that pipeline step by step:

1. Missing head-to-head rates become 0.5 (football_pipeline.models.fill_h2h).
2. Any other missing value becomes the training median (SimpleImputer, strategy="median").
3. Standardise with the training mean and scale (StandardScaler).
4. Multinomial logistic regression: softmax(z @ coef.T + intercept).

Output columns follow the pipeline's class codes: 0 = away, 1 = draw, 2 = home.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "football-match-prediction/multinomial-logreg"
FORMAT_VERSION = 1
# Pipeline class codes, in output-column order.
CLASS_CODES = (0, 1, 2)
CLASS_LABELS = ("away", "draw", "home")
# Reference rows are re-scored at load time; anything looser means the artifact or
# the NumPy build is not reproducing the exported model.
SELF_CHECK_TOLERANCE = 1e-9


class ModelFormatError(ValueError):
    """The model file is missing fields, inconsistent, or fails its self-check."""


@dataclass(frozen=True)
class ExportedModel:
    features: tuple[str, ...]
    fill_before_impute: dict[str, float]
    impute_statistics: np.ndarray
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray
    metadata: dict[str, Any]
    reference_inputs: np.ndarray
    reference_probabilities: np.ndarray

    @property
    def n_features(self) -> int:
        return len(self.features)

    def preprocess(self, X: np.ndarray) -> np.ndarray:
        """Fill, impute and scale. X is (n, n_features) float64 with NaN for missing."""
        X = np.array(X, dtype=np.float64, copy=True)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(f"expected shape (n, {self.n_features}), got {X.shape}")
        for index, name in enumerate(self.features):
            fill = self.fill_before_impute.get(name)
            if fill is not None:
                column = X[:, index]
                column[np.isnan(column)] = fill
        missing = np.isnan(X)
        if missing.any():
            X[missing] = np.broadcast_to(self.impute_statistics, X.shape)[missing]
        return (X - self.scaler_mean) / self.scaler_scale

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probabilities, shape (n, 3), columns [away, draw, home]."""
        logits = self.preprocess(X) @ self.coef.T + self.intercept
        logits -= logits.max(axis=1, keepdims=True)
        np.exp(logits, out=logits)
        logits /= logits.sum(axis=1, keepdims=True)
        return logits

    def self_check(self) -> float:
        """Re-score the reference rows stored at export time. Returns the max abs difference."""
        got = self.predict_proba(self.reference_inputs)
        diff = float(np.max(np.abs(got - self.reference_probabilities)))
        if not diff <= SELF_CHECK_TOLERANCE:
            raise ModelFormatError(
                f"self-check failed: reference probabilities differ by {diff:.3e} "
                f"(tolerance {SELF_CHECK_TOLERANCE:.0e})"
            )
        return diff


def _array(value: Any, name: str, shape: tuple[int, ...], *, allow_nan: bool = False) -> np.ndarray:
    try:
        arr = np.array(value, dtype=np.float64)  # JSON null becomes NaN
    except (TypeError, ValueError) as exc:
        raise ModelFormatError(f"{name}: not a numeric array ({exc})") from exc
    if arr.shape != shape:
        raise ModelFormatError(f"{name}: expected shape {shape}, got {arr.shape}")
    bad = np.isinf(arr) if allow_nan else ~np.isfinite(arr)
    if bad.any():
        raise ModelFormatError(f"{name}: contains non-finite values")
    return arr


def _build(doc: dict[str, Any]) -> ExportedModel:
    features = tuple(str(name) for name in doc["features"])
    classes = doc["classes"]
    pre = doc["preprocessing"]
    params = doc["model"]
    reference = doc["reference"]

    n = len(features)
    if n == 0 or len(set(features)) != n:
        raise ModelFormatError("features must be a non-empty list of unique names")
    if tuple(classes.get("codes", ())) != CLASS_CODES or tuple(classes.get("labels", ())) != CLASS_LABELS:
        raise ModelFormatError(f"classes must be codes {CLASS_CODES} labelled {CLASS_LABELS}")

    fill = pre.get("fill_before_impute", {})
    unknown = set(fill) - set(features)
    if unknown:
        raise ModelFormatError(f"fill_before_impute names unknown features: {sorted(unknown)}")
    fill = {str(k): float(v) for k, v in fill.items()}
    if not all(math.isfinite(v) for v in fill.values()):
        raise ModelFormatError("fill_before_impute values must be finite")

    scale = _array(pre["scaler"]["scale"], "scaler.scale", (n,))
    if (scale <= 0).any():
        raise ModelFormatError("scaler.scale must be strictly positive")

    n_ref = len(reference.get("inputs", []))
    if n_ref == 0:
        raise ModelFormatError("reference.inputs must not be empty")

    return ExportedModel(
        features=features,
        fill_before_impute=fill,
        impute_statistics=_array(pre["imputer"]["statistics"], "imputer.statistics", (n,)),
        scaler_mean=_array(pre["scaler"]["mean"], "scaler.mean", (n,)),
        scaler_scale=scale,
        coef=_array(params["coef"], "model.coef", (len(CLASS_CODES), n)),
        intercept=_array(params["intercept"], "model.intercept", (len(CLASS_CODES),)),
        metadata=dict(doc.get("metadata", {})),
        reference_inputs=_array(reference["inputs"], "reference.inputs", (n_ref, n), allow_nan=True),
        reference_probabilities=_array(
            reference["probabilities"], "reference.probabilities", (n_ref, len(CLASS_CODES))
        ),
    )


def from_dict(doc: dict[str, Any]) -> ExportedModel:
    """Validate an exported document and build the model. Runs the self-check."""
    if not isinstance(doc, dict):
        raise ModelFormatError("model document must be a JSON object")
    if doc.get("format") != FORMAT or doc.get("format_version") != FORMAT_VERSION:
        raise ModelFormatError(
            f"unsupported model format {doc.get('format')!r} v{doc.get('format_version')!r}; "
            f"expected {FORMAT!r} v{FORMAT_VERSION}"
        )
    try:
        model = _build(doc)
    except ModelFormatError:
        raise
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ModelFormatError(f"missing or malformed field: {exc!r}") from exc
    model.self_check()
    return model


def load(path: str | Path) -> ExportedModel:
    """Read, validate and self-check a model file."""
    with Path(path).open(encoding="utf-8") as handle:
        try:
            doc = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ModelFormatError(f"{path}: invalid JSON ({exc})") from exc
    return from_dict(doc)
