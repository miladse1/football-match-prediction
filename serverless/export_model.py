"""Export the production logistic-regression model to a pickle-free JSON file for Lambda.

Run from the repository root in the project's environment (scikit-learn, joblib and
football_pipeline installed; see serverless/requirements-export.txt):

    .venv/bin/python serverless/export_model.py --competition E0

What it does:

1. Reads which run is in production from the pipeline's own reports
   (``model_metrics.json`` and ``final_test_metrics.json``); no database needed.
2. Loads that run's joblib artifact and checks it is the expected
   imputer -> scaler -> multinomial logistic regression pipeline.
3. Writes the fitted parameters, the feature order, the class mapping and the
   head-to-head fill rule to JSON, plus reference rows scored by the original
   scikit-learn pipeline (the Lambda re-scores these at start-up).
4. Reloads the written file with the Lambda runtime code and compares it with the
   original estimator on every row of ``training_rows.csv`` and on the holdout
   log loss the pipeline recorded. Any difference above tolerance aborts the export.

The output is deterministic: the same artifact and data give byte-identical JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from football_inference import model as runtime

SERVERLESS_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = SERVERLESS_DIR / "build" / "model.json"
# Production artifacts are written inside the Airflow container, where the
# repository is mounted at this path.
CONTAINER_ROOT = Path("/opt/project")
SUPPORTED_ALGORITHMS = ("logistic_regression", "logistic_regression_balanced")
EQUIVALENCE_TOLERANCE = 1e-9
N_RANDOM_REFERENCE_ROWS = 8


class ExportError(RuntimeError):
    pass


def _pipeline_imports():
    # Imported lazily so `--help` works without the training stack.
    from football_pipeline import models as pipeline_models
    from football_pipeline.config import ROOT
    from football_pipeline.competitions import processed_dir
    from football_pipeline.constants import FEATURE_VERSION
    from football_pipeline.dataset import FEATURE_COLUMNS
    from football_pipeline.metrics import ALL_CLASSES, CLASS_NAMES

    return pipeline_models, ROOT, processed_dir, FEATURE_VERSION, FEATURE_COLUMNS, ALL_CLASSES, CLASS_NAMES


# --------------------------------------------------------------------------- resolve


def _local_path(recorded: str, root: Path) -> Path:
    path = Path(recorded)
    if path.is_absolute() and path.is_relative_to(CONTAINER_ROOT):
        return root / path.relative_to(CONTAINER_ROOT)
    return path if path.is_absolute() else root / path


def resolve_production_artifact(competition: str) -> tuple[Path, dict[str, Any]]:
    """The artifact the pipeline reports as production for one league, and its recorded holdout result."""
    _, root, processed_dir, *_ = _pipeline_imports()
    folder = processed_dir(competition, root=root)
    report_path = folder / "model_metrics.json"
    final_path = folder / "final_test_metrics.json"
    for path in (report_path, final_path):
        if not path.is_file():
            raise ExportError(f"{path} not found. Run the training pipeline for {competition} first.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    final = json.loads(final_path.read_text(encoding="utf-8"))

    algorithm = report.get("selected_by_walkforward_log_loss")
    run_id = report.get("model_run_id")
    if final.get("algorithm") != algorithm or final.get("model_run_id") != run_id:
        raise ExportError(
            f"{report_path.name} ({algorithm}, run {run_id}) and {final_path.name} "
            f"({final.get('algorithm')}, run {final.get('model_run_id')}) disagree; retrain before exporting."
        )
    artifact = _local_path(str(report["artifact_path"]), root)
    test = final["test"]
    return artifact, {
        "competition": competition,
        "algorithm": algorithm,
        "model_run_id": run_id,
        "feature_version": report.get("feature_version"),
        "trained_through": final.get("trained_through"),
        "holdout": {
            "season": final.get("test_season"),
            "start": test.get("start"),
            "end": test.get("end"),
            "n": test.get("n"),
            "log_loss": test.get("log_loss"),
        },
    }


def load_estimator(path: Path):
    import joblib

    if not path.is_file():
        raise ExportError(f"artifact {path} not found")
    try:
        return joblib.load(path)
    except ModuleNotFoundError as exc:
        if exc.name == "dill":
            raise ExportError(
                "This artifact was pickled inside the Airflow image, which imports dill, so loading it "
                "needs dill too: pip install -r serverless/requirements-export.txt"
            ) from exc
        raise


# --------------------------------------------------------------------------- build


def _check_structure(estimator, n_features: int, all_classes) -> tuple:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if not isinstance(estimator, Pipeline) or [name for name, _ in estimator.steps] != ["imputer", "scaler", "model"]:
        raise ExportError(f"unsupported estimator: expected Pipeline(imputer, scaler, model), got {estimator!r}")
    imputer, scaler, lr = (step for _, step in estimator.steps)
    problems = []
    if not isinstance(imputer, SimpleImputer) or imputer.strategy != "median" or imputer.add_indicator:
        problems.append(f"imputer must be SimpleImputer(strategy='median') without indicator, got {imputer!r}")
    elif not (isinstance(imputer.missing_values, float) and math.isnan(imputer.missing_values)):
        problems.append(f"imputer must treat NaN as missing, got {imputer.missing_values!r}")
    if not isinstance(scaler, StandardScaler) or not (scaler.with_mean and scaler.with_std):
        problems.append(f"scaler must be StandardScaler(with_mean=True, with_std=True), got {scaler!r}")
    if not isinstance(lr, LogisticRegression):
        problems.append(f"model must be LogisticRegression, got {lr!r}")
    elif not np.array_equal(lr.classes_, all_classes) or lr.coef_.shape != (len(all_classes), n_features):
        # A (1, n) coef would be binary; three rows is the multinomial softmax the runtime implements.
        problems.append(f"model must be multinomial over classes {list(all_classes)}, got classes {lr.classes_}, coef {lr.coef_.shape}")
    for name, step in (("imputer", imputer), ("scaler", scaler), ("model", lr)):
        if getattr(step, "n_features_in_", n_features) != n_features:
            problems.append(f"{name} was fitted on {step.n_features_in_} features, expected {n_features}")
    if problems:
        raise ExportError("unsupported estimator:\n  " + "\n  ".join(problems))
    return imputer, scaler, lr


def _reference_inputs(statistics: np.ndarray, mean: np.ndarray, scale: np.ndarray, h2h_index: list[int]) -> np.ndarray:
    """Fixed rows that exercise every preprocessing branch. Seeded, so the export is reproducible."""
    rng = np.random.default_rng(20261219)
    medians = statistics.copy()
    h2h_missing = medians.copy()
    h2h_missing[h2h_index] = np.nan
    all_missing = np.full_like(medians, np.nan)
    random_rows = mean + scale * rng.standard_normal((N_RANDOM_REFERENCE_ROWS, len(mean)))
    random_rows[::3, h2h_index] = np.nan
    return np.vstack([medians, h2h_missing, all_missing, mean + 2 * scale, mean - 2 * scale, random_rows])


def build_document(estimator, metadata: dict[str, Any]) -> dict[str, Any]:
    """Model parameters plus reference rows scored by the original estimator."""
    pipeline_models, _, _, _, feature_columns, all_classes, class_names = _pipeline_imports()
    features = list(feature_columns)
    imputer, scaler, lr = _check_structure(estimator, len(features), all_classes)
    labels = [class_names[int(code)] for code in all_classes]
    if tuple(int(c) for c in all_classes) != runtime.CLASS_CODES or tuple(labels) != runtime.CLASS_LABELS:
        raise ExportError(f"pipeline classes {dict(zip(all_classes, labels))} no longer match the runtime's")

    h2h = list(pipeline_models.H2H_COLUMNS)
    h2h_index = [features.index(name) for name in h2h]
    ref_x = _reference_inputs(imputer.statistics_, scaler.mean_, scaler.scale_, h2h_index)
    ref_p = original_proba(estimator, pd.DataFrame(ref_x, columns=features))

    def floats(values) -> list:
        return np.asarray(values, dtype=np.float64).tolist()

    def nullable(rows) -> list:
        return [[None if math.isnan(v) else v for v in row] for row in floats(rows)]

    import sklearn

    return {
        "format": runtime.FORMAT,
        "format_version": runtime.FORMAT_VERSION,
        "metadata": {
            **metadata,
            "exported_with": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scikit_learn": sklearn.__version__,
            },
        },
        "features": features,
        "classes": {"codes": [int(c) for c in all_classes], "labels": labels},
        "preprocessing": {
            "fill_before_impute": {name: float(pipeline_models.H2H_FILL) for name in h2h},
            "imputer": {"strategy": "median", "statistics": floats(imputer.statistics_)},
            "scaler": {"mean": floats(scaler.mean_), "scale": floats(scaler.scale_)},
        },
        "model": {
            "type": "multinomial_logistic_regression",
            "coef": floats(lr.coef_),
            "intercept": floats(lr.intercept_),
        },
        "reference": {
            "note": "Scored by the original scikit-learn pipeline at export time; re-scored at Lambda start-up.",
            "inputs": nullable(ref_x),
            "probabilities": floats(ref_p),
        },
    }


# --------------------------------------------------------------------------- verify


def original_proba(estimator, frame: pd.DataFrame) -> np.ndarray:
    """The existing production scoring path: fill_h2h, then the fitted pipeline, columns [away, draw, home]."""
    pipeline_models = _pipeline_imports()[0]
    return pipeline_models.predict_proba_3way(estimator, pipeline_models.feature_matrix(frame))


def exported_proba(model: runtime.ExportedModel, frame: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(frame[list(model.features)].to_numpy(dtype=np.float64))


def compare(model: runtime.ExportedModel, estimator, frame: pd.DataFrame) -> dict[str, Any]:
    expected = original_proba(estimator, frame)
    got = exported_proba(model, frame)
    diff = float(np.max(np.abs(got - expected))) if len(frame) else 0.0
    return {
        "rows": int(len(frame)),
        "max_abs_diff": diff,
        "argmax_agreement": int((got.argmax(axis=1) == expected.argmax(axis=1)).sum()),
    }


def holdout_log_loss(model: runtime.ExportedModel, frame: pd.DataFrame, holdout: dict[str, Any]) -> dict[str, Any]:
    from sklearn.metrics import log_loss

    dates = pd.to_datetime(frame["match_date"]).dt.date.astype(str)
    test = frame[(dates >= str(holdout["start"])) & (dates <= str(holdout["end"]))]
    if len(test) != holdout["n"]:
        raise ExportError(f"holdout slice has {len(test)} rows, the pipeline recorded {holdout['n']}")
    exported = float(log_loss(test["result_code"].to_numpy(int), exported_proba(model, test), labels=[0, 1, 2]))
    return {**holdout, "log_loss_recorded": holdout["log_loss"], "log_loss_exported": exported}


def verify(model: runtime.ExportedModel, estimator, frame: pd.DataFrame | None, holdout: dict | None) -> dict[str, Any]:
    result: dict[str, Any] = {"tolerance": EQUIVALENCE_TOLERANCE}
    if frame is None:
        result["training_rows"] = None
        return result
    result["training_rows"] = compare(model, estimator, frame)
    if result["training_rows"]["max_abs_diff"] > EQUIVALENCE_TOLERANCE:
        raise ExportError(f"exported model differs from the original by {result['training_rows']['max_abs_diff']:.3e}")
    if holdout is not None:
        checked = holdout_log_loss(model, frame, holdout)
        checked.pop("log_loss")
        if abs(checked["log_loss_exported"] - checked["log_loss_recorded"]) > EQUIVALENCE_TOLERANCE:
            raise ExportError(f"holdout log loss {checked['log_loss_exported']} != recorded {checked['log_loss_recorded']}")
        result["holdout"] = checked
    return result


# --------------------------------------------------------------------------- main


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dumps(doc: dict[str, Any]) -> str:
    return json.dumps(doc, indent=1, allow_nan=False) + "\n"


def export(competition: str, out: Path, artifact: Path | None = None, training_rows: Path | None = None) -> dict[str, Any]:
    _, root, processed_dir, feature_version, *_ = _pipeline_imports()
    recorded_artifact, info = resolve_production_artifact(competition)
    holdout = info.pop("holdout")
    if artifact is not None and artifact.resolve() != recorded_artifact.resolve():
        holdout = None  # the recorded holdout score belongs to the production artifact only
    artifact = artifact or recorded_artifact
    if info["algorithm"] not in SUPPORTED_ALGORITHMS:
        raise ExportError(
            f"{competition} production model is {info['algorithm']}; this exporter supports {SUPPORTED_ALGORITHMS}"
        )
    if info["feature_version"] != feature_version:
        raise ExportError(f"model feature version {info['feature_version']} != code {feature_version}")

    estimator = load_estimator(artifact)
    rel = artifact.resolve().relative_to(root) if artifact.resolve().is_relative_to(root) else Path(artifact.name)
    metadata = {**info, "source_artifact": str(rel), "source_artifact_sha256": _sha256(artifact)}
    doc = build_document(estimator, metadata)

    rows_path = training_rows or processed_dir(competition, root=root) / "training_rows.csv"
    frame = pd.read_csv(rows_path) if rows_path.is_file() else None
    if frame is None:
        print(f"warning: {rows_path} not found; skipping the real-data equivalence check", file=sys.stderr)

    # Verify the bytes we are about to write, through the runtime loader, before writing them.
    text = dumps(doc)
    model = runtime.from_dict(json.loads(text))
    doc["metadata"]["verification"] = verify(model, estimator, frame, holdout)
    text = dumps(doc)
    runtime.from_dict(json.loads(text))

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--competition", default="E0", help="football-data.co.uk league code (default E0)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output file (default {DEFAULT_OUT})")
    parser.add_argument("--artifact", type=Path, help="override the joblib artifact (skips the recorded-holdout check)")
    parser.add_argument("--training-rows", type=Path, help="override training_rows.csv used for verification")
    args = parser.parse_args(argv)
    try:
        doc = export(args.competition.upper(), args.out, args.artifact, args.training_rows)
    except ExportError as exc:
        print(f"export failed: {exc}", file=sys.stderr)
        return 1
    meta = doc["metadata"]
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes, sha256 {_sha256(args.out)})")
    print(json.dumps({k: meta[k] for k in ("competition", "algorithm", "model_run_id", "source_artifact")}))
    print(json.dumps(meta["verification"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
