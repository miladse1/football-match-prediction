"""The exported JSON model must score exactly like the scikit-learn pipeline it came from."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import export_model
from football_inference import model as runtime
from football_pipeline.dataset import FEATURE_COLUMNS
from football_pipeline.models import (
    H2H_COLUMNS,
    H2H_FILL,
    SKLEARN_MODELS,
    feature_matrix,
    predict_proba_3way,
    target_vector,
)

from conftest import SYNTHETIC_METADATA, make_frame

TOLERANCE = 1e-12


def _runtime_model(doc: dict) -> runtime.ExportedModel:
    # Through the same text round trip the Lambda performs.
    return runtime.from_dict(json.loads(export_model.dumps(doc)))


def test_exported_matches_sklearn_pipeline(fitted_logreg, exported_doc, score_frame):
    model = _runtime_model(exported_doc)
    expected = predict_proba_3way(fitted_logreg, feature_matrix(score_frame))
    got = model.predict_proba(score_frame[list(FEATURE_COLUMNS)].to_numpy(float))
    assert score_frame[list(H2H_COLUMNS)].isna().any().all(), "fixture must exercise the h2h fill"
    assert score_frame["away_elo"].isna().any(), "fixture must exercise the median imputer"
    np.testing.assert_allclose(got, expected, rtol=0, atol=TOLERANCE)
    assert (got.argmax(axis=1) == expected.argmax(axis=1)).all()


def test_compare_helper_reports_equivalence(fitted_logreg, exported_doc, score_frame):
    result = export_model.compare(_runtime_model(exported_doc), fitted_logreg, score_frame)
    assert result["rows"] == len(score_frame)
    assert result["max_abs_diff"] <= TOLERANCE
    assert result["argmax_agreement"] == len(score_frame)


def test_feature_order_and_class_mapping_preserved(exported_doc):
    assert exported_doc["features"] == list(FEATURE_COLUMNS)
    assert exported_doc["classes"] == {"codes": [0, 1, 2], "labels": ["away", "draw", "home"]}
    assert exported_doc["preprocessing"]["fill_before_impute"] == {name: H2H_FILL for name in H2H_COLUMNS}


def test_scoring_is_by_name_not_column_position(fitted_logreg, exported_doc, score_frame):
    model = _runtime_model(exported_doc)
    shuffled = score_frame[list(reversed(score_frame.columns))]
    np.testing.assert_allclose(
        export_model.exported_proba(model, shuffled),
        predict_proba_3way(fitted_logreg, feature_matrix(score_frame)),
        rtol=0,
        atol=TOLERANCE,
    )


def test_missing_h2h_is_filled_with_half_not_the_median(exported_doc, score_frame):
    model = _runtime_model(exported_doc)
    row = score_frame[list(FEATURE_COLUMNS)].dropna().iloc[[0]].to_numpy(float)
    missing, half = row.copy(), row.copy()
    for name in H2H_COLUMNS:
        index = list(FEATURE_COLUMNS).index(name)
        missing[0, index] = np.nan
        half[0, index] = H2H_FILL
    np.testing.assert_array_equal(model.predict_proba(missing), model.predict_proba(half))


def test_export_is_deterministic(fitted_logreg):
    first = export_model.dumps(export_model.build_document(fitted_logreg, dict(SYNTHETIC_METADATA)))
    second = export_model.dumps(export_model.build_document(fitted_logreg, dict(SYNTHETIC_METADATA)))
    assert first == second


def test_balanced_logistic_regression_is_exportable(train_frame, score_frame):
    pipe = SKLEARN_MODELS["logistic_regression_balanced"]()
    pipe.fit(feature_matrix(train_frame), target_vector(train_frame))
    model = _runtime_model(export_model.build_document(pipe, dict(SYNTHETIC_METADATA)))
    np.testing.assert_allclose(
        export_model.exported_proba(model, score_frame),
        predict_proba_3way(pipe, feature_matrix(score_frame)),
        rtol=0,
        atol=TOLERANCE,
    )


@pytest.mark.parametrize("algorithm", ["xgboost", "random_forest"])
def test_non_linear_models_are_refused(train_frame, algorithm):
    pipe = SKLEARN_MODELS[algorithm]()
    pipe.fit(feature_matrix(train_frame), target_vector(train_frame))
    with pytest.raises(export_model.ExportError, match="unsupported estimator"):
        export_model.build_document(pipe, dict(SYNTHETIC_METADATA))


def test_model_trained_without_draws_is_refused(train_frame):
    no_draws = train_frame[train_frame["result_code"] != 1]
    pipe = SKLEARN_MODELS["logistic_regression"]()
    pipe.fit(feature_matrix(no_draws), target_vector(no_draws))
    with pytest.raises(export_model.ExportError, match="multinomial"):
        export_model.build_document(pipe, dict(SYNTHETIC_METADATA))


def test_verify_rejects_a_model_that_drifted(fitted_logreg, exported_doc, score_frame):
    other = SKLEARN_MODELS["logistic_regression"]()
    other_rows = make_frame(800, seed=99)
    other.fit(feature_matrix(other_rows), target_vector(other_rows))
    with pytest.raises(export_model.ExportError, match="differs from the original"):
        export_model.verify(_runtime_model(exported_doc), other, score_frame, None)


def test_container_paths_map_to_the_checkout(tmp_path):
    assert export_model._local_path("/opt/project/data/processed/models/x.joblib", tmp_path) == (
        tmp_path / "data/processed/models/x.joblib"
    )
    assert export_model._local_path("data/x.joblib", tmp_path) == tmp_path / "data/x.joblib"


# --------------------------------------------------------------------------- real artifact (local only)


def _real_e0():
    try:
        artifact, info = export_model.resolve_production_artifact("E0")
    except export_model.ExportError as exc:
        pytest.skip(f"no local production model: {exc}")
    if not artifact.is_file():
        pytest.skip(f"production artifact {artifact} is not on disk")
    pytest.importorskip("dill", reason="the Airflow-pickled artifact needs dill (serverless/requirements-export.txt)")
    from football_pipeline.competitions import processed_dir
    from football_pipeline.config import ROOT

    rows = processed_dir("E0", root=ROOT) / "training_rows.csv"
    if not rows.is_file():
        pytest.skip(f"{rows} not found")
    return artifact, info, pd.read_csv(rows)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_real_production_model_exports_equivalently():
    artifact, info, frame = _real_e0()
    if info["algorithm"] not in export_model.SUPPORTED_ALGORITHMS:
        pytest.skip(f"E0 production model is {info['algorithm']}")
    estimator = export_model.load_estimator(artifact)
    model = _runtime_model(export_model.build_document(estimator, {"competition": "E0"}))

    result = export_model.compare(model, estimator, frame)
    assert result["rows"] == len(frame) > 0
    assert result["max_abs_diff"] <= TOLERANCE
    assert result["argmax_agreement"] == len(frame)

    holdout = export_model.holdout_log_loss(model, frame, info["holdout"])
    assert holdout["log_loss_exported"] == pytest.approx(holdout["log_loss_recorded"], abs=1e-9)
