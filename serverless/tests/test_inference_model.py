"""The NumPy runtime: loading, validation of the model file, and isolation from the training stack."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from football_inference import model as runtime

from conftest import SERVERLESS_DIR


def test_load_round_trips_and_self_checks(model_file, exported_doc):
    model = runtime.load(model_file)
    assert model.features == tuple(exported_doc["features"])
    assert model.self_check() <= runtime.SELF_CHECK_TOLERANCE


def test_probabilities_are_valid(model_file, score_frame):
    model = runtime.load(model_file)
    proba = model.predict_proba(score_frame[list(model.features)].to_numpy(float))
    assert proba.shape == (len(score_frame), 3)
    assert np.isfinite(proba).all() and (proba > 0).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=0, atol=1e-12)


def test_all_missing_row_scores_at_imputed_values(model_file):
    model = runtime.load(model_file)
    proba = model.predict_proba(np.full((1, model.n_features), np.nan))
    assert np.isfinite(proba).all()


def test_wrong_width_is_rejected(model_file):
    model = runtime.load(model_file)
    with pytest.raises(ValueError, match="expected shape"):
        model.predict_proba(np.zeros((1, model.n_features - 1)))


def _broken(doc, mutate):
    doc = copy.deepcopy(doc)
    mutate(doc)
    return doc


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.update(format="something-else"), "unsupported model format"),
        (lambda d: d.update(format_version=2), "unsupported model format"),
        (lambda d: d.pop("preprocessing"), "missing or malformed"),
        (lambda d: d["preprocessing"]["scaler"].pop("scale"), "missing or malformed"),
        (lambda d: d["model"]["coef"].pop(), "model.coef: expected shape"),
        (lambda d: d["preprocessing"]["scaler"]["scale"].__setitem__(0, 0.0), "strictly positive"),
        (lambda d: d["preprocessing"]["imputer"]["statistics"].__setitem__(0, None), "non-finite"),
        (lambda d: d["features"].__setitem__(1, d["features"][0]), "unique"),
        (lambda d: d["classes"].update(labels=["home", "draw", "away"]), "classes must be"),
        (lambda d: d["preprocessing"]["fill_before_impute"].update(not_a_feature=0.5), "unknown features"),
        (lambda d: d["reference"].update(inputs=[], probabilities=[]), "must not be empty"),
        # A tampered coefficient still parses; only the self-check can catch it.
        (lambda d: d["model"]["coef"][0].__setitem__(0, d["model"]["coef"][0][0] + 0.01), "self-check failed"),
    ],
)
def test_bad_model_documents_are_rejected(exported_doc, mutate, message):
    with pytest.raises(runtime.ModelFormatError, match=message):
        runtime.from_dict(_broken(exported_doc, mutate))


def test_invalid_json_file_is_rejected(tmp_path):
    path = tmp_path / "model.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(runtime.ModelFormatError, match="invalid JSON"):
        runtime.load(path)


def test_runtime_does_not_import_the_training_stack(model_file):
    """The Lambda image ships NumPy only. Importing the handler must not need anything else."""
    code = (
        "import json, sys\n"
        "import football_inference.handler\n"
        "heavy = ['sklearn', 'scipy', 'pandas', 'joblib', 'xgboost', 'football_pipeline', 'dill']\n"
        "print(json.dumps(sorted(m for m in heavy if m in sys.modules)))\n"
    )
    env = {**os.environ, "MODEL_PATH": str(model_file), "PYTHONPATH": str(SERVERLESS_DIR)}
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True, cwd=SERVERLESS_DIR
    )
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []


def test_init_fails_when_model_is_missing(tmp_path):
    env = {**os.environ, "MODEL_PATH": str(tmp_path / "absent.json"), "PYTHONPATH": str(SERVERLESS_DIR)}
    result = subprocess.run(
        [sys.executable, "-c", "import football_inference.handler"],
        env=env,
        capture_output=True,
        text=True,
        cwd=SERVERLESS_DIR,
    )
    assert result.returncode != 0
    assert "absent.json" in result.stderr
