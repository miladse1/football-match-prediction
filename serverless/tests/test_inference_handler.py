"""The Lambda handler: event shapes, responses, validation errors and init-once behaviour."""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace

import numpy as np
import pytest

from football_inference import validation
from football_pipeline.dataset import FEATURE_COLUMNS

from conftest import SERVERLESS_DIR, to_request_row

FEATURES = list(FEATURE_COLUMNS)


@pytest.fixture
def row(score_frame) -> dict:
    complete = score_frame[FEATURES].dropna().iloc[0]
    return to_request_row(complete, FEATURES)


def _call(handler, event, request_id="req-1"):
    response = handler.lambda_handler(event, SimpleNamespace(aws_request_id=request_id))
    assert response["headers"] == {"Content-Type": "application/json"}
    return response["statusCode"], json.loads(response["body"])


def _expected(handler, row: dict) -> np.ndarray:
    values = [np.nan if row[name] is None else row[name] for name in FEATURES]
    return handler.MODEL.predict_proba(np.array([values], dtype=float))[0]


def test_single_prediction(handler, row):
    status, body = _call(handler, {"features": row})
    assert status == 200
    prediction = body["prediction"]
    away, draw, home = _expected(handler, row)
    assert (prediction["away_win"], prediction["draw"], prediction["home_win"]) == (away, draw, home)
    assert prediction["predicted_outcome"] == ("away_win", "draw", "home_win")[int(np.argmax([away, draw, home]))]
    assert prediction["imputed_features"] == []
    assert body["model"]["algorithm"] == "logistic_regression"
    assert body["invocation"]["request_id"] == "req-1"


def test_batch_prediction(handler, score_frame):
    rows = [to_request_row(r, FEATURES) for _, r in score_frame[FEATURES].head(25).iterrows()]
    status, body = _call(handler, {"instances": rows})
    assert status == 200
    got = np.array([[p["away_win"], p["draw"], p["home_win"]] for p in body["predictions"]])
    expected = handler.MODEL.predict_proba(score_frame[FEATURES].head(25).to_numpy(float))
    np.testing.assert_array_equal(got, expected)


def test_null_features_are_reported_and_imputed_like_the_pipeline(handler, row):
    row = dict(row, h2h_home_win_rate_n=None, h2h_draw_rate_n=None, away_elo=None)
    status, body = _call(handler, {"features": row})
    assert status == 200
    assert body["prediction"]["imputed_features"] == ["h2h_home_win_rate_n", "away_elo", "h2h_draw_rate_n"]
    assert body["prediction"]["home_win"] == _expected(handler, row)[2]


@pytest.mark.parametrize(
    "event_for",
    [
        lambda body: {"httpMethod": "POST", "body": body, "isBase64Encoded": False},
        lambda body: {"version": "2.0", "requestContext": {"http": {"method": "POST"}}, "body": body},
        lambda body: {
            "requestContext": {"http": {"method": "post"}},
            "body": base64.b64encode(body.encode()).decode(),
            "isBase64Encoded": True,
        },
    ],
    ids=["rest-v1", "http-v2", "base64"],
)
def test_api_gateway_events(handler, row, event_for):
    _, direct = _call(handler, {"features": row})
    status, body = _call(handler, event_for(json.dumps({"features": row})))
    assert status == 200
    assert body["prediction"] == direct["prediction"]


@pytest.mark.parametrize("method", ["GET", "PUT", "DELETE"])
def test_non_post_methods_are_rejected(handler, method):
    status, body = _call(handler, {"requestContext": {"http": {"method": method}}, "body": None})
    assert status == 405
    assert body["error"]["code"] == "method_not_allowed"


@pytest.mark.parametrize(
    ("event", "fragment"),
    [
        ({"httpMethod": "POST", "body": "{not json"}, "not valid JSON"),
        ({"httpMethod": "POST", "body": ""}, "empty"),
        ({"httpMethod": "POST", "body": "!!", "isBase64Encoded": True}, "base64"),
        ({"httpMethod": "POST", "body": "[1, 2]"}, "JSON object"),
        ({}, "exactly one of"),
        ({"features": {}, "instances": []}, "exactly one of"),
        ({"instances": []}, "non-empty list"),
        ({"instances": "abc"}, "non-empty list"),
        ({"features": {}, "extra": 1}, "unknown top-level"),
        ({"features": [1, 2, 3]}, "invalid feature values"),
    ],
)
def test_malformed_requests(handler, event, fragment):
    status, body = _call(handler, event)
    assert status == 400
    error = body["error"]
    assert error["code"] == "invalid_request"
    assert fragment in error["message"] + " ".join(error.get("details", []))


def test_field_errors_are_all_reported(handler, row):
    bad = dict(row, home_win_rate_l5=1.5, home_elo="1500", away_points_l5=True, typo_feature=1.0)
    del bad["ppg_diff_l5"]
    status, body = _call(handler, {"features": bad})
    assert status == 400
    details = "\n".join(body["error"]["details"])
    assert "features.ppg_diff_l5: required" in details
    assert "features.typo_feature: unknown feature" in details
    assert "features.home_win_rate_l5: 1.5 outside [0, 1]" in details
    assert "features.home_elo: must be a number or null" in details
    assert "features.away_points_l5: must be a number or null" in details


def test_nan_and_infinity_literals_are_rejected(handler, row):
    # Python's json module accepts these non-standard literals; the handler must not.
    text = json.dumps({"features": dict(row, home_elo=float("nan"), away_elo=float("inf"))})
    status, body = _call(handler, {"httpMethod": "POST", "body": text})
    assert status == 400
    assert any("home_elo: must be finite" in d for d in body["error"]["details"])
    assert any("away_elo: must be finite" in d for d in body["error"]["details"])


def test_batch_errors_name_the_instance(handler, row):
    status, body = _call(handler, {"instances": [row, dict(row, home_points_l5=16)]})
    assert status == 400
    assert body["error"]["details"] == ["instances[1].home_points_l5: 16 outside [0, 15]"]


def test_batch_size_limit(handler, row):
    status, body = _call(handler, {"instances": [row] * (validation.MAX_INSTANCES + 1)})
    assert status == 400
    assert "maximum" in body["error"]["message"]


def test_cold_start_flag_only_on_first_invocation(handler, row):
    flags = [_call(handler, {"features": row})[1]["invocation"]["cold_start"] for _ in range(3)]
    assert flags == [True, False, False]


def test_model_is_loaded_once_not_per_invocation(handler, row, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("model reloaded during an invocation")

    monkeypatch.setattr(handler.model_lib, "load", fail)
    for _ in range(3):
        assert _call(handler, {"features": row})[0] == 200


def test_unexpected_errors_return_500_without_internals(handler, row, monkeypatch, capsys):
    class Exploding:
        features = handler.MODEL.features

        def predict_proba(self, X):
            raise RuntimeError("secret internal detail")

    monkeypatch.setattr(handler, "MODEL", Exploding())
    status, body = _call(handler, {"features": row}, request_id="req-500")
    assert status == 500
    assert body["error"]["code"] == "internal_error"
    assert "secret" not in json.dumps(body)
    log = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert log["request_id"] == "req-500" and log["status"] == 500
    assert "secret internal detail" in log["traceback"]


def test_one_structured_log_line_per_invocation(handler, row, capsys):
    capsys.readouterr()
    _call(handler, {"features": row}, request_id="req-log")
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["event"] == "invocation"
    assert record["request_id"] == "req-log"
    assert record["status"] == 200 and record["n_instances"] == 1
    assert record["inference_ms"] >= 0 and record["handler_ms"] >= record["inference_ms"]


def test_validation_bounds_cover_exactly_the_pipeline_features():
    assert set(validation.FEATURE_BOUNDS) == set(FEATURE_COLUMNS)


def test_example_request_is_valid():
    body = json.loads((SERVERLESS_DIR / "examples" / "request.json").read_text(encoding="utf-8"))
    parsed = validation.parse_request(body, FEATURES)
    assert parsed.matrix.shape == (1, len(FEATURES))
    assert not parsed.batch
