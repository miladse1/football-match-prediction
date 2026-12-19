"""AWS Lambda entry point: match features in, home / draw / away probabilities out.

The model is loaded and self-checked once, at import, during the Lambda init phase.
Warm invocations reuse it. If the model file is missing or fails its self-check the
import raises, the init fails, and Lambda reports the error instead of serving
wrong probabilities.

Accepted events:

* API Gateway REST (payload v1), HTTP API (payload v2) and Lambda function URLs:
  ``POST`` with a JSON body (optionally base64-encoded).
* Direct invocation (``aws lambda invoke``, the local Runtime Interface Emulator):
  the event itself is the JSON body.

Every response, whichever the event shape, is an API Gateway proxy response
(``statusCode``, ``headers``, ``body``) so all paths serialise the same way.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any

from football_inference import model as model_lib
from football_inference.validation import RequestError, parse_request

_OUTCOME_KEYS = {"away": "away_win", "draw": "draw", "home": "home_win"}
_JSON_HEADERS = {"Content-Type": "application/json"}


def _log(record: dict[str, Any]) -> None:
    # One JSON object per line on stdout; Lambda ships it to CloudWatch Logs,
    # where Logs Insights can filter on the fields directly.
    print(json.dumps(record, separators=(",", ":"), default=str), flush=True)


def _default_model_path() -> Path:
    task_root = os.environ.get("LAMBDA_TASK_ROOT")
    base = Path(task_root) if task_root else Path(__file__).resolve().parents[1]
    return base / "model" / "model.json"


def _initialize() -> tuple[model_lib.ExportedModel, dict[str, Any]]:
    started = time.perf_counter()
    path = Path(os.environ.get("MODEL_PATH") or _default_model_path())
    loaded = model_lib.load(path)
    meta = loaded.metadata
    info = {
        "competition": meta.get("competition"),
        "algorithm": meta.get("algorithm"),
        "model_run_id": meta.get("model_run_id"),
        "feature_version": meta.get("feature_version"),
        "trained_through": meta.get("trained_through"),
    }
    _log(
        {
            "event": "model_loaded",
            "model_path": str(path),
            "load_ms": round((time.perf_counter() - started) * 1000, 3),
            **info,
        }
    )
    return loaded, info


MODEL, MODEL_INFO = _initialize()
_cold_start = True


def _response(status: int, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "statusCode": status,
        "headers": dict(_JSON_HEADERS),
        "body": json.dumps(payload, allow_nan=False),
    }


def _error(status: int, code: str, message: str, details: list[str] | None = None) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if details:
        error["details"] = details
    return _response(status, {"error": error})


def _is_proxy_event(event: Any) -> bool:
    return isinstance(event, dict) and any(key in event for key in ("body", "requestContext", "httpMethod"))


def _http_method(event: dict[str, Any]) -> str | None:
    method = event.get("httpMethod")
    if method is None:
        http = (event.get("requestContext") or {}).get("http") or {}
        method = http.get("method")
    return str(method).upper() if method else None


def _request_body(event: Any) -> Any:
    if not _is_proxy_event(event):
        return event
    raw = event.get("body")
    if raw is None or raw == "":
        raise RequestError("request body is empty")
    if event.get("isBase64Encoded"):
        try:
            raw = base64.b64decode(raw, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, TypeError) as exc:
            raise RequestError("body is marked base64 but could not be decoded") from exc
    if not isinstance(raw, str):
        raise RequestError("body must be a JSON string")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RequestError(f"body is not valid JSON: {exc.msg} at line {exc.lineno} column {exc.colno}") from exc


def _prediction(probs, imputed: list[str]) -> dict[str, Any]:
    labels = model_lib.CLASS_LABELS
    out = {_OUTCOME_KEYS[label]: float(probs[i]) for i, label in enumerate(labels)}
    out["predicted_outcome"] = _OUTCOME_KEYS[labels[int(probs.argmax())]]
    out["imputed_features"] = imputed
    return out


def lambda_handler(event: Any, context: Any = None) -> dict[str, Any]:
    global _cold_start
    started = time.perf_counter()
    cold, _cold_start = _cold_start, False
    request_id = getattr(context, "aws_request_id", None)
    record: dict[str, Any] = {"event": "invocation", "request_id": request_id, "cold_start": cold}
    try:
        if _is_proxy_event(event):
            method = _http_method(event)
            if method is not None and method != "POST":
                record["status"] = 405
                return _error(405, "method_not_allowed", f"{method} is not supported; use POST")
        parsed = parse_request(_request_body(event), MODEL.features)
        inference_started = time.perf_counter()
        proba = MODEL.predict_proba(parsed.matrix)
        record["inference_ms"] = round((time.perf_counter() - inference_started) * 1000, 4)
        record["n_instances"] = len(proba)
        predictions = [_prediction(row, missing) for row, missing in zip(proba, parsed.missing, strict=True)]
        payload: dict[str, Any] = {"predictions": predictions} if parsed.batch else {"prediction": predictions[0]}
        payload["model"] = MODEL_INFO
        payload["invocation"] = {"request_id": request_id, "cold_start": cold}
        record["status"] = 200
        return _response(200, payload)
    except RequestError as exc:
        record["status"] = 400
        record["error"] = exc.message
        return _error(400, "invalid_request", exc.message, exc.details)
    except Exception as exc:  # noqa: BLE001 - last-resort guard; details go to the log, not the client
        record["status"] = 500
        record["error"] = repr(exc)
        record["traceback"] = traceback.format_exc()
        return _error(500, "internal_error", "prediction failed; see the function logs for this request id")
    finally:
        record["handler_ms"] = round((time.perf_counter() - started) * 1000, 4)
        _log(record)
