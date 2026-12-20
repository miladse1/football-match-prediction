"""Parse Lambda's CloudWatch log lines and join them to client-side request records.

Three kinds of line matter, all written to the function's log group:

* the platform ``REPORT`` line, one per invocation: Duration, Billed Duration, Memory
  Size, Max Memory Used and, when the invocation ran the init phase on demand, Init
  Duration;
* the handler's JSON ``invocation`` line, one per invocation: request id, the handler's
  own ``cold_start`` flag, inference and handler time;
* the handler's JSON ``model_loaded`` line, once per execution environment, written
  during init.

A log stream holds exactly one execution environment, so the stream name identifies
the environment that served a request.
"""

from __future__ import annotations

import json
import re
from typing import Iterable

REPORT_RE = re.compile(r"^REPORT RequestId: (?P<id>[0-9a-fA-F-]{8,})")
FIELD_RE = re.compile(r"(Init Duration|Billed Duration|Restore Duration|Duration|Max Memory Used|Memory Size): ([\d.]+)")
STATUS_RE = re.compile(r"Status: (\w+)")
FIELDS = {
    "Duration": "duration_ms",
    "Billed Duration": "billed_ms",
    "Init Duration": "init_ms",
    "Restore Duration": "restore_ms",
    "Memory Size": "memory_size_mb",
    "Max Memory Used": "max_memory_mb",
}

# Request classes. Only the two *_verified classes count as benchmark samples.
WARM = "warm_verified"
COLD = "cold_verified"
PROACTIVE = "cold_proactive_init"  # first request in an environment Lambda initialised ahead of time
THROTTLED = "throttled"
HTTP_ERROR = "http_error"
TRANSPORT_ERROR = "transport_error"
INCORRECT = "incorrect_prediction"
UNMATCHED = "unmatched_logs"
INCONSISTENT = "inconsistent_logs"


def parse_report(message: str) -> dict | None:
    match = REPORT_RE.match(message.strip())
    if not match:
        return None
    out: dict = {"request_id": match.group("id")}
    for name, value in FIELD_RE.findall(message):
        out[FIELDS[name]] = float(value)
    status = STATUS_RE.search(message)
    out["status"] = status.group(1) if status else None
    return out


def parse_json_line(message: str) -> dict | None:
    start = message.find("{")
    if start < 0:
        return None
    try:
        record = json.loads(message[start:])
    except json.JSONDecodeError:
        return None
    return record if isinstance(record, dict) and "event" in record else None


def index_events(events: Iterable[dict]) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    """Index ``filter-log-events`` output by Lambda request id, and model loads by stream.

    Each event needs ``message``, ``logStreamName`` and ``timestamp`` (ms since the epoch).
    """
    invocations: dict[str, dict] = {}
    model_loads: dict[str, list[dict]] = {}
    for event in events:
        message, stream, ts = event["message"], event["logStreamName"], int(event["timestamp"])
        report = parse_report(message)
        if report:
            entry = invocations.setdefault(report["request_id"], {})
            entry["report"] = report
            entry["stream"] = stream
            entry["report_ts"] = ts
            continue
        record = parse_json_line(message)
        if not record:
            continue
        if record["event"] == "invocation" and record.get("request_id"):
            entry = invocations.setdefault(record["request_id"], {})
            entry["handler"] = record
            entry.setdefault("stream", stream)
        elif record["event"] == "model_loaded":
            model_loads.setdefault(stream, []).append({"ts": ts, "load_ms": record.get("load_ms")})
    return invocations, model_loads


def join(request_id: str | None, invocations: dict[str, dict], model_loads: dict[str, list[dict]]) -> dict | None:
    """Everything the logs say about one request, or ``None`` if neither line was found."""
    if not request_id or request_id not in invocations:
        return None
    entry = invocations[request_id]
    report, handler, stream = entry.get("report"), entry.get("handler"), entry.get("stream")
    loads = [m for m in model_loads.get(stream, []) if "report_ts" not in entry or m["ts"] <= entry["report_ts"]]
    return {
        "stream": stream,
        "report": report,
        "handler": handler,
        "model_load_ms": loads[-1]["load_ms"] if loads else None,
        "model_loaded_in_stream": bool(loads),
    }


def classify(status: int | None, correct: bool | None, log: dict | None) -> str:
    """One class per request; see the module constants."""
    if status is None:
        return TRANSPORT_ERROR
    if status == 429:
        return THROTTLED
    if status != 200:
        return HTTP_ERROR
    if not correct:
        return INCORRECT
    if not log or not log.get("report") or not log.get("handler"):
        return UNMATCHED
    init = log["report"].get("init_ms")
    cold = log["handler"].get("cold_start")
    if init is not None and cold is True and log.get("model_loaded_in_stream"):
        return COLD
    if init is None and cold is False:
        return WARM
    if init is None and cold is True:
        return PROACTIVE
    return INCONSISTENT
