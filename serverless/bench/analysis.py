"""Summaries of the saved benchmark records. Pure functions over lists of dicts."""

from __future__ import annotations

from collections import Counter
from statistics import fmean

from bench import cost, logs
from bench.stats import ratio, summarize

MEMORY_SIZES = (512, 1024, 2048)


def _by_memory(rows: list[dict], memory: int) -> list[dict]:
    return [r for r in rows if r["memory_mb"] == memory]


def _utilization(rows: list[dict]) -> dict:
    used = [r["max_memory_mb"] / r["memory_size_mb"] for r in rows if r.get("max_memory_mb") and r.get("memory_size_mb")]
    return {"n": len(used), "mean": round(fmean(used), 4) if used else None, "max": round(max(used), 4) if used else None}


def _failures(rows: list[dict]) -> dict:
    classes = Counter(r["class"] for r in rows)
    failed = classes[logs.THROTTLED] + classes[logs.HTTP_ERROR] + classes[logs.TRANSPORT_ERROR] + classes[logs.INCORRECT]
    return {"failed": failed, "error_rate": ratio(failed, len(rows))}


def warm(rows: list[dict]) -> dict:
    """Measured warm requests (warm-ups excluded); latency statistics from verified warm samples only."""
    out = {}
    for memory in MEMORY_SIZES:
        measured = [r for r in _by_memory(rows, memory) if r["phase"] == "warm"]
        ok = [r for r in measured if r["class"] == logs.WARM]
        out[memory] = {
            "requests": len(measured),
            "classes": dict(Counter(r["class"] for r in measured)),
            **_failures(measured),
            "verified_warm": len(ok),
            "e2e_ms": summarize(r.get("e2e_ms") for r in ok),
            "lambda_duration_ms": summarize(r.get("lambda_duration_ms") for r in ok),
            "billed_ms": summarize(r.get("billed_ms") for r in ok),
            "handler_ms": summarize(r.get("handler_ms") for r in ok),
            "inference_ms": summarize(r.get("inference_ms") for r in ok),
            "outside_lambda_ms": summarize(r["e2e_ms"] - r["lambda_duration_ms"] for r in ok),
            "max_memory_mb": summarize(r.get("max_memory_mb") for r in ok),
            "memory_utilization": _utilization(ok),
            "environments": len({r["environment"] for r in ok}),
            "retried": sum(1 for r in measured if r.get("retried")),
        }
    return out


def cold(rows: list[dict]) -> dict:
    out = {}
    for memory in MEMORY_SIZES:
        attempts = _by_memory(rows, memory)
        ok = [r for r in attempts if r["class"] == logs.COLD]
        out[memory] = {
            "attempts": len(attempts),
            "classes": dict(Counter(r["class"] for r in attempts)),
            **_failures(attempts),
            "verified_cold": len(ok),
            "init_ms": summarize(r.get("init_ms") for r in ok),
            "e2e_ms": summarize(r.get("e2e_ms") for r in ok),
            "lambda_duration_ms": summarize(r.get("lambda_duration_ms") for r in ok),
            "billed_ms": summarize(r.get("billed_ms") for r in ok),
            "model_load_ms": summarize(r.get("model_load_ms") for r in ok),
            "inference_ms": summarize(r.get("inference_ms") for r in ok),
            "max_memory_mb": summarize(r.get("max_memory_mb") for r in ok),
            "memory_utilization": _utilization(ok),
            "update_wait_s": summarize(r.get("update_s") for r in attempts),
        }
    return out


def throughput(rows: list[dict], step_seconds: float) -> list[dict]:
    """One row per (function, offered rate). Achieved throughput counts correct 200 responses.

    Achieved = successful responses / window, where the window is the scheduled duration
    (requests / rate) or, if responses arrived later than that, first scheduled send to
    last response.
    """
    out = []
    for memory in MEMORY_SIZES:
        for rate in sorted({r["step_rps"] for r in _by_memory(rows, memory)}):
            step = [r for r in _by_memory(rows, memory) if r["step_rps"] == rate]
            classes = Counter(r["class"] for r in step)
            success = [r for r in step if r["status"] == 200 and r.get("correct")]
            ends = [r["t_end_s"] for r in step if r.get("t_end_s") is not None]
            span = max(ends) - min(r["scheduled_s"] for r in step) if ends else 0.0
            window = max(len(step) / rate, span) if step else None
            out.append(
                {
                    "memory_mb": memory,
                    "offered_rps": rate,
                    "scheduled": len(step),
                    "schedule_window_s": step_seconds,
                    "successful": len(success),
                    "throttled_429": sum(1 for r in step if r["status"] == 429),
                    "other_http_errors": sum(1 for r in step if r["status"] not in (None, 200, 429)),
                    "transport_errors": sum(1 for r in step if r["status"] is None),
                    "incorrect": classes[logs.INCORRECT],
                    "achieved_rps": round(len(success) / window, 3) if window else None,
                    "window_s": round(window, 3) if window else None,
                    "last_response_s": round(span, 3),
                    "send_lag_ms": summarize(r.get("send_lag_ms") for r in step),
                    "e2e_ms": summarize(r.get("e2e_ms") for r in success),
                    "lambda_duration_ms": summarize(r.get("lambda_duration_ms") for r in success),
                    "cold_starts": classes[logs.COLD] + classes[logs.PROACTIVE],
                    "unverified": classes[logs.UNMATCHED] + classes[logs.INCONSISTENT],
                    "environments": len({r["environment"] for r in success if r.get("environment")}),
                    "memory_utilization": _utilization(success),
                }
            )
    return out


def costs(warm_rows: list[dict], cold_rows: list[dict], all_rows: list[dict], metadata: dict) -> dict:
    """Per-1,000 cost from measured billed durations, plus ECR and CloudWatch shown separately."""
    price = metadata["prices"]["usd"]
    per_memory = {}
    for memory in MEMORY_SIZES:
        # The same sample as the warm latency table: measured requests only, not the discarded warm-ups.
        warm_billed = [r["billed_ms"] for r in warm_rows if r["memory_mb"] == memory and r.get("phase") == "warm" and r["class"] == logs.WARM]
        cold_billed = [r["billed_ms"] for r in cold_rows if r["memory_mb"] == memory and r["class"] == logs.COLD]
        reached = [r for r in all_rows if r["memory_mb"] == memory and r.get("billed_ms") is not None]
        volume = metadata["cloudwatch_logs"][str(memory)]
        log_bytes_per_invocation = volume["message_bytes_in_run_window"] / len(reached) if reached else None
        per_memory[memory] = {
            "warm_per_1000": cost.per_thousand(warm_billed, memory, price) if warm_billed else None,
            "cold_invocation_compute": cost.per_invocation_compute(fmean(cold_billed), memory, price["lambda_gb_s"]) if cold_billed else None,
            "cold_mean_billed_ms": fmean(cold_billed) if cold_billed else None,
            "log_bytes_per_invocation": log_bytes_per_invocation,
            "logs_ingest_per_1000": cost.per_gb(1000 * log_bytes_per_invocation, price["logs_ingest"]) if log_bytes_per_invocation else None,
        }
    # The experiment itself: every request that reached API Gateway, and every billed invocation.
    api_requests = sum(1 for r in all_rows if r.get("status") is not None)
    invocations = [r for r in all_rows if r.get("billed_ms") is not None]
    compute = sum(cost.per_invocation_compute(r["billed_ms"], r["memory_mb"], price["lambda_gb_s"]) for r in invocations)
    log_bytes = sum(v["message_bytes_in_run_window"] for v in metadata["cloudwatch_logs"].values())
    response_bytes = sum(r.get("response_bytes") or 0 for r in all_rows)
    experiment = {
        "api_requests": api_requests,
        "lambda_invocations": len(invocations),
        "lambda_compute": compute,
        "lambda_requests": len(invocations) * price["lambda_req"],
        "api_gateway": api_requests * price["http_api_req"],
        "cloudwatch_logs_ingest": cost.per_gb(log_bytes, price["logs_ingest"]),
        "data_transfer_out": cost.per_gb(response_bytes, price["data_out"]),
    }
    experiment["total"] = sum(v for k, v in experiment.items() if k not in {"api_requests", "lambda_invocations"})
    image_bytes = metadata["image"]["size_bytes"]
    return {
        "per_memory": per_memory,
        "experiment_gross": experiment,
        "ecr_storage_per_month": cost.storage_month(image_bytes, price["ecr_storage"]),
        "ecr_image_bytes": image_bytes,
        # storedBytes lags by hours, so storage is priced on the run's own log bytes, kept a full month
        # (pessimistic: retention is 7 days).
        "cloudwatch_logs_storage_per_month": cost.storage_month(log_bytes, price["logs_storage"]),
    }
