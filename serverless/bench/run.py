"""Benchmark the deployed 512 / 1,024 / 2,048 MB functions through the IAM-authenticated HTTP API.

    .venv/bin/python serverless/bench/run.py --dry-run     # a few requests; output stays in build/
    .venv/bin/python serverless/bench/run.py               # the full experiment
    .venv/bin/python serverless/bench/run.py --restore     # undo a cold-phase change left by a crash

Phases, all with the same payload (examples/request.json), image and client:

Default order: warm, throughput, cold (the cold phase leaves every function without a
warm environment, so it runs last).

warm        Sequential requests, interleaved over the three routes in seeded random
            rounds, paced to a fixed start-to-start interval. A few warm-up requests per
            route come first and are discarded.
cold        Forces a new execution environment by changing one environment variable
            (BENCH_COLD_NONCE) and waiting for the update to finish, then sends one
            request. Bounded: stops at --cold-target verified samples or --cold-max-attempts
            per function. The variable is removed afterwards, also after errors.
throughput  Open-loop constant-rate load at each --rates value for --step-seconds, one
            function at a time, below the API's per-route throttle. A few discarded
            warm-up requests precede each function's steps.

Every response is checked against local inference with the same model file. Each request
is then joined, by Lambda request id, to the function's CloudWatch REPORT line and the
handler's own log line, which confirm warm or cold and give Lambda duration, billed
duration, init duration and memory used.

The client must stay awake for the whole run: on macOS the run holds a caffeinate
assertion, and on any platform it aborts if the wall clock and the monotonic clock drift
apart by more than a second (the machine slept), see bench/clock.py.

Raw data goes to results/<run id>/raw/*.jsonl, sanitised (see bench/sanitize.py).
Unsanitised checkpoints and the fetched log events stay in build/ (git-ignored).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

SERVERLESS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVERLESS_DIR.parent
sys.path.insert(0, str(SERVERLESS_DIR))

import numpy as np  # noqa: E402

from bench import clock, cost, logs, sanitize, schedule  # noqa: E402
from bench.client import CredentialSource, SignedClient  # noqa: E402
from cloud import estimate_cost  # noqa: E402
from cloud.context_tag import context_tag  # noqa: E402
from football_inference import model as model_lib  # noqa: E402

MEMORY_SIZES = (512, 1024, 2048)
FUNCTION = "football-inference-{}"
NONCE_VAR = "BENCH_COLD_NONCE"
TOLERANCE = 1e-12
PESSIMISTIC_BILLED_MS = {"cold": 3000, "other": 100}

# Fields copied from the client record into the saved, sanitised record.
CLIENT_FIELDS = (
    "phase", "memory_mb", "seq", "attempt", "step_rps", "scheduled_s", "t_send_s", "t_end_s", "send_lag_ms",
    "status", "e2e_ms", "connect_ms", "new_connection", "retried", "error", "correct", "max_abs_diff",
    "response_bytes", "body_cold_start", "update_s", "before",
)


class AwsError(RuntimeError):
    pass


class Aws:
    def __init__(self, profile: str, region: str):
        self.exe = shutil.which("aws")
        if self.exe is None:
            sys.exit("AWS CLI v2 not found on PATH")
        self.base = ["--profile", profile, "--region", region]

    def __call__(self, *args: str, region: str | None = None) -> dict:
        base = self.base if region is None else [self.base[0], self.base[1], "--region", region]
        out = subprocess.run([self.exe, *args, *base, "--output", "json"], capture_output=True, text=True, check=False)  # noqa: S603
        if out.returncode != 0:
            raise AwsError(f"aws {' '.join(args[:2])} failed: {out.stderr.strip()[:500]}")
        return json.loads(out.stdout) if out.stdout.strip() else {}


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_state() -> dict:
    def git(*args: str) -> str:
        exe = shutil.which("git") or "git"
        return subprocess.run([exe, "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=False).stdout.strip()  # noqa: S603

    return {"commit": git("rev-parse", "--short=12", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


# --------------------------------------------------------------------------- preflight


def preflight(aws: Aws, args, rates: list[float]) -> dict:
    """Check that the three functions differ only in memory, and gather run metadata."""
    account = aws("sts", "get-caller-identity")["Account"]
    outputs = {o["OutputKey"]: o["OutputValue"] for o in aws("cloudformation", "describe-stacks", "--stack-name", args.stack)["Stacks"][0]["Outputs"]}
    endpoint, api_id = outputs["ApiEndpoint"], outputs["ApiId"]
    repository, digest = outputs["ImageUri"].split("/", 1)[1].split("@")

    image = aws("ecr", "describe-images", "--repository-name", repository, "--image-ids", f"imageDigest={digest}")["imageDetails"][0]
    local_tag = context_tag()
    if local_tag not in image.get("imageTags", []):
        raise SystemExit(f"deployed image was not built from the local build context (local {local_tag}); predictions would not be comparable")

    functions = {}
    for memory in MEMORY_SIZES:
        name = FUNCTION.format(memory)
        cfg = aws("lambda", "get-function-configuration", "--function-name", name)
        resolved = aws("lambda", "get-function", "--function-name", name)["Code"].get("ResolvedImageUri", "")
        problems = []
        if cfg.get("Architectures") != ["arm64"]:
            problems.append(f"architectures {cfg.get('Architectures')}")
        if cfg.get("MemorySize") != memory:
            problems.append(f"memory {cfg.get('MemorySize')}")
        if cfg.get("PackageType") != "Image" or not resolved.endswith(digest):
            problems.append("image differs from the stack's ImageUri")
        if cfg.get("State") != "Active" or cfg.get("LastUpdateStatus") != "Successful":
            problems.append(f"state {cfg.get('State')}/{cfg.get('LastUpdateStatus')}")
        if (cfg.get("Environment") or {}).get("Variables"):
            problems.append(f"environment variables set: {sorted(cfg['Environment']['Variables'])} (run --restore?)")
        if problems:
            raise SystemExit(f"{name}: " + "; ".join(problems))
        functions[memory] = {
            "name": name,
            "architecture": cfg["Architectures"][0],
            "memory_mb": cfg["MemorySize"],
            "timeout_s": cfg["Timeout"],
            "ephemeral_storage_mb": cfg.get("EphemeralStorage", {}).get("Size"),
            "code_sha256": cfg["CodeSha256"],
            "environment_before": cfg.get("Environment"),
        }
    if len({f["code_sha256"] for f in functions.values()}) != 1:
        raise SystemExit("the three functions do not run the same image")

    stage = aws("apigatewayv2", "get-stage", "--api-id", api_id, "--stage-name", "$default")
    route_settings = stage.get("DefaultRouteSettings", {})
    rate_limit = route_settings.get("ThrottlingRateLimit")
    burst_limit = route_settings.get("ThrottlingBurstLimit")
    if stage.get("RouteSettings"):
        raise SystemExit("per-route throttling overrides exist; the plan assumes the stage default only")
    warm_rps_per_route = 1 / (args.warm_interval * len(MEMORY_SIZES))
    if rate_limit is None or max([*rates, warm_rps_per_route]) >= rate_limit:
        raise SystemExit(f"planned load must stay below the API throttle ({rate_limit} req/s)")
    account_settings = aws("lambda", "get-account-settings")["AccountLimit"]

    price = {key: estimate_cost.unit_price(args.profile, args.region, svc, usage) for key, (svc, usage, _) in estimate_cost.PRICES.items()}

    return {
        "account": account,
        "api_id": api_id,
        "endpoint": endpoint,
        "image": {"digest": digest, "context_tag": local_tag, "size_bytes": image["imageSizeInBytes"], "pushed_at": str(image.get("imagePushedAt"))},
        "functions": functions,
        "api": {"type": "HTTP API", "auth": "AWS_IAM", "throttle_rate_rps": rate_limit, "throttle_burst": burst_limit, "throttle_scope": "per route (stage default)"},
        "account_concurrency": {"limit": account_settings.get("ConcurrentExecutions"), "unreserved": account_settings.get("UnreservedConcurrentExecutions")},
        "prices": {"usd": price, "source": "AWS Price List API, first non-zero on-demand tier", "region": args.region, "fetched_utc": now_utc()},
    }


def planned_requests(args, rates: list[float]) -> dict[str, int]:
    per_memory = {
        "warm": args.warmups + args.warm_n,
        "cold": args.cold_max_attempts,
        "throughput": args.tp_warmups + sum(round(r * args.step_seconds) for r in rates),
    }
    return per_memory


def projected_cost(plan: dict[str, int], price: dict[str, float], image_bytes: int) -> float:
    total = 0.0
    for memory in MEMORY_SIZES:
        for phase, count in plan.items():
            billed = PESSIMISTIC_BILLED_MS["cold" if phase == "cold" else "other"]
            total += count * (cost.per_invocation_compute(billed, memory, price["lambda_gb_s"]) + price["lambda_req"] + price["http_api_req"])
    total += cost.storage_month(image_bytes, price["ecr_storage"])
    requests = sum(plan.values()) * len(MEMORY_SIZES)
    total += cost.per_gb(requests * 2048, price["logs_ingest"]) + cost.per_gb(requests * 2048, price["data_out"])
    return total


# --------------------------------------------------------------------------- requests


class Runner:
    def __init__(self, client: SignedClient, body: bytes, expected: list[float], max_requests: int, checkpoint: Path,
                 monitor: clock.SuspendMonitor | None = None):
        self.client, self.body, self.expected, self.monitor = client, body, expected, monitor
        self.max_requests, self.sent = max_requests, 0
        self.lock = threading.Lock()
        self.records: list[dict] = []
        self.checkpoint = checkpoint

    def send(self, memory: int) -> tuple[object, dict]:
        with self.lock:
            if self.sent >= self.max_requests:
                raise RuntimeError(f"request cap reached ({self.max_requests}); stopping")
            self.sent += 1
        if self.monitor is not None:
            self.monitor.check("before a request")
        response = self.client.post(f"/predict/{memory}", self.body)
        if self.monitor is not None:
            self.monitor.check("after a request")
        return response, self.evaluate(response)

    def evaluate(self, response) -> dict:
        out = {
            "status": response.status,
            "e2e_ms": None if response.e2e_ms is None else round(response.e2e_ms, 3),
            "connect_ms": None if response.connect_ms is None else round(response.connect_ms, 3),
            "new_connection": response.new_connection,
            "retried": response.retried,
            "error": response.error,
            "correct": None,
            "max_abs_diff": None,
            "request_id": None,
            "body_cold_start": None,
            "response_bytes": len(response.body),
        }
        if response.status is None:
            return out
        try:
            body = json.loads(response.body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            body = None
        if response.status == 200 and isinstance(body, dict) and isinstance(body.get("prediction"), dict):
            p = body["prediction"]
            got = [p.get("away_win"), p.get("draw"), p.get("home_win")]
            if all(isinstance(v, float) for v in got):
                diff = max(abs(a - b) for a, b in zip(got, self.expected, strict=True))
                out.update(correct=diff <= TOLERANCE, max_abs_diff=diff)
            else:
                out["correct"] = False
            invocation = body.get("invocation") or {}
            out["request_id"] = invocation.get("request_id")
            out["body_cold_start"] = invocation.get("cold_start")
        elif isinstance(body, dict):
            out["error"] = str(body.get("message") or (body.get("error") or {}).get("code"))[:80]
        return out

    def keep(self, record: dict) -> None:
        with self.lock:
            self.records.append(record)
            with self.checkpoint.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")


def run_warm(runner: Runner, args, seed: int) -> None:
    order = [("warmup", m) for m in schedule.interleaved(MEMORY_SIZES, args.warmups, seed)]
    order += [("warm", m) for m in schedule.interleaved(MEMORY_SIZES, args.warm_n, seed + 1)]
    runner.client.connect()
    origin = time.perf_counter()
    next_at = origin
    for seq, (phase, memory) in enumerate(order):
        delay = next_at - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        next_at = time.perf_counter() + args.warm_interval
        response, result = runner.send(memory)
        runner.keep({"phase": phase, "before": "warm" if phase == "warmup" else None, "memory_mb": memory, "seq": seq, "t_send_s": round(response.t_start - origin, 4), "t_end_s": round(response.t_end - origin, 4), **result})
        if seq % 150 == 0:
            print(f"  warm {seq + 1}/{len(order)}", flush=True)


def set_nonce(aws: Aws, function: str, nonce: str | None) -> float:
    """Set (or with ``None`` remove) the cold-start nonce and wait for the update to finish."""
    started = time.perf_counter()
    current = (aws("lambda", "get-function-configuration", "--function-name", function).get("Environment") or {}).get("Variables") or {}
    variables = {k: v for k, v in current.items() if k != NONCE_VAR}
    if nonce is not None:
        variables[NONCE_VAR] = nonce
    aws("lambda", "update-function-configuration", "--function-name", function, "--environment", json.dumps({"Variables": variables}))
    aws("lambda", "wait", "function-updated-v2", "--function-name", function)
    return time.perf_counter() - started


def run_cold(runner: Runner, aws: Aws, args, verify) -> dict:
    """Forced cold starts, round-robin over the functions, bounded per function."""
    attempts = {m: 0 for m in MEMORY_SIZES}
    verified = {m: 0 for m in MEMORY_SIZES}
    changed: set[int] = set()
    origin = time.perf_counter()
    seq = 0
    try:
        while True:
            # Provisional count from the response body; confirmed against CloudWatch below.
            provisional = dict(verified)
            while True:
                active = [m for m in MEMORY_SIZES if provisional[m] < args.cold_target and attempts[m] < args.cold_max_attempts]
                if not active:
                    break
                for memory in active:
                    attempts[memory] += 1
                    changed.add(memory)
                    update_s = set_nonce(aws, FUNCTION.format(memory), uuid.uuid4().hex[:12])
                    runner.client.close()
                    try:
                        runner.client.connect()  # fresh connection, set up outside the timed request
                    except OSError:
                        pass  # post() retries the connection and records any error
                    response, result = runner.send(memory)
                    if result["body_cold_start"] is True and result["correct"]:
                        provisional[memory] += 1
                    runner.keep({"phase": "cold", "memory_mb": memory, "seq": seq, "attempt": attempts[memory], "update_s": round(update_s, 3),
                                 "t_send_s": round(response.t_start - origin, 4), "t_end_s": round(response.t_end - origin, 4), **result})
                    seq += 1
                print(f"  cold attempts {attempts}  provisional {provisional}", flush=True)
            verified = verify([r for r in runner.records if r["phase"] == "cold"])
            print(f"  cold verified from CloudWatch: {verified}", flush=True)
            if all(verified[m] >= args.cold_target or attempts[m] >= args.cold_max_attempts for m in MEMORY_SIZES):
                break
    finally:
        restored = restore(aws, sorted(changed))
    return {"attempts": attempts, "verified": verified, "restored": restored}


def restore(aws: Aws, memories) -> dict:
    result = {}
    for memory in memories:
        name = FUNCTION.format(memory)
        try:
            set_nonce(aws, name, None)
            cfg = aws("lambda", "get-function-configuration", "--function-name", name)
            result[memory] = {"environment_after": cfg.get("Environment"), "last_update_status": cfg.get("LastUpdateStatus")}
        except AwsError as exc:
            result[memory] = {"error": str(exc)}
            print(f"!! could not restore {name}: {exc}\n   run: serverless/bench/run.py --restore", file=sys.stderr)
    return result


def throughput_step(runner: Runner, memory: int, rate: float, args) -> tuple[list[dict], float]:
    offsets = schedule.constant_rate_offsets(rate, args.step_seconds)
    jobs: queue.Queue = queue.Queue()
    results: list = [None] * len(offsets)
    ready = threading.Barrier(args.workers + 1)

    def worker() -> None:
        try:
            runner.client.connect()
        except OSError:
            pass  # post() reconnects and records the error if it persists
        ready.wait()
        while True:
            item = jobs.get()
            if item is None:
                runner.client.close()
                return
            index, due = item
            picked = time.perf_counter()
            try:
                response, result = runner.send(memory)
            except (RuntimeError, clock.ClientSuspended) as exc:  # request cap, or the client slept (checked after the step)
                results[index] = (due, picked, None, {"status": None, "error": str(exc)})
                continue
            results[index] = (due, picked, response, result)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for t in threads:
        t.start()
    ready.wait()
    origin = time.perf_counter() + 0.25
    for index, offset in enumerate(offsets):
        due = origin + offset
        delay = due - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        jobs.put((index, due))
    for _ in threads:
        jobs.put(None)
    for t in threads:
        t.join()

    records = []
    for index, (due, picked, response, result) in enumerate(results):
        # Send lag: how late the request was actually written (queueing and signing included).
        sent = response.t_start if response is not None else picked
        record = {"phase": "throughput", "memory_mb": memory, "step_rps": rate, "seq": index, "scheduled_s": round(due - origin, 4),
                  "send_lag_ms": round((sent - due) * 1000, 3), **result}
        if response is not None:
            record.update(t_send_s=round(response.t_start - origin, 4), t_end_s=round(response.t_end - origin, 4))
        records.append(record)
    return records, origin


def run_throughput(runner: Runner, args, rates: list[float]) -> list[dict]:
    steps = []
    for memory in MEMORY_SIZES:
        runner.client.close()
        for seq in range(args.tp_warmups):  # discarded; stored with phase "warmup"
            response, result = runner.send(memory)
            runner.keep({"phase": "warmup", "before": "throughput", "memory_mb": memory, "seq": seq, **result})
            time.sleep(0.2)
        runner.client.close()
        for rate in rates:
            records, _ = throughput_step(runner, memory, rate, args)
            if runner.monitor is not None:
                runner.monitor.check(f"throughput {memory} MB @ {rate} req/s")
            for record in records:
                runner.keep(record)
            failed = sum(1 for r in records if r["status"] != 200)
            steps.append({"memory_mb": memory, "rate_rps": rate, "sent": len(records), "non_200": failed})
            print(f"  throughput {memory} MB @ {rate} req/s: {len(records)} sent, {failed} not 200", flush=True)
            time.sleep(args.cooldown)
            if failed > 0.2 * len(records):
                print(f"  stopping {memory} MB: more than 20% of requests failed at {rate} req/s", flush=True)
                break
    return steps


# --------------------------------------------------------------------------- CloudWatch


def fetch_events(aws: Aws, memory: int, start_ms: int, end_ms: int) -> list[dict]:
    data = aws("logs", "filter-log-events", "--log-group-name", f"/aws/lambda/{FUNCTION.format(memory)}", "--start-time", str(start_ms), "--end-time", str(end_ms))
    return [{"message": e["message"], "logStreamName": e["logStreamName"], "timestamp": e["timestamp"]} for e in data.get("events", [])]


def collect_logs(aws: Aws, records: list[dict], start_ms: int, *, tries: int = 10, wait_s: float = 15) -> dict[int, list[dict]]:
    """Fetch log events until every 200 response's request id has both its lines (bounded)."""
    events: dict[int, list[dict]] = {}
    for attempt in range(tries):
        end_ms = int(time.time() * 1000) + 60_000
        missing = 0
        for memory in MEMORY_SIZES:
            events[memory] = fetch_events(aws, memory, start_ms, end_ms)
            index, _ = logs.index_events(events[memory])
            wanted = {r["request_id"] for r in records if r["memory_mb"] == memory and r["status"] == 200 and r.get("request_id")}
            missing += sum(1 for rid in wanted if not (index.get(rid, {}).get("report") and index.get(rid, {}).get("handler")))
        if missing == 0:
            return events
        print(f"  waiting for {missing} log records (try {attempt + 1}/{tries})", flush=True)
        time.sleep(wait_s)
    return events


def cold_verifier(aws: Aws, start_ms: int):
    def verify(cold_records: list[dict]) -> dict[int, int]:
        events = collect_logs(aws, cold_records, start_ms)
        counts = {m: 0 for m in MEMORY_SIZES}
        for memory in MEMORY_SIZES:
            index, loads = logs.index_events(events[memory])
            for r in cold_records:
                if r["memory_mb"] == memory and logs.classify(r["status"], r["correct"], logs.join(r["request_id"], index, loads)) == logs.COLD:
                    counts[memory] += 1
        return counts

    return verify


def lambda_metrics(aws: Aws, memory: int, start: dt.datetime, end: dt.datetime) -> dict:
    out = {}
    for metric, stat in (("Invocations", "Sum"), ("Errors", "Sum"), ("Throttles", "Sum"), ("ConcurrentExecutions", "Maximum")):
        data = aws("cloudwatch", "get-metric-statistics", "--namespace", "AWS/Lambda", "--metric-name", metric,
                   "--dimensions", f"Name=FunctionName,Value={FUNCTION.format(memory)}",
                   "--start-time", start.isoformat(), "--end-time", end.isoformat(), "--period", "60", "--statistics", stat)
        values = [p[stat] for p in data.get("Datapoints", [])]
        out[metric] = (sum(values) if stat == "Sum" else max(values)) if values else 0
    return out


def drift(aws: Aws, stack: str) -> str:
    detection = aws("cloudformation", "detect-stack-drift", "--stack-name", stack)["StackDriftDetectionId"]
    for _ in range(30):
        status = aws("cloudformation", "describe-stack-drift-detection-status", "--stack-drift-detection-id", detection)
        if status["DetectionStatus"] != "DETECTION_IN_PROGRESS":
            return status.get("StackDriftStatus", status["DetectionStatus"])
        time.sleep(5)
    return "TIMED_OUT"


# --------------------------------------------------------------------------- output


def finalize(records: list[dict], events: dict[int, list[dict]], hasher: sanitize.Hasher) -> list[dict]:
    indexes = {m: logs.index_events(events.get(m, [])) for m in MEMORY_SIZES}
    out = []
    for r in records:
        index, loads = indexes[r["memory_mb"]]
        log = logs.join(r.get("request_id"), index, loads)
        report = (log or {}).get("report") or {}
        handler = (log or {}).get("handler") or {}
        saved = {k: r[k] for k in CLIENT_FIELDS if k in r}
        saved.update(
            {
                "request": hasher(r.get("request_id")),
                "environment": hasher((log or {}).get("stream")),
                "class": logs.classify(r.get("status"), r.get("correct"), log),
                "lambda_duration_ms": report.get("duration_ms"),
                "billed_ms": report.get("billed_ms"),
                "init_ms": report.get("init_ms"),
                "memory_size_mb": report.get("memory_size_mb"),
                "max_memory_mb": report.get("max_memory_mb"),
                "report_status": report.get("status"),
                "handler_cold_start": handler.get("cold_start"),
                "inference_ms": handler.get("inference_ms"),
                "handler_ms": handler.get("handler_ms"),
                "model_load_ms": (log or {}).get("model_load_ms") if report.get("init_ms") is not None or handler.get("cold_start") else None,
            }
        )
        out.append(saved)
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")


def log_volume(aws: Aws, events: dict[int, list[dict]]) -> dict:
    out = {}
    for memory in MEMORY_SIZES:
        group = f"/aws/lambda/{FUNCTION.format(memory)}"
        groups = aws("logs", "describe-log-groups", "--log-group-name-prefix", group).get("logGroups", [])
        stored = next((g.get("storedBytes") for g in groups if g["logGroupName"] == group), None)
        out[memory] = {
            "events_in_run_window": len(events.get(memory, [])),
            "message_bytes_in_run_window": sum(len(e["message"].encode()) for e in events.get(memory, [])),
            "log_group_stored_bytes": stored,
        }
    return out


# --------------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--profile", default="football-serverless")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--stack", default="football-serverless-api")
    parser.add_argument("--request", type=Path, default=SERVERLESS_DIR / "examples" / "request.json")
    parser.add_argument("--model", type=Path, default=SERVERLESS_DIR / "build" / "model.json")
    parser.add_argument("--phases", default="warm,throughput,cold")
    parser.add_argument("--warm-n", type=int, default=250, help="measured warm requests per function")
    parser.add_argument("--warmups", type=int, default=5, help="discarded warm-up requests per function")
    parser.add_argument("--warm-interval", type=float, default=0.2, help="seconds between warm request starts (all routes)")
    parser.add_argument("--cold-target", type=int, default=20, help="verified cold starts wanted per function")
    parser.add_argument("--cold-max-attempts", type=int, default=30, help="hard cap on forced cold starts per function")
    parser.add_argument("--rates", default="2,5,8", help="offered loads, requests per second")
    parser.add_argument("--step-seconds", type=float, default=60)
    parser.add_argument("--tp-warmups", type=int, default=3, help="discarded requests per function before its throughput steps")
    parser.add_argument("--cooldown", type=float, default=10)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--budget", type=float, default=5.0, help="refuse to start if the pessimistic projected cost (USD) exceeds this")
    parser.add_argument("--dry-run", action="store_true", help="a handful of requests per phase; output stays in build/")
    parser.add_argument("--restore", action="store_true", help="only remove the cold-start variable from all three functions")
    args = parser.parse_args()
    aws = Aws(args.profile, args.region)

    if args.restore:
        print(json.dumps(restore(aws, MEMORY_SIZES), indent=1, default=str))
        return 0
    if args.dry_run:
        args.warm_n, args.warmups, args.cold_target, args.cold_max_attempts = 6, 1, 1, 2
        args.rates, args.step_seconds, args.cooldown, args.tp_warmups = "2", 5, 2, 1
    rates = [float(r) for r in args.rates.split(",")]
    phases = [p for p in args.phases.split(",") if p]

    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ("-dry" if args.dry_run else "")
    private_dir = SERVERLESS_DIR / "build" / "bench" / run_id
    results_dir = private_dir / "results" if args.dry_run else SERVERLESS_DIR / "results" / run_id
    private_dir.mkdir(parents=True, exist_ok=True)

    print("== preflight", flush=True)
    meta = preflight(aws, args, rates)
    price = meta["prices"]["usd"]
    plan = planned_requests(args, rates)
    projected = projected_cost(plan, price, meta["image"]["size_bytes"])
    total_planned = sum(plan.values()) * len(MEMORY_SIZES)
    print(f"plan per function {plan}; {total_planned} requests in all; pessimistic projected cost ${projected:.4f} (budget ${args.budget:.2f})", flush=True)
    if projected > args.budget:
        raise SystemExit("projected cost exceeds the budget")

    model = model_lib.load(args.model)
    features = json.loads(args.request.read_text(encoding="utf-8"))["features"]
    body = json.dumps({"features": features}, separators=(",", ":")).encode()
    matrix = np.array([[np.nan if features[f] is None else features[f] for f in model.features]], dtype=float)
    expected = [float(v) for v in model.predict_proba(matrix)[0]]

    credentials = CredentialSource(args.profile)
    client = SignedClient(meta["endpoint"], args.region, credentials)
    monitor = clock.SuspendMonitor()
    runner = Runner(client, body, expected, max_requests=int(total_planned * 1.1) + 10, checkpoint=private_dir / "client-records.jsonl", monitor=monitor)
    started_utc = dt.datetime.now(dt.timezone.utc)
    start_ms = int(time.time() * 1000) - 5000
    phase_info: dict = {}

    with clock.keep_awake() as sleep_prevention:
        try:
            if "warm" in phases:
                print("== warm", flush=True)
                run_warm(runner, args, args.seed)
            if "throughput" in phases:
                print("== throughput", flush=True)
                phase_info["throughput_steps"] = run_throughput(runner, args, rates)
            if "cold" in phases:
                print("== cold", flush=True)
                phase_info["cold"] = run_cold(runner, aws, args, cold_verifier(aws, start_ms))
                print(f"  restored: {phase_info['cold']['restored']}", flush=True)
            monitor.check("end of the measurements")
        except clock.ClientSuspended as exc:
            raise SystemExit(f"aborted: {exc}. Client records are in {private_dir}; nothing was written to results/.") from exc
    finished_utc = dt.datetime.now(dt.timezone.utc)

    print("== collecting CloudWatch logs", flush=True)
    events = collect_logs(aws, runner.records, start_ms)
    (private_dir / "log-events.json").write_text(json.dumps(events), encoding="utf-8")
    hasher = sanitize.Hasher()
    rows = finalize(runner.records, events, hasher)

    print("== CloudWatch metrics and drift", flush=True)
    metric_start = started_utc.replace(second=0, microsecond=0) - dt.timedelta(minutes=1)
    metric_end = finished_utc.replace(second=0, microsecond=0) + dt.timedelta(minutes=2)
    time.sleep(max(0.0, 120 - (dt.datetime.now(dt.timezone.utc) - finished_utc).total_seconds()))  # metrics lag by 1-2 min
    metrics = {m: lambda_metrics(aws, m, metric_start, metric_end) for m in MEMORY_SIZES}
    drift_status = drift(aws, args.stack) if "cold" in phases else "not checked (no configuration change)"

    for m in MEMORY_SIZES:
        meta["functions"][m].pop("environment_before", None)
    metadata = {
        "run_id": run_id,
        "dry_run": args.dry_run,
        "started_utc": started_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_utc": finished_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "harness": git_state(),
        "client": {"python": platform.python_version(), "os": platform.system(), "machine": platform.machine(), "connection": "HTTPS keep-alive, one connection per client thread; connection set-up excluded from e2e_ms",
                   "sleep_prevention": sleep_prevention, "max_clock_gap_s": round(monitor.max_gap_s, 3)},
        "region": args.region,
        "image": meta["image"],
        "functions": {str(m): f for m, f in meta["functions"].items()},
        "api": meta["api"],
        "account_concurrency": meta["account_concurrency"],
        "prices": meta["prices"],
        "payload": {"source": str(args.request.relative_to(SERVERLESS_DIR)), "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body), "expected_probabilities": dict(zip(model_lib.CLASS_LABELS, expected, strict=True)), "tolerance": TOLERANCE},
        "parameters": {k: v for k, v in vars(args).items() if k not in {"profile", "request", "model", "stack"}} | {"rates": rates},
        "plan_per_function": plan,
        "projected_cost_usd_pessimistic": projected,
        "requests_sent": runner.sent,
        "credential_fetches": credentials.fetches,
        "cold_method": "update-function-configuration sets a fresh BENCH_COLD_NONCE value; after LastUpdateStatus=Successful one request is sent; afterwards the variable is removed",
        "cold": phase_info.get("cold"),
        "throughput_steps": phase_info.get("throughput_steps"),
        "stack_drift_after_restore": drift_status,
        "cloudwatch_metrics": {"window_utc": [metric_start.isoformat(), metric_end.isoformat()], "per_function": {str(m): v for m, v in metrics.items()}},
        "cloudwatch_logs": {str(m): v for m, v in log_volume(aws, events).items()},
    }

    by_phase: dict[str, list[dict]] = {}
    for row in rows:
        by_phase.setdefault("warm" if row["phase"] == "warmup" else row["phase"], []).append(row)
    written = []
    for phase, phase_rows in by_phase.items():
        path = results_dir / "raw" / f"{phase}.jsonl"
        write_jsonl(path, phase_rows)
        written.append(path)
    meta_path = results_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=1, default=str) + "\n", encoding="utf-8")
    written.append(meta_path)
    sanitize.check_files(written, [meta["account"], meta["api_id"], urlsplit(meta["endpoint"]).netloc])

    classes: dict[str, int] = {}
    for row in rows:
        classes[f"{row['phase']}/{row['memory_mb']}/{row['class']}"] = classes.get(f"{row['phase']}/{row['memory_mb']}/{row['class']}", 0) + 1
    print(json.dumps(classes, indent=1, sort_keys=True))
    print(f"requests sent {runner.sent}; drift {drift_status}; output {results_dir}")
    print(f"next: .venv/bin/python serverless/bench/report.py {results_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
