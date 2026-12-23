"""Benchmark harness: statistics, log parsing and joining, cost arithmetic, scheduling,
sanitising, the client's retry and credential refresh, and the report. No AWS calls."""

from __future__ import annotations

import http.client
import json
import math

import pytest

from bench import analysis, client, cost, logs, sanitize, schedule, stats
from cloud import sigv4

REQUEST_ID = "0a1b2c3d-1111-2222-3333-444455556666"
STREAM = "2026/12/20/[$LATEST]0123456789abcdef0123456789abcdef"


# --------------------------------------------------------------------------- statistics


def test_percentile_is_nearest_rank_and_never_interpolates():
    values = list(range(1, 101))  # 1..100
    assert stats.percentile(values, 50) == 50
    assert stats.percentile(values, 95) == 95
    assert stats.percentile(values, 99) == 99
    assert stats.percentile(values, 100) == 100
    assert stats.percentile([3.0, 1.0, 2.0], 50) == 2.0
    assert stats.percentile([10.0, 20.0], 50) == 10.0  # an observed value, not 15
    # 0.95 * 20 is 19 exactly; float arithmetic must not push the rank to 20.
    assert stats.percentile(list(range(1, 21)), 95) == 19


@pytest.mark.parametrize("values, q", [([], 50), ([1.0], 0), ([1.0], 101)])
def test_percentile_rejects_bad_input(values, q):
    with pytest.raises(ValueError):
        stats.percentile(values, q)


def test_summarize_withholds_tail_percentiles_for_small_samples():
    small = stats.summarize([5.0] * 19)
    assert small["n"] == 19 and small["p50"] == 5.0 and small["p95"] is None and small["p99"] is None
    medium = stats.summarize(range(1, 21))
    assert medium["p95"] == 19 and medium["p99"] is None
    large = stats.summarize(range(1, 101))
    assert (large["p50"], large["p95"], large["p99"], large["mean"], large["min"], large["max"]) == (50, 95, 99, 50.5, 1, 100)
    assert stats.summarize([None, None])["n"] == 0
    assert stats.ratio(1, 0) is None and stats.ratio(1, 4) == 0.25


# --------------------------------------------------------------------------- CloudWatch logs

WARM_REPORT = f"REPORT RequestId: {REQUEST_ID}\tDuration: 2.85 ms\tBilled Duration: 3 ms\tMemory Size: 512 MB\tMax Memory Used: 57 MB\t\n"
COLD_REPORT = (
    f"REPORT RequestId: {REQUEST_ID}\tDuration: 41.20 ms\tBilled Duration: 1835 ms\tMemory Size: 1024 MB\tMax Memory Used: 58 MB\t"
    "Init Duration: 1793.12 ms\t\n"
)


def handler_line(cold: bool, request_id: str = REQUEST_ID) -> str:
    return json.dumps({"event": "invocation", "request_id": request_id, "cold_start": cold, "inference_ms": 0.12, "n_instances": 1, "status": 200, "handler_ms": 0.4}) + "\n"


MODEL_LOADED = json.dumps({"event": "model_loaded", "load_ms": 42.5, "model_path": "/var/task/model/model.json"}) + "\n"


def events(*messages, stream=STREAM, start_ts=1_000):
    return [{"message": m, "logStreamName": stream, "timestamp": start_ts + i} for i, m in enumerate(messages)]


def test_parse_report_reads_every_field():
    warm = logs.parse_report(WARM_REPORT)
    assert warm == {"request_id": REQUEST_ID, "duration_ms": 2.85, "billed_ms": 3.0, "memory_size_mb": 512.0, "max_memory_mb": 57.0, "status": None}
    cold = logs.parse_report(COLD_REPORT)
    assert cold["init_ms"] == 1793.12 and cold["billed_ms"] == 1835.0 and cold["duration_ms"] == 41.2
    assert logs.parse_report("START RequestId: x Version: $LATEST") is None
    assert logs.parse_report(WARM_REPORT.rstrip() + "\tStatus: timeout")["status"] == "timeout"


def test_parse_json_line_ignores_plain_text():
    assert logs.parse_json_line("INIT_START Runtime Version: python:3.13") is None
    assert logs.parse_json_line("{not json") is None
    assert logs.parse_json_line('{"no_event": 1}') is None
    assert logs.parse_json_line(handler_line(True))["cold_start"] is True


def test_cold_start_is_verified_by_init_duration_handler_flag_and_model_load():
    index, loads = logs.index_events(events(MODEL_LOADED, f"START RequestId: {REQUEST_ID}", handler_line(True), COLD_REPORT))
    joined = logs.join(REQUEST_ID, index, loads)
    assert joined["model_load_ms"] == 42.5 and joined["stream"] == STREAM
    assert logs.classify(200, True, joined) == logs.COLD


def test_warm_request_is_verified_by_absent_init_and_handler_flag():
    index, loads = logs.index_events(events(handler_line(False), WARM_REPORT))
    assert logs.classify(200, True, logs.join(REQUEST_ID, index, loads)) == logs.WARM


def test_proactive_init_and_inconsistent_logs_are_not_counted():
    index, loads = logs.index_events(events(MODEL_LOADED, handler_line(True), WARM_REPORT))
    assert logs.classify(200, True, logs.join(REQUEST_ID, index, loads)) == logs.PROACTIVE
    # Init Duration without the handler's cold flag (or without model_loaded) is contradictory.
    index, loads = logs.index_events(events(handler_line(False), COLD_REPORT))
    assert logs.classify(200, True, logs.join(REQUEST_ID, index, loads)) == logs.INCONSISTENT
    index, loads = logs.index_events(events(handler_line(True), COLD_REPORT))
    assert logs.classify(200, True, logs.join(REQUEST_ID, index, loads)) == logs.INCONSISTENT


def test_model_load_must_be_in_the_same_stream_and_not_later():
    other = events(MODEL_LOADED, stream="2026/12/20/[$LATEST]other")
    mine = events(handler_line(True), COLD_REPORT, start_ts=5_000)
    index, loads = logs.index_events(other + mine)
    assert logs.classify(200, True, logs.join(REQUEST_ID, index, loads)) == logs.INCONSISTENT
    late = events(handler_line(True), COLD_REPORT) + events(MODEL_LOADED, start_ts=9_000)
    index, loads = logs.index_events(late)
    assert logs.join(REQUEST_ID, index, loads)["model_loaded_in_stream"] is False


def test_classification_of_failures_and_missing_logs():
    assert logs.classify(None, None, None) == logs.TRANSPORT_ERROR
    assert logs.classify(429, None, None) == logs.THROTTLED
    assert logs.classify(500, None, None) == logs.HTTP_ERROR
    assert logs.classify(200, False, None) == logs.INCORRECT
    assert logs.classify(200, True, None) == logs.UNMATCHED
    index, loads = logs.index_events(events(WARM_REPORT))  # REPORT without the handler line
    assert logs.classify(200, True, logs.join(REQUEST_ID, index, loads)) == logs.UNMATCHED
    assert logs.join(None, index, loads) is None and logs.join("unknown", index, loads) is None


# --------------------------------------------------------------------------- cost

PRICE = {"lambda_gb_s": 0.0000133334, "lambda_req": 0.0000002, "http_api_req": 0.000001, "ecr_storage": 0.10, "logs_ingest": 0.50, "logs_storage": 0.03, "data_out": 0.09}


def test_cost_per_thousand_uses_mean_billed_duration_and_memory():
    result = cost.per_thousand([3, 3, 4, 2], 1024, PRICE)  # mean 3 ms at 1 GB
    assert result["mean_billed_ms"] == 3
    assert result["lambda_compute"] == pytest.approx(1000 * 0.003 * 1.0 * 0.0000133334)
    assert result["lambda_requests"] == pytest.approx(0.0002)
    assert result["api_gateway"] == pytest.approx(0.001)
    assert result["total"] == pytest.approx(result["lambda_compute"] + 0.0002 + 0.001)
    # Doubling memory doubles compute and nothing else.
    double = cost.per_thousand([3, 3, 4, 2], 2048, PRICE)
    assert double["lambda_compute"] == pytest.approx(2 * result["lambda_compute"])
    with pytest.raises(ValueError):
        cost.per_thousand([], 512, PRICE)


def test_storage_and_transfer_costs():
    assert cost.gb_seconds(1000, 512) == 0.5
    assert cost.storage_month(1024**3, 0.10) == pytest.approx(0.10)
    assert cost.per_gb(512 * 1024**2, 0.50) == pytest.approx(0.25)
    assert cost.per_invocation_compute(2000, 2048, 0.0000133334) == pytest.approx(4 * 0.0000133334)


# --------------------------------------------------------------------------- scheduling


def test_constant_rate_offsets():
    offsets = schedule.constant_rate_offsets(5, 60)
    assert len(offsets) == 300 and offsets[0] == 0 and offsets[1] == pytest.approx(0.2) and offsets[-1] == pytest.approx(59.8)
    # Never more than `rate` sends in any one-second window: no bursts.
    assert max(sum(1 for t in offsets if s <= t < s + 1) for s in offsets) == 5
    with pytest.raises(ValueError):
        schedule.constant_rate_offsets(0, 10)


def test_interleaved_order_is_balanced_and_reproducible():
    order = schedule.interleaved((512, 1024, 2048), 50, seed=7)
    assert len(order) == 150
    for i in range(0, 150, 3):
        assert sorted(order[i : i + 3]) == [512, 1024, 2048]
    assert order == schedule.interleaved((512, 1024, 2048), 50, seed=7)
    assert order != schedule.interleaved((512, 1024, 2048), 50, seed=8)


# --------------------------------------------------------------------------- sanitising


def test_hasher_is_stable_within_a_run_and_salted():
    h = sanitize.Hasher(b"salt")
    assert h(REQUEST_ID) == h(REQUEST_ID) and len(h(REQUEST_ID)) == 16 and REQUEST_ID not in h(REQUEST_ID)
    assert h(None) is None
    assert sanitize.Hasher(b"other")(REQUEST_ID) != h(REQUEST_ID)


def test_leak_scan_finds_identifiers(tmp_path):
    fake_account = "111122223333"
    clean = tmp_path / "clean.jsonl"
    clean.write_text('{"e2e_ms": 0.123456789012, "request": "a1b2c3d4e5f60718"}\n', encoding="utf-8")
    sanitize.check_files([clean], [fake_account, "abcde12345"])
    for text in (
        f'{{"x": "{fake_account}"}}',
        '{"x": "arn:aws:lambda:us-east-2:fn"}',
        '{"x": "AKIA' + 'IOSFODNN7EXAMPLE"}',  # AWS's documented placeholder access key id, split so secret scanners skip it
        '{"x": "ASIA' + 'IOSFODNN7EXAMPLE"}',  # same placeholder with the temporary-credential prefix
        '{"x": "https://abcde12345.execute-api.us-east-2.amazonaws.com/predict/512"}',
    ):
        dirty = tmp_path / "dirty.json"
        dirty.write_text(text, encoding="utf-8")
        with pytest.raises(RuntimeError, match="identifying data"):
            sanitize.check_files([dirty], [fake_account])


# --------------------------------------------------------------------------- client


def make_source(expirations, now, **kwargs):
    fetched = []

    def fetch(profile):
        fetched.append(profile)
        return sigv4.Credentials("AKIDEXAMPLE", "secret", "token", expirations[min(len(fetched), len(expirations)) - 1])

    return client.CredentialSource("p", fetch=fetch, clock=lambda: now[0], **kwargs), fetched


def test_credentials_refresh_shortly_before_expiry():
    expires = client.expiration_epoch("2026-12-20T12:15:00Z")
    now = [expires - 600]
    source, fetched = make_source(["2026-12-20T12:15:00Z", "2026-12-20T12:30:00Z"], now, margin_s=120, min_interval_s=20)
    source.get()
    source.get()
    assert len(fetched) == 1
    now[0] = expires - 100  # inside the refresh margin
    assert source.get().expiration == "2026-12-20T12:30:00Z" and len(fetched) == 2 and source.fetches == 2
    assert client.expiration_epoch(None) is None
    assert client.expiration_epoch("2026-12-20T12:15:00+00:00") == expires


def test_credential_refresh_is_rate_limited_when_the_cli_returns_the_same_credentials():
    expires = client.expiration_epoch("2026-12-20T12:15:00Z")
    now = [expires - 100]
    source, fetched = make_source(["2026-12-20T12:15:00Z"], now, margin_s=120, min_interval_s=20)
    for _ in range(50):
        source.get()
    assert len(fetched) == 1  # not once per request
    now[0] += 21
    source.get()
    assert len(fetched) == 2
    now[0] = expires - 3  # about to expire: fetch regardless of the interval
    source.get()
    assert len(fetched) == 3


def test_other_threads_do_not_wait_for_a_refresh():
    expires = client.expiration_epoch("2026-12-20T12:15:00Z")
    now = [expires - 100]
    source, fetched = make_source(["2026-12-20T12:15:00Z"], now)
    first = source.get()
    now[0] += 30
    source._lock.acquire()  # another thread is mid-refresh
    try:
        assert source.get() is first and len(fetched) == 1
    finally:
        source._lock.release()


class FakeResponse:
    def __init__(self, status=200, body=b'{"ok": true}'):
        self.status, self._body, self.will_close = status, body, False

    def read(self):
        return self._body


class FakeConnection:
    """Fails the first request on the first connection, like a keep-alive connection the server closed."""

    instances: list = []
    script: list = []

    def __init__(self, host, timeout=None):
        self.host, self.requests = host, []
        FakeConnection.instances.append(self)

    def connect(self):
        pass

    def close(self):
        pass

    def request(self, method, path, body=None, headers=None):
        self.requests.append((method, path, headers))
        outcome = FakeConnection.script.pop(0)
        if isinstance(outcome, Exception):
            raise outcome

    def getresponse(self):
        return FakeResponse()


@pytest.fixture
def fake_client(monkeypatch):
    monkeypatch.setattr(client.http.client, "HTTPSConnection", FakeConnection)
    FakeConnection.instances = []
    source = client.CredentialSource("p", fetch=lambda _: sigv4.Credentials("AKIDEXAMPLE", "secret", "token"))
    return client.SignedClient("https://abc.execute-api.us-east-2.amazonaws.com", "us-east-2", source)


def test_client_signs_and_reuses_the_connection(fake_client):
    FakeConnection.script = [None, None]
    first = fake_client.post("/predict/512", b"{}")
    second = fake_client.post("/predict/512", b"{}")
    assert first.status == 200 and first.new_connection and first.connect_ms is not None
    assert second.status == 200 and not second.new_connection and second.connect_ms is None
    assert len(FakeConnection.instances) == 1
    _, path, headers = FakeConnection.instances[0].requests[0]
    assert path == "/predict/512" and headers["authorization"].startswith("AWS4-HMAC-SHA256") and headers["x-amz-security-token"] == "token"


def test_client_retries_once_on_a_stale_connection(fake_client):
    FakeConnection.script = [None, http.client.RemoteDisconnected("closed"), None]
    fake_client.post("/predict/512", b"{}")
    retried = fake_client.post("/predict/512", b"{}")
    assert retried.status == 200 and retried.retried and retried.new_connection
    assert len(FakeConnection.instances) == 2


def test_client_does_not_retry_a_fresh_connection_or_twice(fake_client):
    FakeConnection.script = [ConnectionResetError()]
    failed = fake_client.post("/predict/512", b"{}")
    assert failed.status is None and failed.error == "ConnectionResetError" and not failed.retried
    FakeConnection.script = [None, BrokenPipeError(), BrokenPipeError()]
    fake_client.post("/predict/512", b"{}")
    twice = fake_client.post("/predict/512", b"{}")
    assert twice.status is None and twice.retried and twice.error == "BrokenPipeError"


def test_client_requires_https():
    with pytest.raises(ValueError):
        client.SignedClient("http://example.com", "us-east-2", None)


# --------------------------------------------------------------------------- runner pieces


def test_runner_checks_every_prediction_against_local_inference(tmp_path):
    from bench import run

    expected = [0.2, 0.3, 0.5]
    runner = run.Runner(None, b"{}", expected, max_requests=1, checkpoint=tmp_path / "c.jsonl")
    body = {"prediction": {"away_win": 0.2, "draw": 0.3, "home_win": 0.5}, "invocation": {"request_id": REQUEST_ID, "cold_start": False}}
    ok = runner.evaluate(client.Response(200, json.dumps(body).encode(), 12.3456, None, False, False, None, 0, 1))
    assert ok["correct"] and ok["max_abs_diff"] == 0 and ok["request_id"] == REQUEST_ID and ok["body_cold_start"] is False
    body["prediction"]["home_win"] = 0.5 + 1e-9
    wrong = runner.evaluate(client.Response(200, json.dumps(body).encode(), 1.0, None, False, False, None, 0, 1))
    assert wrong["correct"] is False
    throttled = runner.evaluate(client.Response(429, b'{"message":"Too Many Requests"}', 1.0, None, False, False, None, 0, 1))
    assert throttled["correct"] is None and throttled["error"] == "Too Many Requests"


class FakeClocks:
    """A wall clock and a monotonic clock; ``sleep`` advances only the wall clock, as macOS does."""

    def __init__(self):
        self.wall_s, self.mono_s = 1_000_000.0, 50.0

    def advance(self, seconds):
        self.wall_s += seconds
        self.mono_s += seconds

    def sleep(self, seconds):
        self.wall_s += seconds


def test_suspend_monitor_tolerates_normal_progress_and_detects_sleep():
    from bench import clock

    clocks = FakeClocks()
    monitor = clock.SuspendMonitor(1.0, wall=lambda: clocks.wall_s, mono=lambda: clocks.mono_s)
    clocks.advance(3600)
    clocks.wall_s += 0.2  # small NTP adjustment
    monitor.check("awake")
    clocks.sleep(900)
    with pytest.raises(clock.ClientSuspended, match="900.2 s"):
        monitor.check("after sleep")
    assert monitor.max_gap_s == pytest.approx(900.2)
    with pytest.raises(clock.ClientSuspended):  # the gap persists, so every later check fails too
        monitor.check("later")


def test_runner_refuses_to_send_or_record_after_the_client_slept(tmp_path):
    from bench import clock, run

    clocks = FakeClocks()
    monitor = clock.SuspendMonitor(1.0, wall=lambda: clocks.wall_s, mono=lambda: clocks.mono_s)

    class SleepyClient:
        def __init__(self):
            self.posts = 0

        def post(self, path, body):
            self.posts += 1
            clocks.sleep(400)  # the machine sleeps while the request is in flight
            return client.Response(403, b'{"message":"Forbidden"}', 1.0, None, False, False, None, 0, 1)

    sleepy = SleepyClient()
    runner = run.Runner(sleepy, b"{}", [0.2, 0.3, 0.5], max_requests=5, checkpoint=tmp_path / "c.jsonl", monitor=monitor)
    with pytest.raises(clock.ClientSuspended):
        runner.send(512)
    with pytest.raises(clock.ClientSuspended):
        runner.send(512)
    assert sleepy.posts == 1 and runner.records == []


def test_finalize_joins_hashes_and_drops_raw_identifiers():
    from bench import run

    record = {"phase": "warm", "memory_mb": 512, "seq": 0, "status": 200, "correct": True, "e2e_ms": 50.0, "request_id": REQUEST_ID}
    rows = run.finalize([record], {512: events(handler_line(False), WARM_REPORT)}, sanitize.Hasher(b"s"))
    (row,) = rows
    assert row["class"] == logs.WARM and row["lambda_duration_ms"] == 2.85 and row["billed_ms"] == 3.0 and row["inference_ms"] == 0.12
    text = json.dumps(row)
    assert REQUEST_ID not in text and STREAM not in text and "request_id" not in row


def test_projected_cost_stays_far_below_the_budget_for_the_default_plan():
    from bench import run

    class Args:
        warmups, warm_n, cold_max_attempts, step_seconds, tp_warmups = 5, 250, 30, 60, 3

    plan = run.planned_requests(Args, [2, 5, 8])
    assert plan == {"warm": 255, "cold": 30, "throughput": 903}
    projected = run.projected_cost(plan, PRICE, 220_000_000)
    assert 0 < projected < 0.1


# --------------------------------------------------------------------------- analysis and report


def synthetic_rows():
    rows = []
    for m in (512, 1024, 2048):
        for i in range(120):
            rows.append({"phase": "warm", "memory_mb": m, "class": logs.WARM, "e2e_ms": 40.0 + i, "lambda_duration_ms": 2.0, "billed_ms": 3.0,
                         "handler_ms": 0.5, "inference_ms": 0.1, "max_memory_mb": 57.0, "memory_size_mb": float(m), "environment": "e1", "status": 200, "correct": True})
        rows.append({"phase": "warm", "memory_mb": m, "class": logs.THROTTLED, "status": 429, "e2e_ms": 5.0})
        rows.append({"phase": "warmup", "memory_mb": m, "class": logs.WARM, "status": 200, "correct": True, "e2e_ms": 999.0, "lambda_duration_ms": 2.0,
                     "billed_ms": 3.0, "max_memory_mb": 57.0, "memory_size_mb": float(m), "environment": "e1"})
    return rows


def test_warm_summary_excludes_warmups_and_counts_failures():
    summary = analysis.warm(synthetic_rows())[512]
    assert summary["requests"] == 121 and summary["verified_warm"] == 120 and summary["failed"] == 1
    assert summary["error_rate"] == pytest.approx(1 / 121)
    assert summary["e2e_ms"]["max"] == 159.0  # the 999 ms warm-up is excluded
    assert summary["e2e_ms"]["p99"] is not None and summary["outside_lambda_ms"]["min"] == 38.0
    assert summary["memory_utilization"]["max"] == round(57 / 512, 4)


def test_cost_uses_the_same_warm_sample_as_the_latency_table():
    rows = synthetic_rows()
    for r in rows:
        if r["phase"] == "warmup":
            r["billed_ms"] = 900.0  # a warm-up must not move the per-1,000 cost
    metadata = {
        "prices": {"usd": {"lambda_gb_s": 0.0000133334, "lambda_req": 0.0000002, "http_api_req": 0.000001,
                           "ecr_storage": 0.10, "logs_ingest": 0.50, "logs_storage": 0.03, "data_out": 0.09}},
        "cloudwatch_logs": {str(m): {"message_bytes_in_run_window": 1000, "log_group_stored_bytes": 0} for m in (512, 1024, 2048)},
        "image": {"size_bytes": 220_000_000},
    }
    result = analysis.costs(rows, [], rows, metadata)["per_memory"][512]["warm_per_1000"]
    assert result["n"] == 120 and result["mean_billed_ms"] == 3.0


def test_throughput_summary_separates_offered_achieved_and_failures():
    rows = []
    for i in range(10):
        status = 429 if i == 3 else (None if i == 4 else 200)
        rows.append({"phase": "throughput", "memory_mb": 512, "step_rps": 2.0, "seq": i, "scheduled_s": i * 0.5, "t_send_s": i * 0.5,
                     "t_end_s": i * 0.5 + 0.05 if status else None, "send_lag_ms": 0.2, "status": status, "correct": status == 200 or None,
                     "e2e_ms": 50.0 if status else None, "lambda_duration_ms": 2.0 if status == 200 else None,
                     "class": {200: logs.WARM, 429: logs.THROTTLED, None: logs.TRANSPORT_ERROR}[status], "environment": "e1" if status == 200 else None})
    (step,) = analysis.throughput(rows, 5)
    assert (step["scheduled"], step["successful"], step["throttled_429"], step["transport_errors"], step["other_http_errors"]) == (10, 8, 1, 0 + 1, 0)
    assert step["window_s"] == 5 and step["last_response_s"] == pytest.approx(4.55)
    assert step["achieved_rps"] == pytest.approx(8 / 5)
    # Responses arriving after the schedule ends stretch the window.
    rows[-1]["t_end_s"] = 7.5
    (late,) = analysis.throughput(rows, 5)
    assert late["window_s"] == 7.5 and late["achieved_rps"] == pytest.approx(round(8 / 7.5, 3))


def test_report_writes_tables_and_charts(tmp_path):
    pytest.importorskip("matplotlib")
    from bench import report

    run_dir = tmp_path / "run"
    (run_dir / "raw").mkdir(parents=True)
    warm = synthetic_rows()
    cold = [{"phase": "cold", "memory_mb": m, "attempt": i, "class": logs.COLD, "status": 200, "correct": True, "init_ms": 600.0 + 10 * i, "e2e_ms": 900.0,
             "lambda_duration_ms": 40.0, "billed_ms": 700.0, "model_load_ms": 40.0, "max_memory_mb": 58.0, "memory_size_mb": float(m), "update_s": 3.0}
            for m in (512, 1024, 2048) for i in range(20)]
    throughput = [{"phase": "throughput", "memory_mb": m, "step_rps": 2.0, "seq": i, "scheduled_s": i * 0.5, "t_end_s": i * 0.5 + 0.05, "send_lag_ms": 0.1,
                   "status": 200, "correct": True, "class": logs.WARM, "e2e_ms": 45.0, "lambda_duration_ms": 2.0, "billed_ms": 3.0, "environment": "e1",
                   "max_memory_mb": 57.0, "memory_size_mb": float(m)} for m in (512, 1024, 2048) for i in range(10)]
    for name, rows in (("warm", warm), ("cold", cold), ("throughput", throughput)):
        (run_dir / "raw" / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    metadata = {
        "run_id": "test", "started_utc": "s", "finished_utc": "f", "region": "us-east-2", "requests_sent": 1, "stack_drift_after_restore": "IN_SYNC",
        "harness": {"commit": "abc", "dirty": False}, "client": {"os": "Darwin", "machine": "arm64", "python": "3.14", "connection": "keep-alive"},
        "image": {"digest": "sha256:" + "0" * 64, "context_tag": "ctx-0", "size_bytes": 220_000_000},
        "prices": {"usd": PRICE, "source": "test", "fetched_utc": "now"}, "parameters": {"step_seconds": 5},
        "cloudwatch_logs": {str(m): {"message_bytes_in_run_window": 100_000, "log_group_stored_bytes": 1_000_000} for m in (512, 1024, 2048)},
        "cloudwatch_metrics": {"per_function": {str(m): {"Invocations": 1, "Errors": 0, "Throttles": 0, "ConcurrentExecutions": 1} for m in (512, 1024, 2048)}},
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    import sys

    argv = sys.argv
    sys.argv = ["report.py", str(run_dir)]
    try:
        assert report.main() == 0
    finally:
        sys.argv = argv
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["cold"]["1024"]["verified_cold"] == 20 and summary["cold"]["1024"]["init_ms"]["p95"] == 780.0  # 19th of 600..790
    per_1000 = summary["cost"]["per_memory"]["512"]["warm_per_1000"]
    assert math.isclose(per_1000["total"], 1000 * (0.003 * 0.5 * PRICE["lambda_gb_s"] + PRICE["lambda_req"] + PRICE["http_api_req"]))
    text = (run_dir / "summary.md").read_text()
    assert "## Warm requests" in text and "| 2048 MB |" in text
    assert {p.name for p in (run_dir / "charts").iterdir()} == {
        "warm_e2e_latency.svg", "warm_lambda_duration.svg", "cold_init_duration.svg", "throughput.svg", "cost_per_1000.svg"
    }
