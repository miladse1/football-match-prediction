# Lambda inference benchmark: 512 vs 1,024 vs 2,048 MB (ARM64)

Run `20261220T071238Z`, 20 December 2026, 07:12–07:34 UTC, `us-east-2`. All numbers below
come from [results/20261220T071238Z/summary.md](results/20261220T071238Z/summary.md),
which `bench/report.py` computes from the raw records in the same directory.

## Findings

**For this model, memory size does not change latency, and 512 MB is the cheapest.** The
model is a small logistic regression: inference takes about 0.1 ms and the function uses
under 60 MB. Lambda execution is about 2 ms at every size. End-to-end latency is about
45 ms, almost all of it outside Lambda (network, API Gateway, Lambda's invoke path).
More memory only raises the compute price, and compute is a small share of the cost
per prediction.

**Samples.** Every request in the run succeeded and every sample was verified against
CloudWatch:

* 250/250 warm requests per configuration;
* 900/900 throughput requests per configuration;
* 20/20 forced cold starts per configuration, in 20 attempts each (cap 30).

Errors: none. Throttles: none, in the client records or in the `AWS/Lambda` metrics. The
`Invocations` metric (1,178 per function) equals the number of invocations found in the
logs. Maximum concurrency was 1. Afterwards, the cold-start variable was removed from all
three functions, and CloudFormation drift detection reported `IN_SYNC`.

### Warm latency (n = 250 per configuration, sequential, interleaved)

| Memory | e2e p50 / p95 / p99 (ms) | Lambda duration p50 / p95 / p99 (ms) | Outside Lambda p50 (ms) | Inference p50 (ms) | Billed mean (ms) | Max memory used | Memory utilisation |
|---:|---|---|---:|---:|---:|---:|---:|
| 512 MB | 45.3 / 58.7 / 64.1 | 1.93 / 2.19 / 3.04 | 43.3 | 0.105 | 2.31 | 58 MB | 11.3% |
| 1,024 MB | 45.1 / 58.6 / 65.3 | 2.07 / 2.35 / 3.47 | 43.0 | 0.119 | 2.74 | 60 MB | 5.9% |
| 2,048 MB | 44.9 / 58.4 / 66.8 | 1.93 / 2.23 / 6.74 | 42.9 | 0.105 | 2.44 | 59 MB | 2.9% |

Error rate 0.00% for all three. "Outside Lambda" is `e2e_ms − Duration` per request.
Memory utilisation is the largest `Max Memory Used` over the allocation.

Each configuration served all its warm requests from **one** execution environment.
So the small differences between them, such as 1,024 MB's 0.14 ms higher median
duration, show one environment against another, not an effect of memory size. Billed
duration is rounded up to whole milliseconds, which is why its mean is higher than the
measured duration.

![Warm end-to-end latency, ECDF](results/20261220T071238Z/charts/warm_e2e_latency.svg)

![Warm Lambda duration, ECDF](results/20261220T071238Z/charts/warm_lambda_duration.svg)

### Cold starts (forced by a configuration change, n = 20 per configuration)

| Memory | Init Duration p50 / p95 (ms) | Init min – max (ms) | e2e p50 / p95 (ms) | Billed mean (ms) | Model load p50 (ms) | Max memory used |
|---:|---|---|---|---:|---:|---:|
| 512 MB | 254.9 / 312.2 | 170.7 – 481.7 | 467.4 / 566.5 | 264.4 | 1.9 | 58 MB |
| 1,024 MB | 262.0 / 340.4 | 181.9 – 345.4 | 468.5 / 605.4 | 268.6 | 1.9 | 58 MB |
| 2,048 MB | 263.2 / 348.4 | 187.3 – 361.5 | 447.0 / 591.3 | 264.8 | 2.0 | 58 MB |

Initialisation takes about a quarter of a second at every size. Loading the model is
about 2 ms of it; the rest is starting the runtime and importing Python and NumPy, which
more memory does not noticeably speed up. A cold request costs about 420 ms more end to
end than a warm one. For container images, the init time is billed, so a cold start
bills about 265 ms against about 2.5 ms for a warm request. Each configuration update
took about 7 s to finish (`update_s`, median 7.05–7.11 s).

These are configuration-change cold starts of an image Lambda had already cached. The
first invocations after the Phase 3 deployment were slower (single observations of
551–1,793 ms; see Limitations).

![Cold-start Init Duration per sample](results/20261220T071238Z/charts/cold_init_duration.svg)

### Throughput (open loop, constant rate, 60 s per step, one function at a time)

| Memory | Offered | Scheduled | Successful | Achieved | 429 | Other HTTP errors | Transport errors | e2e p50 / p95 / p99 (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 512 MB | 2 req/s | 120 | 120 | 2.00 req/s | 0 | 0 | 0 | 52.7 / 78.6 / 82.8 |
| 512 MB | 5 req/s | 300 | 300 | 5.00 req/s | 0 | 0 | 0 | 48.8 / 79.5 / 275.8 |
| 512 MB | 8 req/s | 480 | 480 | 8.00 req/s | 0 | 0 | 0 | 49.5 / 76.8 / 83.5 |
| 1,024 MB | 2 req/s | 120 | 120 | 2.00 req/s | 0 | 0 | 0 | 50.2 / 81.1 / 87.5 |
| 1,024 MB | 5 req/s | 300 | 300 | 5.00 req/s | 0 | 0 | 0 | 48.7 / 76.9 / 88.7 |
| 1,024 MB | 8 req/s | 480 | 480 | 8.00 req/s | 0 | 0 | 0 | 47.0 / 75.2 / 81.0 |
| 2,048 MB | 2 req/s | 120 | 120 | 2.00 req/s | 0 | 0 | 0 | 50.8 / 80.3 / 94.3 |
| 2,048 MB | 5 req/s | 300 | 300 | 5.00 req/s | 0 | 0 | 0 | 48.9 / 77.7 / 166.0 |
| 2,048 MB | 8 req/s | 480 | 480 | 8.00 req/s | 0 | 0 | 0 | 47.9 / 75.5 / 87.3 |

Achieved throughput equalled the offered load in every step, with no throttles, errors,
cold starts or extra environments. One environment per function handled 8 requests/s,
because each request occupies it for only about 2 ms.

The larger p99 values at 5 requests/s come from a few requests of 270–530 ms (six at
512 MB, four at 2,048 MB). Their Lambda durations were normal, 1.8–2.2 ms, so the delay
was outside the function, on the network or API path.

The client sent requests on time (send lag p95 10.4–10.5 ms in every step). The one
exception was a single request at 1,024 MB and 2 requests/s, sent 772 ms late. It is
kept in the data. The run refreshed its credentials three times, and a refresh holds up
the request of the worker that runs it; that is a possible cause, but it was not
recorded, so this is not confirmed.

These tests show that the setup handles 8 requests/s per function with headroom. They
say nothing about Lambda's maximum throughput: the account's concurrency limit (10) and
the API throttle (10 requests/s per route) were deliberately not approached.

![Offered vs achieved throughput](results/20261220T071238Z/charts/throughput.svg)

### Cost per 1,000 predictions (gross on-demand list prices)

Prices are from the AWS Price List API at run time for `us-east-2`, Arm. Compute uses
the mean billed duration of the verified warm requests.

| Memory | Lambda compute | Lambda requests | API Gateway (HTTP API) | **Total / 1,000** | Compute per cold start |
|---:|---:|---:|---:|---:|---:|
| 512 MB | $0.000015 | $0.000200 | $0.001000 | **$0.001215** | $0.000002 |
| 1,024 MB | $0.000037 | $0.000200 | $0.001000 | **$0.001237** | $0.000004 |
| 2,048 MB | $0.000065 | $0.000200 | $0.001000 | **$0.001265** | $0.000007 |

The API Gateway request price is about 80% of the cost per prediction at every size.
Lambda compute is 1–5%. So 2,048 MB costs 4% more per prediction than 512 MB, for no
measured latency benefit.

Costs reported separately:

* **CloudWatch Logs:** ingestion about $0.00020 per 1,000 predictions (about 430 bytes
  of log messages per invocation, at $0.50/GB). Storing this run's logs for a full month
  would cost $0.000043; the log groups keep 7 days.
* **ECR:** $0.0205 per month for the 220.2 MB image ($0.10/GB-month). This is a fixed
  monthly cost, not a per-prediction one, and is larger than this whole run.

**Gross cost of the run:** $0.0055. That is 3,534 API requests and 3,534 invocations:
API Gateway $0.0035, Lambda requests $0.0007, Lambda compute $0.0004, CloudWatch Logs
ingestion $0.0007, data transfer out $0.0001. ECR storage is not included.

Counting all Phase 4 traffic (two dry runs, the stopped run and the sleep-confounded run
described below), the gross total is about $0.012, against a budget of $5. These are
gross estimates.

**Free plan credits.** The account is on the AWS Free plan, so usage draws on its
credits and is not charged. The remaining credit balance read the same after the runs as
before them. Billing data lags by up to a day, so that reading neither confirms nor
measures the cost. Free plan credits are not subtracted from any figure here.

![Cost per 1,000 predictions by component](results/20261220T071238Z/charts/cost_per_1000.svg)

### Runs that were not used

Two earlier full runs were set aside. They are kept only in git-ignored `build/bench/`.

* **`20261220T054649Z`, stopped during the warm phase.** It had made no configuration
  change. Its credential refresh would have re-run the AWS CLI on every request during
  the throughput phase. The refresh was fixed (rate-limited, non-blocking) before the
  next run.
* **`20261220T055007Z`, completed but invalid.** The client Mac idle-slept for most of
  that run. Its power log shows 15-minute sleeps between wake windows of about 45 s, and
  the monotonic clock that paces the harness stopped during each sleep. The run showed
  six cold starts in the warm phase, two 403s, one client timeout, and two Lambda
  throttles (HTTP 503). The 403s came from requests signed before a sleep and sent after
  it. The timeout: the function ran in 1.75 ms, but the response was lost. The throttles
  came from a burst of nine queued requests released on wake at 512 MB, 8 requests/s,
  which reached the account's concurrency limit of 10. None of this was controlled load.
  The harness now keeps the machine awake and aborts if the clocks diverge (see
  Method). The valid run above was made after that change.

## What was compared

Three Lambda functions that differ **only** in memory size: `football-inference-512`,
`-1024` and `-2048`. All three:

* run the same container image, pinned by digest (same `CodeSha256`), built from the
  content-tagged build context, which holds the same exported model (`build/model.json`);
* are `arm64`, with a 10 s timeout, 512 MB ephemeral storage and no environment variables;
* sit behind the same IAM-authenticated (SigV4) HTTP API, with one route each, in `us-east-2`.

Every request sends the same payload: `examples/request.json`, one real 2025/26 holdout
match. Every response is compared with local inference using the same model file and
must match within 1e-12. Requests come from one client machine over the same home
internet connection, in one run. The harness checks all of this before sending
anything (`preflight` in `bench/run.py`) and refuses to start if a function differs.

## Method

`bench/run.py` drives the experiment; `bench/report.py` turns the saved records into
the tables and charts. Run order: warm, throughput, cold.

**Client.** A standard-library HTTPS client (`bench/client.py`) signs every request
with the repository's SigV4 signer (`cloud/sigv4.py`), using temporary credentials from
`aws login`, refreshed before they expire. Each client thread keeps one persistent
connection, opened *before* the clock starts. **End-to-end latency (`e2e_ms`)** is
the time from writing the request to reading the full response on an established
connection. It includes the internet round trip, API Gateway, Lambda's invoke path
and the function. DNS, TCP and TLS set-up are excluded and recorded separately. A
request on a connection the server had closed is retried once on a fresh connection
and flagged. Nothing else is retried: throttles and errors are recorded as they come.

**The client stays awake.** On macOS the run holds a `caffeinate -i -s` assertion for its
whole duration (released when the process exits; no power setting changes), and on any
platform it compares the wall clock with the monotonic clock before and after every
request. If they drift apart by more than one second, the machine slept or its clock was
set, and the run aborts without writing results (`bench/clock.py`). The maximum gap
observed is saved in `metadata.json` (`client.max_clock_gap_s`).

**Joining client and server.** The function returns its Lambda request id. After the
run the harness fetches the functions' CloudWatch log events and joins three records
to each request by that id:

* the platform `REPORT` line: `Duration` (**Lambda execution duration**), `Billed
  Duration`, `Memory Size`, `Max Memory Used` and, for an on-demand cold start, `Init
  Duration` (**initialisation duration**);
* the handler's JSON line: its own `cold_start` flag and **`inference_ms`**, the
  `predict_proba` call alone;
* the handler's `model_loaded` line, written once per execution environment during init,
  with `load_ms`.

The log stream identifies the execution environment.

**Classification.** Each request gets exactly one class. Only verified samples feed the
latency statistics.

| Class | Rule |
|---|---|
| `warm_verified` | HTTP 200, prediction matches, `REPORT` has no `Init Duration`, handler `cold_start` false |
| `cold_verified` | HTTP 200, prediction matches, `REPORT` has `Init Duration`, handler `cold_start` true, and a `model_loaded` line in the same stream before it |
| `cold_proactive_init` | handler `cold_start` true but no `Init Duration`: Lambda initialised the environment ahead of the request |
| `throttled`, `http_error`, `transport_error`, `incorrect_prediction` | as named |
| `unmatched_logs`, `inconsistent_logs` | log lines missing or contradictory |

Lambda does not publish initialisation time as a standard CloudWatch metric (only
through Lambda Insights, which would add an extension to the image). The CloudWatch
evidence for a cold start is therefore the platform's `Init Duration` in the `REPORT`
log line, cross-checked with the handler's log lines. As a further check, the harness
reads the `AWS/Lambda` metrics `Invocations`, `Errors`, `Throttles` and
`ConcurrentExecutions` for the run window and compares the invocation counts with the
logs.

**Warm phase.** Five warm-up requests per function (discarded), then 250 measured
requests per function. Requests are sequential, interleaved across the three routes in
seeded random rounds (each round contains every function once), and start every 0.2 s,
which is about 1.7 requests/s per route. Interleaving spreads any drift in network
conditions evenly over the three configurations.

**Throughput phase.** One function at a time (512, then 1,024, then 2,048 MB). Three
discarded warm-up requests come first, then open-loop, constant-rate load at 2, 5 and
8 requests/s for 60 s each, with a 10 s pause between steps. Send times are fixed in
advance: evenly spaced, not Poisson, so the offered load never bursts. Sixteen worker
threads, each with its own kept-alive connection, send the requests. The report gives:

* the offered rate;
* scheduled requests;
* successful responses (HTTP 200 and a correct prediction);
* **achieved throughput**: successful responses divided by the larger of the scheduled
  window and the time from the first scheduled send to the last response;
* 429 throttles, other HTTP errors and transport errors, each separately;
* send lag (how late the client dispatched a request);
* latency;
* cold starts during the step.

Every rate stays below the API's per-route throttle of 10 requests/s (burst 20). The
expected Lambda concurrency (rate × duration) stays far below the account limit of 10.
The harness stops raising the load on a function if more than 20% of a step's requests
fail.

**Cold phase.** To force a cold start, the harness sets an environment variable
`BENCH_COLD_NONCE` to a fresh random value with `update-function-configuration`. A
configuration change makes Lambda serve later invocations from new execution
environments. After the update reports `Successful`, the harness opens a fresh
connection (outside the timing) and sends one request. Functions are visited
round-robin. The harness counts a provisional cold start from the response body, then
confirms each one from CloudWatch as above. It stops at 20 verified cold starts or 30
attempts per function, whichever comes first. The variable is then removed in a
`finally` block, which also runs after an error; `run.py --restore` does the same by
hand. Finally, the harness reads each function's configuration back and runs
CloudFormation drift detection on the stack.

**Statistics.** Percentiles are nearest-rank, so every reported value was actually
observed. p95 is reported only for n ≥ 20 and p99 only for n ≥ 100; smaller samples
show "–".

**Cost.** Gross on-demand list prices, fetched from the AWS Price List API at run time
and saved with the run. Cost per 1,000 predictions = 1,000 × (mean billed duration of
verified warm requests × memory in GB × price per GB-second + Lambda request price +
HTTP API request price). The report lists separately:

* the compute cost of a cold start, from the measured billed duration, which includes
  `Init Duration` for container images;
* CloudWatch Logs ingestion, from the log bytes the run actually produced;
* CloudWatch Logs storage;
* ECR storage, from the image size;
* the whole run's gross cost.

## Raw data and reproduction

`report.py` is deterministic: run on the saved `raw/*.jsonl` and `metadata.json`, it
reproduces `summary.json`, `summary.md` and the charts byte for byte. This was checked
before publishing. The run's `metadata.json` records the harness as commit `1a6da742dce2`
with uncommitted changes, because the harness was not yet committed when it ran. Those
changes were committed in `b6c5a1e`. Afterwards, one reporting fix was made: the cost
table now uses the same 250 measured warm requests as the latency table, and before it
also counted the discarded warm-ups. Mean billed durations changed by 0.01 ms and the
dollar figures did not change.

`results/<run id>/` holds:

| File | Content |
|---|---|
| `raw/warm.jsonl` | every warm and warm-up request (warm-ups have `"phase": "warmup"` and say which phase they preceded) |
| `raw/throughput.jsonl` | every throughput request, with `scheduled_s`, `send_lag_ms` and `step_rps` |
| `raw/cold.jsonl` | every cold-start attempt, with `attempt` and `update_s` (seconds for the configuration update to finish) |
| `metadata.json` | parameters, image digest, function configurations, throttle and concurrency limits, prices with fetch time, payload hash, cold-start method, restore result, drift status, CloudWatch metric counts and log volume |
| `summary.json`, `summary.md` | the tables, recomputed by `report.py` |
| `charts/*.svg` | the charts |

The data is sanitised (`bench/sanitize.py`):

* no account id, API id or host, ARNs or credentials;
* Lambda request ids and log stream names replaced by hashes salted per run (equal within
  the run, meaningless outside it);
* every written file scanned for the account id, API id, host and ARN, ECR registry and
  access-key patterns before the run is declared complete.

Unsanitised checkpoints and the fetched log events stay in `build/bench/` (git-ignored).

```bash
.venv/bin/python -m pip install -r serverless/requirements-bench.txt   # matplotlib, for charts
.venv/bin/python serverless/cloud/estimate_cost.py                     # projected cost first
.venv/bin/python serverless/bench/run.py --dry-run                     # ~57 requests, output in build/
.venv/bin/python serverless/bench/run.py                               # the full run
.venv/bin/python serverless/bench/report.py serverless/results/<run id>
```

## Limitations

* **One client, one location, one run.** End-to-end latency includes the internet path
  from a home connection to `us-east-2` and its variability. The figures describe this
  client, not AWS in general. Interleaving makes the three configurations comparable to
  each other; it does not make the absolute numbers portable.
* **The gap between e2e latency and Lambda duration is not broken down.** The remainder
  (`outside_lambda_ms`) covers network, TLS record processing, API Gateway and Lambda's
  invoke path together. HTTP API access logs, which would separate API Gateway's share,
  are not enabled (see DEPLOYMENT_PLAN.md §7).
* **Forced cold starts are configuration-change cold starts.** They create new execution
  environments for an image Lambda has already cached and optimised. They are not the
  cold start right after a new image is deployed, or after long idleness. Those were
  slower in the Phase 3 smoke test: single observations of 551–1,793 ms `Init Duration`,
  against this run's medians of 255–263 ms. Treat this run's cold starts as a lower range, and
  the smoke-test values as anecdotes, not statistics.
* **The model is tiny.** Inference is about 0.1 ms and memory use is under 60 MB, so the
  workload is dominated by fixed overheads. More memory (and the CPU that comes with it)
  has little to speed up here. A heavier model would show a different trade-off.
* **Throughput is bounded by the account and the API, not by Lambda.** The account's
  concurrency limit is 10, and the API throttles each route at 10 requests/s. The
  harness offered at most 8 requests/s to one function at a time. These results say
  nothing about maximum Lambda throughput, and none is claimed.
* **Measured costs are tiny and rounded by billing granularity.** Billed duration is
  rounded up to the next millisecond, which at 2–3 ms is a large relative step. Cost
  differences between configurations at this scale are real but economically negligible.
  The per-1,000 figure is dominated by the API Gateway request price, not by memory.
* **The run's own credits and free-tier effects are not measured.** The figures are
  gross list-price estimates. AWS billing data lags by up to a day; the Free plan credit
  balance was read before and after the runs for reference (unchanged), not used as a
  measurement.
* **CloudWatch Logs bytes are message bytes.** CloudWatch may meter ingestion with
  per-event overhead, so the logs cost is an approximation. It is still far below one cent.

## ECR image vulnerability findings

ECR basic scanning of the benchmarked image reports **55 findings: 24 high, 23 medium,
7 low, 1 undefined, 0 critical**. All are in Amazon Linux 2023 OS packages of the AWS
Lambda Python 3.13 base image (`public.ecr.aws/lambda/python:3.13`, pinned by digest).
None are in NumPy or project code. The pinned digest was still the newest AWS base image
on 20 December 2026.

Each finding was matched against the Amazon Linux 2023 security advisories
(`updateinfo.xml` from the AL2023 repositories, 2,658 advisories, compared with
`rpm`'s version ordering):

* **Fixable now: 55 of 55.** For every finding, a newer package that fixes it is already
  in the AL2023 repositories. AWS has not yet rebuilt the Lambda base image with these
  packages.
* **Awaiting upstream patches: 0.**

Per-finding detail (CVE, severity, CVSS, installed and fixed version, advisory):
[results/ecr-scan-20261220.json](results/ecr-scan-20261220.json).

| Package (installed) | Findings | Fixed in | Advisory (issued) |
|---|---|---|---|
| glibc, glibc-common, glibc-langpack-en, glibc-minimal-langpack 2.34-231.amzn2023.0.6 | 2 high each | 2.34-231.amzn2023.0.7 / .0.8 | ALAS2023-2026-3571 (2026-12-04), ALAS2023-2026-3597 (2026-12-09) |
| gpgme 1.23.2-182.amzn2023.0.1 | 1 high | 1.23.2-183.amzn2023 | ALAS2023-2026-3527 (2026-12-04) |
| krb5-libs 1.21.3-8.amzn2023.0.2 | 9 high | 1.21.3-8.amzn2023.0.3 | ALAS2023-2026-3525 (2026-12-04) |
| libyaml 0.2.5-5.amzn2023.0.2 | 1 high, 1 undefined | 0.2.5-5.amzn2023.0.3 | ALAS2023-2026-3601 (2026-12-09) |
| libzstd 1.5.5-1.amzn2023.0.1 | 1 medium | 1.5.7-2.amzn2023.0.1 | ALAS2023-2026-3572 (2026-12-04) |
| openssl-fips-provider-latest, openssl-snapsafe-libs 3.5.8-1.amzn2023.0.4 | 8 medium, 3 low each | 3.5.8-1.amzn2023.0.5 | ALAS2023-2026-3560 (2026-12-04) |
| rpm, rpm-libs 4.16.1.3-29.amzn2023.0.9 | 2 high each | 4.16.1.3-29.amzn2023.0.10 | ALAS2023-2026-3430 (2026-11-12) |
| sqlite-libs 3.40.0-1.amzn2023.0.8 | 6 medium, 1 high, 1 low | 3.40.0-1.amzn2023.0.9 / .0.10 | ALAS2023-2026-3452 (2026-11-12), ALAS2023-2026-3573 (2026-12-04) |

**Remediation, applied after the benchmark to a separate image.** Patching before the
measurements would have changed the image under test, so the fix came afterwards. The
benchmark results above remain measurements of the **original, unpatched** image:
`sha256:4bd901129fbd0ee0131dd72358c1130c8911fcf9baa3a27ab5d322fef3ce8c41`, tag
`ctx-9e4ba2ed7b04`.

`serverless/Dockerfile` now upgrades the affected packages from the AL2023 repositories,
directly after the pinned base image:

```dockerfile
RUN microdnf -y --releasever=latest upgrade \
        glibc glibc-common glibc-langpack-en glibc-minimal-langpack gpgme krb5-libs libyaml libzstd \
        openssl-fips-provider-latest openssl-snapsafe-libs rpm rpm-libs sqlite-libs \
    && microdnf clean all
```

The patched image (tag `ctx-64d26cd9304b`, digest `sha256:086dfb452c2f…`) was validated on
20 December 2026 as follows:

| Check | Result |
|---|---|
| Build-time model self-check | passed |
| Upgraded packages | all 13 at or above the fixed versions in the table |
| Local smoke test through the Lambda Runtime Interface Emulator (`smoke_test.py`) | 9/9 checks; probabilities bit-identical to the benchmarked image |
| ECR basic scan on push | **0 findings** (the benchmarked image: 55, the same day) |
| Cloud smoke test after deploying it to all three functions (`cloud/smoke_test_aws.py`) | 20/20 checks; max difference from local inference 5.6e-17; IAM access control unchanged |

Scan record: [results/ecr-scan-patched-20261220.json](results/ecr-scan-patched-20261220.json).

The patched image was **not benchmarked**. Its compressed size in ECR (232.0 MB, against 220.2 MB) and the
upgraded system libraries could change cold-start time slightly, so the numbers above
should not be quoted for it. Once AWS publishes a Lambda base image that already contains
these fixes, bump the pinned digest and remove the upgrade step.
