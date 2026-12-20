# Benchmark run 20261220T071238Z

2026-12-20T07:12:45Z to 2026-12-20T07:34:23Z, region us-east-2, image `sha256:4bd901129fbd…` (context `ctx-9e4ba2ed7b04`), harness commit `1a6da742dce2` (uncommitted changes).
Client: Darwin arm64, Python 3.14.6; HTTPS keep-alive, one connection per client thread; connection set-up excluded from e2e_ms. Sleep prevention: caffeinate -i -s for the duration of the run; largest wall-vs-monotonic clock gap 0.018 s.
Requests sent: 3,534. Stack drift after restoring the cold-start change: IN_SYNC.

Percentiles are nearest-rank; p95 needs n ≥ 20 and p99 n ≥ 100, otherwise “–”. Latency figures use verified samples only.

## Warm requests

| Memory | Requests | Verified warm | Error rate | e2e p50 / p95 / p99 (ms) | Lambda duration p50 / p95 / p99 (ms) | Inference p50 (ms) | Billed mean (ms) | Max memory used (MB) | Environments |
|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| 512 MB | 250 | 250 | 0.00% | 45.3 / 58.7 / 64.1 | 1.93 / 2.19 / 3.04 | 0.105 | 2.31 | 58 | 1 |
| 1024 MB | 250 | 250 | 0.00% | 45.1 / 58.6 / 65.3 | 2.07 / 2.35 / 3.47 | 0.119 | 2.74 | 60 | 1 |
| 2048 MB | 250 | 250 | 0.00% | 44.9 / 58.4 / 66.8 | 1.93 / 2.23 / 6.74 | 0.105 | 2.44 | 59 | 1 |

Request classes (warm): 512 MB {'warm_verified': 250}; 1024 MB {'warm_verified': 250}; 2048 MB {'warm_verified': 250}

## Cold starts

| Memory | Attempts | Verified cold | Init p50 / p95 (ms) | Init min – max (ms) | e2e p50 / p95 (ms) | Billed mean (ms) | Model load p50 (ms) | Max memory used (MB) |
|---:|---:|---:|---|---|---|---:|---:|---:|
| 512 MB | 20 | 20 | 254.9 / 312.2 | 170.7 – 481.7 | 467.4 / 566.5 | 264.4 | 1.9 | 58 |
| 1024 MB | 20 | 20 | 262.0 / 340.4 | 181.9 – 345.4 | 468.5 / 605.4 | 268.6 | 1.9 | 58 |
| 2048 MB | 20 | 20 | 263.2 / 348.4 | 187.3 – 361.5 | 447.0 / 591.3 | 264.8 | 2.0 | 58 |

Request classes (cold): 512 MB {'cold_verified': 20}; 1024 MB {'cold_verified': 20}; 2048 MB {'cold_verified': 20}

## Throughput (one function at a time)

| Memory | Offered (req/s) | Scheduled | Successful | Achieved (req/s) | 429 | Other HTTP errors | Transport errors | e2e p50 / p95 / p99 (ms) | Send lag p95 (ms) | Cold starts | Environments |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 512 MB | 2 | 120 | 120 | 2.00 | 0 | 0 | 0 | 52.7 / 78.6 / 82.8 | 10.50 | 0 | 1 |
| 512 MB | 5 | 300 | 300 | 5.00 | 0 | 0 | 0 | 48.8 / 79.5 / 275.8 | 10.47 | 0 | 1 |
| 512 MB | 8 | 480 | 480 | 8.00 | 0 | 0 | 0 | 49.5 / 76.8 / 83.5 | 10.46 | 0 | 1 |
| 1024 MB | 2 | 120 | 120 | 2.00 | 0 | 0 | 0 | 50.2 / 81.1 / 87.5 | 10.49 | 0 | 1 |
| 1024 MB | 5 | 300 | 300 | 5.00 | 0 | 0 | 0 | 48.7 / 76.9 / 88.7 | 10.48 | 0 | 1 |
| 1024 MB | 8 | 480 | 480 | 8.00 | 0 | 0 | 0 | 47.0 / 75.2 / 81.0 | 10.47 | 0 | 1 |
| 2048 MB | 2 | 120 | 120 | 2.00 | 0 | 0 | 0 | 50.8 / 80.3 / 94.3 | 10.50 | 0 | 1 |
| 2048 MB | 5 | 300 | 300 | 5.00 | 0 | 0 | 0 | 48.9 / 77.7 / 166.0 | 10.44 | 0 | 1 |
| 2048 MB | 8 | 480 | 480 | 8.00 | 0 | 0 | 0 | 47.9 / 75.5 / 87.3 | 10.43 | 0 | 1 |

## Cost (gross on-demand list prices, before Free Tier and credits)

Prices (AWS Price List API, first non-zero on-demand tier, fetched 2026-12-20T07:12:45Z): Lambda Arm $0.0000133334/GB-s, $0.0000002/request; HTTP API $0.000001/request; ECR $0.10/GB-month; CloudWatch Logs ingest $0.50/GB.

| Memory | Mean billed (ms, warm) | Lambda compute / 1,000 | Lambda requests / 1,000 | API Gateway / 1,000 | Total / 1,000 | CloudWatch Logs ingest / 1,000 (separate) | Compute per cold start |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 MB | 2.32 | $0.000015 | $0.000200 | $0.001000 | $0.001215 | $0.000201 | $0.000002 |
| 1024 MB | 2.75 | $0.000037 | $0.000200 | $0.001000 | $0.001237 | $0.000201 | $0.000004 |
| 2048 MB | 2.44 | $0.000065 | $0.000200 | $0.001000 | $0.001265 | $0.000201 | $0.000007 |

ECR storage for the 220.2 MB image: $0.020510 per month. CloudWatch Logs storage for this run's log bytes, kept a full month: $0.000043 per month.

This run, gross: 3,534 API requests and 3,534 billed invocations; Lambda compute $0.000405, Lambda requests $0.000707, API Gateway $0.003534, CloudWatch Logs ingest $0.000711, data transfer out $0.000123; total $0.005480 (ECR storage not included).

## CloudWatch metrics cross-check

| Memory | Invocations (metric) | Invocations seen in logs | Errors | Throttles | Max concurrent executions |
|---:|---:|---:|---:|---:|---:|
| 512 MB | 1,178 | 1,178 | 0 | 0 | 1 |
| 1024 MB | 1,178 | 1,178 | 0 | 0 | 1 |
| 2048 MB | 1,178 | 1,178 | 0 | 0 | 1 |
