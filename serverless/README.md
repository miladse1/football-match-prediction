# Serverless inference (AWS Lambda container)

Serves the production match-outcome model as a Lambda function that takes pre-match
features as JSON and returns home-win, draw and away-win probabilities. It is the base
for a benchmark of cold-start latency, warm latency, throughput and cost per 1,000
predictions at 512 MB, 1,024 MB and 2,048 MB.

**Status:** deployed to AWS `us-east-2` as three ARM64 functions (512, 1,024 and 2,048 MB)
behind an IAM-authenticated HTTP API, smoke-tested against local inference and
benchmarked, then deleted on 20 December 2026 (`cloud/deploy.sh all` recreates it). The
image now includes a security-patch layer added after the benchmark (see the Dockerfile
and BENCHMARK.md). See [DEPLOYMENT_PLAN.md](DEPLOYMENT_PLAN.md) for the deployment and
[BENCHMARK.md](BENCHMARK.md) for the benchmark's method, results and limitations.
Timings from the local emulator are not Lambda measurements.

This directory is separate from the data pipeline. It reads the pipeline's reports and
artifacts but changes nothing in `src/`, the DAG or the database.

## Layout

| Path | Purpose |
|---|---|
| `export_model.py` | Converts the production joblib pipeline to `build/model.json` and verifies it |
| `football_inference/model.py` | Loads the JSON model and scores with NumPy only |
| `football_inference/validation.py` | Request schema, feature bounds, error details |
| `football_inference/handler.py` | Lambda entry point |
| `Dockerfile`, `requirements.txt` | Lambda image (AWS Python 3.13 base + hash-pinned NumPy) |
| `smoke_test.py` | Calls the running container through the emulator |
| `infra/` | CloudFormation: ECR repository stack, Lambda + HTTP API stack |
| `cloud/` | `deploy.sh`, `destroy.sh`, cost estimate, SigV4 signer, AWS smoke test |
| `bench/` | Benchmark harness: signed keep-alive client, runner, sleep guard, CloudWatch join, statistics, cost, report and charts |
| `results/` | Sanitised raw benchmark data, summaries and charts per run; ECR scan analysis |
| `requirements-bench.txt` | matplotlib, for the benchmark charts (local only) |
| `DEPLOYMENT_PLAN.md` | AWS account model, deployment, cost, cleanup, known issues |
| `BENCHMARK.md` | Benchmark method, findings, limitations, image vulnerability analysis |
| `examples/request.json` | One real 2025/26 holdout match (Liverpool v Brentford, 24 May 2026) |
| `tests/` | Unit tests, run by the root `pytest` |
| `build/` | Exported model; generated, git-ignored |

## Which model

The Premier League (`E0`) production model: unweighted logistic regression, model run 85,
trained through 2024/25 and scored once on the 2025/26 holdout. Logistic regression is
the production model in four of the five leagues. A fitted logistic regression is an
imputer, a scaler, and a 3 × 25 weight matrix, so it can be exported exactly as plain
numbers and served without scikit-learn or pickle.

The exporter also handles the other logistic-regression leagues (`D1`, `I1`, `F1`) with
`--competition`. It refuses La Liga (`SP1`), whose production model is XGBoost; see
[Limitations](#limitations).

## Export

```bash
pip install -r serverless/requirements-export.txt   # adds dill; see the note in that file
.venv/bin/python serverless/export_model.py --competition E0
```

The exporter:

1. Finds the production run in `data/processed/model_metrics.json` and checks it against
   `final_test_metrics.json` (no database needed).
2. Loads the joblib artifact and refuses anything but
   `SimpleImputer(median) → StandardScaler → multinomial LogisticRegression` over classes 0/1/2.
3. Writes `build/model.json`:
   * `features`: the 25 names in training order (`football_pipeline.dataset.FEATURE_COLUMNS`)
   * `classes`: codes `[0, 1, 2]` = `away`, `draw`, `home` (`football_pipeline.metrics.CLASS_NAMES`)
   * `preprocessing`: the head-to-head fill (0.5, from `fill_h2h`), imputer medians, scaler mean and scale
   * `model`: coefficients and intercepts
   * `reference`: 13 fixed inputs and the original pipeline's probabilities for them
   * `metadata`: run id, source artifact SHA-256, library versions, verification results
4. Reloads the written JSON with the Lambda code and compares it with the original
   estimator on every row of `training_rows.csv`, then recomputes the holdout log loss
   and compares it with the recorded value. It aborts if any difference exceeds 1e-9.

The output is deterministic: the same artifact gives a byte-identical file.

## API

`POST` a JSON body with every feature named. Send `null` for an unknown value; it is
filled exactly as the training pipeline does (head-to-head rates → 0.5, anything else →
training median) and listed in `imputed_features`.

```json
{"features": {"home_win_rate_l5": 0.4, "away_win_rate_l5": 0.2, "...": "all 25 features"}}
{"instances": [{"home_win_rate_l5": 0.4, "...": "..."}, {"...": "..."}]}
```

`instances` takes up to 1,000 matches per call.

Response (`200`), shown for `examples/request.json`:

```json
{
  "prediction": {
    "away_win": 0.1771171922590568,
    "draw": 0.19692326979236693,
    "home_win": 0.6259595379485762,
    "predicted_outcome": "home_win",
    "imputed_features": []
  },
  "model": {"competition": "E0", "algorithm": "logistic_regression", "model_run_id": 85,
            "feature_version": "v2-draw-aware", "trained_through": "2025-07-31"},
  "invocation": {"request_id": "…", "cold_start": true}
}
```

Batch requests return `predictions` (a list) instead of `prediction`.

Errors return `{"error": {"code", "message", "details"}}`:

| Status | When |
|---|---|
| 400 `invalid_request` | Bad JSON or base64, wrong shape, missing or unknown feature, non-numeric, non-finite or out-of-range value, too many instances. `details` lists every problem. |
| 405 `method_not_allowed` | An HTTP method other than `POST` through API Gateway |
| 500 `internal_error` | Unexpected failure. The client gets no internals; the traceback goes to the log. |

Range checks are only the ones that hold by construction in `spark_features.py`: rates in
[0, 1], points over five matches in [0, 15], points-per-game difference in [−3, 3], goal
averages, Elo ratings and the Elo gap ≥ 0.

The handler accepts API Gateway REST (payload v1), HTTP API (v2) and function URL
events, and direct invocations where the event is the body itself. It always answers
with an API Gateway proxy response.

## Build and test locally

```bash
.venv/bin/python -m pytest -q serverless/tests
docker build --platform linux/arm64 -t football-inference:local serverless
docker run --rm -p 127.0.0.1:9000:8080 football-inference:local
python serverless/smoke_test.py          # in another terminal
```

Set `--platform` to the architecture the Lambda function will use (`linux/arm64` or
`linux/amd64`). The build loads the model and runs its self-check, so a broken export
fails the build, not the first cold start.

## Design notes

* **Load once.** The model is read, validated and self-checked at import, during Lambda's
  init phase. Warm invocations reuse it. A missing or inconsistent model fails the init.
* **No pickle at runtime.** The joblib artifact pulls in scikit-learn, SciPy and (because
  Airflow pickled it) `dill`, and only loads with matching library versions. The JSON
  export needs NumPy only, which keeps the image small and the cold start honest about
  what the benchmark measures.
* **Start-up self-check.** The Lambda re-scores the reference rows and refuses to start if
  they differ from the export by more than 1e-9. This catches a corrupted file or a NumPy
  build that scores differently.
* **Names, not positions.** Clients must name all 25 features, so a reordered or
  misspelt column is an error instead of a silently wrong prediction.
* **Benchmark hooks.** Each invocation writes one JSON log line (`request_id`,
  `cold_start`, `n_instances`, `inference_ms`, `handler_ms`, `status`), and init writes
  `model_loaded` with `load_ms`. CloudWatch's `REPORT` lines (`Init Duration`, `Billed
  Duration`, `Max Memory Used`) remain the authoritative source for cold starts and cost.
  `cold_start` means "first invocation in this execution environment"; with provisioned
  concurrency that is not a user-visible cold start.
* **Reproducible image.** Base image pinned by digest, NumPy pinned by version and hash.

## Limitations

* Only logistic-regression production models export. La Liga's XGBoost model would need
  XGBoost's own JSON format and the XGBoost runtime in the image.
* The function expects ready-made features. Computing them for an upcoming fixture needs
  the match history in PostgreSQL, which the Lambda does not have.
* The exported file is a snapshot. Re-export and rebuild after the pipeline promotes a new
  run; `metadata.source_artifact_sha256` shows which artifact an image contains.
* Benchmark limitations are listed in [BENCHMARK.md](BENCHMARK.md); deployment limitations in
  [DEPLOYMENT_PLAN.md](DEPLOYMENT_PLAN.md).
