# AWS deployment: serverless inference

**Status:** deployed to `us-east-2`, smoke-tested (20/20 checks) and benchmarked on
20 December 2026 (results and method: [BENCHMARK.md](BENCHMARK.md)). A security-patched
image then passed the same smoke test. All AWS resources were deleted the same day with
`cloud/destroy.sh`, and the removal was verified (§6). `cloud/deploy.sh all` recreates
the deployment.

Three ARM64 Lambda functions (512, 1,024 and 2,048 MB) run the same Phase 1 image
behind an IAM-authenticated, throttled HTTP API. Everything is defined in two
CloudFormation templates and deployed and removed with the AWS CLI only.

## 1. Account model

The account was created through the new AWS sign-up experience. It is an AWS Builder
ID-managed **project account** on the Free plan:

* **Sign-in:** `aws login --profile football-serverless` opens a browser and returns a
  temporary session for the managed role `AccountFullAccessRole` (path `/managed/`,
  `AdministratorAccess`). No IAM users or access keys exist or are needed. Sessions
  refresh for up to 12 hours.
* **Organization guardrails:** the account belongs to an AWS Organization whose service
  control policies explicitly deny regional services (CloudFormation, ECR, Lambda, API
  Gateway, execute-api) outside the project's region, **`us-east-2`**. Global services
  such as IAM are allowed. The scripts refuse to run if the profile's region is anything
  else.
* **Free plan:** $120 in credits and an expiry date, plus an AWS-created $1/month
  "zero-spend" budget. Free plan accounts are not charged; usage draws on the credits.
  IAM Identity Center is not available, which is why the managed role, not Identity
  Center, is the way in.
* **New-account Lambda quota:** 10 concurrent executions for the whole account, all
  unreserved. Lambda keeps an unreserved floor, so reserved concurrency per function is
  impossible until AWS raises the quota. The 2,048 MB functions deployed without a
  memory-quota problem.

Verify all of this, read-only, with:

```bash
aws sts get-caller-identity --profile football-serverless
aws lambda get-account-settings --profile football-serverless
aws freetier get-account-plan-state --region us-east-1 --profile football-serverless
```

## 2. What is deployed

| Stack | Resources |
|---|---|
| `football-serverless-ecr` ([infra/ecr.yaml](infra/ecr.yaml)) | ECR repository `football-inference`: immutable tags, scan on push, AES-256, lifecycle keeps 5 images, `EmptyOnDelete`. The repository policy lets only `lambda.amazonaws.com` pull, and only for this account's `football-inference-*` functions. |
| `football-serverless-api` ([infra/api.yaml](infra/api.yaml)) | 3 functions `football-inference-{512,1024,2048}` (image by digest, arm64, 10 s timeout). One execution role that can only `CreateLogStream`/`PutLogEvents` on the three log groups. 3 log groups with 7-day retention. HTTP API with routes `POST /predict/{512,1024,2048}`, all `AWS_IAM`, no catch-all route. `$default` stage at 10 req/s, burst 20. Invoke permissions scoped to each function's own route. |

Every resource is tagged `Project=football-serverless`.

**Throttling detail:** HTTP API default route settings apply **per route**, so each
memory size gets 10 req/s with a burst of 20. The account's 10-concurrent-execution
Lambda quota is the overall ceiling.

## 3. Deploy

Prerequisites: `aws login --profile football-serverless`, Docker running, and
`serverless/build/model.json` from `serverless/export_model.py`.

```bash
python3 serverless/cloud/estimate_cost.py              # live us-east-2 prices, pessimistic usage
serverless/cloud/deploy.sh all                         # or step by step: ecr, image, api
.venv/bin/python serverless/cloud/smoke_test_aws.py    # 16 signed/unsigned requests, compared with local inference
```

* **Image tag:** `deploy.sh image` tags the image with a hash of the exact build context
  (`cloud/context_tag.py`). It skips the build when that tag is already in ECR, and it
  pushes one single-platform manifest (`--provenance=false --sbom=false`), as Lambda
  requires.
* **Deploy by digest:** the API stack only accepts an image by digest (the template
  rejects tags), so each function's `ResolvedImageUri` names exactly what was measured.
* **Smoke-test pre-check:** before sending anything, the smoke test checks that the
  deployed image's tag equals the local context tag. A match means the local-versus-AWS
  comparison is like for like.

## 4. Calling the API

Requests are signed with SigV4 for service `execute-api` using the CLI session
(`cloud/sigv4.py`, standard library only; credentials come from
`aws configure export-credentials` and are never written to disk). Unsigned requests or
requests with bad signatures get `403` from API Gateway and never reach Lambda.

To let any other principal call the API, give it `execute-api:Invoke` on the stack
output `InvokeResourcePattern`.

## 5. Cost

`cloud/estimate_cost.py` multiplies live AWS list prices by explicit, pessimistic usage.
It assumes a 3 s billed cold start (the init phase is billed) and 50 ms warm calls; the
benchmark measured about 265 ms and 2–3 ms. On 20 December 2026 its gross estimates, before
the free tier and credits, were:

| Scope | Gross estimate | ×10 safety |
|---|---:|---:|
| Deploy + smoke tests | $0.05 | $0.51 |
| Benchmark (`bench/run.py` defaults plus dry runs, 3,675 requests) | $0.06 | $0.65 |

Measured afterwards: the benchmark run itself cost $0.0055 gross (3,534 requests), and all
Phase 4 traffic, including dry runs and the two runs that were set aside, about $0.012
gross ([BENCHMARK.md](BENCHMARK.md#cost-per-1000-predictions-gross-on-demand-list-prices)).
ECR storage, about $0.02 per month, is not included in either figure.

ECR storage ($0.10/GB-month for a 220 MB image) is the largest item. While the stacks
exist, idle cost is ECR storage only: Lambda, the HTTP API and CloudWatch charge per use.

## 6. Cleanup

```bash
serverless/cloud/destroy.sh --yes
```

It deletes the API stack (functions, role, routes, stage, log groups), then the ECR stack
(the repository and its images, via `EmptyOnDelete`). It then lists anything still tagged
`Project=football-serverless`, any `/aws/lambda/football-inference*` log groups and the
repository; all three should come back empty. Locally, `aws logout --profile
football-serverless` removes the cached session, and `docker image rm` removes the
built image.

**Done on 20 December 2026.** `destroy.sh` deleted both stacks, and its verification
lists came back empty. Separate queries then confirmed that none of these exist any more:
the three `football-inference-*` functions, the HTTP API, the `football-inference` ECR
repository, the execution role and every role under the `/football-serverless/` IAM
path, the `/aws/lambda/football-inference*` log groups, and both stacks. No other
resource in the account was changed. The benchmarked image is kept in the local Docker
store as tag `ctx-9e4ba2ed7b04`; its digest is recorded in the run's `metadata.json`.

## 7. Known issues

* **Base-image CVEs:** ECR basic scanning reports 55 findings (24 high, 0 critical), all
  in Amazon Linux 2023 packages of the AWS Lambda Python 3.13 base image (glibc,
  krb5-libs, rpm, sqlite, openssl and others), none in NumPy or project code. The pinned
  digest was still the newest AWS base image on 20 December 2026. All 55 have fixed
  packages in the AL2023 repositories already (none await an upstream patch); the
  analysis is in [BENCHMARK.md](BENCHMARK.md#ecr-image-vulnerability-findings). **Resolved
  after the benchmark:** the Dockerfile now upgrades the 13 affected packages; the patched
  image scanned with 0 findings and passed the 20-check cloud smoke test. It was not
  benchmarked; the benchmark results belong to the unpatched digest `sha256:4bd90112…`.
* **No reserved concurrency** on this account (see §1). Throughput tests above 10
  concurrent executions would need a quota increase.
* **No API access logs.** HTTP API access logging to CloudWatch can require an
  account-level CloudWatch Logs resource policy, so it was left out. The Lambda `REPORT` lines and the handler's JSON
  logs carry the timing data the benchmark needs.
* **CI coverage:** CI lints and tests the Python helpers but does not run `cfn-lint` or
  `shellcheck` on the templates and scripts.
