# AWS Lambda container image for the match-outcome inference handler.
#
# Build context is serverless/, and serverless/build/model.json must exist first:
#
#   .venv/bin/python serverless/export_model.py --competition E0
#   docker build --platform linux/arm64 -t football-inference:local serverless
#
# --platform must match the Lambda function's architecture (arm64 or x86_64).
# Only NumPy is installed: scoring is a few matrix operations, so scikit-learn,
# SciPy, pandas and joblib stay out of the image.
#
# The base is pinned by digest (a multi-arch index, valid for both architectures)
# so every benchmark run measures the same runtime. Bump it deliberately to pick
# up AWS patches, and re-run the benchmarks when you do.
FROM public.ecr.aws/lambda/python:3.13@sha256:52dd585ea7dcaf2f13d7fc3c8413472c9afac1747dd56177e37bdaa94852c23a

# Security patch layer. ECR scanning of the benchmarked image (built without this step,
# digest sha256:4bd901129fbd…) found 55 CVEs in Amazon Linux 2023 packages of the base
# image, all with fixes already published in the AL2023 repositories (BENCHMARK.md,
# "ECR image vulnerability findings"). Until AWS rebuilds the base image, upgrade exactly
# those packages here. Drop this step once the pinned base digest already contains them.
RUN microdnf -y --releasever=latest upgrade \
        glibc glibc-common glibc-langpack-en glibc-minimal-langpack gpgme krb5-libs libyaml libzstd \
        openssl-fips-provider-latest openssl-snapsafe-libs rpm rpm-libs sqlite-libs \
    && microdnf clean all

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --require-hashes --only-binary=:all: \
        -r /tmp/requirements.txt --target "${LAMBDA_TASK_ROOT}" \
    && rm /tmp/requirements.txt

COPY football_inference/ ${LAMBDA_TASK_ROOT}/football_inference/
COPY build/model.json ${LAMBDA_TASK_ROOT}/model/model.json

# Fail the build, not the first cold start, if the model does not load or fails
# its self-check. LAMBDA_TASK_ROOT is already on PYTHONPATH in the base image.
RUN python -c "from football_inference import model; m = model.load('${LAMBDA_TASK_ROOT}/model/model.json'); print('model ok:', m.metadata['competition'], m.metadata['algorithm'], 'run', m.metadata['model_run_id'])"

CMD ["football_inference.handler.lambda_handler"]
