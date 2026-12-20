"""Deployment helpers: SigV4 signing, the content-addressed image tag and the cost arithmetic."""

from __future__ import annotations

import datetime as dt
import shutil

import pytest

from cloud import estimate_cost, sigv4
from cloud.context_tag import CONTEXT_DIRS, CONTEXT_FILES, context_files, context_tag

from conftest import SERVERLESS_DIR

# AWS SigV4 test suite, "get-vanilla" (published example credentials, not real ones).
EXAMPLE = sigv4.Credentials("AKIDEXAMPLE", "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY")
EXAMPLE_TIME = dt.datetime(2015, 8, 30, 12, 36, 0, tzinfo=dt.timezone.utc)


def test_sigv4_matches_aws_test_vector():
    headers = sigv4.sign("GET", "https://example.amazonaws.com/", region="us-east-1", service="service", credentials=EXAMPLE, now=EXAMPLE_TIME)
    assert headers["x-amz-date"] == "20150830T123600Z"
    assert headers["authorization"] == (
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, "
        "SignedHeaders=host;x-amz-date, "
        "Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31"
    )


def test_sigv4_signs_session_token_body_and_extra_headers():
    creds = sigv4.Credentials("AKIDEXAMPLE", "secret", "session-token")
    common = dict(region="us-east-2", credentials=creds, headers={"Content-Type": "application/json"}, now=EXAMPLE_TIME)
    a = sigv4.sign("POST", "https://abc.execute-api.us-east-2.amazonaws.com/predict/512", body=b'{"a":1}', **common)
    b = sigv4.sign("POST", "https://abc.execute-api.us-east-2.amazonaws.com/predict/512", body=b'{"a":2}', **common)
    assert a["x-amz-security-token"] == "session-token"
    assert "SignedHeaders=content-type;host;x-amz-date;x-amz-security-token," in a["authorization"]
    assert "/us-east-2/execute-api/aws4_request" in a["authorization"]
    assert a["authorization"] != b["authorization"], "the body must be part of the signature"


def test_credentials_repr_hides_secrets():
    text = repr(sigv4.Credentials("AKIAABCDEFGH", "very-secret", "token-value"))
    assert "very-secret" not in text and "token-value" not in text and "ABCDEFGH" not in text


@pytest.fixture
def context_copy(tmp_path):
    """A copy of the build context. The exported model is git-ignored (absent in CI), so use a stand-in."""
    for name in (*CONTEXT_FILES, *CONTEXT_DIRS):
        source = SERVERLESS_DIR / name
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
        elif source.is_file() and name != "build/model.json":
            shutil.copy2(source, target)
    (tmp_path / "build" / "model.json").write_text('{"stand-in": true}\n', encoding="utf-8")
    assert len(context_files(tmp_path)) >= len(CONTEXT_FILES)
    return tmp_path


def test_context_tag_is_stable_and_content_addressed(context_copy):
    tag = context_tag(context_copy)
    assert tag.startswith("ctx-") and len(tag) == 16
    assert context_tag(context_copy) == tag
    (context_copy / "tests_not_in_context.txt").write_text("ignored", encoding="utf-8")
    assert context_tag(context_copy) == tag, "files outside the build context must not change the tag"
    model = context_copy / "build" / "model.json"
    model.write_text(model.read_text(encoding="utf-8") + " ", encoding="utf-8")
    assert context_tag(context_copy) != tag, "any change to the model must change the tag"


def test_context_tag_requires_the_model(context_copy):
    (context_copy / "build" / "model.json").unlink()
    with pytest.raises(FileNotFoundError, match="model.json"):
        context_tag(context_copy)


def test_cost_estimate_arithmetic():
    price = {k: 0.0 for k in estimate_cost.PRICES}
    price.update(lambda_gb_s=1.0, lambda_req=1.0, http_api_req=1.0)
    scenario = {"per_memory": {"cold": 1, "warm": 0, "batch": 0}, "api_share": 1.0, "extra_api_requests": 5, "ecr_gb_months": 0, "logs_insights_gb": 0}
    lines = {label: cost for label, cost, _ in estimate_cost.estimate(scenario, price)}
    cold_seconds = estimate_cost.BILLED_MS["cold"] / 1000
    assert lines["Lambda compute"] == pytest.approx(cold_seconds * (512 + 1024 + 2048) / 1024)
    assert lines["Lambda requests"] == 3
    assert lines["HTTP API requests"] == 3 + 5
