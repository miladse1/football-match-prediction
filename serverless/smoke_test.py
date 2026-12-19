"""Smoke-test the container locally through the Lambda Runtime Interface Emulator.

The AWS base image ships the emulator. Start the container, then run this script
(standard library only):

    docker run --rm -p 127.0.0.1:9000:8080 football-inference:local
    python serverless/smoke_test.py

It sends the example request as a direct invocation and wrapped in API Gateway
REST, HTTP API and base64 events, then checks the error paths. It exits non-zero
on the first failed check and prints the example response.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import sys
import urllib.request
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:9000/2015-03-31/functions/function/invocations"
DEFAULT_REQUEST = Path(__file__).resolve().parent / "examples" / "request.json"


def invoke(url: str, event) -> dict:
    data = json.dumps(event).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - local emulator URL
        return json.loads(response.read())


def check(condition: bool, message: str) -> None:
    if not condition:
        print(f"FAIL: {message}", file=sys.stderr)
        sys.exit(1)
    print(f"ok    {message}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--request", type=Path, default=DEFAULT_REQUEST)
    args = parser.parse_args()
    body = json.loads(args.request.read_text(encoding="utf-8"))
    body_text = json.dumps(body)

    direct = invoke(args.url, body)
    check(direct["statusCode"] == 200, f"direct invocation -> {direct['statusCode']}")
    payload = json.loads(direct["body"])
    prediction = payload["prediction"]
    total = prediction["home_win"] + prediction["draw"] + prediction["away_win"]
    check(math.isclose(total, 1.0, abs_tol=1e-12), f"probabilities sum to 1 ({total!r})")

    events = {
        "API Gateway REST (v1)": {"httpMethod": "POST", "body": body_text, "isBase64Encoded": False},
        "HTTP API (v2)": {"version": "2.0", "requestContext": {"http": {"method": "POST"}}, "body": body_text},
        "base64 body": {
            "requestContext": {"http": {"method": "POST"}},
            "body": base64.b64encode(body_text.encode()).decode(),
            "isBase64Encoded": True,
        },
    }
    for name, event in events.items():
        response = invoke(args.url, event)
        same = json.loads(response["body"]).get("prediction") == prediction
        check(response["statusCode"] == 200 and same, f"{name} -> {response['statusCode']}, same prediction")

    batch = invoke(args.url, {"instances": [body["features"]] * 3})
    check(
        batch["statusCode"] == 200 and json.loads(batch["body"])["predictions"] == [prediction] * 3,
        "batch of 3 -> 200, identical rows",
    )

    bad = dict(body["features"], home_win_rate_l5=1.5)
    bad.pop("away_elo")
    for name, event, status in [
        ("GET", {"requestContext": {"http": {"method": "GET"}}, "body": None}, 405),
        ("malformed JSON", {"httpMethod": "POST", "body": "{not json"}, 400),
        ("invalid features", {"features": bad}, 400),
    ]:
        response = invoke(args.url, event)
        check(response["statusCode"] == status, f"{name} -> {response['statusCode']}")
        if name == "invalid features":
            print("      " + response["body"])

    print("\nexample request:", args.request)
    print(json.dumps(direct, indent=2))
    print("decoded body:")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
