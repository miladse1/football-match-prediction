"""Limited smoke test of the deployed functions through the IAM-authenticated HTTP API.

    .venv/bin/python serverless/cloud/smoke_test_aws.py [--profile football-serverless]

Sends 16 requests in total: per memory size two single predictions, one batch of four and
one invalid request; plus four access-control probes (unsigned, bad signature, unknown
route, wrong method). Every probability is compared with local inference using the same
build/model.json. Before sending anything it checks that the deployed image was built
from exactly the local build context (content tag), so the comparison is meaningful.

Afterwards it reads each function's CloudWatch REPORT lines. Those are single
observations for a smoke test, not benchmark results.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SERVERLESS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVERLESS_DIR))

import numpy as np  # noqa: E402

from cloud import sigv4  # noqa: E402
from cloud.context_tag import context_tag  # noqa: E402
from football_inference import model as model_lib  # noqa: E402

MEMORY_SIZES = (512, 1024, 2048)
TOLERANCE = 1e-12
REPORT_RE = re.compile(r"(Init Duration|Billed Duration|Duration|Max Memory Used|Memory Size): ([\d.]+)")


def aws(*args: str) -> dict:
    exe = shutil.which("aws")
    if exe is None:
        sys.exit("AWS CLI v2 not found")
    out = subprocess.run([exe, *args, "--output", "json"], capture_output=True, text=True, check=False)  # noqa: S603
    if out.returncode != 0:
        sys.exit(f"aws {' '.join(args[:2])} failed: {out.stderr.strip()}")
    return json.loads(out.stdout) if out.stdout.strip() else {}


def http(method: str, url: str, body: bytes | None, headers: dict[str, str]) -> tuple[int, dict | str, float]:
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - https API Gateway URL from the stack
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as exc:
        status, raw = exc.code, exc.read()
    elapsed_ms = (time.perf_counter() - started) * 1000
    try:
        return status, json.loads(raw), elapsed_ms
    except json.JSONDecodeError:
        return status, raw.decode("utf-8", "replace"), elapsed_ms


class Client:
    def __init__(self, endpoint: str, region: str, credentials: sigv4.Credentials):
        self.endpoint, self.region, self.credentials = endpoint.rstrip("/"), region, credentials

    def call(self, method: str, path: str, payload=None, *, signed: bool = True, tamper: bool = False):
        url = self.endpoint + path
        body = json.dumps(payload).encode() if payload is not None else b""
        headers = {"content-type": "application/json"}
        if signed:
            headers = sigv4.sign(method, url, region=self.region, credentials=self.credentials, body=body, headers=headers)
            if tamper:
                headers["authorization"] = headers["authorization"][:-4] + "0000"
        return http(method, url, body or None, headers)


def probabilities(prediction: dict) -> list[float]:
    return [prediction["away_win"], prediction["draw"], prediction["home_win"]]


def local_matrix(rows: list[dict], features: tuple[str, ...]) -> np.ndarray:
    return np.array([[np.nan if row[f] is None else row[f] for f in features] for row in rows], dtype=float)


def check(results: list, ok: bool, label: str, detail: str = "") -> None:
    results.append({"check": label, "ok": bool(ok), "detail": detail})
    print(f"{'ok  ' if ok else 'FAIL'}  {label}{('  ' + detail) if detail else ''}")


def report_lines(function: str, since_ms: int, base: list[str]) -> list[dict]:
    events = aws(
        "logs", "filter-log-events", "--log-group-name", f"/aws/lambda/{function}",
        "--start-time", str(since_ms), "--filter-pattern", '"REPORT RequestId"', *base,
    ).get("events", [])
    parsed = []
    for event in events:
        fields = dict(REPORT_RE.findall(event["message"]))
        parsed.append({k: float(v) for k, v in fields.items()})
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--profile", default="football-serverless")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--stack", default="football-serverless-api")
    parser.add_argument("--request", type=Path, default=SERVERLESS_DIR / "examples" / "request.json")
    parser.add_argument("--model", type=Path, default=SERVERLESS_DIR / "build" / "model.json")
    parser.add_argument("--out", type=Path, default=SERVERLESS_DIR / "build" / "smoke-aws.json")
    args = parser.parse_args()
    base = ["--profile", args.profile, "--region", args.region]

    outputs = {o["OutputKey"]: o["OutputValue"] for o in aws("cloudformation", "describe-stacks", "--stack-name", args.stack, *base)["Stacks"][0]["Outputs"]}
    repository, digest = outputs["ImageUri"].split("/", 1)[1].split("@")
    tags = aws("ecr", "describe-images", "--repository-name", repository, "--image-ids", f"imageDigest={digest}", *base)["imageDetails"][0].get("imageTags", [])
    local_tag = context_tag()
    results: list[dict] = []
    check(results, local_tag in tags, "deployed image built from the local build context", f"local {local_tag}, deployed {tags}")
    if local_tag not in tags:
        print("Local files differ from the deployed image; predictions would not be comparable.", file=sys.stderr)
        return 1

    model = model_lib.load(args.model)
    example = json.loads(args.request.read_text(encoding="utf-8"))["features"]
    batch = [
        example,
        dict(example, h2h_home_win_rate_n=None, h2h_draw_rate_n=None),
        dict(example, away_elo=None),
        {name: None for name in model.features},
    ]
    expected_single = model.predict_proba(local_matrix([example], model.features))[0]
    expected_batch = model.predict_proba(local_matrix(batch, model.features))

    client = Client(outputs["ApiEndpoint"], args.region, sigv4.credentials_from_cli(args.profile))
    started_ms = int(time.time() * 1000) - 5000
    observations = {}
    max_diff = 0.0

    for memory in MEMORY_SIZES:
        path = f"/predict/{memory}"
        print(f"\n-- {memory} MB  POST {path}")
        rows = []
        for attempt in (1, 2):
            status, body, ms = client.call("POST", path, {"features": example})
            ok = status == 200 and isinstance(body, dict) and "prediction" in body
            diff = float(np.max(np.abs(np.array(probabilities(body["prediction"])) - expected_single))) if ok else float("nan")
            max_diff = max(max_diff, diff) if ok else max_diff
            cold = body.get("invocation", {}).get("cold_start") if ok else None
            check(results, ok and diff <= TOLERANCE, f"{memory} MB single #{attempt}: 200, matches local", f"max|diff|={diff:.1e} cold_start={cold} client={ms:.0f} ms")
            rows.append({"request": f"single #{attempt}", "status": status, "client_ms": round(ms, 1), "cold_start": cold, "max_abs_diff": diff})
            if attempt == 1 and ok:
                observations.setdefault("first_response", {})[memory] = body

        status, body, ms = client.call("POST", path, {"instances": batch})
        ok = status == 200 and isinstance(body, dict) and len(body.get("predictions", [])) == len(batch)
        diff = float(np.max(np.abs(np.array([probabilities(p) for p in body["predictions"]]) - expected_batch))) if ok else float("nan")
        max_diff = max(max_diff, diff) if ok else max_diff
        imputed = [len(p["imputed_features"]) for p in body["predictions"]] if ok else None
        check(results, ok and diff <= TOLERANCE and imputed == [0, 2, 1, len(model.features)], f"{memory} MB batch of {len(batch)}: 200, matches local", f"max|diff|={diff:.1e} imputed={imputed}")
        rows.append({"request": "batch", "status": status, "client_ms": round(ms, 1), "max_abs_diff": diff})

        status, body, ms = client.call("POST", path, {"features": dict(example, home_win_rate_l5=1.5)})
        check(results, status == 400 and body.get("error", {}).get("code") == "invalid_request", f"{memory} MB invalid feature: 400", str(body.get("error", {}).get("details")))
        rows.append({"request": "invalid", "status": status, "client_ms": round(ms, 1)})
        observations.setdefault("requests", {})[memory] = rows

    print("\n-- access control")
    for label, call, expected in [
        ("unsigned POST /predict/512", lambda: client.call("POST", "/predict/512", {"features": example}, signed=False), 403),
        ("bad signature POST /predict/512", lambda: client.call("POST", "/predict/512", {"features": example}, tamper=True), 403),
        ("signed POST /predict/4096 (no route)", lambda: client.call("POST", "/predict/4096", {"features": example}), 404),
        ("signed GET /predict/512 (no route)", lambda: client.call("GET", "/predict/512"), 404),
    ]:
        status, body, _ = call()
        check(results, status == expected, f"{label}: {expected}", f"got {status} {str(body)[:80]}")

    print("\n-- CloudWatch REPORT lines (single smoke-test observations, not benchmarks)")
    for memory in MEMORY_SIZES:
        reports: list[dict] = []
        for _ in range(12):  # log delivery is asynchronous
            reports = report_lines(f"football-inference-{memory}", started_ms, base)
            if len(reports) >= 4:
                break
            time.sleep(5)
        observations.setdefault("reports", {})[memory] = reports
        for r in reports:
            init = f"init {r['Init Duration']:.1f} ms, " if "Init Duration" in r else ""
            print(f"  {memory:>4} MB: {init}duration {r.get('Duration', 0):.2f} ms, billed {r.get('Billed Duration', 0):.0f} ms, max memory {r.get('Max Memory Used', 0):.0f} MB")
        check(results, len(reports) == 4, f"{memory} MB: 4 REPORT lines in CloudWatch", f"found {len(reports)}")

    failed = [r for r in results if not r["ok"]]
    summary = {"image": outputs["ImageUri"], "context_tag": local_tag, "max_abs_diff_vs_local": max_diff, "checks": results, "observations": observations}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed; max |diff| vs local inference = {max_diff:.1e}; details in {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
