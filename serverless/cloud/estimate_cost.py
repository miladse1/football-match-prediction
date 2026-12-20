"""Estimate the cost of deploying and exercising the inference stack, from live AWS list prices.

    python serverless/cloud/estimate_cost.py [--profile football-serverless] [--region us-east-2]

Prices come from the AWS Price List API at run time. Usage figures are explicit,
deliberately pessimistic assumptions (listed in SCENARIOS), not measurements. Costs
are gross list prices: before the Free Tier's always-free allowances and before
credits, so the real charge is lower or zero.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys

REGION_PREFIX = {"us-east-2": "USE2", "us-east-1": "USE1", "us-west-2": "USW2"}
GB = 1024**3

# (service code, usage type suffix, label). The region prefix is added at run time.
PRICES = {
    "lambda_gb_s": ("AWSLambda", "Lambda-GB-Second-ARM", "Lambda Arm compute, per GB-second"),
    "lambda_req": ("AWSLambda", "Request-ARM", "Lambda Arm requests, per request"),
    "http_api_req": ("AmazonApiGateway", "ApiGatewayHttpRequest", "HTTP API requests, per request"),
    "ecr_storage": ("AmazonECR", "TimedStorage-ByteHrs", "ECR storage, per GB-month"),
    "logs_ingest": ("AmazonCloudWatch", "DataProcessing-Bytes", "CloudWatch Logs ingestion, per GB"),
    "logs_storage": ("AmazonCloudWatch", "TimedStorage-ByteHrs", "CloudWatch Logs storage, per GB-month"),
    "logs_scan": ("AmazonCloudWatch", "DataScanned-Bytes", "Logs Insights scanned, per GB"),
    "data_out": ("AWSDataTransfer", "DataTransfer-Out-Bytes", "Data transfer out to internet, per GB"),
}

MEMORY_MB = (512, 1024, 2048)

# Pessimistic assumptions. Billed duration includes the INIT phase for cold starts.
SCENARIOS = {
    "Phase 3: deploy + smoke tests (done)": {
        "per_memory": {"cold": 2, "warm": 10, "batch": 2},
        "api_share": 1.0,  # fraction of invocations that go through API Gateway
        "extra_api_requests": 20,  # 403/404 probes that never reach Lambda
        "ecr_gb_months": 0.5,
        "logs_insights_gb": 0.1,
    },
    "Phase 4: benchmark (bench/run.py defaults, plus dry runs)": {
        # per memory size: up to 30 forced cold starts; 5 warm-ups + 250 warm requests;
        # 60 s each at 2, 5 and 8 req/s (900 requests); up to 40 dry-run requests.
        "per_memory": {"cold": 30, "warm": 5 + 250 + 900 + 40, "batch": 0},
        "api_share": 1.0,
        "extra_api_requests": 0,
        "ecr_gb_months": 0.5,
        "logs_insights_gb": 0.0,  # the harness uses filter-log-events, not Logs Insights
    },
}
BILLED_MS = {"cold": 3000, "warm": 50, "batch": 200}
LOG_BYTES_PER_INVOCATION = 1536
RESPONSE_BYTES = 2048
SAFETY_FACTOR = 10


def _aws(*args: str) -> dict:
    aws = shutil.which("aws")
    if aws is None:
        sys.exit("AWS CLI v2 not found on PATH")
    out = subprocess.run([aws, *args, "--output", "json"], capture_output=True, text=True, check=False)  # noqa: S603
    if out.returncode != 0:
        sys.exit(f"aws {' '.join(args[:2])} failed: {out.stderr.strip()}")
    return json.loads(out.stdout)


def unit_price(profile: str, region: str, service: str, usage_suffix: str) -> float:
    """Price of the first non-zero tier (pessimistic: ignores free tiers and volume discounts)."""
    usage_type = f"{REGION_PREFIX[region]}-{usage_suffix}"
    data = _aws(
        "pricing", "get-products", "--profile", profile, "--region", "us-east-1",
        "--service-code", service, "--filters", f"Type=TERM_MATCH,Field=usagetype,Value={usage_type}",
    )
    tiers = []
    for item in data.get("PriceList", []):
        product = json.loads(item)
        for term in product["terms"].get("OnDemand", {}).values():
            for dim in term["priceDimensions"].values():
                tiers.append((float(dim.get("beginRange", 0)), float(dim["pricePerUnit"]["USD"])))
    nonzero = sorted(t for t in tiers if t[1] > 0)
    if not nonzero:
        sys.exit(f"no price found for {service} {usage_type}")
    return nonzero[0][1]


def estimate(scenario: dict, price: dict[str, float]) -> list[tuple[str, float, str]]:
    invocations = 0
    gb_seconds = 0.0
    for memory in MEMORY_MB:
        for kind, count in scenario["per_memory"].items():
            invocations += count
            gb_seconds += count * BILLED_MS[kind] / 1000 * memory / 1024
    api_requests = invocations * scenario["api_share"] + scenario["extra_api_requests"]
    log_gb = invocations * LOG_BYTES_PER_INVOCATION / GB
    out_gb = api_requests * RESPONSE_BYTES / GB
    return [
        ("Lambda compute", gb_seconds * price["lambda_gb_s"], f"{gb_seconds:,.0f} GB-s"),
        ("Lambda requests", invocations * price["lambda_req"], f"{invocations:,} invocations"),
        ("HTTP API requests", api_requests * price["http_api_req"], f"{api_requests:,.0f} requests"),
        ("ECR storage", scenario["ecr_gb_months"] * price["ecr_storage"], f"{scenario['ecr_gb_months']} GB-month"),
        ("CloudWatch Logs ingest", log_gb * price["logs_ingest"], f"{log_gb * 1024:,.1f} MB"),
        ("CloudWatch Logs storage", log_gb * price["logs_storage"], "1 month (7-day retention)"),
        ("Logs Insights queries", scenario["logs_insights_gb"] * price["logs_scan"], f"{scenario['logs_insights_gb']} GB scanned"),
        ("Data transfer out", out_gb * price["data_out"], f"{out_gb * 1024:,.2f} MB"),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--profile", default="football-serverless")
    parser.add_argument("--region", default="us-east-2", choices=sorted(REGION_PREFIX))
    parser.add_argument("--budget", type=float, default=5.0, help="fail if the pessimistic total exceeds this (USD)")
    args = parser.parse_args()

    price = {key: unit_price(args.profile, args.region, svc, usage) for key, (svc, usage, _) in PRICES.items()}
    print(f"List prices, {args.region} (AWS Price List API):")
    for key, (_, _, label) in PRICES.items():
        print(f"  {label:<44} ${price[key]:.10f}".rstrip("0"))
    print(f"Assumed billed duration: cold {BILLED_MS['cold']} ms, warm {BILLED_MS['warm']} ms, batch {BILLED_MS['batch']} ms\n")

    worst = 0.0
    for name, scenario in SCENARIOS.items():
        lines = estimate(scenario, price)
        total = sum(cost for _, cost, _ in lines)
        print(f"{name}  (gross, before free tier and credits)")
        for label, cost, quantity in lines:
            print(f"  {label:<26} {quantity:>26}   ${cost:9.4f}")
        print(f"  {'total':<26} {'':>26}   ${total:9.4f}   (x{SAFETY_FACTOR} safety: ${total * SAFETY_FACTOR:.2f})\n")
        worst += total * SAFETY_FACTOR
    print(f"All scenarios with the x{SAFETY_FACTOR} safety factor: ${worst:.2f} (budget ${args.budget:.2f})")
    return 0 if worst <= args.budget else 1


if __name__ == "__main__":
    sys.exit(main())
