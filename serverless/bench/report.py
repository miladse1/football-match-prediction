"""Summary tables and charts from a saved benchmark run.

    .venv/bin/python serverless/bench/report.py serverless/results/<run id>

Reads raw/*.jsonl and metadata.json from the run directory and writes summary.json,
summary.md and charts/*.svg next to them. Needs matplotlib (requirements-bench.txt).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SERVERLESS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVERLESS_DIR))

from bench import analysis, logs  # noqa: E402

MEMORY_SIZES = analysis.MEMORY_SIZES
# Categorical slots 1-3 of the reference palette; colour follows the memory size in every chart.
COLORS = {512: "#257de0", 1024: "#f47230", 2048: "#00b894"}
COMPONENT_COLORS = {"api_gateway": "#f2a600", "lambda_requests": "#ee7fac", "lambda_compute": "#008a17"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def fmt(value, digits: int = 1) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return f"{value:,}"


def usd(value) -> str:
    return "–" if value is None else f"${value:.6f}"


# --------------------------------------------------------------------------- markdown


def markdown(summary: dict, metadata: dict) -> str:
    lines = [f"# Benchmark run {metadata['run_id']}", ""]
    lines += [
        f"{metadata['started_utc']} to {metadata['finished_utc']}, region {metadata['region']}, image `{metadata['image']['digest'][:19]}…` "
        f"(context `{metadata['image']['context_tag']}`), harness commit `{metadata['harness']['commit']}`{' (uncommitted changes)' if metadata['harness']['dirty'] else ''}.",
        f"Client: {metadata['client']['os']} {metadata['client']['machine']}, Python {metadata['client']['python']}; {metadata['client']['connection']}."
        + (f" Sleep prevention: {metadata['client']['sleep_prevention']}; largest wall-vs-monotonic clock gap {metadata['client']['max_clock_gap_s']} s."
           if "max_clock_gap_s" in metadata["client"] else ""),
        f"Requests sent: {metadata['requests_sent']:,}. Stack drift after restoring the cold-start change: {metadata['stack_drift_after_restore']}.",
        "",
        "Percentiles are nearest-rank; p95 needs n ≥ 20 and p99 n ≥ 100, otherwise “–”. Latency figures use verified samples only.",
        "",
        "## Warm requests",
        "",
        "| Memory | Requests | Verified warm | Error rate | e2e p50 / p95 / p99 (ms) | Lambda duration p50 / p95 / p99 (ms) | Inference p50 (ms) | Billed mean (ms) | Max memory used (MB) | Environments |",
        "|---:|---:|---:|---:|---|---|---:|---:|---:|---:|",
    ]
    for m in MEMORY_SIZES:
        w = summary["warm"][str(m)]
        e, d = w["e2e_ms"], w["lambda_duration_ms"]
        lines.append(
            f"| {m} MB | {w['requests']} | {w['verified_warm']} | {fmt(100 * w['error_rate'] if w['error_rate'] is not None else None, 2)}% "
            f"| {fmt(e['p50'])} / {fmt(e['p95'])} / {fmt(e['p99'])} | {fmt(d['p50'], 2)} / {fmt(d['p95'], 2)} / {fmt(d['p99'], 2)} "
            f"| {fmt(w['inference_ms']['p50'], 3)} | {fmt(w['billed_ms']['mean'], 2)} | {fmt(w['max_memory_mb']['max'], 0)} | {w['environments']} |"
        )
    lines += ["", "Request classes (warm): " + "; ".join(f"{m} MB {summary['warm'][str(m)]['classes']}" for m in MEMORY_SIZES), ""]

    lines += [
        "## Cold starts",
        "",
        "| Memory | Attempts | Verified cold | Init p50 / p95 (ms) | Init min – max (ms) | e2e p50 / p95 (ms) | Billed mean (ms) | Model load p50 (ms) | Max memory used (MB) |",
        "|---:|---:|---:|---|---|---|---:|---:|---:|",
    ]
    for m in MEMORY_SIZES:
        c = summary["cold"][str(m)]
        i, e = c["init_ms"], c["e2e_ms"]
        lines.append(
            f"| {m} MB | {c['attempts']} | {c['verified_cold']} | {fmt(i['p50'])} / {fmt(i['p95'])} | {fmt(i['min'])} – {fmt(i['max'])} "
            f"| {fmt(e['p50'])} / {fmt(e['p95'])} | {fmt(c['billed_ms']['mean'])} | {fmt(c['model_load_ms']['p50'])} | {fmt(c['max_memory_mb']['max'], 0)} |"
        )
    lines += ["", "Request classes (cold): " + "; ".join(f"{m} MB {summary['cold'][str(m)]['classes']}" for m in MEMORY_SIZES), ""]

    lines += [
        "## Throughput (one function at a time)",
        "",
        "| Memory | Offered (req/s) | Scheduled | Successful | Achieved (req/s) | 429 | Other HTTP errors | Transport errors | e2e p50 / p95 / p99 (ms) | Send lag p95 (ms) | Cold starts | Environments |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for t in summary["throughput"]:
        e = t["e2e_ms"]
        lines.append(
            f"| {t['memory_mb']} MB | {fmt(t['offered_rps'], 0)} | {t['scheduled']} | {t['successful']} | {fmt(t['achieved_rps'], 2)} | {t['throttled_429']} "
            f"| {t['other_http_errors']} | {t['transport_errors']} | {fmt(e['p50'])} / {fmt(e['p95'])} / {fmt(e['p99'])} | {fmt(t['send_lag_ms']['p95'], 2)} | {t['cold_starts']} | {t['environments']} |"
        )

    c = summary["cost"]
    price = metadata["prices"]["usd"]
    lines += [
        "",
        "## Cost (gross on-demand list prices, before Free Tier and credits)",
        "",
        f"Prices ({metadata['prices']['source']}, fetched {metadata['prices']['fetched_utc']}): Lambda Arm ${price['lambda_gb_s']:.10f}/GB-s, "
        f"${price['lambda_req']:.7f}/request; HTTP API ${price['http_api_req']:.6f}/request; ECR ${price['ecr_storage']:.2f}/GB-month; "
        f"CloudWatch Logs ingest ${price['logs_ingest']:.2f}/GB.",
        "",
        "| Memory | Mean billed (ms, warm) | Lambda compute / 1,000 | Lambda requests / 1,000 | API Gateway / 1,000 | Total / 1,000 | CloudWatch Logs ingest / 1,000 (separate) | Compute per cold start |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in MEMORY_SIZES:
        p = c["per_memory"][str(m)]
        k = p["warm_per_1000"] or {}
        lines.append(
            f"| {m} MB | {fmt(k.get('mean_billed_ms'), 2)} | {usd(k.get('lambda_compute'))} | {usd(k.get('lambda_requests'))} | {usd(k.get('api_gateway'))} "
            f"| {usd(k.get('total'))} | {usd(p['logs_ingest_per_1000'])} | {usd(p['cold_invocation_compute'])} |"
        )
    x = c["experiment_gross"]
    lines += [
        "",
        f"ECR storage for the {c['ecr_image_bytes'] / 1e6:,.1f} MB image: {usd(c['ecr_storage_per_month'])} per month. "
        f"CloudWatch Logs storage for this run's log bytes, kept a full month: {usd(c['cloudwatch_logs_storage_per_month'])} per month.",
        "",
        f"This run, gross: {x['api_requests']:,} API requests and {x['lambda_invocations']:,} billed invocations; Lambda compute {usd(x['lambda_compute'])}, "
        f"Lambda requests {usd(x['lambda_requests'])}, API Gateway {usd(x['api_gateway'])}, CloudWatch Logs ingest {usd(x['cloudwatch_logs_ingest'])}, "
        f"data transfer out {usd(x['data_transfer_out'])}; total {usd(x['total'])} (ECR storage not included).",
        "",
        "## CloudWatch metrics cross-check",
        "",
        "| Memory | Invocations (metric) | Invocations seen in logs | Errors | Throttles | Max concurrent executions |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for m in MEMORY_SIZES:
        metric = metadata["cloudwatch_metrics"]["per_function"][str(m)]
        lines.append(f"| {m} MB | {fmt(metric['Invocations'], 0)} | {fmt(summary['invocations_in_logs'][str(m)], 0)} | {fmt(metric['Errors'], 0)} | {fmt(metric['Throttles'], 0)} | {fmt(metric['ConcurrentExecutions'], 0)} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- charts


def _style(plt) -> None:
    plt.rcParams.update(
        {
            "svg.fonttype": "none",
            "font.size": 10,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "svg.hashsalt": "football-bench",
        }
    )


def _ecdf(ax, values: list[float], memory: int) -> None:
    ordered = sorted(values)
    n = len(ordered)
    ys = [(i + 1) / n for i in range(n)]
    ax.step(ordered, ys, where="post", color=COLORS[memory], linewidth=2, label=f"{memory} MB (n={n})")


def chart_ecdf(rows: list[dict], field: str, title: str, xlabel: str, path: Path, plt, *, log_x: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for m in MEMORY_SIZES:
        values = [r[field] for r in rows if r["memory_mb"] == m and r.get(field) is not None]
        if values:
            _ecdf(ax, values, m)
    for q in (0.5, 0.95, 0.99):
        ax.axhline(q, color=MUTED, linewidth=0.8, linestyle=":")
        ax.text(1.0, q, f" p{int(q * 100)}", transform=ax.get_yaxis_transform(), va="center", ha="left", color=MUTED, fontsize=9)
    if log_x:
        from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, 1.01)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Fraction of requests at or below")
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)


def chart_cold(rows: list[dict], path: Path, plt) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for row_index, m in enumerate(MEMORY_SIZES):
        values = sorted(r["init_ms"] for r in rows if r["memory_mb"] == m and r["class"] == logs.COLD)
        if not values:
            continue
        ys = [row_index + (i % 5 - 2) * 0.06 for i in range(len(values))]  # deterministic spread so dots don't hide each other
        ax.scatter(values, ys, s=36, color=COLORS[m], edgecolors="#ffffff", linewidths=1.5, zorder=3)
        median = values[(len(values) + 1) // 2 - 1]
        ax.plot([median, median], [row_index - 0.3, row_index + 0.3], color=TEXT, linewidth=1.5, zorder=2)
        ax.text(median, row_index - 0.34, f"median {median:,.0f} ms", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(MEMORY_SIZES)), [f"{m} MB (n={sum(1 for r in rows if r['memory_mb'] == m and r['class'] == logs.COLD)})" for m in MEMORY_SIZES])
    ax.set_ylim(len(MEMORY_SIZES) - 0.4, -0.75)  # 512 MB on top
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Init Duration from the CloudWatch REPORT line (ms)")
    ax.set_title("Cold starts: init duration per verified sample", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)


def chart_throughput(steps: list[dict], path: Path, plt) -> None:
    rates = sorted({s["offered_rps"] for s in steps})
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    width = 0.26
    for j, m in enumerate(MEMORY_SIZES):
        for i, rate in enumerate(rates):
            step = next((s for s in steps if s["memory_mb"] == m and s["offered_rps"] == rate), None)
            if step is None or step["achieved_rps"] is None:
                continue
            x = i + (j - 1) * (width + 0.02)
            ax.bar(x, step["achieved_rps"], width=width, color=COLORS[m], label=f"{m} MB" if i == 0 else None, zorder=3)
    for i, rate in enumerate(rates):
        ax.plot([i - 0.45, i + 0.45], [rate, rate], color=TEXT, linewidth=1, linestyle="--", zorder=4)
        ax.text(i + 0.46, rate, f"offered {rate:g}", va="center", fontsize=9, color=MUTED)
    ax.set_xticks(range(len(rates)), [f"{r:g} req/s" for r in rates])
    ax.set_xlim(-0.6, len(rates) - 0.1)
    ax.set_xlabel("Offered load (open loop, constant rate)")
    ax.set_ylabel("Achieved successful req/s")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(rates) * 1.15)
    ax.set_title("Throughput: offered vs achieved, one function at a time", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)


def chart_cost(cost_summary: dict, path: Path, plt) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    labels = {"api_gateway": "API Gateway requests", "lambda_requests": "Lambda requests", "lambda_compute": "Lambda compute"}
    for row_index, m in enumerate(MEMORY_SIZES):
        k = cost_summary["per_memory"][str(m)]["warm_per_1000"]
        if not k:
            continue
        left = 0.0
        for component in ("api_gateway", "lambda_requests", "lambda_compute"):
            value = k[component]
            ax.barh(row_index, value, left=left, height=0.55, color=COMPONENT_COLORS[component], edgecolor="#ffffff", linewidth=2,
                    label=labels[component] if row_index == 0 else None, zorder=3)
            left += value
        ax.text(left, row_index, f"  ${left:.6f}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(MEMORY_SIZES)), [f"{m} MB" for m in MEMORY_SIZES])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("USD per 1,000 warm predictions (gross list price)")
    ax.set_title("Cost per 1,000 predictions, from measured billed duration", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.55), ncol=3)
    ax.margins(x=0.25)
    fig.tight_layout()
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)


# --------------------------------------------------------------------------- main


def build_summary(run_dir: Path) -> tuple[dict, dict, dict[str, list[dict]]]:
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    raw = {phase: read_jsonl(run_dir / "raw" / f"{phase}.jsonl") for phase in ("warm", "cold", "throughput")}
    all_rows = raw["warm"] + raw["cold"] + raw["throughput"]
    summary = {
        "run_id": metadata["run_id"],
        "warm": {str(k): v for k, v in analysis.warm(raw["warm"]).items()},
        "cold": {str(k): v for k, v in analysis.cold(raw["cold"]).items()},
        "throughput": analysis.throughput(raw["throughput"], metadata["parameters"]["step_seconds"]),
        "cost": analysis.costs(raw["warm"], raw["cold"], all_rows, metadata),
        "invocations_in_logs": {str(m): sum(1 for r in all_rows if r["memory_mb"] == m and r.get("billed_ms") is not None) for m in MEMORY_SIZES},
    }
    summary["cost"]["per_memory"] = {str(k): v for k, v in summary["cost"]["per_memory"].items()}
    return summary, metadata, raw


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    summary, metadata, raw = build_summary(args.run_dir)
    (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    (args.run_dir / "summary.md").write_text(markdown(summary, metadata), encoding="utf-8")

    import matplotlib

    matplotlib.use("svg")
    import matplotlib.pyplot as plt

    _style(plt)
    charts = args.run_dir / "charts"
    charts.mkdir(exist_ok=True)
    warm_ok = [r for r in raw["warm"] if r["phase"] == "warm" and r["class"] == logs.WARM]
    chart_ecdf(warm_ok, "e2e_ms", "Warm requests: end-to-end latency at the client", "End-to-end latency over a kept-alive HTTPS connection (ms, log scale)", charts / "warm_e2e_latency.svg", plt, log_x=True)
    chart_ecdf(warm_ok, "lambda_duration_ms", "Warm requests: Lambda duration (CloudWatch REPORT)", "Lambda Duration (ms)", charts / "warm_lambda_duration.svg", plt)
    if raw["cold"]:
        chart_cold(raw["cold"], charts / "cold_init_duration.svg", plt)
    if summary["throughput"]:
        chart_throughput(summary["throughput"], charts / "throughput.svg", plt)
    chart_cost(summary["cost"], charts / "cost_per_1000.svg", plt)
    print(f"wrote {args.run_dir / 'summary.md'}, summary.json and charts/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
