"""Summarize one or more Locust *_stats.csv files into a Markdown benchmark table."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

HTTP_TYPES = {"GET", "POST", "PUT", "DELETE", "PATCH"}


def load_stats(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def format_markdown(entries: list[tuple[str, Path]]) -> str:
    header = (
        "| Run | Endpoint | Requests | Failures | RPS "
        "| Avg (ms) | P50 (ms) | P95 (ms) | P99 (ms) |"
    )
    lines = [
        header,
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, path in entries:
        http_reqs = 0
        http_fails = 0
        http_rps = 0.0
        for row in load_stats(path):
            name = row.get("Name", "")
            req_type = row.get("Type", "")
            if name == "Aggregated":
                # Skip Locust's raw Aggregated row because custom SSE/DEGRADED metrics
                # would otherwise double-count streamed HTTP requests in RPS.
                continue
            reqs = int(row.get("Request Count", "0") or 0)
            fails = int(row.get("Failure Count", "0") or 0)
            rps_val = float(row.get("Requests/s", 0) or 0)
            if req_type in HTTP_TYPES:
                http_reqs += reqs
                http_fails += fails
                http_rps += rps_val
            display = f"{req_type} {name}".strip()
            avg = f"{float(row.get('Average Response Time', 0) or 0):.1f}"
            lines.append(
                f"| {label} | {display} | {reqs} "
                f"| {fails} | {rps_val:.2f} | {avg} "
                f"| {row.get('50%', '0')} | {row.get('95%', '0')} | {row.get('99%', '0')} |"
            )
        lines.append(
            f"| {label} | **HTTP Total (deduped)** | **{http_reqs}** "
            f"| **{http_fails}** | **{http_rps:.2f}** | - | - | - | - |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Format Locust *_stats.csv files as Markdown.")
    parser.add_argument(
        "runs",
        nargs="+",
        help="Pairs of label=path/to/run_stats.csv (or plain path/to/run_stats.csv)",
    )
    args = parser.parse_args()
    entries: list[tuple[str, Path]] = []
    for item in args.runs:
        if "=" in item:
            label, raw_path = item.split("=", maxsplit=1)
        else:
            raw_path = item
            label = Path(raw_path).stem.removesuffix("_stats")
        entries.append((label, Path(raw_path).expanduser().resolve()))
    print(format_markdown(entries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
