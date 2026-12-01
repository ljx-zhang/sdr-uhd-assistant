"""Functional smoke probe for /health, /v1/ask, and /v1/ask/stream."""

from __future__ import annotations

import argparse
import json
import urllib.request


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe SDR UHD Assistant HTTP and SSE endpoints.")
    parser.add_argument("base_url", help="Service base URL, e.g. http://127.0.0.1:18001")
    parser.add_argument("--label", default="probe")
    parser.add_argument(
        "--question",
        default="两个线程可以同时调用同一个 RX streamer 的 recv 吗？",
    )
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    with urllib.request.urlopen(f"{base}/health", timeout=10) as response:
        health = json.loads(response.read().decode("utf-8"))
    print(
        f"[{args.label}] /health: status={health['status']} chunks={health['chunk_count']} "
        f"upstream={health['upstream'].get('status')} fallback={health['fallback_enabled']}"
    )

    body = json.dumps({"question": args.question}, ensure_ascii=False).encode("utf-8")
    ask_req = urllib.request.Request(
        f"{base}/v1/ask",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(ask_req, timeout=60) as response:
        ask_data = json.loads(response.read().decode("utf-8"))
    print(
        f"[{args.label}] /v1/ask: behavior={ask_data['behavior']} "
        f"generator={ask_data['generator']} valid={ask_data['valid']} "
        f"degraded={ask_data['degraded']} timings={ask_data['timings_ms']}"
    )
    if ask_data.get("degradation_reason"):
        print(f"[{args.label}] /v1/ask reason: {ask_data['degradation_reason']}")
    first_line = ask_data["answer"].splitlines()[0][:140] if ask_data["answer"] else ""
    print(f"[{args.label}] /v1/ask answer: {first_line}")

    stream_req = urllib.request.Request(
        f"{base}/v1/ask/stream",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    done_obj = None
    delta_count = 0
    with urllib.request.urlopen(stream_req, timeout=60) as response:
        current_event = ""
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line.startswith("event:"):
                current_event = line[6:].strip()
            elif line.startswith("data:"):
                if current_event == "delta":
                    delta_count += 1
                elif current_event == "done":
                    done_obj = json.loads(line[5:].strip())
    if done_obj is None:
        raise RuntimeError("SSE stream ended without done event")
    print(
        f"[{args.label}] /v1/ask/stream: deltas={delta_count} "
        f"generator={done_obj['generator']} valid={done_obj['valid']} "
        f"degraded={done_obj['degraded']} timings={done_obj['timings_ms']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
