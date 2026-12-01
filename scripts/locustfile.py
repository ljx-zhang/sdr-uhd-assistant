"""Locust load-testing script for SDR UHD Assistant HTTP and SSE endpoints.

Examples:
    # Local llama-server (RTX 5060) or lab A100 vLLM behind FastAPI on port 8001:
    locust -f scripts/locustfile.py --headless -u 4 -r 2 -t 60s \
        --host http://127.0.0.1:8001 --csv artifacts/bench_u4

    # Focus only on SSE streaming (measures both total latency and TTFT):
    SDR_LOCUST_MODE=stream locust -f scripts/locustfile.py --headless -u 4 -r 2 -t 60s \
        --host http://127.0.0.1:8001
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

from locust import HttpUser, between, events, task

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = PROJECT_ROOT / "data" / "dev-questions.json"
LOCUST_MODE = os.getenv("SDR_LOCUST_MODE", "mixed").strip().lower()
REQUEST_TIMEOUT = float(os.getenv("SDR_LOCUST_TIMEOUT", "120"))


def _load_questions() -> tuple[list[str], list[str]]:
    if QUESTIONS_PATH.exists():
        payload = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
        answerable = [
            item["question"]
            for item in payload.get("questions", [])
            if item.get("expected_behavior") == "answer_with_evidence"
        ]
        clarify = [
            item["question"]
            for item in payload.get("questions", [])
            if item.get("expected_behavior") == "clarify_missing_context"
        ]
        if answerable:
            return answerable, clarify
    return (
        [
            "两个线程可以同时调用同一个 RX streamer 的 recv 吗？",
            "接收端创建 streamer 后，采样会自动持续送给应用吗？",
            "B2x0 修改 master clock rate 后原同步还有效吗？",
        ],
        ["我这台 USRP 的序列号是多少？"],
    )


ANSWERABLE_QUESTIONS, CLARIFY_QUESTIONS = _load_questions()


def _pick_question() -> str:
    # 85% LLM-backed evidence questions, 15% policy-gate fast-path questions.
    if CLARIFY_QUESTIONS and random.random() < 0.15:
        return random.choice(CLARIFY_QUESTIONS)
    return random.choice(ANSWERABLE_QUESTIONS)


def _record_custom_metric(
    *,
    request_type: str,
    name: str,
    response_time_ms: float,
    response_length: int = 0,
    exception: Exception | None = None,
) -> None:
    events.request.fire(
        request_type=request_type,
        name=name,
        response_time=response_time_ms,
        response_length=response_length,
        exception=exception,
    )


class SDRAssistantUser(HttpUser):
    wait_time = between(0.2, 0.8)

    @task(5)
    def ask_sync(self) -> None:
        if LOCUST_MODE == "stream":
            return
        question = _pick_question()
        with self.client.post(
            "/v1/ask",
            json={"question": question},
            timeout=REQUEST_TIMEOUT,
            name="/v1/ask",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}: {response.text[:160]}")
                return
            try:
                body = response.json()
            except ValueError as error:
                response.failure(f"Invalid JSON: {error}")
                return
            if body.get("degraded"):
                _record_custom_metric(
                    request_type="DEGRADED",
                    name="/v1/ask [degraded]",
                    response_time_ms=response.elapsed.total_seconds() * 1000.0,
                    response_length=len(response.content),
                )
            if not body.get("valid", False):
                errors = ", ".join(body.get("citation_errors", []))
                response.failure(f"Citation invalid: {errors}")
                return
            response.success()

    @task(5)
    def ask_stream(self) -> None:
        if LOCUST_MODE == "sync":
            return
        question = _pick_question()
        started = time.perf_counter()
        ttft_ms: float | None = None
        done_payload: dict | None = None
        current_event = ""
        byte_count = 0

        with self.client.post(
            "/v1/ask/stream",
            json={"question": question},
            timeout=REQUEST_TIMEOUT,
            stream=True,
            name="/v1/ask/stream [TTFB]",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}: {response.text[:160]}")
                return
            for raw_line in response.iter_lines(decode_unicode=True):
                if raw_line is None:
                    continue
                byte_count += len(raw_line)
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("event:"):
                    current_event = line[len("event:") :].strip()
                elif line.startswith("data:"):
                    data_str = line[len("data:") :].strip()
                    if current_event == "delta" and ttft_ms is None:
                        ttft_ms = (time.perf_counter() - started) * 1000.0
                    elif current_event == "done":
                        done_payload = json.loads(data_str)
                    elif current_event == "error":
                        response.failure(f"SSE error event: {data_str[:160]}")
                        return

            total_ms = (time.perf_counter() - started) * 1000.0
            if ttft_ms is not None:
                _record_custom_metric(
                    request_type="SSE",
                    name="/v1/ask/stream [TTFT]",
                    response_time_ms=ttft_ms,
                    response_length=byte_count,
                )
            _record_custom_metric(
                request_type="SSE",
                name="/v1/ask/stream [E2E]",
                response_time_ms=total_ms,
                response_length=byte_count,
            )
            if done_payload is None:
                response.failure("SSE stream ended without done event")
                return
            if done_payload.get("degraded"):
                _record_custom_metric(
                    request_type="DEGRADED",
                    name="/v1/ask/stream [degraded]",
                    response_time_ms=total_ms,
                    response_length=byte_count,
                )
            if not done_payload.get("valid", False):
                errors = ", ".join(done_payload.get("citation_errors", []))
                response.failure(f"Citation invalid: {errors}")
                return
            response.success()

    @task(1)
    def health_check(self) -> None:
        with self.client.get("/health", name="/health", catch_response=True) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Unhealthy: HTTP {response.status_code}")
