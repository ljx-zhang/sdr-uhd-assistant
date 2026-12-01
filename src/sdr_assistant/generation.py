"""Generation backends with no mandatory cloud or framework dependency."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


class GenerationError(RuntimeError):
    """Raised when an upstream generation backend fails or returns malformed data."""


class Generator(Protocol):
    name: str

    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


def strip_reasoning_markup(text: str) -> str:
    """Remove reasoning blocks that some local chat templates emit despite disabled thinking."""
    return re.sub(r"^\s*<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


def normalize_chat_completions_endpoint(endpoint_or_base: str) -> str:
    """Accept either a base URL, a /v1 prefix, or a full /v1/chat/completions URL."""
    cleaned = endpoint_or_base.strip().rstrip("/")
    if not cleaned:
        raise ValueError("Generation endpoint must not be empty")
    if cleaned.endswith("/v1/chat/completions"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


def derive_models_endpoint(endpoint_or_base: str) -> str:
    """Derive the OpenAI-compatible /v1/models health probe URL from a completions endpoint."""
    completions = normalize_chat_completions_endpoint(endpoint_or_base)
    return completions[: -len("/chat/completions")] + "/models"


class ReasoningStreamFilter:
    """Incrementally strip a leading <think>...</think> block from streamed text deltas."""

    def __init__(self) -> None:
        self._state = "detect"
        self._buffer = ""

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        if self._state == "passthrough":
            return chunk
        self._buffer += chunk
        if self._state == "detect":
            stripped = self._buffer.lstrip()
            if not stripped:
                return ""
            if THINK_OPEN.startswith(stripped):
                if stripped == THINK_OPEN:
                    self._buffer = ""
                    self._state = "in_think"
                return ""
            if stripped.startswith(THINK_OPEN):
                self._buffer = stripped[len(THINK_OPEN) :]
                self._state = "in_think"
            else:
                self._state = "passthrough"
                output = self._buffer
                self._buffer = ""
                return output
        if self._state == "in_think":
            close_index = self._buffer.find(THINK_CLOSE)
            if close_index == -1:
                # Keep only a tail that could form a partial closing tag.
                keep = len(THINK_CLOSE) - 1
                if len(self._buffer) > keep:
                    self._buffer = self._buffer[-keep:]
                return ""
            remainder = self._buffer[close_index + len(THINK_CLOSE) :]
            self._buffer = remainder
            self._state = "trim_after_think"
        if self._state == "trim_after_think":
            trimmed = self._buffer.lstrip()
            if not trimmed:
                self._buffer = ""
                return ""
            self._state = "passthrough"
            self._buffer = ""
            return trimmed
        return ""

    def finalize(self) -> str:
        if self._state == "detect":
            output = self._buffer
            self._buffer = ""
            self._state = "passthrough"
            return output
        if self._state == "trim_after_think":
            output = self._buffer.lstrip()
            self._buffer = ""
            self._state = "passthrough"
            return output
        self._buffer = ""
        return ""


@dataclass
class EvidencePreviewGenerator:
    """A deterministic fallback that exposes evidence without pretending to be an LLM."""

    name: str = "evidence-preview"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt
        marker = "<EVIDENCE>"
        evidence = user_prompt.split(marker, maxsplit=1)[-1].strip()
        return (
            "当前为证据预览模式，尚未调用生成模型。请根据以下固定文档证据进行判断：\n\n"
            + evidence
        )

    def generate_stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        yield self.generate(system_prompt, user_prompt)


@dataclass
class OpenAICompatibleGenerator:
    endpoint: str
    model: str
    temperature: float = 0.1
    max_tokens: int = 768
    timeout_seconds: int = 120
    name: str = "openai-compatible-local"
    api_key: str | None = None

    @property
    def completions_endpoint(self) -> str:
        return normalize_chat_completions_endpoint(self.endpoint)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _payload(self, system_prompt: str, user_prompt: str, *, stream: bool) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": stream,
        }

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        endpoint = self.completions_endpoint
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(
                self._payload(system_prompt, user_prompt, stream=False), ensure_ascii=False
            ).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise GenerationError(
                f"Local generation endpoint is unavailable: {endpoint} ({error})"
            ) from error
        except json.JSONDecodeError as error:
            raise GenerationError(
                f"Generation endpoint returned non-JSON payload: {endpoint} ({error})"
            ) from error
        try:
            content = str(body["choices"][0]["message"]["content"])
            return strip_reasoning_markup(content)
        except (KeyError, IndexError, TypeError) as error:
            raise GenerationError(
                "Generation endpoint returned an invalid chat-completions payload"
            ) from error

    def generate_stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        endpoint = self.completions_endpoint
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(
                self._payload(system_prompt, user_prompt, stream=True), ensure_ascii=False
            ).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        reasoning_filter = ReasoningStreamFilter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":") or not line.startswith("data:"):
                        continue
                    data_text = line[5:].strip()
                    if data_text == "[DONE]":
                        break
                    try:
                        event = json.loads(data_text)
                    except json.JSONDecodeError as error:
                        raise GenerationError(
                            f"Generation stream returned invalid JSON chunk: {error}"
                        ) from error
                    choices = event.get("choices")
                    if not isinstance(choices, list) or not choices:
                        continue
                    delta = choices[0].get("delta")
                    if not isinstance(delta, dict):
                        continue
                    piece = delta.get("content")
                    if piece is None:
                        continue
                    cleaned = reasoning_filter.feed(str(piece))
                    if cleaned:
                        yield cleaned
        except GenerationError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise GenerationError(
                f"Local generation endpoint is unavailable: {endpoint} ({error})"
            ) from error
        tail = reasoning_filter.finalize()
        if tail:
            yield tail

    def probe_health(self, timeout_seconds: float = 2.0) -> dict[str, Any]:
        models_url = derive_models_endpoint(self.endpoint)
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(models_url, headers=headers, method="GET")
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            models = [
                str(item["id"])
                for item in body.get("data", [])
                if isinstance(item, dict) and "id" in item
            ]
            return {
                "status": "ok",
                "endpoint": models_url,
                "latency_ms": latency_ms,
                "models": models,
            }
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return {
                "status": "unreachable",
                "endpoint": models_url,
                "latency_ms": latency_ms,
                "error": str(error),
            }
