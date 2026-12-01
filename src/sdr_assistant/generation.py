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
TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


class GenerationError(RuntimeError):
    """Raised when an upstream generation backend fails or returns malformed data."""


@dataclass(frozen=True)
class ToolCallRequest:
    id: str
    name: str
    arguments_raw: str
    arguments: dict[str, Any] | None = None
    parse_error: str | None = None


@dataclass(frozen=True)
class ChatTurnResponse:
    content: str
    tool_calls: tuple[ToolCallRequest, ...] = ()
    finish_reason: str | None = None
    raw_message: dict[str, Any] | None = None


def parse_tool_arguments_json(raw: Any) -> tuple[dict[str, Any] | None, str, str | None]:
    if isinstance(raw, dict):
        return dict(raw), json.dumps(raw, ensure_ascii=False), None
    text = str(raw or "").strip()
    if not text:
        return {}, "{}", None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as error:
        return None, text, f"invalid JSON arguments: {error}"
    if not isinstance(parsed, dict):
        return None, text, "tool arguments must decode to a JSON object"
    return parsed, text, None


def extract_inline_tool_calls(content: str) -> tuple[str, tuple[ToolCallRequest, ...]]:
    """Parse fallback <tool_call>{...}</tool_call> blocks when backend omits native tool_calls."""
    matches = list(TOOL_CALL_TAG_RE.finditer(content))
    if not matches:
        return content, ()
    calls: list[ToolCallRequest] = []
    for index, match in enumerate(matches, start=1):
        block = match.group(1)
        try:
            payload = json.loads(block)
        except json.JSONDecodeError as error:
            calls.append(
                ToolCallRequest(
                    id=f"inline_call_{index}",
                    name="",
                    arguments_raw=block,
                    arguments=None,
                    parse_error=f"invalid <tool_call> JSON: {error}",
                )
            )
            continue
        if not isinstance(payload, dict) or not payload.get("name"):
            calls.append(
                ToolCallRequest(
                    id=f"inline_call_{index}",
                    name="",
                    arguments_raw=block,
                    arguments=None,
                    parse_error="missing tool name in <tool_call> payload",
                )
            )
            continue
        args, raw_args, parse_error = parse_tool_arguments_json(payload.get("arguments", {}))
        calls.append(
            ToolCallRequest(
                id=str(payload.get("id") or f"inline_call_{index}"),
                name=str(payload["name"]).strip(),
                arguments_raw=raw_args,
                arguments=args,
                parse_error=parse_error,
            )
        )
    cleaned = TOOL_CALL_TAG_RE.sub("", content).strip()
    return cleaned, tuple(calls)


class Generator(Protocol):
    name: str

    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


class ToolChatClient(Protocol):
    name: str

    def generate_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        tool_choice: str = "auto",
    ) -> ChatTurnResponse: ...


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

    def generate_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        tool_choice: str = "auto",
    ) -> ChatTurnResponse:
        endpoint = self.completions_endpoint
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice

        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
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
            choice = body["choices"][0]
            message = choice["message"]
            finish_reason = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError) as error:
            raise GenerationError(
                "Generation endpoint returned an invalid chat-completions payload"
            ) from error

        raw_content = message.get("content")
        cleaned_content = strip_reasoning_markup(str(raw_content or ""))

        native_calls = message.get("tool_calls") or []
        parsed_calls: list[ToolCallRequest] = []
        if isinstance(native_calls, list) and native_calls:
            for index, raw_call in enumerate(native_calls, start=1):
                if not isinstance(raw_call, dict):
                    continue
                fn = raw_call.get("function") or {}
                call_id = str(raw_call.get("id") or f"call_{index}")
                name = str(fn.get("name") or "").strip() if isinstance(fn, dict) else ""
                args_raw = fn.get("arguments", "{}") if isinstance(fn, dict) else "{}"
                args, serialized, parse_error = parse_tool_arguments_json(args_raw)
                parsed_calls.append(
                    ToolCallRequest(
                        id=call_id,
                        name=name,
                        arguments_raw=serialized,
                        arguments=args,
                        parse_error=parse_error,
                    )
                )
        elif tools and "<tool_call>" in cleaned_content:
            cleaned_content, inline_calls = extract_inline_tool_calls(cleaned_content)
            parsed_calls.extend(inline_calls)

        return ChatTurnResponse(
            content=cleaned_content,
            tool_calls=tuple(parsed_calls),
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            raw_message=message if isinstance(message, dict) else None,
        )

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
