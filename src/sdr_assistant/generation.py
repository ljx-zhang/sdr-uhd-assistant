"""Generation backends with no mandatory cloud or framework dependency."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol


class Generator(Protocol):
    name: str

    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


def strip_reasoning_markup(text: str) -> str:
    """Remove reasoning blocks that some local chat templates emit despite disabled thinking."""
    return re.sub(r"^\s*<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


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


@dataclass
class OpenAICompatibleGenerator:
    endpoint: str
    model: str
    temperature: float = 0.1
    max_tokens: int = 768
    timeout_seconds: int = 120
    name: str = "openai-compatible-local"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Local generation endpoint is unavailable: {self.endpoint} ({error})"
            ) from error
        try:
            content = str(body["choices"][0]["message"]["content"])
            return strip_reasoning_markup(content)
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError(
                "Generation endpoint returned an invalid chat-completions payload"
            ) from error
