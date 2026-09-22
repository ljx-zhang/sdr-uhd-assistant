"""Download the pinned optional GGUF generator into the ignored artifacts tree."""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    config = json.loads(
        (PROJECT_ROOT / "config" / "generation.json").read_text(encoding="utf-8")
    )
    model = config["recommended_local_model"]
    target = PROJECT_ROOT / "artifacts" / "models" / "qwen3-4b-gguf"
    path = hf_hub_download(
        repo_id=model["repository"],
        revision=model["revision"],
        filename=model["filename"],
        local_dir=target,
    )
    print(path)


if __name__ == "__main__":
    main()

