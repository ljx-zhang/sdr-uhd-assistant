"""Download and verify the pinned llama.cpp Windows Vulkan runtime."""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    config = json.loads(
        (PROJECT_ROOT / "config" / "generation.json").read_text(encoding="utf-8")
    )
    runtime = config["llama_cpp_runtime"]
    download_dir = PROJECT_ROOT / "artifacts" / "downloads"
    runtime_dir = PROJECT_ROOT / "artifacts" / "runtime" / runtime["release"]
    download_dir.mkdir(parents=True, exist_ok=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    archive = download_dir / runtime["asset"]
    partial = archive.with_suffix(archive.suffix + ".part")

    if not archive.is_file():
        with urllib.request.urlopen(runtime["url"]) as response, partial.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        partial.replace(archive)

    actual = hashlib.sha256(archive.read_bytes()).hexdigest()
    if actual != runtime["sha256"]:
        raise RuntimeError(f"llama.cpp archive SHA256 mismatch: {actual}")

    root = runtime_dir.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            destination = (runtime_dir / member.filename).resolve()
            if root not in destination.parents and destination != root:
                raise RuntimeError(f"Unsafe path in runtime archive: {member.filename}")
        bundle.extractall(runtime_dir)
    print(runtime_dir)


if __name__ == "__main__":
    main()

