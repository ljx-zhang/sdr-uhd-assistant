"""Optional exact dense retrieval using the model repository's ONNX export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .corpus import corpus_fingerprint
from .models import Chunk, SearchHit


class VectorDependencyError(RuntimeError):
    pass


class OnnxEncoder:
    """Minimal E5-compatible encoder with explicit pooling and truncation checks."""

    def __init__(
        self,
        *,
        model_name: str,
        model_revision: str,
        model_cache: Path,
        max_length: int = 512,
    ):
        try:
            import numpy as np
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer
        except ImportError as error:
            raise VectorDependencyError(
                "Dense retrieval requires: python -m pip install -e '.[vector]'"
            ) from error

        self._np = np
        self.max_length = max_length
        local_dir = model_cache / model_name.replace("/", "--") / model_revision
        local_dir.mkdir(parents=True, exist_ok=True)
        model_path = hf_hub_download(
            repo_id=model_name,
            filename="onnx/model.onnx",
            revision=model_revision,
            local_dir=local_dir,
        )
        tokenizer_path = hf_hub_download(
            repo_id=model_name,
            filename="onnx/tokenizer.json",
            revision=model_revision,
            local_dir=local_dir,
        )
        self._tokenizer = Tokenizer.from_file(tokenizer_path)
        self._session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {item.name for item in self._session.get_inputs()}

    def token_lengths(self, texts: list[str]) -> list[int]:
        return [len(encoding.ids) for encoding in self._tokenizer.encode_batch(texts)]

    def encode(self, texts: list[str], *, batch_size: int = 16) -> Any:
        matrices: list[Any] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encodings = self._tokenizer.encode_batch(batch)
            lengths = [len(encoding.ids) for encoding in encodings]
            if lengths and max(lengths) > self.max_length:
                index = start + lengths.index(max(lengths))
                raise ValueError(
                    f"Embedding input {index} has {max(lengths)} tokens; "
                    f"limit is {self.max_length}. Refusing silent truncation."
                )
            width = max(lengths, default=0)
            pad_id = self._tokenizer.token_to_id("<pad>")
            if pad_id is None:
                pad_id = 1
            input_ids = self._np.full((len(batch), width), pad_id, dtype=self._np.int64)
            attention_mask = self._np.zeros((len(batch), width), dtype=self._np.int64)
            token_type_ids = self._np.zeros((len(batch), width), dtype=self._np.int64)
            for row, encoding in enumerate(encodings):
                size = len(encoding.ids)
                input_ids[row, :size] = encoding.ids
                attention_mask[row, :size] = encoding.attention_mask
                token_type_ids[row, :size] = encoding.type_ids
            candidates = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            }
            inputs = {
                name: value
                for name, value in candidates.items()
                if name in self._input_names
            }
            hidden_state = self._session.run(None, inputs)[0]
            mask = attention_mask[..., None].astype(hidden_state.dtype)
            pooled = (hidden_state * mask).sum(axis=1) / self._np.clip(
                mask.sum(axis=1), 1e-9, None
            )
            norms = self._np.linalg.norm(pooled, axis=1, keepdims=True)
            matrices.append(pooled / self._np.clip(norms, 1e-12, None))
        return self._np.concatenate(matrices, axis=0)


class DenseRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        *,
        model_name: str,
        model_revision: str,
        cache_dir: Path,
        device: str | None = None,
    ):
        if not model_revision:
            raise ValueError("model_revision is required for reproducible dense retrieval")
        if device not in {None, "cpu"}:
            raise ValueError("The ONNX backend currently supports --device cpu only")
        try:
            import numpy as np
        except ImportError as error:
            raise VectorDependencyError(
                "Dense retrieval requires: python -m pip install -e '.[vector]'"
            ) from error

        self._np = np
        self.chunks = chunks
        self.model_name = model_name
        self.model_revision = model_revision
        self.name = f"dense-onnx:{model_name}"
        self._is_e5 = "e5" in model_name.casefold()
        self._encoder = OnnxEncoder(
            model_name=model_name,
            model_revision=model_revision,
            model_cache=cache_dir / "models",
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        safe_name = model_name.replace("/", "--")
        prefix = cache_dir / safe_name
        matrix_path = prefix.with_suffix(".npy")
        metadata_path = prefix.with_suffix(".json")
        expected = {
            "backend": "onnx-mean-pooling-v1",
            "corpus_fingerprint": corpus_fingerprint(chunks),
            "model_name": model_name,
            "model_revision": model_revision,
            "chunk_count": len(chunks),
        }
        if self._cache_matches(metadata_path, expected) and matrix_path.is_file():
            self._embeddings = np.load(matrix_path)
        else:
            passages = [self._passage_text(chunk.retrieval_text) for chunk in chunks]
            self._embeddings = self._encoder.encode(passages)
            np.save(matrix_path, self._embeddings)
            metadata_path.write_text(
                json.dumps(expected, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

    @staticmethod
    def _cache_matches(path: Path, expected: dict[str, Any]) -> bool:
        if not path.is_file():
            return False
        try:
            actual = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return actual == expected

    def _query_text(self, text: str) -> str:
        return f"query: {text}" if self._is_e5 else text

    def _passage_text(self, text: str) -> str:
        return f"passage: {text}" if self._is_e5 else text

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        query_vector = self._encoder.encode([self._query_text(query)])[0]
        scores = self._embeddings @ query_vector
        top_indices = self._np.argsort(-scores)[:top_k]
        return [
            SearchHit(
                chunk=self.chunks[int(index)],
                score=float(scores[index]),
                rank=rank,
                retriever=self.name,
            )
            for rank, index in enumerate(top_indices, start=1)
        ]
