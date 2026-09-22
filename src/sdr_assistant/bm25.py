"""A dependency-free BM25 baseline suitable for the small pinned corpus."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from .models import Chunk, SearchHit

TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_:.+-]*|\d+(?:\.\d+)+(?:-[A-Za-z0-9]+)?|\d+|[\u4e00-\u9fff]"
)


def tokenize(text: str) -> list[str]:
    return [match.group(0).casefold() for match in TOKEN_RE.finditer(text)]


class BM25Retriever:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        name: str = "bm25",
    ):
        if not chunks:
            raise ValueError("Cannot build BM25 over an empty corpus")
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.name = name
        self._documents = [Counter(tokenize(chunk.retrieval_text)) for chunk in self.chunks]
        self._lengths = [sum(document.values()) for document in self._documents]
        self._average_length = sum(self._lengths) / len(self._lengths)
        self._document_frequency: Counter[str] = Counter()
        for document in self._documents:
            self._document_frequency.update(document.keys())

    def _idf(self, term: str) -> float:
        frequency = self._document_frequency.get(term, 0)
        corpus_size = len(self._documents)
        return math.log(1.0 + (corpus_size - frequency + 0.5) / (frequency + 0.5))

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        query_terms = Counter(tokenize(query))
        scored: list[tuple[float, int]] = []
        for index, document in enumerate(self._documents):
            score = 0.0
            length_norm = 1.0 - self.b + self.b * self._lengths[index] / self._average_length
            for term, query_frequency in query_terms.items():
                term_frequency = document.get(term, 0)
                if term_frequency == 0:
                    continue
                numerator = term_frequency * (self.k1 + 1.0)
                denominator = term_frequency + self.k1 * length_norm
                score += self._idf(term) * numerator / denominator * query_frequency
            if score > 0.0:
                scored.append((score, index))
        scored.sort(key=lambda item: (-item[0], self.chunks[item[1]].chunk_id))
        return [
            SearchHit(
                chunk=self.chunks[index],
                score=score,
                rank=rank,
                retriever=self.name,
            )
            for rank, (score, index) in enumerate(scored[:top_k], start=1)
        ]

