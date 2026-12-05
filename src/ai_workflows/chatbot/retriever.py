"""TF-IDF retriever in pure Python: no vector database or embedding API needed to run.

The interface (`search(query, k) -> [(chunk, score)]`) is the seam where an embedding
model or vector store can replace this class without changing the bot.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from ai_workflows.common.text import content_words


@dataclass(frozen=True)
class Chunk:
    id: str  # citation id, e.g. "refund-policy-02"
    doc: str  # source document name
    text: str


class Retriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        n = len(chunks)
        df: Counter[str] = Counter()
        for chunk in chunks:
            df.update(set(content_words(chunk.text, min_len=2)))
        self._idf = {term: math.log((1 + n) / (1 + d)) + 1 for term, d in df.items()}
        self._vectors = [self._vectorize(c.text) for c in chunks]

    def _vectorize(self, text: str) -> dict[str, float]:
        tf = Counter(content_words(text, min_len=2))
        vec = {t: (1 + math.log(c)) * self._idf[t] for t, c in tf.items() if t in self._idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = self._vectorize(query)
        if not q:
            return []
        scored = []
        for chunk, vec in zip(self.chunks, self._vectors):
            score = sum(w * vec.get(t, 0.0) for t, w in q.items())
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]
