import hashlib
import re
from typing import Iterator

import numpy as np

from app.providers.base import Message

_TOKEN_RE = re.compile(r"[0-9a-zA-Z가-힣]+")


def _tokenize(text: str) -> list[str]:
    """Words plus character bigrams, so lexically similar texts embed closer.

    Korean is not space-delimited well, so bigrams help capture overlap between
    queries like "연차 며칠" and "연차 개수".
    """
    tokens: list[str] = []
    for word in _TOKEN_RE.findall(text.lower()):
        tokens.append(word)
        tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
    return tokens


class MockEmbeddingProvider:
    """Deterministic hashing vectorizer. No external model, but lexical overlap
    still yields higher cosine similarity, so retrieval and semantic caching
    behave plausibly in mock mode."""

    def __init__(self, dim: int) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = np.zeros(self._dim, dtype=float)
            for token in _tokenize(text):
                digest = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
                index = digest % self._dim
                sign = 1.0 if (digest >> 8) & 1 else -1.0
                vector[index] += sign
            norm = np.linalg.norm(vector)
            if norm > 0:
                vector /= norm
            vectors.append(vector.tolist())
        return vectors


class MockLLMProvider:
    def generate(self, messages: list[Message]) -> str:
        question = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
        )
        context = next((m["content"] for m in messages if m["role"] == "system"), "")
        snippet = " ".join(context.split())[:200]
        return f"[mock answer] 질문: {question}\n참고 컨텍스트(일부): {snippet}"

    def generate_stream(self, messages: list[Message]) -> Iterator[str]:
        answer = self.generate(messages)
        for word in answer.split(" "):
            yield word + " "
