import time
from dataclasses import dataclass
from typing import Any

import numpy as np


class ResponseCache:
    """Exact-match TTL cache for QA answers.

    Keyed per session so a repeated question inside one conversation hits the
    cache, while the same wording in another conversation stays independent.
    """

    def __init__(self, ttl_seconds: int) -> None:
        self._ttl = ttl_seconds
        self._store: dict[str, tuple[float, Any]] = {}

    @staticmethod
    def make_key(session_id: str | None, question: str) -> str:
        return f"{session_id or '-'}::{question.strip().lower()}"

    def get(self, key: str) -> Any | None:
        item = self._store.get(key)
        if item is None:
            return None
        expires_at, value = item
        if time.monotonic() > expires_at:
            del self._store[key]
            return None
        return value

    def set(self, key: str, value: Any) -> None:
        self._store[key] = (time.monotonic() + self._ttl, value)


@dataclass
class _SemanticEntry:
    session_id: str | None
    embedding: np.ndarray
    expires_at: float
    value: Any


class SemanticCache:
    """Returns a cached answer when a new question is semantically close to a
    previous one, even if the wording differs.

    Brute-force cosine over an in-memory list — appropriate for this scope;
    at scale it would be backed by the vector DB. Embeddings are assumed
    L2-normalized, so a dot product equals cosine similarity.
    """

    def __init__(self, ttl_seconds: int, threshold: float) -> None:
        self._ttl = ttl_seconds
        self._threshold = threshold
        self._entries: list[_SemanticEntry] = []

    def get(
        self, session_id: str | None, embedding: list[float]
    ) -> tuple[Any, float] | None:
        """Returns (value, similarity) for the closest live entry in the session
        if it clears the threshold, else None."""
        now = time.monotonic()
        query = np.asarray(embedding, dtype=float)
        best_value: Any | None = None
        best_sim = -1.0

        live: list[_SemanticEntry] = []
        for entry in self._entries:
            if entry.expires_at <= now:
                continue  # drop expired
            live.append(entry)
            if entry.session_id != session_id:
                continue
            similarity = float(np.dot(query, entry.embedding))
            if similarity > best_sim:
                best_sim, best_value = similarity, entry.value
        self._entries = live

        if best_value is not None and best_sim >= self._threshold:
            return best_value, best_sim
        return None

    def set(self, session_id: str | None, embedding: list[float], value: Any) -> None:
        self._entries.append(
            _SemanticEntry(
                session_id=session_id,
                embedding=np.asarray(embedding, dtype=float),
                expires_at=time.monotonic() + self._ttl,
                value=value,
            )
        )
