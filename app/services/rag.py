from __future__ import annotations

from typing import TYPE_CHECKING, Iterator

from app.providers.base import EmbeddingProvider, LLMProvider, Message
from app.services.cache import ResponseCache, SemanticCache
from app.services.sessions import SessionStore

if TYPE_CHECKING:
    from app.services.vectorstore import VectorStore

_SYSTEM_PROMPT = (
    "당신은 업무 매뉴얼 안내 챗봇입니다. "
    "아래 컨텍스트에 근거해서만 한국어로 정확하게 답하세요. "
    "컨텍스트에서 답을 찾을 수 없으면 모른다고 답하세요.\n\n"
    "[컨텍스트]\n{context}"
)


class RAGService:
    def __init__(
        self,
        embedder: EmbeddingProvider,
        llm: LLMProvider,
        store: VectorStore,
        cache: ResponseCache,
        semantic_cache: SemanticCache,
        sessions: SessionStore,
        top_k: int,
        history_limit: int,
    ) -> None:
        self._embedder = embedder
        self._llm = llm
        self._store = store
        self._cache = cache
        self._semantic_cache = semantic_cache
        self._sessions = sessions
        self._top_k = top_k
        self._history_limit = history_limit

    def answer(self, question: str, session_id: str | None) -> dict:
        cache_key = self._cache.make_key(session_id, question)
        cached, cache_type, similarity, query_vector = self._check_caches(
            cache_key, session_id, question
        )
        if cached is not None:
            return {
                **cached,
                "cached": True,
                "cache_type": cache_type,
                "cache_similarity": similarity,
            }

        hits = self._dedup(self._store.search(query_vector, self._top_k))
        messages = self._build_messages(hits, self._history(session_id), question)
        answer = self._llm.generate(messages)

        result = self._finalize(cache_key, session_id, query_vector, question, answer, hits)
        return {**result, "cached": False, "cache_type": None, "cache_similarity": None}

    def answer_stream(self, question: str, session_id: str | None) -> Iterator[dict]:
        """Yields incremental events: {"delta": str} tokens, then a final
        {"done": True, "sources": [...], "cached": bool, "cache_type": ...}."""
        cache_key = self._cache.make_key(session_id, question)
        cached, cache_type, similarity, query_vector = self._check_caches(
            cache_key, session_id, question
        )
        if cached is not None:
            yield {"delta": cached["answer"]}
            yield {
                "done": True,
                "sources": cached["sources"],
                "cached": True,
                "cache_type": cache_type,
                "cache_similarity": similarity,
            }
            return

        hits = self._dedup(self._store.search(query_vector, self._top_k))
        messages = self._build_messages(hits, self._history(session_id), question)

        parts: list[str] = []
        for token in self._llm.generate_stream(messages):
            parts.append(token)
            yield {"delta": token}

        result = self._finalize(
            cache_key, session_id, query_vector, question, "".join(parts), hits
        )
        yield {
            "done": True,
            "sources": result["sources"],
            "cached": False,
            "cache_type": None,
            "cache_similarity": None,
        }

    def _check_caches(
        self, cache_key: str, session_id: str | None, question: str
    ) -> tuple[dict | None, str | None, float | None, list[float] | None]:
        """Returns (cached_result, cache_type, similarity, query_vector). The
        embedding is computed once here (only on exact-cache miss) and returned
        so the caller can reuse it for retrieval. `similarity` is set only for a
        semantic hit."""
        exact = self._cache.get(cache_key)
        if exact is not None:
            return exact, "exact", None, None

        query_vector = self._embedder.embed([question])[0]
        hit = self._semantic_cache.get(session_id, query_vector)
        if hit is not None:
            value, similarity = hit
            return value, "semantic", similarity, query_vector
        return None, None, None, query_vector

    def _history(self, session_id: str | None) -> list[Message]:
        if not session_id:
            return []
        return self._sessions.get_history(session_id, self._history_limit)

    @staticmethod
    def _dedup(hits: list[dict]) -> list[dict]:
        """Drop repeated chunks (same doc_id + chunk_index), keeping the first
        (highest-scoring, since hits arrive best-first). Applied once after
        search so context and sources stay consistent."""
        seen: set[tuple] = set()
        unique = []
        for hit in hits:
            key = (hit["doc_id"], hit["chunk_index"])
            if key not in seen:
                seen.add(key)
                unique.append(hit)
        return unique

    def _finalize(
        self,
        cache_key: str,
        session_id: str | None,
        query_vector: list[float],
        question: str,
        answer: str,
        hits: list[dict],
    ) -> dict:
        sources = [
            {
                "doc_id": hit["doc_id"],
                "chunk_index": hit["chunk_index"],
                "section": hit.get("section") or None,
                "score": hit["score"],
            }
            for hit in hits
        ]
        if session_id:
            self._sessions.add_message(session_id, "user", question)
            self._sessions.add_message(session_id, "assistant", answer)

        result = {"answer": answer, "sources": sources}
        self._cache.set(cache_key, result)
        self._semantic_cache.set(session_id, query_vector, result)
        return result

    def _build_messages(
        self, hits: list[dict], history: list[Message], question: str
    ) -> list[Message]:
        context = self._format_context(hits)
        system: Message = {"role": "system", "content": _SYSTEM_PROMPT.format(context=context)}
        user: Message = {"role": "user", "content": question}
        return [system, *history, user]

    @staticmethod
    def _format_context(hits: list[dict]) -> str:
        if not hits:
            return "(관련 문서를 찾지 못했습니다.)"
        lines = []
        for hit in hits:
            label = hit.get("section") or f"{hit['doc_id']}#{hit['chunk_index']}"
            lines.append(f"[{label}] {hit['text']}")
        return "\n\n".join(lines)
