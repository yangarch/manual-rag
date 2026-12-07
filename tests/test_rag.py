from app.services.cache import ResponseCache, SemanticCache
from app.services.rag import RAGService
from app.services.sessions import SessionStore


class FakeEmbedder:
    dim = 8

    def embed(self, texts):
        return [[0.0] * self.dim for _ in texts]


class MappingEmbedder:
    """Maps known questions to fixed (normalized) vectors for deterministic
    semantic-cache tests."""

    dim = 2

    def __init__(self, mapping):
        self._mapping = mapping

    def embed(self, texts):
        return [self._mapping[t] for t in texts]


class FakeStore:
    def __init__(self, hits):
        self._hits = hits

    def search(self, vector, top_k):
        return self._hits[:top_k]


class RecordingLLM:
    def __init__(self):
        self.calls = 0
        self.last_messages = None

    def generate(self, messages):
        self.calls += 1
        self.last_messages = messages
        return f"answer-{self.calls}"

    def generate_stream(self, messages):
        self.calls += 1
        self.last_messages = messages
        for token in ("partial-", f"answer-{self.calls}"):
            yield token


def _service(tmp_path, llm, hits, embedder=None, threshold=0.85):
    return RAGService(
        embedder=embedder or FakeEmbedder(),
        llm=llm,
        store=FakeStore(hits),
        cache=ResponseCache(ttl_seconds=300),
        semantic_cache=SemanticCache(ttl_seconds=300, threshold=threshold),
        sessions=SessionStore(str(tmp_path / "s.db")),
        top_k=3,
        history_limit=10,
    )


def test_answer_returns_sources_and_calls_llm(tmp_path):
    hits = [
        {
            "doc_id": "d",
            "chunk_index": 1,
            "section": "제2장 > 2.1 연차 휴가",
            "text": "연차 규정",
            "score": 0.9,
        }
    ]
    llm = RecordingLLM()
    service = _service(tmp_path, llm, hits)

    result = service.answer("연차 며칠?", session_id="s1")

    assert result["cached"] is False
    assert result["answer"] == "answer-1"
    assert result["sources"] == [
        {
            "doc_id": "d",
            "chunk_index": 1,
            "section": "제2장 > 2.1 연차 휴가",
            "score": 0.9,
        }
    ]
    assert llm.calls == 1


def test_identical_question_hits_cache_and_skips_llm(tmp_path):
    llm = RecordingLLM()
    service = _service(tmp_path, llm, hits=[])

    first = service.answer("연차 며칠?", session_id="s1")
    second = service.answer("연차 며칠?", session_id="s1")

    assert first["cached"] is False
    assert second["cached"] is True
    assert second["answer"] == first["answer"]
    assert llm.calls == 1  # second call served from cache


def test_duplicate_hits_are_deduped_in_sources(tmp_path):
    # Milvus can return the same (doc_id, chunk_index) more than once
    # (e.g. the same file uploaded twice). Sources must be deduped, keeping
    # the highest-scoring occurrence (hits arrive best-first).
    hits = [
        {"doc_id": "d", "chunk_index": 1, "section": "s1", "text": "t", "score": 0.9},
        {"doc_id": "d", "chunk_index": 1, "section": "s1", "text": "t", "score": 0.8},
        {"doc_id": "d", "chunk_index": 2, "section": "s2", "text": "t2", "score": 0.7},
    ]
    llm = RecordingLLM()
    service = _service(tmp_path, llm, hits)

    result = service.answer("질문", session_id=None)

    keys = [(s["doc_id"], s["chunk_index"]) for s in result["sources"]]
    assert keys == [("d", 1), ("d", 2)]
    assert result["sources"][0]["score"] == 0.9

    # Dedup is applied once after search, so the LLM context is deduped too.
    context = llm.last_messages[0]["content"]
    assert context.count("[s1]") == 1
    assert context.count("[s2]") == 1


def test_semantically_similar_question_hits_cache(tmp_path):
    # Q1 and Q2 differ in wording but embed almost identically; Q3 is unrelated.
    mapping = {
        "연차 며칠이야?": [1.0, 0.0],
        "신규 입사자 연차 개수 알려줘": [0.985, 0.174],  # cos ~0.985 vs Q1
        "재택근무 신청 방법은?": [0.0, 1.0],
    }
    llm = RecordingLLM()
    service = _service(tmp_path, llm, hits=[], embedder=MappingEmbedder(mapping))

    first = service.answer("연차 며칠이야?", session_id="s1")
    second = service.answer("신규 입사자 연차 개수 알려줘", session_id="s1")
    third = service.answer("재택근무 신청 방법은?", session_id="s1")

    assert first["cache_type"] is None
    assert second["cached"] is True and second["cache_type"] == "semantic"
    assert second["cache_similarity"] >= 0.9
    assert second["answer"] == first["answer"]
    assert third["cached"] is False  # below threshold -> LLM runs again
    assert llm.calls == 2  # Q1 and Q3 only


def test_answer_stream_emits_deltas_then_done(tmp_path):
    hits = [
        {
            "doc_id": "d",
            "chunk_index": 1,
            "section": "제2장 > 2.1 연차 휴가",
            "text": "연차",
            "score": 0.9,
        }
    ]
    llm = RecordingLLM()
    service = _service(tmp_path, llm, hits)

    events = list(service.answer_stream("연차 며칠?", session_id="s1"))
    deltas = [e["delta"] for e in events if "delta" in e]
    done = next(e for e in events if e.get("done"))

    assert "".join(deltas) == "partial-answer-1"
    assert done["cached"] is False
    assert done["sources"][0]["section"] == "제2장 > 2.1 연차 휴가"


def test_answer_stream_serves_from_cache_without_generating(tmp_path):
    llm = RecordingLLM()
    service = _service(tmp_path, llm, hits=[])

    list(service.answer_stream("연차 며칠?", session_id="s1"))
    events = list(service.answer_stream("연차 며칠?", session_id="s1"))
    done = next(e for e in events if e.get("done"))

    assert done["cached"] is True
    assert done["cache_type"] == "exact"
    assert llm.calls == 1  # second stream came from the cache


def test_history_is_injected_into_prompt(tmp_path):
    llm = RecordingLLM()
    service = _service(tmp_path, llm, hits=[])

    service.answer("첫 질문", session_id="s1")
    service.answer("두 번째 질문", session_id="s1")

    contents = [m["content"] for m in llm.last_messages]
    # Prior turn (question + answer) must be present before the new question.
    assert "첫 질문" in contents
    assert "두 번째 질문" in contents
    assert llm.last_messages[0]["role"] == "system"
    assert llm.last_messages[-1] == {"role": "user", "content": "두 번째 질문"}
