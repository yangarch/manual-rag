import pytest
from fastapi.testclient import TestClient

from app.dependencies import Container
from app.main import app
from app.services.jobs import JobManager
from app.services.resilience import CircuitOpenError
from app.services.sessions import SessionStore


class StubRAG:
    def answer(self, question, session_id):
        return {
            "answer": "stub answer",
            "sources": [{"doc_id": "d", "chunk_index": 0, "score": 0.9}],
            "cached": False,
        }

    def answer_stream(self, question, session_id):
        yield {"delta": "stub "}
        yield {"delta": "answer"}
        yield {
            "done": True,
            "sources": [{"doc_id": "d", "chunk_index": 0, "score": 0.9}],
            "cached": False,
            "cache_type": None,
        }


def _client_with_rag(rag, session_store=None):
    app.state.container = Container(
        job_manager=JobManager(processor=lambda text, doc_id: 0),
        rag_service=rag,
        session_store=session_store or SessionStore(":memory:"),
    )
    return TestClient(app)


@pytest.fixture
def client():
    # Inject fakes directly so the HTTP layer is tested without Milvus/lifespan.
    # TestClient is used without `with`, so the real lifespan does not run.
    return _client_with_rag(StubRAG())


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_index_page_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "테스트 콘솔" in response.text


def test_upload_returns_job_id(client):
    response = client.post(
        "/documents", files={"file": ("manual.txt", b"some content", "text/plain")}
    )
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued"
    assert body["job_id"]


def test_chunk_preview_shows_section_labels(client):
    text = (
        "제1장: 근태\n1.1 근무 시간\n코어타임은 10시 30분.\n"
        "제2장: 휴가\n2.1 연차 휴가\n1개월 만근 시 1일 발생."
    ).encode("utf-8")
    response = client.post(
        "/documents/preview", files={"file": ("m.txt", text, "text/plain")}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["chunk_count"] >= 1
    assert "chunk_size" in data and "chunk_overlap" in data
    assert any("2.1 연차 휴가" in (c["section"] or "") for c in data["chunks"])


def test_chunk_preview_rejects_non_txt(client):
    response = client.post(
        "/documents/preview", files={"file": ("m.pdf", b"x", "application/pdf")}
    )
    assert response.status_code == 400


def test_upload_rejects_non_txt(client):
    response = client.post(
        "/documents", files={"file": ("manual.pdf", b"data", "application/pdf")}
    )
    assert response.status_code == 400


def test_job_status_not_found(client):
    response = client.get("/jobs/does-not-exist")
    assert response.status_code == 404


def test_qa_returns_answer_and_sources(client):
    response = client.post("/qa", json={"question": "연차 며칠?", "session_id": "s1"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "stub answer"
    assert body["sources"][0]["doc_id"] == "d"
    assert body["cached"] is False


def test_qa_validates_empty_question(client):
    response = client.post("/qa", json={"question": ""})
    assert response.status_code == 422


def test_qa_stream_emits_sse(client):
    response = client.post("/qa/stream", json={"question": "연차?", "session_id": "s1"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    body = response.text
    assert "data:" in body
    assert '"delta": "stub "' in body
    assert '"done": true' in body


def test_session_history_endpoint():
    store = SessionStore(":memory:")
    store.add_message("s9", "user", "연차 며칠?")
    store.add_message("s9", "assistant", "1개월 만근 시 1일 발생합니다.")
    client = _client_with_rag(StubRAG(), session_store=store)

    response = client.get("/sessions/s9/history")
    assert response.status_code == 200
    data = response.json()
    assert data["session_id"] == "s9"
    assert [m["content"] for m in data["messages"]] == [
        "연차 며칠?",
        "1개월 만근 시 1일 발생합니다.",
    ]


def test_session_history_empty_for_unknown_session():
    client = _client_with_rag(StubRAG())
    response = client.get("/sessions/nope/history")
    assert response.status_code == 200
    assert response.json()["messages"] == []


def test_qa_returns_503_when_circuit_open():
    class CircuitOpenRAG:
        def answer(self, question, session_id):
            raise CircuitOpenError("open")

    client = _client_with_rag(CircuitOpenRAG())
    response = client.post("/qa", json={"question": "연차?"})
    assert response.status_code == 503


def test_qa_returns_503_on_upstream_error():
    class BrokenRAG:
        def answer(self, question, session_id):
            raise RuntimeError("provider down")

    client = _client_with_rag(BrokenRAG())
    response = client.post("/qa", json={"question": "연차?"})
    assert response.status_code == 503
