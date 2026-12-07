from pathlib import Path
import time

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("pymilvus")

from app.config import settings
from app.main import app


def test_manual_upload_question_cache_and_history(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "mock")
    monkeypatch.setattr(settings, "openai_api_key", None)
    monkeypatch.setattr(settings, "milvus_uri", str(tmp_path / "manual.db"))
    monkeypatch.setattr(settings, "sqlite_path", str(tmp_path / "sessions.db"))
    manual = Path(__file__).parents[1] / "sample" / "team_handbook.txt"

    with TestClient(app) as client:
        uploaded = client.post(
            "/documents",
            files={"file": (manual.name, manual.read_bytes(), "text/plain")},
        )
        assert uploaded.status_code == 202
        job_id = uploaded.json()["job_id"]
        deadline = time.monotonic() + 10
        while True:
            job = client.get(f"/jobs/{job_id}").json()
            if job["status"] in {"completed", "failed"}:
                break
            assert time.monotonic() < deadline, job
            time.sleep(0.02)
        assert job["status"] == "completed", job
        assert job["chunk_count"] > 0

        question = {"question": "모니터는 몇 대까지 대여할 수 있나요?", "session_id": "public-demo"}
        first = client.post("/qa", json=question)
        assert first.status_code == 200
        first = first.json()
        assert first["cached"] is False
        assert first["sources"]
        assert any("2.1 모니터 대여" in (s["section"] or "") for s in first["sources"])
        assert {s["doc_id"] for s in first["sources"]} == {manual.name}

        second = client.post("/qa", json=question).json()
        assert second["cached"] is True
        assert second["cache_type"] == "exact"
        assert second["answer"] == first["answer"]
        assert second["sources"] == first["sources"]

        history = client.get("/sessions/public-demo/history").json()
        assert [message["role"] for message in history["messages"]] == ["user", "assistant"]
        streamed = client.post("/qa/stream", json=question)
        assert streamed.status_code == 200
        assert '"done": true' in streamed.text
