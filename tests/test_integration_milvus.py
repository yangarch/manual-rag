import pytest

pytest.importorskip("pymilvus")

from app.providers.mock import MockEmbeddingProvider  # noqa: E402
from app.services.ingestion import IngestionService  # noqa: E402
from app.services.vectorstore import VectorStore  # noqa: E402

MANUAL = """제2장 휴가 규정
2.1 연차 휴가
신규 입사자는 1개월 만근 시 1일의 연차가 발생합니다.

제3장 복리후생
3.1 복지 포인트
정규직을 대상으로 연간 복지 포인트를 지급합니다.

제1장 근태
1.2 재택근무
부서장 승인 하에 주 2회까지 재택근무가 가능합니다."""


def test_ingest_and_retrieve_with_milvus_lite(tmp_path):
    embedder = MockEmbeddingProvider(dim=256)
    store = VectorStore(uri=str(tmp_path / "milvus.db"), dim=embedder.dim)
    ingestion = IngestionService(embedder, store, chunk_size=60, chunk_overlap=10)

    count = ingestion.process(MANUAL, doc_id="manual.txt")
    assert count > 0

    query = embedder.embed(["재택근무는 주 몇 회 가능한가요"])[0]
    hits = store.search(query, top_k=3)

    assert hits
    # Scores are exposed as similarity (higher = more relevant), sorted best-first.
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert any("재택근무" in hit["text"] for hit in hits)
    # Structure-aware chunking attaches section labels (e.g. "1.2 재택근무").
    assert "section" in hits[0]
    assert any("재택근무" in (hit["section"] or "") for hit in hits)
