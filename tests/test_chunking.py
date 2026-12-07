import pytest

from app.services.chunking import chunk_document, chunk_text

MANUAL = """2026년 매뉴얼
제2장: 휴가 규정
2.1 연차 휴가
신규 입사자는 1개월 만근 시 1일의 연차가 발생합니다.
2.2 병가
연간 최대 5일의 유급 병가.
제3장: 복리후생
3.1 복지 포인트
정규직 대상으로 지급합니다."""


def test_empty_text_returns_no_chunks():
    assert chunk_text("", chunk_size=100, overlap=10) == []
    assert chunk_text("   \n  ", chunk_size=100, overlap=10) == []


def test_chunks_respect_size_limit():
    text = "\n".join(f"line {i}" for i in range(50))
    chunks = chunk_text(text, chunk_size=40, overlap=10)
    assert chunks
    assert all(len(c) <= 40 for c in chunks)


def test_consecutive_chunks_overlap():
    text = "\n".join(f"sentence number {i}" for i in range(30))
    chunks = chunk_text(text, chunk_size=50, overlap=15)
    assert len(chunks) >= 2
    # The tail of one chunk should reappear at the head of the next.
    tail = chunks[0][-15:]
    assert tail in chunks[1]


def test_long_line_is_hard_split():
    text = "x" * 250
    chunks = chunk_text(text, chunk_size=100, overlap=0)
    assert all(len(c) <= 100 for c in chunks)
    assert "".join(chunks) == text


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=10, overlap=10)


def test_chunk_document_labels_sections_with_chapter_and_section():
    chunks = chunk_document(MANUAL, chunk_size=200, overlap=0)
    annual = next(c for c in chunks if "연차가 발생" in c.text)
    assert annual.section.startswith("제2장")
    assert "2.1 연차 휴가" in annual.section


def test_chunk_document_without_headings_uses_empty_label():
    chunks = chunk_document("그냥 문장 하나.\n또 다른 문장.", chunk_size=200, overlap=0)
    assert chunks
    assert all(c.section == "" for c in chunks)


def test_chunk_document_respects_size_within_section():
    body = "제1장: 근태\n" + "\n".join(f"규정 {i}" for i in range(40))
    chunks = chunk_document(body, chunk_size=40, overlap=10)
    assert all(len(c.text) <= 40 for c in chunks)
    assert all(c.section.startswith("제1장") for c in chunks)
