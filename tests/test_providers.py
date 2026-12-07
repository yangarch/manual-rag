import numpy as np

from app.providers.mock import MockEmbeddingProvider, MockLLMProvider


def _cos(a, b):
    return float(np.dot(a, b))


def test_embedding_dim_matches():
    provider = MockEmbeddingProvider(dim=128)
    (vector,) = provider.embed(["hello"])
    assert len(vector) == 128


def test_embedding_is_deterministic():
    provider = MockEmbeddingProvider(dim=64)
    first = provider.embed(["같은 문장"])[0]
    second = provider.embed(["같은 문장"])[0]
    assert first == second


def test_embedding_is_normalized():
    provider = MockEmbeddingProvider(dim=64)
    (vector,) = provider.embed(["연차 휴가 규정"])
    assert abs(np.linalg.norm(vector) - 1.0) < 1e-6


def test_lexically_similar_texts_are_closer():
    provider = MockEmbeddingProvider(dim=512)
    query = provider.embed(["신규 입사자 연차는 며칠인가요"])[0]
    similar = provider.embed(["연차 개수 알려줘"])[0]
    unrelated = provider.embed(["재택근무 신청 방법"])[0]
    assert _cos(query, similar) > _cos(query, unrelated)


def test_mock_llm_references_context():
    llm = MockLLMProvider()
    answer = llm.generate(
        [
            {"role": "system", "content": "연차는 1개월 만근 시 1일 발생"},
            {"role": "user", "content": "연차 며칠?"},
        ]
    )
    assert "연차 며칠?" in answer
    assert "1개월 만근" in answer


def test_mock_llm_stream_matches_full_answer():
    llm = MockLLMProvider()
    messages = [
        {"role": "system", "content": "연차는 1개월 만근 시 1일 발생"},
        {"role": "user", "content": "연차 며칠?"},
    ]
    streamed = "".join(llm.generate_stream(messages))
    assert streamed.strip() == llm.generate(messages).strip()
