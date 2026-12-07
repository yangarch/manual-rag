from app.services.cache import SemanticCache


def test_returns_value_and_similarity_above_threshold():
    cache = SemanticCache(ttl_seconds=300, threshold=0.9)
    cache.set("s1", [1.0, 0.0], {"answer": "a"})
    # cos([0.98, 0.2], [1,0]) ~= 0.98 >= 0.9
    hit = cache.get("s1", [0.98, 0.2])
    assert hit is not None
    value, similarity = hit
    assert value == {"answer": "a"}
    assert similarity >= 0.9


def test_returns_none_below_threshold():
    cache = SemanticCache(ttl_seconds=300, threshold=0.9)
    cache.set("s1", [1.0, 0.0], {"answer": "a"})
    assert cache.get("s1", [0.5, 0.87]) is None


def test_is_session_scoped():
    cache = SemanticCache(ttl_seconds=300, threshold=0.9)
    cache.set("s1", [1.0, 0.0], {"answer": "a"})
    assert cache.get("s2", [1.0, 0.0]) is None


def test_expired_entry_is_not_returned():
    cache = SemanticCache(ttl_seconds=-1, threshold=0.9)
    cache.set("s1", [1.0, 0.0], {"answer": "a"})
    assert cache.get("s1", [1.0, 0.0]) is None
