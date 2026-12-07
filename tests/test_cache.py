from app.services.cache import ResponseCache


def test_make_key_normalizes_question_and_session():
    assert ResponseCache.make_key("s1", "  연차 며칠? ") == ResponseCache.make_key(
        "s1", "연차 며칠?"
    )
    assert ResponseCache.make_key("s1", "Hello") == ResponseCache.make_key("s1", "hello")
    assert ResponseCache.make_key("s1", "q") != ResponseCache.make_key("s2", "q")


def test_set_and_get_hit():
    cache = ResponseCache(ttl_seconds=300)
    key = ResponseCache.make_key("s1", "q")
    cache.set(key, {"answer": "a"})
    assert cache.get(key) == {"answer": "a"}


def test_get_miss_returns_none():
    cache = ResponseCache(ttl_seconds=300)
    assert cache.get("absent") is None


def test_expired_entry_is_evicted():
    cache = ResponseCache(ttl_seconds=-1)  # already expired on insert
    key = ResponseCache.make_key("s1", "q")
    cache.set(key, {"answer": "a"})
    assert cache.get(key) is None
