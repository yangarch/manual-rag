from app.services.sessions import SessionStore


def _store(tmp_path):
    return SessionStore(str(tmp_path / "sessions.db"))


def test_history_is_returned_in_chronological_order(tmp_path):
    store = _store(tmp_path)
    store.add_message("s1", "user", "첫 질문")
    store.add_message("s1", "assistant", "첫 답변")
    store.add_message("s1", "user", "두 번째 질문")

    history = store.get_history("s1", limit=10)
    assert [m["content"] for m in history] == ["첫 질문", "첫 답변", "두 번째 질문"]


def test_limit_returns_most_recent_in_order(tmp_path):
    store = _store(tmp_path)
    for i in range(5):
        store.add_message("s1", "user", f"q{i}")

    history = store.get_history("s1", limit=2)
    assert [m["content"] for m in history] == ["q3", "q4"]


def test_sessions_are_isolated(tmp_path):
    store = _store(tmp_path)
    store.add_message("s1", "user", "s1 message")
    store.add_message("s2", "user", "s2 message")

    assert [m["content"] for m in store.get_history("s1", 10)] == ["s1 message"]
    assert [m["content"] for m in store.get_history("s2", 10)] == ["s2 message"]
