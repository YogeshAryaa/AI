from app.memory.session_manager import InMemoryStore, SessionManager, build_store


def test_isolation_between_sessions_and_tenants():
    m = SessionManager(InMemoryStore())
    a = m.get_or_create("t1", "s1"); a.current_topic = "secret"; m.save(a)
    assert m.get("t1", "s2") is None
    assert m.get("t2", "s1") is None
    assert m.get("t1", "s1").current_topic == "secret"


def test_delete_and_limits():
    m = SessionManager(InMemoryStore(), max_turns=2)
    s = m.get_or_create(None, "s"); s.recent_turns = [{"role": "user", "text": str(i)} for i in range(20)]; m.save(s)
    assert len(m.get(None, "s").recent_turns) == 4
    assert m.delete(None, "s") and m.get(None, "s") is None


def test_ttl_expiry():
    st = InMemoryStore(); st.set("k", "v", ttl=-1)
    assert st.get("k") is None


def test_redis_unavailable_falls_back():
    assert build_store("redis://127.0.0.1:1/0").name == "memory"
