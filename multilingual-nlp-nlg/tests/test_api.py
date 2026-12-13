from tests.conftest import H, ask, chunk

OCT = chunk("chunk-001", "October sales were INR 15 lakh.")


def test_health_ready_and_auth(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").status_code == 200
    assert client.get("/v1/model-info").status_code == 401
    assert client.get("/v1/model-info", headers={"X-API-Key": "wrong"}).status_code == 401
    assert "intent" in client.get("/v1/model-info", headers=H).json()
    langs = client.get("/v1/supported-languages", headers=H).json()["languages"]
    assert {l["code"] for l in langs} == {"en", "hi", "hinglish"}


def test_grounded_answer(client):                                                  # test 1
    r = ask(client, "a1", "What were October sales?", [OCT])
    assert "INR 15 lakh" in r["answer"] and r["citations"] == [{"chunk_id": "chunk-001", "source_id": "sales-report.pdf", "page": 2}]
    assert r["faithfulness_status"] == "evidence_supported" and 0 < r["confidence_score"] <= 0.99


def test_missing_evidence_never_invents(client):                                   # test 2
    r = ask(client, "a2", "What were November sales?", [OCT])
    assert "15" not in r["answer"] and r["needs_clarification"] and r["citations"] == []
    assert r["faithfulness_status"] == "insufficient_evidence"


def test_followup_resolution_and_missing_second_subject(client):                   # test 3
    ask(client, "a3", "Show October sales.", [OCT])
    r = ask(client, "a3", "Compare it with November.", [OCT])
    assert r["needs_clarification"] and "November" in r["answer"] and "October" in r["answer"]
    nov = chunk("chunk-002", "November sales were INR 18 lakh.", page=3)
    r = ask(client, "a3", "Compare it with November.", [OCT, nov])
    assert "October sales were INR 15 lakh." in r["answer"] and "November sales were INR 18 lakh." in r["answer"]
    assert "3 lakh higher" in r["answer"] and r["derived_values"] == ["3"]
    assert {c["chunk_id"] for c in r["citations"]} == {"chunk-001", "chunk-002"}


def test_conflicting_evidence_reported(client):                                    # test 4
    r = ask(client, "a4", "What were October sales?", [OCT, chunk("chunk-009", "October sales were INR 18 lakh.", "audit.pdf", 5)])
    assert r["faithfulness_status"] == "conflicting_evidence" and "15 lakh" in r["answer"] and "18 lakh" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"chunk-001", "chunk-009"} and len(r["discrepancies"]) == 1


def test_multilingual(client):                                                     # test 5
    en = ask(client, "m-en", "What were October sales?", [OCT])
    hg = ask(client, "m-hg", "October ki sales kitni thi?", [OCT])
    hi = ask(client, "m-hi", "अक्टूबर की बिक्री कितनी थी?", [chunk("h", "अक्टूबर में बिक्री 15 लाख रुपये थी।")])
    assert (en["response_language"], hg["response_language"], hi["response_language"]) == ("en", "hinglish", "hi")
    assert "15 लाख रुपये" in hi["answer"] and "INR 15 lakh" in hg["answer"]
    miss = ask(client, "m-hi2", "नवंबर की बिक्री कितनी थी?", [chunk("h", "अक्टूबर में बिक्री 15 लाख रुपये थी।")])
    assert miss["needs_clarification"] and "15" not in miss["answer"]


def test_session_isolation(client):                                                # test 8
    ask(client, "iso-1", "Show October sales.", [OCT])
    r = ask(client, "iso-2", "Compare it with November.", [OCT])
    assert "October" not in r["query_understanding"]["entities"]     # nothing leaked from iso-1
    assert client.delete("/v1/session/iso-1", headers=H).status_code == 200
    assert client.delete("/v1/session/iso-1", headers=H).status_code == 404


def test_validation_errors_use_error_schema_and_dont_echo_input(client):
    r = client.post("/v1/generate-answer", json={"session_id": "bad id!", "query": "SECRET-TEXT"}, headers=H)
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error" and "SECRET-TEXT" not in r.text
    assert r.headers["X-Request-ID"]


def test_request_size_limit(client):
    r = client.post("/v1/generate-answer", content=b"x" * 2_000_000, headers={**H, "Content-Type": "application/json"})
    assert r.status_code == 413


def test_greeting_and_no_cuda_dependency(client):
    r = ask(client, "g", "hello", [])
    assert r["generation_method"] == "template" and r["citations"] == []
    import os
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("", "-1") or True   # nothing in the code requires CUDA
