import json

from app.learning.approval import set_status
from app.learning.pii_filter import redact
from app.learning.training_export import export_approved
from tests.conftest import H, ask, chunk


def test_pii_redaction():
    t, found = redact("mail me at a.b@x.com or call +91 98765 43210, PAN ABCDE1234F")
    assert "a.b@x.com" not in t and "98765" not in t and "ABCDE1234F" not in t and len(found) >= 3


def test_feedback_pipeline_requires_approval(client, pipeline, tmp_path):   # acceptance test 7
    r = ask(client, "fb1", "What were October sales?", [chunk("c1", "October sales were INR 15 lakh.")])
    body = {"turn_id": r["turn_id"], "session_id": "fb1", "rating": 2,
            "corrected_answer": "October sales were INR 15 lakh. Contact john@example.com", "follow_up_query": "Compare with November"}
    fb = client.post("/v1/feedback", json={**body, "verification_score": 1.0}, headers=H).json()   # client score ignored
    assert fb["accepted"] and fb["pii_filtered"] and fb["approval_status"] == "pending" and not fb["training_eligible"]
    out = export_approved(pipeline.feedback, tmp_path)
    assert out["count"] == 0                                    # pending items never reach training data
    assert set_status(pipeline.feedback, fb["feedback_id"], "approved", "tester")
    out = export_approved(pipeline.feedback, tmp_path)
    rows = [json.loads(l) for l in (tmp_path / out["file"]).read_text(encoding="utf-8").splitlines()]
    assert out["count"] == 1 and "john@example.com" not in rows[0]["target_answer"]


def test_unsupported_correction_cannot_be_approved(client, pipeline):
    r = ask(client, "fb2", "What were October sales?", [chunk("c1", "October sales were INR 15 lakh.")])
    fb = client.post("/v1/feedback", json={"turn_id": r["turn_id"], "session_id": "fb2", "rating": 1,
                                           "corrected_answer": "October sales were INR 99 lakh."}, headers=H).json()
    assert any("not_in_verified_evidence" in n for n in fb["quality_notes"])
    try:
        set_status(pipeline.feedback, fb["feedback_id"], "approved")
        assert False, "should be refused"
    except ValueError:
        pass


def test_feedback_for_other_session_rejected(client):
    r = ask(client, "fb3", "What were October sales?", [chunk("c1", "October sales were INR 15 lakh.")])
    x = client.post("/v1/feedback", json={"turn_id": r["turn_id"], "session_id": "someone-else", "rating": 5}, headers=H)
    assert x.status_code == 404
