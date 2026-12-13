import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
_tmp = tempfile.mkdtemp(prefix="nlpnlg_test_")
os.environ["SERVICE_API_KEY"] = "test-key"
os.environ["AUTH_DISABLED"] = "false"
os.environ["FEEDBACK_DB"] = os.path.join(_tmp, "fb.db")
os.environ["DATA_DIR"] = os.path.join(_tmp, "data")
os.environ["REDIS_URL"] = ""
os.environ["LOG_LEVEL"] = "WARNING"
os.makedirs(os.path.join(_tmp, "data", "feedback"), exist_ok=True)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402
from app.pipeline import Pipeline  # noqa: E402

H = {"X-API-Key": "test-key"}


def chunk(cid, text, src="sales-report.pdf", page=2):
    return {"chunk_id": cid, "text": text, "source_id": src, "page": page, "metadata": {}}


@pytest.fixture(scope="session")
def pipeline():
    return Pipeline()


@pytest.fixture()
def client(pipeline):
    with TestClient(create_app(pipeline)) as c:
        yield c


def ask(client, sid, q, chunks, **kw):
    body = {"session_id": sid, "query": q, "retrieved_chunks": chunks, **kw}
    r = client.post("/v1/generate-answer", json=body, headers=H)
    assert r.status_code == 200, r.text
    return r.json()
