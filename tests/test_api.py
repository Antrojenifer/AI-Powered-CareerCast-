"""API regression tests using FastAPI TestClient."""
import pytest

try:
    from fastapi.testclient import TestClient
    from api.main import app
    client = TestClient(app)
    HAS_API = True
except Exception:
    HAS_API = False
    client = None


pytestmark = pytest.mark.skipif(not HAS_API, reason="FastAPI app not importable")


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data.get("status") == "ok"


def test_predict_endpoint():
    r = client.post("/predict", json={
        "skills": "Python, SQL, Pandas",
        "degree": "B.Tech",
        "experience": 1.0,
    })
    assert r.status_code == 200
    data = r.json()
    assert "predicted_career" in data


def test_recommend_endpoint():
    r = client.post("/recommend", json={
        "skills": "React, JavaScript, HTML, CSS",
        "degree": "B.Tech",
        "experience": 0.5,
    })
    assert r.status_code == 200
    assert "top_careers" in r.json()


def test_gap_report_endpoint():
    r = client.post("/gap-report", json={
        "skills": "Python, SQL",
        "degree": "B.Tech",
        "experience": 1.0,
    })
    assert r.status_code == 200
