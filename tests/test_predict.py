"""Integration tests — prediction pipeline."""
import pytest
from ml.predict import predict_career, get_metrics


def test_predict_returns_career():
    r = predict_career(
        skills="Python, SQL, Machine Learning, Pandas",
        degree="B.Tech",
        experience=1.0,
        top_k=5,
    )
    assert "predicted_career" in r
    assert r["predicted_career"]
    assert "confidence" in r
    assert "top_careers" in r
    assert len(r["top_careers"]) >= 1


def test_top_k_length():
    r = predict_career(skills="Java, Spring Boot, SQL", degree="B.Tech", experience=2, top_k=3)
    assert len(r["top_careers"]) <= 3


def test_user_skills_parsed():
    r = predict_career(skills="Python, Docker, AWS", degree="B.Tech", experience=0, top_k=5)
    skills = r.get("user_skills") or []
    assert isinstance(skills, list)
    assert len(skills) >= 1


def test_metrics_loadable():
    m = get_metrics()
    assert isinstance(m, dict)
