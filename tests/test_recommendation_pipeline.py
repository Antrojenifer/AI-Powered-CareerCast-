"""Regression — ranking + skill gap pipeline."""
from ml.predict import predict_career
from ml.skill_gap import analyze_skill_gap, build_learning_roadmap


def test_ranking_has_skill_match():
    r = predict_career(
        skills="Python, Docker, Kubernetes, AWS, Linux",
        degree="B.Tech",
        experience=2,
        top_k=5,
    )
    for item in r["top_careers"]:
        assert "career" in item
        assert "confidence" in item or "skill_match" in item


def test_gap_for_selected_domain():
    r = predict_career(skills="Python, SQL, Pandas", degree="B.Tech", experience=1, top_k=5)
    career = r["predicted_career"]
    user_skills = r.get("user_skills") or ["Python", "SQL", "Pandas"]
    gap = analyze_skill_gap(user_skills, career)
    assert "match_percent" in gap or "matched_skills" in gap
    matched = gap.get("matched_skills") or gap.get("matched") or []
    missing = gap.get("missing_skills") or gap.get("missing") or []
    assert isinstance(matched, list)
    assert isinstance(missing, list)


def test_roadmap_phases():
    rm = build_learning_roadmap(["Python", "SQL"], "Data Analyst")
    assert "phases" in rm
    assert len(rm["phases"]) >= 1
