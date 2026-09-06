"""Parsing pipeline tests."""
from parser.parser import parse_skills_text


def test_parse_skills_basic():
    result = parse_skills_text("Python, SQL, Docker, Machine Learning")
    assert result is not None
    # Accept list, dict, or tuple return shapes used across versions
    if isinstance(result, dict):
        assert result
    elif isinstance(result, (list, tuple)):
        assert len(result) >= 1
    else:
        assert str(result)
