"""Parsing pipeline tests."""
from parser.parser import parse_skills_text
from parser import parser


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



def test_java_does_not_match_javascript(monkeypatch):
    monkeypatch.setattr(
        parser,
        "KNOWN_SKILLS",
        ["java", "javascript"]
    )

    assert parser.parse_skills_text("Java") == ["Java"]
    assert parser.parse_skills_text("JavaScript") == ["Javascript"]


def test_script_does_not_match_javascript(monkeypatch):
    monkeypatch.setattr(
        parser,
        "KNOWN_SKILLS",
        ["javascript"]
    )

    assert parser.parse_skills_text("script") == ["Script"]


def test_multiple_skills(monkeypatch):
    monkeypatch.setattr(
        parser,
        "KNOWN_SKILLS",
        ["java", "javascript", "python"]
    )

    result = parser.parse_skills_text("Java, JavaScript, Python")

    assert result == ["Java", "Javascript", "Python"]


def test_skill_aliases(monkeypatch):
    monkeypatch.setattr(
        parser,
        "KNOWN_SKILLS",
        ["javascript", "python"]
    )

    result = parser.parse_skills_text("JS, Py")

    assert result == ["Javascript", "Python"]


def test_unknown_skill_is_preserved(monkeypatch):
    monkeypatch.setattr(parser, "KNOWN_SKILLS", ["python"])

    assert parser.parse_skills_text("Rust") == ["Rust"]


def test_duplicate_skills_are_removed(monkeypatch):
    monkeypatch.setattr(parser, "KNOWN_SKILLS", ["java"])

    assert parser.parse_skills_text("Java, java") == ["Java"]
