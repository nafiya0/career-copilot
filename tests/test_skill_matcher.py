from copilot.ingest.skill_matcher import extract_skills, load_skills


def test_load_skills_has_expected_entries():
    skills = load_skills()
    names = {s.canonical for s in skills}
    assert {"Python", "C", "Go", "R", "SQL", "FastAPI", "ChromaDB", "BM25"}.issubset(names)


def test_ambiguous_tokens_do_not_false_match_words():
    text = "We are going to build a modern architecture for our career platform."
    found = extract_skills(text)
    assert "Go" not in found
    assert "R" not in found
    assert "C" not in found


def test_ambiguous_tokens_match_when_standalone():
    text = "Experience with Python, Go, R, and C in backend and data pipelines."
    found = extract_skills(text)
    assert found == ["C", "Go", "Python", "R"]


def test_context_gating_for_ambiguous_skills():
    casual_text = "Let us go and see how the rest of the team reviews work."
    assert extract_skills(casual_text, require_context_for_ambiguous=True) == []

    tech_text = "Strong backend experience with Go concurrency and microservice design."
    assert extract_skills(tech_text, require_context_for_ambiguous=True) == ["Go"]