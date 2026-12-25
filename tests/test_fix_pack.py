import sys, io, types
sys.path.insert(0, "src")
import pytest
from pypdf import PdfReader
from copilot.text_utils import strip_citations, renumber_citations, normalize_url, clean_llm_text, pdf_safe
from copilot.llm_resilience import chat_once, complete_full, LLMUnavailable, _join
from copilot.skill_match import analyze, build_vocab, normalize
from copilot.resume_parse import parse_resume, extract_contacts, extract_pdf_links
from copilot.tailor import tailor_resume, validate_rewrite, split_batches
from copilot.pdf_export import build_resume_pdf

# ---------- fakes ----------
class Err(Exception):
    def __init__(self, status): self.status_code = status; super().__init__(f"HTTP {status}")

def make_client(script):
    """script: list of str | Exception | (str, finish_reason). Consumed in order; last repeats."""
    calls = {"n": 0}
    def create(**kw):
        i = min(calls["n"], len(script) - 1); calls["n"] += 1
        item = script[i]
        if isinstance(item, Exception): raise item
        text, fin = item if isinstance(item, tuple) else (item, "stop")
        msg = types.SimpleNamespace(content=text)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason=fin)])
    c = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
    c.calls = calls
    return c

# ---------- citations ----------
def test_strip_citations():
    t = "Strong fit [doc_a93561486cf5_c006, doc_b1234abcd_c002] for the role. Also [doc_a935614"
    out = strip_citations(t)
    assert "doc_" not in out and out.startswith("Strong fit for the role.")

def test_renumber_citations():
    t = "Python is key [doc_a1_c001, doc_b2_c003]. MLflow too [doc_a1_c001]."
    out, srcs = renumber_citations(t, {"doc_a1_c001": {}, "doc_b2_c003": {}})
    assert "[1][2]" in out and out.count("[1]") == 2 and srcs == [(1, "doc_a1_c001"), (2, "doc_b2_c003")]

def test_markdown_clean_runs_before_return():
    assert clean_llm_text("**Hi** `x`\n## Title") == "Hi x\nTitle"

def test_urls():
    assert normalize_url(" https:// github.com/nafiya0 ", "github") == "https://github.com/nafiya0"
    assert normalize_url("nafiya0", "github") == "https://github.com/nafiya0"
    assert normalize_url("in/some-one", "linkedin") == "https://linkedin.com/in/some-one"
    assert normalize_url("javascript:alert(1)") is None
    assert normalize_url("evil.com/x", "github") is None

# ---------- LLM wrapper ----------
def test_retry_on_503_then_success():
    c = make_client([Err(503), Err(503), "hello"])
    r = chat_once(c, model="m", messages=[], sleep=lambda s: None)
    assert r.text == "hello" and c.calls["n"] == 3

def test_non_retryable_raises_immediately():
    c = make_client([Err(400)])
    with pytest.raises(Err): chat_once(c, model="m", messages=[], sleep=lambda s: None)
    assert c.calls["n"] == 1

def test_all_fail_raises_unavailable():
    with pytest.raises(LLMUnavailable):
        chat_once(make_client([Err(503)]), model="m", messages=[], max_retries=2, sleep=lambda s: None)

def test_continuation_on_length():
    c = make_client([("PART ONE of the resume that was cut off mid-", "length"), ("sentence and then it ends.", "stop")])
    r = complete_full(c, model="m", messages=[], sleep=lambda s: None)
    assert r.continuations == 1 and "mid-" in r.text and r.text.endswith("ends.") and not r.truncated

def test_join_removes_overlap():
    assert _join("alpha beta gamma delta epsilon", "gamma delta epsilon zeta") == "alpha beta gamma delta epsilon zeta"

# ---------- skills ----------
JD = """Agent and Analytics Engineer. Requirements: Databricks, Claude, Agent Bricks, Model Serving,
Databricks AI Search, MCP, AI Dev Kit, Databricks SQL, Metric Views, AI/BI Dashboards, Genie Agents,
SQL Warehouses, MLflow, LLM-as-Judge, Golden Datasets, Production Monitoring, Pharma Commercial KPIs.
Strong Python and Go (golang) skills. We are looking to go ahead quickly."""
RESUME = """Built RAG pipelines with Python and vector search. Tracked experiments in MLflow.
Deployed models as REST endpoints; added monitoring of model drift in production. Used Power BI dashboards."""

def test_every_jd_term_is_classified_and_niche_terms_not_dropped():
    rep = analyze(RESUME, JD, build_vocab(["Python", "MLflow", "SQL", "Go"]))
    names = {r.norm for r in rep.results}
    for must in ["databricks", "claude", "agent bricks", "model serving", "databricks ai search", "mcp",
                 "ai dev kit", "databricks sql", "metric views", "ai bi dashboards", "genie agents",
                 "sql warehouses", "mlflow", "llm as judge", "golden datasets", "production monitoring",
                 "pharma commercial kpis"]:
        assert must in names, f"dropped: {must}"
    s = rep.summary(); assert s["have"] + s["related"] + s["missing"] == s["total"]
    by = {r.norm: r for r in rep.results}
    assert by["mlflow"].status == "have"
    assert by["databricks"].status == "missing" and by["claude"].status == "missing"
    assert by["production monitoring"].status in ("related", "have")
    assert by["python"].status == "have"

def test_ambiguous_go_and_normalisation():
    rep = analyze("I love python", "We go ahead with this algorithm. Python needed.", build_vocab(["Go", "Python"]))
    assert "go" not in {r.norm for r in rep.results}
    assert normalize("AI/BI") == "ai bi" and normalize("LLM-as-Judge") == "llm as judge"
    rep2 = analyze("Backend in Go", "Experience with Go (golang) services", build_vocab(["Go"]))
    assert {r.norm: r.status for r in rep2.results}.get("go") == "have"

# ---------- parsing ----------
RESUME_FULL = """Nafiya A
nafiya@example.com | +91 98765 43210 | LinkedIn | GitHub

SUMMARY
AI student building RAG apps.

EDUCATION
B.Tech Computer Science, 2026

EXPERIENCE
Data Intern, Acme (2025)
- Built dashboards used by 12 analysts
- Tracked experiments in MLflow

PROJECTS
Energy Consumption Anomaly Detection System (2026)
- Detected anomalies with Python and Isolation Forest
- Reduced false alerts by 20%

TECHNICAL
SKILLS
Languages: SQL, Python
Tools: Git, MLflow

SOFT SKILLS
Teamwork, communication
"""

def test_parse_merges_split_technical_skills_heading():
    p = parse_resume(RESUME_FULL)
    keys = [s.key for s in p.sections]
    assert keys == ["summary", "education", "experience", "projects", "technical_skills", "soft_skills"]
    assert p.sections[4].title == "TECHNICAL SKILLS" and "Languages" in p.sections[4].body

# ---------- tailoring ----------
GOOD = "- Built dashboards used by 12 analysts\n- Tracked experiments in MLflow for model monitoring"

def test_tailor_keeps_all_sections_and_falls_back_on_fabrication():
    class Router:
        def __init__(s): s.chat = s; s.completions = s
        def create(s, **kw):
            sysmsg = kw["messages"][0]["content"] + kw["messages"][1]["content"]
            if "SECTION: EXPERIENCE" in sysmsg:      # fabricate a number + forbidden skill
                out = "Data Intern, Acme (2025)\n- Built Databricks dashboards used by 500 analysts\n- Tracked experiments in MLflow"
            elif "SECTION: PROJECTS" in sysmsg:      # truncated / dropped bullet
                out = "Energy Consumption Anomaly Detection System (2026)"
            else:
                out = "AI student building RAG apps with MLflow-based monitoring."
            msg = types.SimpleNamespace(content=out)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")])
    res = tailor_resume(RESUME_FULL, JD, Router(), "m", vocab=build_vocab(["Python", "MLflow", "SQL"]))
    txt = res.to_text()
    for must in ["SUMMARY", "EDUCATION", "EXPERIENCE", "PROJECTS", "TECHNICAL SKILLS", "SOFT SKILLS",
                 "Reduced false alerts by 20%", "used by 12 analysts", "Teamwork"]:
        assert must in txt, must
    assert "500 analysts" not in txt and "Databricks dashboards" not in txt
    assert any(w.startswith("EXPERIENCE") and "kept original" in w for w in res.warnings)
    assert any("Not added" in w for w in res.warnings)

def test_validate_rewrite_rules():
    o = "- Reduced errors by 20%\n- Used Python"
    assert validate_rewrite(o, o, ["databricks"]) is None
    assert "invented" in validate_rewrite(o, "- Reduced errors by 35%\n- Used Python", [])
    assert "bullets" in validate_rewrite(o, "- Reduced errors by 20%  and more words here to pad the length ok", [])

def test_split_batches_small_calls():
    body = "\n".join(f"Role {i}\n- did {'x'*400}\n- did y" for i in range(12))
    assert len(split_batches(body, 2000)) > 1

# ---------- PDF links ----------
def test_pdf_has_clickable_links_and_roundtrips_contacts():
    p = parse_resume(RESUME_FULL)
    buf = build_resume_pdf(p.header, p.sections, linkedin_url="linkedin.com/in/nafiya",
                           github_url=" https:// github.com/nafiya0 ")
    data = buf.getvalue()
    uris = extract_pdf_links(data)
    assert "https://linkedin.com/in/nafiya" in uris and "https://github.com/nafiya0" in uris
    assert any(u.startswith("mailto:") for u in uris)
    text = "\n".join(pg.extract_text() for pg in PdfReader(io.BytesIO(data)).pages)
    assert "TECHNICAL SKILLS" in text and "Reduced false alerts by 20%" in text
    c = extract_contacts("x", uris)
    assert "linkedin.com/in/nafiya" in c["linkedin"] and "github.com/nafiya0" in c["github"]

def test_pdf_survives_hostile_and_unicode_text():
    from copilot.resume_parse import Section
    s = [Section("summary", "SUMMARY", ["R&D <script>alert(1)</script> \u2192 ML \u2014 done"])]
    assert build_resume_pdf(["Name"], s).getvalue().startswith(b"%PDF")