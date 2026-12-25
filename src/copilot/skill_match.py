"""Deterministic + semantic skill matcher.
Every JD term ends in exactly one bucket: have / related / missing. Nothing is silently dropped."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache

# ---------- normalisation ----------
def normalize(s: str) -> str:
    s = (s or "").lower().replace("&", " and ")
    s = re.sub(r"[\u2010-\u2015]", "-", s)
    s = re.sub(r"(?<=[a-z0-9])[/\\_\-](?=[a-z0-9])", " ", s)   # ai/bi, llm-as-judge, metric_views
    s = re.sub(r"[^a-z0-9+#.\s]", " ", s)                       # keep + # . for c++, c#, .net, node.js
    s = re.sub(r"(?<![a-z0-9])\.(?![a-z0-9])", " ", s)
    s = re.sub(r"(?<=[a-z0-9])\.+(?=\s|$)", "", s)               # sentence-final periods: "python." -> "python"
    return re.sub(r"\s+", " ", s).strip()


@lru_cache(maxsize=4096)
def _rx(norm_phrase: str) -> re.Pattern:
    body = re.escape(norm_phrase).replace(r"\ ", r"\s+")
    plural = "(?:s|es)?" if len(norm_phrase) >= 4 else ""
    return re.compile(rf"(?<![a-z0-9+#.]){body}{plural}(?![a-z0-9+#])(?!\.[a-z0-9])")


# Short/ambiguous names: need original capitalisation AND a context word.
AMBIGUOUS = {
    "go": (r"\bGo\b", r"golang|goroutine|backend|microservice|programming language"),
    "r": (r"\bR\b(?!&)", r"ggplot|tidyverse|statistic|cran|shiny|programming language|data analysis"),
    "c": (r"\bC\b(?![+#])", r"embedded|c\+\+|compiler|systems programming|programming language"),
}


def _present(raw: str, norm: str, phrase_norm: str):
    if phrase_norm in AMBIGUOUS:
        cap, ctx = AMBIGUOUS[phrase_norm]
        m = re.search(cap, raw)
        return m if (m and re.search(ctx, raw, re.I)) else None
    return _rx(phrase_norm).search(norm)


# ---------- master keywords across all target roles ----------
# Covers:
# - AI / GenAI / LLM / Agentic (AI Engineer, Junior/Associate AI Engineer, AI Developer,
#   Generative AI Engineer, Junior GenAI Developer, LLM/AI Application Developer,
#   AI Solutions Developer, AI/ML Developer)
# - ML / Data Science / R&D (ML Engineer, Junior ML Engineer, ML Developer, ML Associate,
#   Data Scientist, Junior/Associate Data Scientist, Data Science Associate, R&D Engineer)
# - Data / BI / Analytics (Data Analyst, Junior Data Analyst, BI Analyst,
#   Analytics Engineer, Technical Analyst)
# - Python / Software / Automation / Graduate (Python Developer, Junior Python Developer,
#   Python Automation Engineer, Software/Graduate/Associate/Junior Software Engineer,
#   Application Developer, Backend Developer (Python), Intelligent Automation Developer,
#   Graduate Trainee Engineer)
ROLE_KEYWORDS: list[str] = [
    # Core languages, CS & software engineering
    "python", "sql", "c", "c++", "c#", "java", "javascript", "typescript", "html", "css",
    "oop", "object-oriented programming", "dsa", "data structures", "algorithms",
    "dbms", "database", "operating systems", "computer networks", "system design",
    "software development", "application development", "backend development", "api",
    "rest api", "fastapi", "flask", "django", "microservices", "unit testing",
    "testing", "debugging", "code review", "version control", "git", "github",
    "vs code", "docker", "linux", "ci/cd", "automation", "scripting", "ai automation",
    "intelligent automation", "workflow automation",

    # AI, GenAI, LLMs, Agents & Evaluation
    "artificial intelligence", "generative ai", "genai", "llm", "large language model",
    "language model", "llm integration", "ai agents", "multi-agent systems",
    "multi agent", "agentic workflows", "rag", "retrieval-augmented generation",
    "prompt engineering", "prompts", "structured output", "structured data",
    "tool calling", "function calling", "embeddings", "vector search", "vector database",
    "eval sets", "llm evaluation", "model evaluation", "evaluating model performance",
    "hard checks", "guardrails", "validation", "schema validation", "json",
    "coding agents", "claude", "claude code", "codex", "gemini api", "openai api",
    "anthropic", "langchain", "langgraph", "llamaindex", "hugging face", "streamlit",
    "jupyter notebook",

    # ML, Data Science & R&D
    "machine learning", "supervised learning", "unsupervised learning", "deep learning",
    "predictive modelling", "predictive analytics", "statistical analysis", "statistics",
    "feature engineering", "data preprocessing", "data cleaning", "exploratory data analysis",
    "eda", "anomaly detection", "time-series analysis", "forecasting", "cross-validation",
    "hyperparameter tuning", "experimentation", "a/b testing", "nlp", "natural language processing",
    "computer vision", "scikit-learn", "pandas", "numpy", "matplotlib", "seaborn",
    "pytorch", "tensorflow", "research and development", "r&d",

    # Data, BI & Analytics Engineering
    "data analysis", "data analytics", "business intelligence", "analytics engineer",
    "technical analyst", "data visualization", "dashboards", "reporting", "kpi",
    "metrics", "data modeling", "etl", "elt", "data pipeline", "messy input",
    "data quality", "root cause analysis", "excel", "power bi", "tableau", "looker",
    "dbt", "snowflake", "bigquery", "redshift", "airflow", "databricks", "model serving",

    # Communication, ownership & collaboration
    "analytical thinking", "problem solving", "communication", "teamwork", "adaptability",
    "cross-functional", "stakeholder communication", "documentation",
]


# ---------- vocab ----------
# synonyms => treated as HAVE ; related => treated as RELATED (never claimed as direct experience)
SEED_SYNONYMS = {
    "mcp": ["model context protocol"],
    "ci cd": ["cicd", "continuous integration", "continuous deployment"],
    "llm as judge": ["llm judge", "model graded evaluation"],
    "golang": ["go lang"],
    "node.js": ["nodejs", "node js"],
    "c#": ["csharp"],
    ".net": ["dotnet"],
    "ai bi dashboards": ["aibi dashboards", "ai bi dashboard"],
    "llm": ["large language model", "language model", "llms"],
    "large language model": ["llm", "language model"],
    "language model": ["llm", "large language model"],
    "generative ai": ["genai", "generative artificial intelligence"],
    "multi-agent systems": ["multi agent", "7-agent", "multi-agent"],
    "data cleaning": ["data cleansing"],
    "exploratory data analysis": ["eda"],
    "predictive modelling": ["predictive modeling"],
    "time-series analysis": ["time series analysis", "time-series forecasting", "time series forecasting"],
    "version control": ["git", "github"],
    "object-oriented programming": ["oop"],
    "data structures": ["dsa"],
    "natural language processing": ["nlp"],
    "ai automation": ["intelligent automation", "automated workflow"],
}

SEED_RELATED = {
    "golden datasets": ["golden dataset", "ground truth dataset", "benchmark dataset", "evaluation dataset"],
    "eval sets": ["model evaluation", "evaluating model performance", "evaluation", "llm evaluation", "testing", "validation"],
    "llm evaluation": ["eval sets", "model evaluation", "evaluating model performance", "testing"],
    "model evaluation": ["eval sets", "llm evaluation", "evaluating model performance", "validation"],
    "hard checks": ["validation", "schema validation", "guardrails", "anomaly detection", "risk assessment", "unit testing", "testing"],
    "structured output": ["structured data", "json", "schema validation", "pydantic"],
    "structured data": ["data preprocessing", "data cleaning", "feature engineering", "dbms", "sql", "json"],
    "tool calling": ["function calling", "api", "rest api", "gemini api", "yfinance api", "api integration"],
    "ai agents": ["multi-agent systems", "multi agent", "7-agent", "agentic", "ai solution architect copilot"],
    "ai system": ["generative ai", "llm integration", "multi-agent systems", "anomaly detection system", "genai application"],
    "prompts": ["prompt engineering", "system prompt", "llm integration"],
    "prompt engineering": ["prompts", "system prompt", "llm integration"],
    "coding agents": ["claude code", "codex", "ai automation", "vs code", "git", "github"],
    "data pipeline": ["data preprocessing", "data cleaning", "etl", "elt", "automated workflow", "end-to-end"],
    "messy input": ["data cleaning", "data preprocessing", "real-world", "data quality"],
    "predictive modelling": ["predictive analytics", "forecasting", "supervised learning", "machine learning"],
    "forecasting": ["time-series analysis", "predictive modelling", "lstm"],
    "dashboards": ["data visualization", "streamlit", "reporting", "matplotlib", "power bi", "tableau"],
    "backend development": ["api", "rest api", "fastapi", "flask", "django", "python", "dbms"],
    "software development": ["oop", "dsa", "python", "git", "github", "application development"],
    "automation": ["ai automation", "automated workflow", "scripting", "python"],
    "communication": ["cross-functional", "collaborated", "documentation", "teamwork"],
    "production monitoring": ["model monitoring", "drift monitoring", "observability"],
    "model serving": ["model deployment", "inference endpoint", "serving models"],
    "databricks ai search": ["vector search", "semantic search", "rag"],
    "agent bricks": ["multi agent", "langgraph", "agent framework"],
    "genie agents": ["text to sql", "nl to sql", "conversational analytics"],
    "metric views": ["semantic layer", "metrics layer", "kpi definitions"],
    "sql warehouses": ["data warehouse", "sql warehouse"],
    "databricks sql": ["sql", "spark sql"],
    "pharma commercial kpis": ["pharma analytics", "commercial analytics", "healthcare analytics", "kpi"],
    "ai bi dashboards": ["dashboards", "power bi", "tableau"],
}


def build_vocab(all_skills=(), semantic_aliases=None, extra_skills=()) -> dict:
    """vocab[norm] = {"display", "syn": [norm...], "rel": [norm...]}.
    ADAPTER: pass your skills_db.ALL_CS_SKILLS and SEMANTIC_ALIASES (dict canonical -> [aliases])."""
    v: dict[str, dict] = {}

    def entry(name):
        n = normalize(name)
        return v.setdefault(n, {"display": name, "syn": set(), "rel": set()}) if n else None

    for s in [*ROLE_KEYWORDS, *all_skills, *extra_skills]:
        entry(s)
    for k, al in SEED_SYNONYMS.items():
        e = entry(k)
        if e is not None:
            e["syn"].update(normalize(a) for a in al)
    for k, al in SEED_RELATED.items():
        e = entry(k)
        if e is not None:
            e["rel"].update(normalize(a) for a in al)
    for k, al in (semantic_aliases or {}).items():
        e = entry(k)
        if e is not None:
            e["rel"].update(normalize(a) for a in (al if isinstance(al, (list, tuple, set)) else [al]))
    for e in v.values():
        e["syn"], e["rel"] = sorted(e["syn"]), sorted(e["rel"])
    return v


# ---------- JD term mining ----------
STOP = set("""the you we our your experience strong ability knowledge proven responsibilities requirements
qualifications preferred bonus about role job team company work build design develop lead manage must should will
years year with and for in of to a an as or understanding familiarity hands solid excellent communication
responsible join who what why how this that at on is are be have has bachelor master degree computer science
english monday tuesday wednesday thursday friday remote hybrid onsite location salary benefits equal opportunity
employer apply required plus nice years minimum candidate candidates ideal looking seeking we're
engineer engineers developer developers analyst analysts manager scientist specialist consultant intern""".split())
SENT_END = ".!?:\n\u2022-*"


def _is_stopphrase(n: str) -> bool:
    toks = n.split()
    return not toks or all(t in STOP for t in toks)


def _strip_lead(phrase: str) -> str:
    toks = phrase.split()
    while toks and normalize(toks[0]) in STOP:
        toks.pop(0)
    return " ".join(toks)


def mine_candidates(jd: str) -> list[str]:
    c: list[str] = []
    c += re.findall(r"\b[A-Za-z]*[a-z][A-Z][A-Za-z0-9]*\b", jd)                       # MLflow, PySpark
    c += re.findall(r"\b[A-Z]{2,}(?:[/\-][A-Z]{2,}|[/\-][A-Za-z]{1,3})*\b", jd)       # MCP, SQL, AI/BI
    c += re.findall(r"\b[a-z]+(?:-[a-z]+){2,4}\b", jd)                                # llm-as-judge
    for m in re.finditer(r"\b[A-Z][A-Za-z0-9]+(?:[ \-][A-Z][A-Za-z0-9/]+){1,3}\b", jd):  # Metric Views
        c.append(_strip_lead(m.group(0)))
    for m in re.finditer(r"\b[A-Z][a-z0-9]{3,}\b", jd):                               # Databricks, Claude (mid-sentence)
        prev = jd[:m.start()].rstrip()[-1:]
        if prev and prev not in SENT_END and normalize(m.group(0)) not in STOP:
            c.append(m.group(0))
    for m in re.finditer(r"(?:such as|including|e\.g\.,?|like)\s+([^.;\n]{3,200})", jd, re.I):
        c += [x.strip(" ()") for x in re.split(r",|\band\b|\bor\b", m.group(1)) if 2 < len(x.strip()) < 40]
    for m in re.finditer(r"\(([^()\n]{3,120})\)", jd):
        c += [x.strip() for x in m.group(1).split(",") if 1 < len(x.strip()) < 40]
    return c


def extract_jd_terms(jd: str, vocab: dict, extra_terms=(), llm_terms=()) -> dict:
    nj = normalize(jd)
    found: dict[str, dict] = {}

    def add(display, source):
        n = normalize(display)
        if len(n) < 2 or _is_stopphrase(n) or n.isdigit():
            return
        if source == "dictionary":
            hit = _present(jd, nj, n)
        else:
            hit = _rx(n).search(nj) if n not in AMBIGUOUS else _present(jd, nj, n)
        cnt = len(_rx(n).findall(nj)) if n not in AMBIGUOUS else 1
        if source in ("user", "llm") and not hit:
            cnt = 1                                  # user/LLM-supplied: trust, still report
        elif not hit:
            return
        d = found.setdefault(n, {"term": display.strip(), "source": source, "count": 0})
        d["count"] = max(d["count"], cnt)

    for n, e in vocab.items():
        add(e["display"], "dictionary")
    for t in extra_terms:
        add(t, "user")
    for t in llm_terms:
        add(t, "llm")
    for t in mine_candidates(jd):
        if normalize(t) not in found:
            add(t, "mined")
    return _drop_fragments(found, nj)


def _drop_fragments(found: dict, nj: str) -> dict:
    """Drop mined fragments that only occur INSIDE longer terms ('Views' inside 'Metric Views')."""
    masked = nj
    for n in sorted(found, key=len, reverse=True):
        if n not in AMBIGUOUS:
            masked = _rx(n).sub(" \u0000 ", masked) if found[n]["source"] != "mined" or " " in n else masked
    out = {}
    for n, info in found.items():
        if info["source"] == "mined":
            longer = [m for m in found if m != n and len(m) > len(n) and _rx(n).search(m)]
            alone = masked
            for m in sorted(longer, key=len, reverse=True):
                alone = _rx(m).sub(" \u0000 ", alone)
            if longer and not _rx(n).search(alone):
                continue
        out[n] = info
    return out


def llm_extract_terms(client, model, jd: str, **kw) -> list[str]:
    """Optional extra pass. Union with rules; failure never blocks analysis."""
    from .llm_resilience import chat_once
    try:
        r = chat_once(
            client,
            model=model,
            max_tokens=1500,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract every distinct tool, platform, technology, technique, metric and domain keyword "
                        "a candidate must know from this job description. Keep multi-word names intact. "
                        "Reply ONLY with a JSON array of strings."
                    ),
                },
                {"role": "user", "content": jd[:12000]},
            ],
            **kw,
        )
        m = re.search(r"\[.*\]", r.text, re.S)
        return [str(x) for x in json.loads(m.group(0))] if m else []
    except Exception:  # noqa: BLE001
        return []


# ---------- classification ----------
@dataclass
class TermResult:
    term: str
    norm: str
    status: str        # have | related | missing
    how: str           # exact | synonym | alias | reverse_alias | tokens | none
    source: str
    count: int = 1
    evidence: str = ""


@dataclass
class SkillReport:
    results: list[TermResult]

    def bucket(self, status):
        return [r for r in self.results if r.status == status]

    @property
    def have(self):
        return self.bucket("have")

    @property
    def related(self):
        return self.bucket("related")

    @property
    def missing(self):
        return self.bucket("missing")

    def summary(self):
        return {
            "total": len(self.results),
            "have": len(self.have),
            "related": len(self.related),
            "missing": len(self.missing),
        }


def _snippet(nr: str, m) -> str:
    return nr[max(0, m.start() - 40): m.end() + 40].strip() if m and hasattr(m, "start") else ""


def _classify(n, info, vocab, raw_resume, nr, rtoks) -> TermResult:
    base = dict(term=info["term"], norm=n, source=info["source"], count=info["count"])

    # 1. Direct match on resume
    m = _present(raw_resume, nr, n)
    if m:
        return TermResult(**base, status="have", how="exact", evidence=_snippet(nr, m))

    # 2. Direct synonym => HAVE
    e = vocab.get(n, {"syn": [], "rel": []})
    for a in e["syn"]:
        m = _present(raw_resume, nr, a)
        if m:
            return TermResult(**base, status="have", how="synonym", evidence=_snippet(nr, m))

    # 3. Reverse synonym check (resume has a synonym key pointing to n) => HAVE
    for k, entry_obj in vocab.items():
        if n in entry_obj["syn"]:
            m = _present(raw_resume, nr, k)
            if m:
                return TermResult(**base, status="have", how="synonym", evidence=_snippet(nr, m))

    # 4. Forward related alias => RELATED
    for a in e["rel"]:
        m = _present(raw_resume, nr, a)
        if m:
            return TermResult(**base, status="related", how="alias", evidence=_snippet(nr, m))

    # 5. Reverse related alias (resume has a term whose related list includes n) => RELATED
    for k, entry_obj in vocab.items():
        if n in entry_obj["rel"]:
            m = _present(raw_resume, nr, k)
            if m:
                return TermResult(**base, status="related", how="reverse_alias", evidence=_snippet(nr, m))

    # 6. Multi-token overlap => RELATED
    toks = [t for t in n.split() if t not in STOP and len(t) > 1]
    if len(toks) >= 2 and all(t in rtoks for t in toks):
        return TermResult(**base, status="related", how="tokens", evidence=" ".join(toks))

    return TermResult(**base, status="missing", how="none")


def analyze(resume_text: str, jd_text: str, vocab: dict | None = None, extra_terms=(), llm_terms=()) -> SkillReport:
    vocab = vocab if vocab is not None else build_vocab()
    nr = normalize(resume_text)
    rtoks = set(nr.split())
    terms = extract_jd_terms(jd_text, vocab, extra_terms, llm_terms)
    results = [_classify(n, info, vocab, resume_text, nr, rtoks) for n, info in terms.items()]
    assert len(results) == len(terms), "a JD term was dropped"          # invariant
    order = {"missing": 0, "related": 1, "have": 2}
    results.sort(key=lambda r: (order[r.status], r.source != "dictionary", -r.count, r.term.lower()))
    return SkillReport(results)