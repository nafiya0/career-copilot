"""Section-by-section resume tailoring. Truncation can't hide sections, fabrication is validated in code."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm_resilience import LLMUnavailable, complete_full
from .resume_parse import BULLET_RE, ParsedResume, Section, parse_resume
from .skill_match import SkillReport, _rx, analyze, normalize
from .text_utils import clean_llm_text

SYSTEM = """You are a sharp technical resume editor. Rewrite text so it aligns naturally and strongly with the target role WITHOUT inventing anything.

HARD RULES:
1. Keep every bullet, entry, date, employer, institution, number, and metric. Preserve the exact same number of bullets.
2. NEVER fabricate skills, tools, cloud services, frameworks, models, or metrics that are not already in the candidate's text. Never use any term from FORBIDDEN_KEYWORDS unless it already appears in that exact text.
3. Weave relevant terms from ALLOWED_KEYWORDS (including natural semantic equivalents) into concrete, believable engineering statements where the candidate's actual work supports them.
4. ZERO robotic filler or keyword stuffing: NEVER write phrases like "using advanced Skills", "within an AI context", "to support AI initiatives", "foundational AI capabilities", or "where applicable". Write direct, natural, recruiter-ready phrasing.
5. Keep bullets clear, active, and well-proportioned (roughly 16-26 words per bullet) so the full one-page resume reads smoothly and fills the page cleanly without padding.
6. Output plain text only, preserving the exact layout and starting bullets with '- '. No markdown, no commentary, no headings."""

REWRITE_KEYS = {"summary", "experience", "projects"}
ORDER = [
    "summary",
    "education",
    "experience",
    "projects",
    "technical_skills",
    "soft_skills",
    "certifications",
    "achievements",
]


@dataclass
class TailorResult:
    header: list[str]
    sections: list[Section]
    skill_report: SkillReport
    log: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_text(self) -> str:
        parts = ["\n".join(self.header)]
        for s in self.sections:
            parts.append(f"{s.title.upper()}\n{s.body}")
        return "\n\n".join(p for p in parts if p.strip())


# ---------- helpers ----------
def _nums(t: str) -> set[str]:
    return set(re.findall(r"\d+(?:[.,]\d+)?%?", t))


def _bullets(t: str) -> int:
    return sum(1 for l in t.splitlines() if BULLET_RE.match(l) or l.strip().startswith("- "))


def _to_dash_bullets(t: str) -> str:
    return "\n".join(("- " + BULLET_RE.sub("", l, 1).strip()) if BULLET_RE.match(l) else l for l in t.splitlines())


def split_batches(body: str, max_chars: int = 3500) -> list[str]:
    """Split at entry boundaries (non-bullet line right after a bullet) so each LLM call stays small."""
    entries, cur, prev_bullet = [], [], False
    for l in body.splitlines():
        is_b = bool(BULLET_RE.match(l)) or l.strip().startswith("- ")
        if cur and prev_bullet and not is_b and l.strip():
            entries.append("\n".join(cur))
            cur = []
        cur.append(l)
        prev_bullet = is_b or (prev_bullet and not l.strip())
    if cur:
        entries.append("\n".join(cur))
    batches, buf = [], ""
    for e in entries:
        if buf and len(buf) + len(e) > max_chars:
            batches.append(buf)
            buf = ""
        buf += ("\n" if buf else "") + e
    return [*batches, buf] if buf.strip() else batches


def validate_rewrite(orig: str, new: str, forbidden: list[str]) -> str | None:
    if not new.strip():
        return "empty output"
    if len(new) < 0.6 * len(orig):
        return "output much shorter than input (truncation/dropped content)"
    if _bullets(new) < _bullets(orig):
        return "bullets were dropped"
    if _nums(new) - _nums(orig):
        return f"new numbers invented: {sorted(_nums(new) - _nums(orig))}"
    no, nn = normalize(orig), normalize(new)
    bad = [f for f in forbidden if _rx(f).search(nn) and not _rx(f).search(no)]
    if bad:
        return f"used skills the candidate does not have: {bad}"
    return None


def rewrite_block(client, model, name, block, allowed, forbidden, jd_excerpt, fallback_models=()):
    src = _to_dash_bullets(block)
    user = (
        f"SECTION: {name}\n"
        f"ALLOWED_KEYWORDS: {', '.join(allowed) or '(none)'}\n"
        f"FORBIDDEN_KEYWORDS: {', '.join(forbidden) or '(none)'}\n"
        f"JOB CONTEXT (for alignment and tone only; never claim unowned skills):\n{jd_excerpt}\n\n"
        f"TEXT TO REWRITE:\n{src}"
    )
    reason = None
    for attempt in range(2):
        extra = "" if attempt == 0 else f"\nYour previous attempt was rejected: {reason}. Fix this strictly."
        try:
            r = complete_full(
                client,
                model=model,
                max_tokens=4096,
                temperature=0.2,
                messages=[
                    {"role": "system", "content": SYSTEM + extra},
                    {"role": "user", "content": user},
                ],
                fallback_models=fallback_models,
            )
        except LLMUnavailable as e:
            return block, True, f"LLM unavailable: {e}"
        out = clean_llm_text(r.text)
        reason = validate_rewrite(src, out, forbidden)
        if reason is None:
            return out, False, "ok"
    return block, True, reason  # SAFE FALLBACK: keep the original text


def reorder_skills(body: str, jd_text: str) -> str:
    nj = normalize(jd_text)
    out = []
    for line in body.splitlines():
        if ":" in line:
            head, items = line.split(":", 1)
            parts = [p.strip() for p in items.split(",") if p.strip()]
            parts.sort(key=lambda p: not _rx(normalize(p)).search(nj) if normalize(p) else True)
            out.append(f"{head}: {', '.join(parts)}")
        else:
            out.append(line)
    return "\n".join(out)


# ---------- main ----------
def tailor_resume(
    resume_text: str,
    jd_text: str,
    client,
    model: str,
    vocab=None,
    extra_terms=(),
    llm_terms=(),
    fallback_models=(),
) -> TailorResult:
    parsed: ParsedResume = parse_resume(resume_text)
    report = analyze(resume_text, jd_text, vocab, extra_terms, llm_terms)
    allowed = [r.term for r in report.have + report.related]
    forbidden_disp = [r.term for r in report.missing]
    excerpt = jd_text[:1500]
    res = TailorResult(parsed.header, [], report)

    if not parsed.sections:
        res.warnings.append("No section headings detected; resume returned unchanged.")
    for s in parsed.sections:
        new = Section(s.key, s.title, list(s.lines))
        if s.key in REWRITE_KEYS and s.body.strip():
            outs = []
            for i, b in enumerate(split_batches(s.body)):
                text, fell_back, why = rewrite_block(
                    client, model, s.title, b, allowed, forbidden_disp, excerpt, fallback_models
                )
                res.log.append({"section": s.title, "batch": i, "fallback": fell_back, "reason": why})
                if fell_back:
                    res.warnings.append(f"{s.title} (part {i + 1}): kept original - {why}")
                outs.append(text)
            new.lines = "\n\n".join(outs).splitlines() if len(outs) > 1 else outs[0].splitlines()
        elif s.key == "technical_skills":
            new.lines = reorder_skills(s.body, jd_text).splitlines()
        res.sections.append(new)

    # completeness guard: every original section must exist and be non-empty
    orig = {(s.key, bool(s.body.strip())) for s in parsed.sections}
    now = {(s.key, bool(s.body.strip())) for s in res.sections}
    assert orig == now, f"Section lost during tailoring: {orig ^ now}"
    res.sections.sort(key=lambda s: ORDER.index(s.key) if s.key in ORDER else len(ORDER))
    if report.missing:
        res.warnings.append(
            "Not added (no evidence in your resume): " + ", ".join(r.term for r in report.missing[:15])
        )
    return res