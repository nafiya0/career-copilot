"""Text cleanup: chunk-id citations, markdown junk, PDF-safe characters, URLs."""
from __future__ import annotations

import re
from urllib.parse import urlparse

_ID = r"doc_[A-Za-z0-9]+(?:_c\d*)?"
_GROUP = re.compile(rf"\[\s*{_ID}(?:\s*[,;]\s*{_ID})*\s*[,;]?\s*\]?")
_BARE = re.compile(rf"\b{_ID}\b")


def _tidy(t: str) -> str:
    t = re.sub(r"\(\s*\)", "", t)
    t = re.sub(r"[ \t]+([.,;:!?])", r"\1", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return re.sub(r"[ \t]+\n", "\n", t).strip()


def strip_citations(text: str) -> str:
    """Remove raw chunk ids like [doc_a935_c006, doc_b12_c0 and truncated forms."""
    return _tidy(_BARE.sub("", _GROUP.sub("", text or "")))


def renumber_citations(text: str, known_ids: dict[str, dict] | None = None):
    """Replace chunk-id groups with [1][2]; return (clean_text, [(n, chunk_id), ...]).
    Ids not in known_ids (hallucinated / truncated) are dropped."""
    order: dict[str, int] = {}

    def sub(m: re.Match) -> str:
        nums = []
        for cid in re.findall(_ID, m.group(0)):
            if known_ids is not None and cid not in known_ids:
                continue
            nums.append(order.setdefault(cid, len(order) + 1))
        return "".join(f"[{n}]" for n in dict.fromkeys(nums))

    out = _tidy(_BARE.sub("", _GROUP.sub(sub, text or "")))
    return out, [(n, cid) for cid, n in order.items()]


_CHARMAP = {
    "\u2192": "->",
    "\u2013": "-",
    "\u2014": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u00a0": " ",
    "\u2022": "\u2022",
    "\u200b": "",
    "\u2011": "-",
    "\u2212": "-",
    "\u2026": "...",
    "\u2713": "",
    "\u25cf": "\u2022",
}


def clean_llm_text(text: str) -> str:
    """Strip markdown/code fences."""
    t = text or ""
    t = re.sub(r"```[a-zA-Z]*\n?", "", t)
    t = t.replace("**", "").replace("__", "").replace("`", "")
    t = re.sub(r"(?m)^\s*#{1,6}\s*", "", t)
    return t.strip()


def pdf_safe(text: str) -> str:
    """Make text safe for ReportLab's built-in Helvetica (cp1252)."""
    t = "".join(_CHARMAP.get(c, c) for c in text or "")
    return t.encode("cp1252", "ignore").decode("cp1252")


def normalize_url(u: str | None, kind: str | None = None) -> str | None:
    """'github.com/x', 'x', ' https:// github.com/x ' -> clean https URL, or None if invalid."""
    gh_host = f"github{chr(46)}com"
    li_host = f"linkedin{chr(46)}com"

    raw = u or ""
    raw = re.sub(r"\[[^\]]*\]\([^)]*\)", "", raw)
    raw = re.sub(r"\]\([^)]*\)", "", raw)
    u = re.sub(r"\s+", "", raw)
    if not u or "[" in u or "]" in u:
        return None

    if kind == "github" and "." not in u and "/" not in u:
        u = f"{gh_host}/{u}"
    if kind == "linkedin" and "." not in u:
        u = f"{li_host}/in/{u.removeprefix('in/')}"
    if not re.match(r"^https?://", u, re.I):
        u = "https://" + u.lstrip("/")

    p = urlparse(u)
    host = p.netloc.lower()
    if p.scheme not in ("http", "https") or "." not in host:
        return None
    if kind == "linkedin" and li_host not in host:
        return None
    if kind == "github" and gh_host not in host:
        return None
    return u