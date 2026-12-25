"""Resume text/links extraction and section parsing (robust to 'TECHNICAL' / 'SKILLS' split headings)."""
from __future__ import annotations
import io, re
from dataclasses import dataclass, field

SECTION_PATTERNS = {
    "summary": r"(?:professional\s+)?summary|profile|objective|about\s+me|career\s+objective",
    "education": r"education(?:al)?(?:\s+background)?|academics?",
    "experience": r"(?:work\s+|professional\s+)?experience|internships?|employment(?:\s+history)?",
    "projects": r"(?:academic\s+|personal\s+|key\s+)?projects?",
    "soft_skills": r"soft\s+skills|interpersonal\s+skills",
    "technical_skills": r"technical(?:\s+skills)?|skills|tech\s+stack|core\s+competencies|technologies",
    "certifications": r"certifications?(?:\s+(?:and|&)\s+courses)?|courses|licenses",
    "achievements": r"achievements?|awards?(?:\s+(?:and|&)\s+honou?rs)?|honou?rs|publications?|"
                    r"extracurriculars?|extracurricular\s+activities|leadership|volunteer(?:ing)?",
}
_COMPILED = {k: re.compile(rf"^(?:{v})$", re.I) for k, v in SECTION_PATTERNS.items()}
BULLET_RE = re.compile(r"^\s*(?:[\u2022\u25cf\u25aa\u25e6\u00b7\-\*\u2013]|\d+[.)])\s+")


@dataclass
class Section:
    key: str
    title: str
    lines: list[str] = field(default_factory=list)

    @property
    def body(self) -> str:
        return "\n".join(self.lines).strip("\n")


@dataclass
class ParsedResume:
    header: list[str]
    sections: list[Section]


def heading_key(line: str):
    t = re.sub(r"\s+", " ", line.strip().rstrip(":").strip())
    if not t or len(t) > 40 or BULLET_RE.match(line):
        return None
    for k, rx in _COMPILED.items():
        if rx.match(t):
            return k
    return None


def parse_resume(text: str) -> ParsedResume:
    header: list[str] = []
    sections: list[Section] = []
    cur: Section | None = None
    for raw in (text or "").replace("\r", "").split("\n"):
        line = raw.rstrip()
        key = heading_key(line)
        if key:
            title = line.strip().rstrip(":").strip()
            if cur is not None and not any(l.strip() for l in cur.lines) and \
               (key == cur.key or "technical_skills" in (key, cur.key)):
                if title.lower() not in cur.title.lower():
                    cur.title = f"{cur.title} {title}".strip()      # TECHNICAL + SKILLS
                cur.key = "technical_skills" if "technical_skills" in (key, cur.key) else key
                continue
            cur = Section(key, title)
            sections.append(cur)
        elif cur is None:
            header.append(line)
        else:
            cur.lines.append(line)
    return ParsedResume([l for l in header if l.strip()], sections)


# ---------- uploads ----------
def extract_text_and_links(uploaded) -> tuple[str, list[str]]:
    """Accepts a Streamlit UploadedFile, bytes, or a path. Returns (text, hyperlink URIs)."""
    name = getattr(uploaded, "name", str(uploaded) if isinstance(uploaded, str) else "").lower()
    if hasattr(uploaded, "getvalue"):
        data = uploaded.getvalue()
    elif isinstance(uploaded, (bytes, bytearray)):
        data = bytes(uploaded)
    else:
        data = open(uploaded, "rb").read()
    if name.endswith(".pdf") or data[:4] == b"%PDF":
        from pypdf import PdfReader
        r = PdfReader(io.BytesIO(data))
        text = "\n".join((p.extract_text() or "") for p in r.pages).strip()
        if not text:
            raise ValueError("No selectable text found (scanned PDF?). Paste the text instead.")
        return text, extract_pdf_links(data)
    if name.endswith(".docx"):
        import docx
        d = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in d.paragraphs).strip(), []
    return data.decode("utf-8", "ignore"), []


def extract_text_from_upload(uploaded) -> str:       # backwards-compatible name from the earlier draft
    return extract_text_and_links(uploaded)[0]


def extract_pdf_links(data: bytes) -> list[str]:
    """Real hyperlink annotations hidden behind plain-text labels like 'LinkedIn'."""
    from pypdf import PdfReader
    out: list[str] = []
    try:
        for page in PdfReader(io.BytesIO(data)).pages:
            for a in (page.get("/Annots") or []):
                try:
                    act = a.get_object().get("/A")
                    act = act.get_object() if act is not None else None
                    if act and act.get("/URI"):
                        out.append(str(act["/URI"]))
                except Exception:  # noqa: BLE001
                    continue
    except Exception:  # noqa: BLE001
        pass
    return list(dict.fromkeys(out))


def extract_contacts(text: str, pdf_links=()) -> dict:
    blob = "\n".join([text or "", *pdf_links])
    def first(rx): 
        m = re.search(rx, blob, re.I)
        return m.group(0) if m else None
    return {
        "email": first(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
        "phone": first(r"\+?\d[\d\s\-()]{8,}\d"),
        "linkedin": first(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[\w\-%]+/?"),
        "github": first(r"(?:https?://)?(?:www\.)?github\.com/[\w\-]+/?"),
    }