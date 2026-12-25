"""ReportLab export with clean, balanced full one-page layout and clickable links."""
from __future__ import annotations

import re
from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import HRFlowable, KeepTogether, Paragraph, SimpleDocTemplate, Spacer

from .resume_parse import BULLET_RE
from .text_utils import clean_llm_text, normalize_url, pdf_safe

_URL = re.compile(r"(https?://[^\s<>\"]+)")
_EMAIL = re.compile(r"([\w.+-]+@[\w-]+\.[\w.-]+)")
_PHONE = re.compile(r"(\+\d{1,3})\s+(\d{6,12})")
LINK_COLOR = "#1a4fa0"


def _inline(text: str) -> str:
    t = escape(pdf_safe(clean_llm_text(text)))
    t = _URL.sub(lambda m: f'<link href="{m.group(1)}" color="{LINK_COLOR}">{m.group(1)}</link>', t)
    return _EMAIL.sub(lambda m: f'<link href="mailto:{m.group(1)}" color="{LINK_COLOR}">{m.group(1)}</link>', t)


def _clean_header_lines(header: list[str]) -> tuple[str, str, list[str]]:
    """Split header into (name, tagline, contact_items) cleanly without wrapping artifacts."""
    cleaned = [pdf_safe(clean_llm_text(l)).strip() for l in header if l and l.strip()]
    if not cleaned:
        return "", "", []

    name_line = cleaned[0]
    rest = cleaned[1:]

    tagline = ""
    contact_items: list[str] = []
    for line in rest:
        parts = [p.strip() for p in re.split(r"\s*\|\s*", line) if p.strip()]
        for p in parts:
            p = _PHONE.sub(r"\1&nbsp;\2", p)
            if "@" in p or "linkedin" in p.lower() or "github" in p.lower() or re.search(r"\d{7,}", p):
                if p not in contact_items:
                    contact_items.append(p)
            elif re.search(
                r"(kerala|india|kochi|kannur|bangalore|bengaluru|trivandrum|alappuzha|chennai|hyderabad|remote)",
                p,
                re.I,
            ):
                if p not in contact_items:
                    contact_items.append(p)
            else:
                if not tagline:
                    tagline = p
                elif p.lower() not in tagline.lower():
                    tagline = f"{tagline} | {p}"

    return name_line, tagline, contact_items


def _contact_line(contact_items: list[str], linkedin: str | None, github: str | None) -> str:
    """Rebuild the contact line; labels become real links when a valid URL exists."""
    txt = escape(" | ".join(contact_items))
    txt = txt.replace("&amp;nbsp;", "&nbsp;")

    for label, url in (("LinkedIn", linkedin), ("GitHub", github)):
        tag = f'<link href="{url}" color="{LINK_COLOR}">{label}</link>' if url else None
        if tag and re.search(label, txt, re.I):
            txt = re.sub(label, tag, txt, count=1, flags=re.I)
        elif tag:
            txt = f"{txt} | {tag}" if txt else tag

    txt = _EMAIL.sub(lambda m: f'<link href="mailto:{m.group(1)}" color="{LINK_COLOR}">{m.group(1)}</link>', txt)
    return txt


def build_resume_pdf(header, sections, target=None, *, linkedin_url=None, github_url=None):
    """header: list[str] (name first). sections: list[Section]. target: path or BytesIO (default BytesIO).
    Tuned to fill 1 full A4 page cleanly with balanced margins, readable typography, and clickable links."""
    li, gh = normalize_url(linkedin_url, "linkedin"), normalize_url(github_url, "github")
    buf = target if target is not None else BytesIO()

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=13 * mm,
        bottomMargin=12 * mm,
        title="Resume",
    )

    name_style = ParagraphStyle(
        "n",
        fontName="Helvetica-Bold",
        fontSize=19,
        leading=23,
        alignment=TA_CENTER,
        spaceAfter=3,
        textColor=colors.HexColor("#1d1426"),
    )
    tagline_style = ParagraphStyle(
        "t",
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=13,
        alignment=TA_CENTER,
        spaceAfter=3,
        textColor=colors.HexColor("#4a375c"),
    )
    contact_style = ParagraphStyle(
        "c",
        fontName="Helvetica",
        fontSize=9.3,
        leading=12.5,
        alignment=TA_CENTER,
        spaceAfter=8,
        textColor=colors.HexColor("#333333"),
    )
    h_style = ParagraphStyle(
        "h",
        fontName="Helvetica-Bold",
        fontSize=10.8,
        leading=13,
        spaceBefore=10,
        spaceAfter=2,
        textColor=colors.HexColor("#2b1a3a"),
    )
    body_style = ParagraphStyle(
        "b",
        fontName="Helvetica",
        fontSize=9.8,
        leading=13.5,
        spaceAfter=2.5,
        textColor=colors.HexColor("#111111"),
    )
    entry_style = ParagraphStyle(
        "e",
        parent=body_style,
        fontName="Helvetica-Bold",
        spaceBefore=5,
        spaceAfter=1.5,
    )
    bullet_style = ParagraphStyle(
        "bl",
        parent=body_style,
        leftIndent=13,
        bulletIndent=3,
        spaceAfter=3.2,
    )

    story = []
    if header:
        name_line, tagline, contact_items = _clean_header_lines(header)
        if name_line:
            story.append(Paragraph(escape(name_line), name_style))
        if tagline:
            story.append(Paragraph(escape(tagline), tagline_style))
        if contact_items or li or gh:
            story.append(Paragraph(_contact_line(contact_items, li, gh), contact_style))

    for s in sections:
        block = [
            Paragraph(escape(pdf_safe(s.title.upper())), h_style),
            HRFlowable(width="100%", thickness=0.7, color=colors.HexColor("#8a6d3b"), spaceAfter=4),
        ]
        for line in s.lines:
            if not line.strip():
                block.append(Spacer(1, 3))
                continue
            if BULLET_RE.match(line) or line.strip().startswith("- "):
                txt = BULLET_RE.sub("", line, 1) if BULLET_RE.match(line) else line.strip()[2:]
                block.append(Paragraph(_inline(txt), bullet_style, bulletText="\u2022"))
            else:
                block.append(
                    Paragraph(
                        _inline(line),
                        entry_style if len(line) < 90 and not line.endswith(".") else body_style,
                    )
                )
        story.append(KeepTogether(block[:3]))
        story.extend(block[3:])

    doc.build(story)
    if target is None:
        buf.seek(0)
        return buf