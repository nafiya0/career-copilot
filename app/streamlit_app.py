import hashlib
import io
import re
import sys
from html import escape
from pathlib import Path
from urllib.parse import quote_plus

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
for p in (str(SRC), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from copilot.auth import (
    authenticate_user,
    resend_verification_code,
    set_user_password,
    start_registration,
    update_user_links,
    verify_email_code,
)
from copilot.llm_resilience import LLMUnavailable
from copilot.pdf_export import build_resume_pdf
from copilot.pipeline import CareerCopilot
from copilot.resume_parse import extract_contacts, extract_text_and_links
from copilot.schemas import DocKind
from copilot.skill_match import analyze, build_vocab, llm_extract_terms
from copilot.skills_db import ALL_CS_SKILLS, SEMANTIC_ALIASES
from copilot.tailor import tailor_resume
from copilot.text_utils import renumber_citations, strip_citations
from ui.components import render_abstention_card, render_hero
from ui.theme import configure_page, load_css

configure_page()
load_css()

st.markdown(
    """
    <style>
    .cc-ring-panel {
        display: flex;
        align-items: center;
        gap: 24px;
        padding: 20px 24px;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.12);
        background: rgba(255, 255, 255, 0.03);
        margin: 14px 0 18px 0;
        flex-wrap: wrap;
    }
    .cc-ring-wrap {
        position: relative;
        width: 156px;
        height: 156px;
        flex-shrink: 0;
    }
    .cc-ring-center {
        position: absolute;
        inset: 0;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        pointer-events: none;
    }
    .cc-ring-num {
        font-size: 34px;
        font-weight: 800;
        line-height: 1.05;
    }
    .cc-ring-sub {
        font-size: 12px;
        opacity: 0.75;
        margin-top: 2px;
    }
    .cc-ring-meta {
        flex: 1;
        min-width: 220px;
    }
    .cc-ring-title {
        font-size: 19px;
        font-weight: 700;
        margin-bottom: 6px;
    }
    .cc-ring-desc {
        font-size: 14px;
        opacity: 0.85;
        margin-bottom: 12px;
    }
    .cc-mini-stats {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
    }
    .cc-mini-pill {
        padding: 6px 12px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.07);
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_vocab():
    return build_vocab(ALL_CS_SKILLS, SEMANTIC_ALIASES)


@st.cache_resource
def get_copilot() -> CareerCopilot:
    return CareerCopilot.from_defaults()


copilot = get_copilot()


def _get_model_name(llm_client) -> str:
    return (
        getattr(llm_client, "model", None)
        or getattr(getattr(llm_client, "cfg", None), "llm_model", None)
        or getattr(getattr(llm_client, "cfg", None), "model", None)
        or "gemini-flash-latest"
    )


def _learning_links(topic: str) -> list[tuple[str, str]]:
    q = quote_plus(topic.strip())
    return [
        (f"YouTube Tutorials: {topic}", f"https://www.youtube.com/results?search_query={q}+tutorial"),
        (f"Official Docs / Search: {topic}", f"https://www.google.com/search?q={q}+documentation"),
        (f"GeeksforGeeks: {topic}", f"https://www.geeksforgeeks.org/?s={q}"),
    ]


for key, default in {
    "user": None,
    "auth_mode": "Login",
    "go_to_login": False,
    "reg_step": 1,
    "pending_email": "",
    "demo_otp": None,
    "active_card": None,
    "prep_choice": None,
    "prep_result": "",
    "prep_citations": [],
    "project_explanation": "",
    "project_slides_md": "",
    "project_pptx_bytes": None,
    "last_iv_jd_file": None,
    "last_iv_res_file": None,
    "last_proj_file": None,
    "resume_text": "",
    "jd_text": "",
    "notes_text": "",
    "tailored_resume": "",
    "buddy_history": [],
    "ask_history": [],
    "last_r_file": None,
    "last_j_file": None,
    "compare_ready": False,
    "tailored_pdf_bytes": None,
    "compare_result": "",
    "compare_citations": [],
    "active_compare_view": None,
    "fit_score": None,
    "pdf_links": [],
    "li_input": "",
    "gh_input": "",
    "indexed_ids": set(),
    "skill_report": None,
    "llm_terms": [],
    "tailor_result": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def _reset_session_for_user_change():
    st.session_state.active_card = None
    st.session_state.prep_choice = None
    st.session_state.prep_result = ""
    st.session_state.prep_citations = []
    st.session_state.project_explanation = ""
    st.session_state.project_slides_md = ""
    st.session_state.project_pptx_bytes = None
    st.session_state.last_iv_jd_file = None
    st.session_state.last_iv_res_file = None
    st.session_state.last_proj_file = None
    st.session_state.resume_text = ""
    st.session_state.jd_text = ""
    st.session_state.notes_text = ""
    st.session_state.tailored_resume = ""
    st.session_state.buddy_history = []
    st.session_state.ask_history = []
    st.session_state.last_r_file = None
    st.session_state.last_j_file = None
    st.session_state.compare_ready = False
    st.session_state.tailored_pdf_bytes = None
    st.session_state.compare_result = ""
    st.session_state.compare_citations = []
    st.session_state.active_compare_view = None
    st.session_state.fit_score = None
    st.session_state.pdf_links = []
    st.session_state.li_input = ""
    st.session_state.gh_input = ""
    st.session_state.skill_report = None
    st.session_state.llm_terms = []
    st.session_state.tailor_result = None
    for widget_key in (
        "r_area",
        "j_area",
        "li_url_field",
        "gh_url_field",
        "iv_jd_area",
        "iv_res_area",
        "proj_desc_area",
    ):
        if widget_key in st.session_state:
            del st.session_state[widget_key]


def _chip_list(items: list[str], cls: str = "") -> str:
    if not items:
        return '<span class="cc-card-meta">None detected</span>'
    return "".join(f'<span class="cc-chip {cls}">{escape(i)}</span>' for i in items)


def ensure_indexed(text: str, title: str, doc_kind: DocKind) -> str:
    doc_id = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    if doc_id in st.session_state.indexed_ids:
        return doc_id
    if hasattr(copilot, "index") and hasattr(copilot.index, "has") and copilot.index.has(doc_id):
        st.session_state.indexed_ids.add(doc_id)
        return doc_id
    copilot.add_text(text, title=title, doc_kind=doc_kind)
    st.session_state.indexed_ids.add(doc_id)
    return doc_id


def _extract_answer_text(res) -> str:
    if isinstance(res, str):
        return res
    ans = getattr(res, "answer", res)
    if isinstance(ans, str):
        return ans
    for attr in ("answer", "text", "content"):
        val = getattr(ans, attr, None)
        if isinstance(val, str):
            return val
    return str(ans) if ans is not None else ""


def _build_known_hits(res) -> dict:
    hits = getattr(res, "retrieved_hits", None) or []
    known = {}
    for idx, h in enumerate(hits):
        if isinstance(h, dict):
            cid = h.get("chunk_id") or h.get("id") or f"chunk_{idx}"
            known[cid] = h.get("text", str(h))
        elif isinstance(h, str):
            known[f"chunk_{idx}"] = h
        else:
            cid = getattr(h, "chunk_id", None) or getattr(h, "id", None) or f"chunk_{idx}"
            known[cid] = getattr(h, "text", str(h))
    return known


def _friendly_source_label(cid: str, hits_by_id: dict) -> str:
    hit = hits_by_id.get(cid)
    title = ""
    part_num = None
    m = re.search(r"_c(\d+)$", str(cid))
    if m:
        part_num = int(m.group(1)) + 1

    if isinstance(hit, dict):
        title = hit.get("title") or ""
        kind_obj = hit.get("doc_kind")
        kind = getattr(kind_obj, "value", str(kind_obj or ""))
    elif hit is not None and not isinstance(hit, str):
        title = getattr(hit, "title", "") or ""
        kind_obj = getattr(hit, "doc_kind", None)
        kind = getattr(kind_obj, "value", str(kind_obj or ""))
    else:
        kind = ""

    base = title.strip() or kind.replace("_", " ").title() or "Uploaded Document"
    if part_num is not None:
        return f"{base} — part {part_num}"
    return base


def _clean_display_text(text: str) -> str:
    cleaned = re.sub(r"(?:\[\d+\])+", "", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def _safe_ask(prompt: str, top_k: int = 8, clean_footnotes: bool = False):
    try:
        res = copilot.ask(prompt, top_k=top_k, candidate_k=max(top_k * 3, 18))
        raw_text = _extract_answer_text(res)
        known = _build_known_hits(res)
        try:
            clean, sources = renumber_citations(raw_text, known)
        except Exception:
            clean = strip_citations(raw_text)
            sources = []

        if clean_footnotes:
            clean = _clean_display_text(clean)

        hits_by_id = {}
        for h in getattr(res, "retrieved_hits", None) or []:
            if isinstance(h, dict):
                hid = h.get("chunk_id") or h.get("id")
                if hid:
                    hits_by_id[hid] = h
            elif not isinstance(h, str):
                hid = getattr(h, "chunk_id", None) or getattr(h, "id", None)
                if hid:
                    hits_by_id[hid] = h

        friendly_sources = [
            (n, _friendly_source_label(cid, hits_by_id)) for n, cid in sources
        ]
        return res, clean, friendly_sources, None
    except LLMUnavailable:
        return None, "", [], "The AI service is busy right now. Your input is saved — please retry in a few seconds."
    except Exception as exc:
        return None, "", [], f"{type(exc).__name__}: {exc}"


def _scorecard_lists() -> tuple[list[str], list[str], list[str]]:
    rep = st.session_state.skill_report
    if not rep:
        return [], [], []
    have = [r.term for r in rep.have]
    related = [r.term for r in rep.related]
    core_gaps = [r.term for r in rep.missing if r.source in ("dictionary", "user", "llm")]
    return have, related, core_gaps


def _compute_baseline_score(have_count: int, related_count: int, missing_count: int) -> int:
    total_weight = have_count + related_count + missing_count
    if total_weight <= 0:
        return 0
    earned = have_count * 1.0 + related_count * 0.5
    return max(0, min(100, round((earned / total_weight) * 100)))


def _extract_score_from_text(text: str, fallback_score: int) -> int:
    patterns = [
        r"(?:fit\s*score|overall\s*fit|match\s*score)[^\d]{0,20}(\d{1,3})\s*(?:/\s*100|%)",
        r"\b(\d{1,3})\s*/\s*100\b",
        r"\b(\d{1,3})\s*%\s*(?:fit|match)",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            val = int(m.group(1))
            if 0 <= val <= 100:
                return val
    return fallback_score


def _render_score_ring(score: int, have_count: int, related_count: int, missing_count: int) -> str:
    clamped = max(0, min(100, int(score)))
    radius = 60
    circumference = 2 * 3.14159265 * radius
    dash_offset = circumference * (1 - clamped / 100.0)

    if clamped >= 75:
        ring_color = "#22c55e"
        verdict = "Strong Role Fit"
        summary = "Your current skills line up closely with most core expectations for this role."
    elif clamped >= 45:
        ring_color = "#f97316"
        verdict = "Moderate Role Fit"
        summary = "You have a solid foundation, with clear skill gaps you can close with focused practice."
    else:
        ring_color = "#ef4444"
        verdict = "Early-Stage Fit"
        summary = "Several role-specific tools and concepts are missing right now—treat them as your roadmap."

    return (
        '<div class="cc-ring-panel">'
        f'<div class="cc-ring-wrap">'
        '<svg width="156" height="156" viewBox="0 0 156 156">'
        '<circle cx="78" cy="78" r="60" fill="none" stroke="rgba(255,255,255,0.12)" stroke-width="14"/>'
        f'<circle cx="78" cy="78" r="60" fill="none" stroke="{ring_color}" stroke-width="14" '
        'stroke-linecap="round" transform="rotate(-90 78 78)" '
        f'stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{dash_offset:.2f}"/>'
        "</svg>"
        '<div class="cc-ring-center">'
        f'<div class="cc-ring-num" style="color:{ring_color};">{clamped}%</div>'
        '<div class="cc-ring-sub">Fit Score</div>'
        "</div></div>"
        '<div class="cc-ring-meta">'
        f'<div class="cc-ring-title">{escape(verdict)}</div>'
        f'<div class="cc-ring-desc">{escape(summary)}</div>'
        '<div class="cc-mini-stats">'
        f'<span class="cc-mini-pill">Matched: {have_count}</span>'
        f'<span class="cc-mini-pill">Partial: {related_count}</span>'
        f'<span class="cc-mini-pill">Missing: {missing_count}</span>'
        "</div></div></div>"
    )


def _extract_upload_text(uploaded_file) -> str:
    if uploaded_file is None:
        return ""
    try:
        text, _ = extract_text_and_links(uploaded_file)
        return text or ""
    except Exception:
        name = uploaded_file.name.lower()
        raw = uploaded_file.getvalue()
        if name.endswith(".pdf"):
            try:
                from pypdf import PdfReader

                reader = PdfReader(io.BytesIO(raw))
                return "\n".join((p.extract_text() or "") for p in reader.pages).strip()
            except Exception:
                return raw.decode("latin-1", errors="replace")
        return raw.decode("utf-8", errors="replace")


def _parse_slides_from_markdown(slides_md: str, default_title: str) -> list[tuple[str, list[str]]]:
    slides: list[tuple[str, list[str]]] = []
    current_title = ""
    current_bullets: list[str] = []

    for raw_line in slides_md.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        heading_match = re.match(r"^(?:#{1,4}\s*)?(?:slide\s*\d+\s*[:\-]\s*)?(.+)$", line, flags=re.IGNORECASE)
        is_heading = line.startswith("#") or bool(re.match(r"^\*{0,2}slide\s*\d+\s*[:\-]", line, flags=re.IGNORECASE))
        if is_heading and heading_match:
            if current_title or current_bullets:
                slides.append((current_title or default_title, current_bullets))
            cleaned_title = re.sub(r"\*+", "", heading_match.group(1)).strip()
            current_title = cleaned_title
            current_bullets = []
        else:
            cleaned_bullet = re.sub(r"^[\-\*\u2022\d\.\)]+\s*", "", line)
            cleaned_bullet = re.sub(r"\*\*(.*?)\*\*", r"\1", cleaned_bullet).strip()
            if cleaned_bullet:
                current_bullets.append(cleaned_bullet)

    if current_title or current_bullets:
        slides.append((current_title or default_title, current_bullets))

    if not slides:
        slides.append((default_title, [ln.strip() for ln in slides_md.splitlines() if ln.strip()][:6]))
    return slides


def _build_project_pptx(slides_md: str, project_title: str) -> tuple[bytes | None, str | None]:
    try:
        from pptx import Presentation
        from pptx.util import Pt
    except ImportError:
        return None, "Install `python-pptx` (and include it in `requirements.txt` when hosting) to enable .pptx downloads."

    prs = Presentation()
    title_text = project_title.strip() or "Project Presentation"

    title_slide = prs.slides.add_slide(prs.slide_layouts[0])
    title_slide.shapes.title.text = title_text
    if len(title_slide.placeholders) > 1:
        title_slide.placeholders[1].text = "Generated by Career Copilot"

    parsed = _parse_slides_from_markdown(slides_md, title_text)
    for s_title, bullets in parsed:
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = s_title[:90]
        tf = slide.placeholders[1].text_frame
        tf.clear()
        items = bullets[:7] if bullets else ["Key details discussed during presentation."]
        for idx, bullet in enumerate(items):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.text = bullet[:220]
            p.font.size = Pt(18)

    buf = io.BytesIO()
    prs.save(buf)
    buf.seek(0)
    return buf.getvalue(), None


if st.session_state.user is None:
    st.markdown(
        render_hero(
            "Career Copilot",
            "Sign in to access your private resume tailor, interview coach, and study companion.",
        ),
        unsafe_allow_html=True,
    )

    if "auth_radio" not in st.session_state:
        st.session_state.auth_radio = "Login"

    col_l, col_mid, col_r = st.columns([1, 1.4, 1])
    with col_mid:
        mode = st.radio(
            "Account",
            ["Login", "Register"],
            key="auth_radio",
            horizontal=True,
            label_visibility="collapsed",
        )

        if mode == "Login":
            with st.form("login_form"):
                email = st.text_input("Email", value=st.session_state.pending_email)
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)
            if submitted:
                user, msg = authenticate_user(email, password)
                if user:
                    _reset_session_for_user_change()
                    st.session_state.user = user
                    st.rerun()
                else:
                    st.error(msg)

        else:
            step = st.session_state.reg_step
            st.caption(f"Registration — Step {step} of 3")

            if step == 1:
                with st.form("register_step1"):
                    name = st.text_input("Username / Full Name")
                    age = st.number_input("Age", min_value=13, max_value=100, value=21, step=1)
                    email = st.text_input("Email", value=st.session_state.pending_email)
                    submitted = st.form_submit_button("Send Verification Code", type="primary", use_container_width=True)
                if submitted:
                    ok, msg, demo_code = start_registration(name, int(age), email)
                    if ok:
                        st.session_state.pending_email = email.strip().lower()
                        st.session_state.demo_otp = demo_code
                        st.session_state.reg_step = 2
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

            elif step == 2:
                st.write(f"Verifying **{st.session_state.pending_email}**")
                if st.session_state.get("demo_otp"):
                    st.info(f"Local/Demo verification code: **{st.session_state.demo_otp}**")
                with st.form("register_step2"):
                    code = st.text_input("6-Digit Verification Code", max_chars=6)
                    v_submitted = st.form_submit_button("Verify Email", type="primary", use_container_width=True)
                if v_submitted:
                    ok, msg = verify_email_code(st.session_state.pending_email, code)
                    if ok:
                        st.session_state.demo_otp = None
                        st.session_state.reg_step = 3
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

                b1, b2 = st.columns(2)
                if b1.button("Resend Code", use_container_width=True):
                    ok, msg, demo_code = resend_verification_code(st.session_state.pending_email)
                    if ok:
                        st.session_state.demo_otp = demo_code
                        st.info(msg)
                        st.rerun()
                    else:
                        st.warning(msg)
                if b2.button("← Change Email", use_container_width=True):
                    st.session_state.reg_step = 1
                    st.rerun()

            else:
                st.success(f"Email verified: **{st.session_state.pending_email}**")
                with st.form("register_step3"):
                    password = st.text_input("Create Password", type="password")
                    confirm = st.text_input("Confirm Password", type="password")
                    p_submitted = st.form_submit_button("Complete Registration", type="primary", use_container_width=True)
                if p_submitted:
                    ok, msg = set_user_password(st.session_state.pending_email, password, confirm)
                    if ok:
                        st.session_state.reg_step = 1
                        st.session_state.auth_radio = "Login"
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)
    st.stop()


h_left, h_right = st.columns([4, 1.4])
with h_left:
    st.markdown(
        render_hero(
            f"Welcome back, {st.session_state.user['name']}",
            "Choose a workspace below—every answer stays grounded in your documents with clear proof.",
        ),
        unsafe_allow_html=True,
    )
with h_right:
    with st.popover("💬 Ask Buddy", use_container_width=True):
        st.markdown("**Doubt-Clearing Buddy**")
        buddy_q = st.text_input("Ask any doubt right now", key="buddy_input")
        if st.button("Send", key="buddy_send", type="primary"):
            if buddy_q.strip():
                with st.spinner("Thinking..."):
                    _, clean, _, err = _safe_ask(buddy_q.strip(), top_k=3, clean_footnotes=True)
                reply = err if err else clean
                st.session_state.buddy_history.insert(0, (buddy_q.strip(), reply))
        for q, a in st.session_state.buddy_history[:3]:
            st.markdown(f"**You:** {q}\n\n**Buddy:** {a}")
            st.divider()
    if st.button("Logout", use_container_width=True):
        _reset_session_for_user_change()
        st.session_state.user = None
        st.rerun()


if st.session_state.active_card is None:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            '<div class="cc-card"><div class="cc-card-title">1. Compare Resume & JD</div>'
            '<p class="cc-card-meta">Skill-gap scorecard, missing-skill lessons, ATS tailoring, and PDF download.</p></div>',
            unsafe_allow_html=True,
        )
        if st.button("Open Compare & Tailor", key="open_compare", type="primary", use_container_width=True):
            st.session_state.active_card = "compare"
            st.rerun()

        st.write("")
        st.markdown(
            '<div class="cc-card"><div class="cc-card-title">3. Study Materials & Revision</div>'
            '<p class="cc-card-meta">Learn any topic with OR without PDFs—brief lessons, cheat sheets, and quizzes.</p></div>',
            unsafe_allow_html=True,
        )
        if st.button("Open Study Hub", key="open_study", type="primary", use_container_width=True):
            st.session_state.active_card = "study"
            st.rerun()

    with c2:
        st.markdown(
            '<div class="cc-card"><div class="cc-card-title">2. Interview & Project Prep</div>'
            '<p class="cc-card-meta">Role & resume interview coaching, project explanations, and downloadable PPT decks.</p></div>',
            unsafe_allow_html=True,
        )
        if st.button("Open Interview & Project Prep", key="open_interview", type="primary", use_container_width=True):
            st.session_state.active_card = "interview"
            st.session_state.prep_choice = None
            st.session_state.prep_result = ""
            st.session_state.prep_citations = []
            st.session_state.project_explanation = ""
            st.session_state.project_slides_md = ""
            st.session_state.project_pptx_bytes = None
            st.rerun()

        st.write("")
        st.markdown(
            '<div class="cc-card"><div class="cc-card-title">4. Ask Anything in My Docs</div>'
            '<p class="cc-card-meta">Free-form Q&A across all uploaded files with verified proof cards.</p></div>',
            unsafe_allow_html=True,
        )
        if st.button("Open Ask Anything", key="open_ask", type="primary", use_container_width=True):
            st.session_state.active_card = "ask"
            st.rerun()
    st.stop()


if st.button("← Back"):
    st.session_state.active_card = None
    st.session_state.prep_choice = None
    st.session_state.prep_result = ""
    st.session_state.prep_citations = []
    st.rerun()


if st.session_state.active_card == "compare":
    st.header("Compare Resume & JD")
    st.caption("Upload a resume to automatically extract your links, then click **Save & Analyze Resume + JD**.")

    if "r_area" not in st.session_state:
        st.session_state.r_area = st.session_state.resume_text
    if "j_area" not in st.session_state:
        st.session_state.j_area = st.session_state.jd_text
    if "li_url_field" not in st.session_state:
        st.session_state.li_url_field = st.session_state.li_input
    if "gh_url_field" not in st.session_state:
        st.session_state.gh_url_field = st.session_state.gh_input

    col_r, col_j = st.columns(2)
    with col_r:
        r_file = st.file_uploader("Upload Resume (PDF/DOCX/TXT/MD)", type=["pdf", "docx", "txt", "md"], key="r_up")
        if r_file is not None and r_file.name != st.session_state.last_r_file:
            try:
                extracted, links = extract_text_and_links(r_file)
                contacts = extract_contacts(extracted, links)
                extracted_li = (contacts.get("linkedin") or "").strip()
                extracted_gh = (contacts.get("github") or "").strip()

                st.session_state.r_area = extracted
                st.session_state.resume_text = extracted
                st.session_state.pdf_links = links
                st.session_state.last_r_file = r_file.name
                st.session_state.li_input = extracted_li
                st.session_state.gh_input = extracted_gh
                st.session_state.li_url_field = extracted_li
                st.session_state.gh_url_field = extracted_gh
                st.rerun()
            except ValueError as err:
                st.error(str(err))
        st.text_area("Resume Text", height=190, key="r_area")
        st.session_state.resume_text = st.session_state.r_area

    with col_j:
        j_file = st.file_uploader("Upload Job Description (PDF/DOCX/TXT/MD)", type=["pdf", "docx", "txt", "md"], key="j_up")
        if j_file is not None and j_file.name != st.session_state.last_j_file:
            try:
                extracted, _ = extract_text_and_links(j_file)
                st.session_state.j_area = extracted
                st.session_state.jd_text = extracted
                st.session_state.last_j_file = j_file.name
            except ValueError as err:
                st.error(str(err))
        st.text_area("Job Description Text", height=190, key="j_area")
        st.session_state.jd_text = st.session_state.j_area

    u = st.session_state.user
    l_col, g_col = st.columns(2)
    with l_col:
        li_url = st.text_input(
            "LinkedIn URL",
            placeholder="Extracted automatically from your uploaded resume",
            key="li_url_field",
        )
    with g_col:
        gh_url = st.text_input(
            "GitHub URL",
            placeholder="Extracted automatically from your uploaded resume",
            key="gh_url_field",
        )
    st.session_state.li_input = li_url.strip()
    st.session_state.gh_input = gh_url.strip()

    save_clicked = st.button(
        "Save & Analyze Resume + JD",
        type="primary",
        use_container_width=True,
        key="btn_save_analyze",
    )
    save_slot = st.empty()

    if save_clicked:
        if not st.session_state.resume_text.strip() or not st.session_state.jd_text.strip():
            st.error("Please provide both Resume and Job Description.")
        else:
            update_user_links(u["id"], st.session_state.li_input, st.session_state.gh_input)
            st.session_state.user["linkedin_url"] = st.session_state.li_input
            st.session_state.user["github_url"] = st.session_state.gh_input
            with save_slot.container():
                with st.spinner("Analysing"):
                    ensure_indexed(st.session_state.resume_text, "My Resume", DocKind.RESUME)
                    ensure_indexed(st.session_state.jd_text, "Target JD", DocKind.JOB_DESCRIPTION)
                    llm_client = copilot.generator.llm_client
                    model_name = _get_model_name(llm_client)
                    llm_terms = llm_extract_terms(llm_client.client, model_name, st.session_state.jd_text)
                    st.session_state.llm_terms = llm_terms
                    report = analyze(
                        st.session_state.resume_text,
                        st.session_state.jd_text,
                        get_vocab(),
                        llm_terms=llm_terms,
                    )
                    st.session_state.skill_report = report
                    h_cnt = len(report.have)
                    r_cnt = len(report.related)
                    m_cnt = len([x for x in report.missing if x.source in ("dictionary", "user", "llm")])
                    st.session_state.fit_score = _compute_baseline_score(h_cnt, r_cnt, m_cnt)
                    st.session_state.compare_ready = True
                    st.session_state.compare_result = ""
                    st.session_state.compare_citations = []
                    st.session_state.tailor_result = None
                    st.session_state.active_compare_view = None

    if st.session_state.compare_ready and st.session_state.skill_report:
        rep = st.session_state.skill_report
        have_list, related_list, core_gaps = _scorecard_lists()
        base_score = (
            st.session_state.fit_score
            if st.session_state.fit_score is not None
            else _compute_baseline_score(len(have_list), len(related_list), len(core_gaps))
        )

        if rep.summary()["total"] == 0:
            st.info("No keywords detected — paste a longer JD.")
        else:
            st.markdown(
                _render_score_ring(base_score, len(have_list), len(related_list), len(core_gaps)),
                unsafe_allow_html=True,
            )
            st.subheader("Instant Skill-Gap Scorecard")
            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                st.markdown("**Have**")
                st.markdown(_chip_list(have_list, "cc-badge-ok"), unsafe_allow_html=True)
            with sc2:
                st.markdown("**Related (partial evidence)**")
                st.markdown(_chip_list(related_list), unsafe_allow_html=True)
            with sc3:
                other_gaps = [r.term for r in rep.missing if r.source == "mined"]
                st.markdown("**Missing — Core gaps**")
                st.markdown(_chip_list(core_gaps, "cc-badge-warn"), unsafe_allow_html=True)
                if other_gaps:
                    st.markdown("**Other JD keywords**")
                    st.markdown(_chip_list(other_gaps), unsafe_allow_html=True)

        a1, a2, a3 = st.columns(3)
        with a1:
            fit_clicked = st.button("Check Overall Fit", use_container_width=True, key="btn_check_fit")
        with a2:
            tailor_clicked = st.button(
                "Tailor Resume (ATS Keywords)",
                type="primary",
                use_container_width=True,
                key="btn_tailor_resume",
            )
        with a3:
            spot_clicked = st.button("Spot Dealbreakers", use_container_width=True, key="btn_spot_dealbreakers")

        s1, s2, s3 = st.columns(3)
        with s1:
            fit_slot = st.empty()
        with s2:
            tailor_slot = st.empty()
        with s3:
            spot_slot = st.empty()

        if fit_clicked:
            st.session_state.active_compare_view = "fit"
            st.session_state.tailor_result = None
            st.session_state.compare_result = ""
            st.session_state.compare_citations = []

            fit_prompt = (
                "Give an overall fit assessment of my resume for this job role in plain, clear language. "
                "Do NOT write a skill-by-skill course or learning guide (that belongs in Spot Dealbreakers).\n\n"
                f"Matched skills ({len(have_list)}): {', '.join(have_list) or 'None'}.\n"
                f"Partial/related skills ({len(related_list)}): {', '.join(related_list) or 'None'}.\n"
                f"Missing core skills ({len(core_gaps)}): {', '.join(core_gaps) or 'None'}.\n\n"
                "Structure your response into these exact four sections:\n"
                "#### Do We Fit?\n"
                "A clear, honest verdict on whether I am a strong fit, partial fit, or early-stage fit right now, and why.\n"
                "#### How Much We Fit\n"
                "State a fit score out of 100 (e.g., Fit Score: XX/100), explain how the score is reflected by the matched vs. missing areas, and highlight where my background already lines up.\n"
                "#### Why We Don't Fit Yet\n"
                "Summarize the main gaps and missing role expectations holding back a higher fit right now.\n"
                "#### What to Improve\n"
                "Give practical, big-picture priorities on how to strengthen my profile, projects, and resume positioning for this role."
            )
            with fit_slot.container():
                with st.spinner("Checking"):
                    _, clean, sources, err = _safe_ask(fit_prompt, top_k=8, clean_footnotes=True)
            if err:
                st.session_state.compare_result = f"⚠️ {err}"
                st.session_state.compare_citations = []
            else:
                st.session_state.fit_score = _extract_score_from_text(clean, base_score)
                st.session_state.compare_result = clean
                st.session_state.compare_citations = sources
            st.rerun()

        if tailor_clicked:
            st.session_state.active_compare_view = "tailor"
            st.session_state.compare_result = ""
            st.session_state.compare_citations = []
            st.session_state.tailor_result = None

            llm_client = copilot.generator.llm_client
            model_name = _get_model_name(llm_client)
            with tailor_slot.container():
                with st.spinner("Analysing"):
                    st.session_state.tailor_result = tailor_resume(
                        st.session_state.resume_text,
                        st.session_state.jd_text,
                        llm_client.client,
                        model_name,
                        vocab=get_vocab(),
                        llm_terms=st.session_state.llm_terms,
                        fallback_models=getattr(llm_client, "fallback_models", ()),
                    )
            st.rerun()

        if spot_clicked:
            st.session_state.active_compare_view = "spot"
            st.session_state.tailor_result = None
            st.session_state.compare_result = ""
            st.session_state.compare_citations = []

            spot_prompt = (
                "Explain EVERY single missing skill and partial/related skill listed below, one by one. "
                "Do NOT skip any item, and do NOT group multiple skills into one bullet.\n\n"
                f"Missing Skills: {', '.join(core_gaps) or 'any missing skills from the job description'}\n"
                f"Partial / Related Skills to Strengthen: {', '.join(related_list) or 'None'}\n\n"
                "For EACH item, use this exact format:\n"
                "#### <Skill Name>\n"
                "* **What it is:** Clear, simple explanation in everyday words (no jargon).\n"
                "* **How to learn it:** Practical, step-by-step actions and a small hands-on task."
            )
            with spot_slot.container():
                with st.spinner("Checking"):
                    _, clean, sources, err = _safe_ask(spot_prompt, top_k=8, clean_footnotes=True)
            if err:
                st.session_state.compare_result = f"⚠️ {err}"
                st.session_state.compare_citations = []
            else:
                st.session_state.compare_result = clean
                st.session_state.compare_citations = sources
            st.rerun()

        if st.session_state.active_compare_view in ("fit", "spot") and st.session_state.compare_result:
            st.markdown(st.session_state.compare_result)
            if st.session_state.compare_citations:
                with st.expander("Sources & Proof"):
                    for num, label in st.session_state.compare_citations:
                        st.markdown(f"- **[{num}]** {label}")

        if st.session_state.active_compare_view == "tailor" and st.session_state.tailor_result is not None:
            tr = st.session_state.tailor_result
            tailored_text = getattr(tr, "tailored_resume", None) or getattr(tr, "text", None) or str(tr)
            st.session_state.tailored_resume = tailored_text
            st.subheader("ATS-Tailored Resume")
            st.text_area("Tailored Resume Preview", value=tailored_text, height=280, key="tailored_preview")
            try:
                pdf_bytes = build_resume_pdf(
                    tailored_text,
                    linkedin_url=st.session_state.li_input,
                    github_url=st.session_state.gh_input,
                )
                st.download_button(
                    "Download Tailored Resume (PDF)",
                    data=pdf_bytes,
                    file_name="tailored_resume.pdf",
                    mime="application/pdf",
                    type="primary",
                )
            except Exception as exc:
                st.warning(f"PDF export unavailable right now ({exc}). You can still copy the tailored text above.")


elif st.session_state.active_card == "interview":
    st.header("Interview & Project Prep")

    p1, p2, p3 = st.columns([2, 2, 1])
    with p1:
        if st.button("Interview Prep", key="choose_interview_prep", type="primary", use_container_width=True):
            st.session_state.prep_choice = "interview"
            st.session_state.prep_result = ""
            st.session_state.prep_citations = []
            st.rerun()
    with p2:
        if st.button("Project Prep", key="choose_project_prep", type="primary", use_container_width=True):
            st.session_state.prep_choice = "project"
            st.session_state.project_explanation = ""
            st.session_state.project_slides_md = ""
            st.session_state.project_pptx_bytes = None
            st.rerun()
    with p3:
        if st.button("Switch Mode", key="reset_prep_choice", use_container_width=True):
            st.session_state.prep_choice = None
            st.session_state.prep_result = ""
            st.session_state.prep_citations = []
            st.session_state.project_explanation = ""
            st.session_state.project_slides_md = ""
            st.session_state.project_pptx_bytes = None
            st.rerun()

    if st.session_state.prep_choice is None:
        st.info("Choose **Interview Prep** or **Project Prep** above to continue.")
        st.stop()

    st.divider()

    if st.session_state.prep_choice == "interview":
        st.markdown("### Interview Prep")

        if "iv_jd_area" not in st.session_state:
            st.session_state.iv_jd_area = st.session_state.jd_text
        if "iv_res_area" not in st.session_state:
            st.session_state.iv_res_area = st.session_state.resume_text

        c_role, c_res = st.columns(2)

        with c_role:
            iv_jd_file = st.file_uploader(
                "Upload Interviewing Role Description (PDF/DOCX/TXT/MD)",
                type=["pdf", "docx", "txt", "md"],
                key="iv_jd_up",
            )
            if iv_jd_file is not None and iv_jd_file.name != st.session_state.last_iv_jd_file:
                extracted_jd = _extract_upload_text(iv_jd_file).strip()
                if extracted_jd:
                    st.session_state.iv_jd_area = extracted_jd
                    st.session_state.jd_text = extracted_jd
                    st.session_state.last_iv_jd_file = iv_jd_file.name
                    st.rerun()
                else:
                    st.warning("Could not read text from the uploaded role description file. Paste it below instead.")

            iv_jd_text = st.text_area(
                "Role Description / Job Description",
                height=180,
                placeholder="Paste the interviewing role description here (or upload a file above)...",
                key="iv_jd_area",
            )
            st.session_state.jd_text = iv_jd_text

        with c_res:
            iv_res_file = st.file_uploader(
                "Upload Resume (PDF/DOCX/TXT/MD)",
                type=["pdf", "docx", "txt", "md"],
                key="iv_res_up",
            )
            if iv_res_file is not None and iv_res_file.name != st.session_state.last_iv_res_file:
                extracted_res = _extract_upload_text(iv_res_file).strip()
                if extracted_res:
                    st.session_state.iv_res_area = extracted_res
                    st.session_state.resume_text = extracted_res
                    st.session_state.last_iv_res_file = iv_res_file.name
                    st.rerun()
                else:
                    st.warning("Could not read text from the uploaded resume PDF. Paste it below instead.")

            iv_res_text = st.text_area(
                "Your Resume",
                height=180,
                placeholder="Paste your resume text here (or upload a PDF above)...",
                key="iv_res_area",
            )
            st.session_state.resume_text = iv_res_text

        if st.button("Generate Complete Interview Prep", type="primary", use_container_width=True, key="btn_gen_iv_full"):
            final_jd = (st.session_state.iv_jd_area or "").strip()
            final_res = (st.session_state.iv_res_area or "").strip()
            if not final_jd and not final_res:
                st.error("Please provide at least a role description or a resume (text or file).")
            else:
                if final_res:
                    st.session_state.resume_text = final_res
                if final_jd:
                    st.session_state.jd_text = final_jd
                try:
                    if final_res:
                        ensure_indexed(final_res, "My Resume", DocKind.RESUME)
                    if final_jd:
                        ensure_indexed(final_jd, "Interview Role JD", DocKind.JOB_DESCRIPTION)
                except Exception:
                    pass

                prompt = (
                    "Based on whatever the candidate provided below (role description, resume, or both), generate a complete, "
                    "practical interview preparation pack. Organize it into these exact sections:\n\n"
                    "#### 1. Role-Specific Interview Questions\n"
                    "Questions the interviewer is most likely to ask based on the provided info, with concise points on how to answer each.\n\n"
                    "#### 2. Coding Questions\n"
                    "Relevant coding/scripting/SQL/algorithmic or data-handling problems tied to the role or skills, with what the interviewer checks and approach hints.\n\n"
                    "#### 3. Technical & System Questions\n"
                    "Deep technical questions covering architecture, pipelines, evaluation, validation/edge cases, trade-offs, and debugging.\n\n"
                    "#### 4. General Interview Tips\n"
                    "Clear, actionable tips on communication, explaining thought process, handling unknowns honestly, and pacing answers.\n\n"
                    "#### 5. Extra Details to Crack the Interview\n"
                    "Smart questions to ask the interviewer, potential weak spots to address proactively, and a final day-before checklist.\n\n"
                    f"Role Description:\n{final_jd[:3500] or 'Not provided'}\n\n"
                    f"Resume:\n{final_res[:3500] or 'Not provided'}"
                )
                with st.spinner("Generating interview questions, coding challenges, and tips..."):
                    _, clean, sources, err = _safe_ask(prompt, top_k=8, clean_footnotes=True)
                st.session_state.prep_result = f"⚠️ {err}" if err else clean
                st.session_state.prep_citations = [] if err else sources

        if st.session_state.prep_result:
            st.divider()
            st.markdown("### Your Interview Prep Pack")
            st.markdown(st.session_state.prep_result)
            if st.session_state.prep_citations:
                with st.expander("Sources & Proof"):
                    for num, label in st.session_state.prep_citations:
                        st.markdown(f"- **[{num}]** {label}")

    elif st.session_state.prep_choice == "project":
        st.markdown("### Project Prep")

        if "proj_desc_area" not in st.session_state:
            st.session_state.proj_desc_area = ""

        proj_title = st.text_input(
            "Project Title",
            placeholder="e.g., Career Copilot or Anomaly Detector",
            key="proj_title_input",
        )
        proj_file = st.file_uploader(
            "Upload Project File (optional — PDF/DOCX/TXT/MD/PY)",
            type=["pdf", "docx", "txt", "md", "py"],
            key="proj_file_up",
        )
        if proj_file is not None and proj_file.name != st.session_state.last_proj_file:
            extracted_proj = _extract_upload_text(proj_file).strip()
            st.session_state.last_proj_file = proj_file.name
            if extracted_proj and not st.session_state.proj_desc_area.strip():
                st.session_state.proj_desc_area = extracted_proj
                st.rerun()

        proj_desc = st.text_area(
            "Project Description",
            height=160,
            placeholder="Describe what your project does, tools/stack used, and key features...",
            key="proj_desc_area",
        )

        proj_file_text = _extract_upload_text(proj_file).strip() if proj_file is not None else ""
        combined_project_text = "\n\n".join(
            [part for part in (proj_file_text, (proj_desc or "").strip()) if part]
        )

        b1, b2 = st.columns(2)
        with b1:
            explain_clicked = st.button(
                "Explain My Project",
                type="primary",
                use_container_width=True,
                key="btn_explain_proj",
            )
        with b2:
            deck_clicked = st.button(
                "Make Project Presentation & PPT",
                use_container_width=True,
                key="btn_make_proj_ppt",
            )

        if explain_clicked:
            if not combined_project_text:
                st.error("Please enter a project description or upload a project file first.")
            else:
                try:
                    ensure_indexed(combined_project_text, proj_title.strip() or "Project Notes", DocKind.NOTES)
                except Exception:
                    pass
                explain_prompt = (
                    f"Explain the project '{proj_title.strip() or 'this project'}' clearly for an interview or demo. Cover:\n"
                    "#### 1. Quick Summary\n"
                    "#### 2. Problem & Solution\n"
                    "#### 3. Architecture & Tech Stack\n"
                    "#### 4. Key Trade-offs & Challenges\n"
                    "#### 5. Likely Questions & Answers\n\n"
                    f"Project Description:\n{combined_project_text[:4500]}"
                )
                with st.spinner("Explaining project..."):
                    _, clean, _, err = _safe_ask(explain_prompt, top_k=8, clean_footnotes=True)
                st.session_state.project_explanation = f"⚠️ {err}" if err else clean

        if deck_clicked:
            if not combined_project_text:
                st.error("Please enter a project description or upload a project file first.")
            else:
                try:
                    ensure_indexed(combined_project_text, proj_title.strip() or "Project Notes", DocKind.NOTES)
                except Exception:
                    pass
                ppt_prompt = (
                    f"Create a 7-slide presentation outline for '{proj_title.strip() or 'Project Presentation'}'. "
                    "Use `## Slide N: <Title>` headings with 3-5 short bullets (`- ...`) per slide:\n"
                    "1. Problem Statement\n"
                    "2. Solution Overview\n"
                    "3. Architecture & Flow\n"
                    "4. Tech Stack\n"
                    "5. Key Features / Results\n"
                    "6. Challenges & Trade-offs\n"
                    "7. Next Steps & Summary\n\n"
                    f"Project Description:\n{combined_project_text[:4500]}"
                )
                with st.spinner("Building presentation & PPT..."):
                    _, clean, _, err = _safe_ask(ppt_prompt, top_k=8, clean_footnotes=True)
                if err:
                    st.session_state.project_slides_md = f"⚠️ {err}"
                    st.session_state.project_pptx_bytes = None
                else:
                    st.session_state.project_slides_md = clean
                    pptx_bytes, pptx_err = _build_project_pptx(clean, proj_title)
                    st.session_state.project_pptx_bytes = pptx_bytes
                    if pptx_err:
                        st.warning(pptx_err)

        if st.session_state.project_explanation:
            st.divider()
            st.markdown("### Project Explanation")
            st.markdown(st.session_state.project_explanation)

        if st.session_state.project_slides_md:
            st.divider()
            st.markdown("### Project Presentation")
            st.markdown(st.session_state.project_slides_md)
            if st.session_state.project_pptx_bytes:
                safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", (proj_title.strip() or "project_presentation")).strip("_")
                st.download_button(
                    "Download Presentation (.pptx)",
                    data=st.session_state.project_pptx_bytes,
                    file_name=f"{safe_name or 'project_presentation'}.pptx",
                    mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                    type="primary",
                    use_container_width=True,
                )


elif st.session_state.active_card == "study":
    st.header("Study Materials & Revision")
    st.caption("Learn any topic with or without uploaded notes—get clear explanations, key takeaways, and practice checks.")

    s_file = st.file_uploader(
        "Optional Study File (PDF/DOCX/TXT/MD)",
        type=["pdf", "docx", "txt", "md"],
        key="study_file_up",
    )
    s_text = _extract_upload_text(s_file)
    if s_text.strip():
        ensure_indexed(s_text, f"Study Doc: {s_file.name}", DocKind.NOTES)
        st.session_state.notes_text = s_text

    topic = st.text_input(
        "Topic to Study or Revise",
        placeholder="e.g., LLM evaluation sets, schema validation, anomaly detection, SQL joins",
        key="study_topic_input",
    )
    study_format = st.selectbox(
        "Output Style",
        ["Clear Lesson + Cheat Sheet", "Step-by-Step Breakdown + Practice Questions", "Quick Revision Summary"],
        key="study_format_select",
    )

    if st.button("Generate Study Guide", type="primary", key="btn_gen_study"):
        if not topic.strip() and not s_text.strip():
            st.error("Enter a topic or upload a study file first.")
        else:
            effective_topic = topic.strip() or "the uploaded study material"
            prompt = (
                f"Create a '{study_format}' on '{effective_topic}'. "
                f"Use plain, clear language with concrete examples and practical checks. "
                f"Reference any uploaded notes when relevant.\n"
                f"Notes snippet: {s_text[:1500] or 'None'}"
            )
            with st.spinner("Generating study guide..."):
                _, clean, sources, err = _safe_ask(prompt, top_k=6, clean_footnotes=True)
            if err:
                st.error(err)
            else:
                st.markdown(clean)
                if topic.strip():
                    st.markdown("**Further Learning Links**")
                    for label, url in _learning_links(topic.strip()):
                        st.markdown(f"- [{label}]({url})")
                if sources:
                    with st.expander("Sources & Proof"):
                        for num, label in sources:
                            st.markdown(f"- **[{num}]** {label}")


elif st.session_state.active_card == "ask":
    st.header("Ask Anything in My Docs")
    st.caption("Upload documents and ask questions grounded in your files.")

    q_file = st.file_uploader(
        "Upload Document (PDF/DOCX/TXT/MD)",
        type=["pdf", "docx", "txt", "md"],
        key="ask_file_up",
    )
    q_text = _extract_upload_text(q_file)
    if q_text.strip():
        ensure_indexed(q_text, f"Doc: {q_file.name}", DocKind.NOTES)

    question = st.text_input("Your Question", placeholder="Ask a question about your uploaded documents...", key="ask_q_input")
    if st.button("Ask Document", type="primary", key="btn_ask_doc"):
        if not question.strip():
            st.error("Please type a question first.")
        else:
            with st.spinner("Searching your documents..."):
                res, clean, sources, err = _safe_ask(question.strip(), top_k=6, clean_footnotes=False)
            if err:
                st.error(err)
            elif not clean.strip():
                st.markdown(render_abstention_card("No grounded answer found in the indexed documents."), unsafe_allow_html=True)
            else:
                st.session_state.ask_history.insert(0, (question.strip(), clean, sources))

    for q_item, ans_item, src_item in st.session_state.ask_history[:5]:
        st.markdown(f"**Q:** {q_item}")
        st.markdown(ans_item)
        if src_item:
            with st.expander("Verified Sources"):
                for num, label in src_item:
                    st.markdown(f"- **[{num}]** {label}")
        st.divider()