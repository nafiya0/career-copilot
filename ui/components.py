from html import escape
from typing import Iterable


def render_hero(title: str, subtitle: str, prompt_chips: Iterable[str] = ()) -> str:
    chips_html = "".join(
        f'<span class="cc-chip">{escape(str(chip))}</span>' for chip in prompt_chips
    )
    chips_block = f'<div class="cc-chips-row">{chips_html}</div>' if chips_html else ""
    return (
        '<section class="cc-hero">'
        f'<h1 class="cc-hero-title">{escape(title)}</h1>'
        f'<p class="cc-hero-sub">{escape(subtitle)}</p>'
        f"{chips_block}"
        "</section>"
    )


def render_citation_chips(chunk_ids: Iterable[str]) -> str:
    chips = [
        f'<span class="cc-chip">[{escape(str(cid))}]</span>'
        for cid in chunk_ids
        if str(cid).strip()
    ]
    return "".join(chips)


def render_verifier_badge(status: str, detail: str = "") -> str:
    normalized = status.strip().lower()
    if normalized == "verified":
        badge_cls = "cc-chip cc-badge-ok"
    elif normalized in {"partially verified", "unverified claims removed"}:
        badge_cls = "cc-chip cc-badge-warn"
    else:
        badge_cls = "cc-chip cc-badge-bad"

    title_attr = f' title="{escape(detail)}"' if detail else ""
    return f'<span class="{badge_cls}"{title_attr}>{escape(status)}</span>'


def render_abstention_card(
    message: str = "Not enough evidence in the sources to answer this reliably.",
    suggestion: str = "Try rephrasing your question or broadening your document filters.",
) -> str:
    return (
        '<div class="cc-abstain">'
        '<div class="cc-card-title">Not enough evidence in the sources</div>'
        f'<p class="cc-card-meta">{escape(message)}</p>'
        f'<p style="margin:0;color:#F4EEF7;font-size:0.9rem;">{escape(suggestion)}</p>'
        "</div>"
    )


def render_empty_state(
    title: str = "No matching documents found",
    detail: str = "Adjust your filters or upload a resume, job description, or study note.",
) -> str:
    return (
        '<div class="cc-empty">'
        f'<div class="cc-card-title">{escape(title)}</div>'
        f'<p style="margin:0;color:#A99BB5;font-size:0.9rem;">{escape(detail)}</p>'
        "</div>"
    )


def render_skill_rail(cards: Iterable[dict]) -> str:
    rendered_cards: list[str] = []
    for item in cards:
        skill = escape(str(item.get("skill", "")))
        pct = max(0, min(100, int(item.get("pct", 0))))
        jd_count = int(item.get("jd_count", 0))
        evidence = escape(str(item.get("evidence", "")))
        rendered_cards.append(
            '<div class="cc-card cc-rail-card">'
            f'<div class="cc-card-title">{skill}</div>'
            f'<div class="cc-card-meta">{pct}% of JDs · {jd_count} roles</div>'
            '<div class="cc-progress-track">'
            f'<div class="cc-progress-fill" style="width:{pct}%;"></div>'
            "</div>"
            f'<p style="margin:6px 0 0 0;font-size:0.84rem;color:#F4EEF7;">{evidence}</p>'
            "</div>"
        )
    return f'<div class="cc-rail">{"".join(rendered_cards)}</div>'


def render_skeleton_row(count: int = 3) -> str:
    blocks = "".join('<div class="cc-skeleton"></div>' for _ in range(max(1, count)))
    return f'<div style="display:grid;gap:12px;">{blocks}</div>'