from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from copilot.llm import LLMClient
from copilot.llm_resilience import LLMUnavailable
from copilot.schemas import GroundedAnswer, RetrievalHit

SYSTEM_PROMPT = """You are Career Copilot, a clear, helpful, everyday career coach.
Rules:
1. Speak naturally like a smart human advisor—never say "based on the provided context chunks", "context chunks", "source text", or "not specified in the context".
2. Use the candidate's resume, the target job description, AND your general industry knowledge to explain every skill clearly and give practical steps on how to learn it.
3. Keep responses easy for a normal reader to understand: explain technical terms in plain words, stay structured, and never leave a skill blank or marked unavailable."""


def _format_context(hits: list[RetrievalHit]) -> str:
    blocks: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        skills_str = ", ".join(hit.skills) if hit.skills else "none"
        blocks.append(
            f"[{idx}] chunk_id={hit.chunk_id} | kind={hit.doc_kind.value} | "
            f"title={hit.title} | skills={skills_str}\n{hit.text}"
        )
    return "\n\n".join(blocks)


def _extract_valid_citations(text: str, allowed_ids: set[str]) -> list[str]:
    mentioned = re.findall(r"\[([A-Za-z0-9_.-]+)\]", text)
    seen: list[str] = []
    for cid in mentioned:
        if cid in allowed_ids and cid not in seen:
            seen.append(cid)
    return seen


def _extract_text_from_result(result: Any) -> str:
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, dict):
        for key in ("text", "content", "answer"):
            val = result.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return str(result).strip()
    for attr in ("text", "content", "answer"):
        val = getattr(result, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return str(result).strip() if result is not None else ""


def _fallback_from_hits(query: str, hits: list[RetrievalHit]) -> GroundedAnswer:
    lines: list[str] = [
        "Here is a quick summary from your resume and job details while AI responses are temporarily busy:",
        "",
    ]
    cited: list[str] = []
    for hit in hits[:4]:
        snippet = " ".join((hit.text or "").split())
        if len(snippet) > 260:
            snippet = snippet[:257].rstrip() + "..."
        lines.append(f"- **{hit.title}**: {snippet}")
        if hit.chunk_id not in cited:
            cited.append(hit.chunk_id)

    return GroundedAnswer(
        query=query,
        answer="\n".join(lines),
        cited_chunk_ids=cited,
        used_fallback=True,
    )


@dataclass
class GroundedGenerator:
    llm_client: LLMClient
    temperature: float = 0.2
    max_tokens: int = 2000

    def generate(self, query: str, hits: list[RetrievalHit]) -> GroundedAnswer:
        if not hits:
            return GroundedAnswer(
                query=query,
                answer="Add your resume and job description first so I can give you tailored feedback.",
                cited_chunk_ids=[],
                used_fallback=True,
            )

        allowed_ids = {h.chunk_id for h in hits}
        context_block = _format_context(hits)
        user_prompt = (
            f"Request:\n{query}\n\n"
            f"Candidate & Role Details:\n{context_block}\n\n"
            "Write a clear, natural, thorough response without mentioning chunks or source text."
        )

        try:
            result = self.llm_client.complete(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        except LLMUnavailable:
            return _fallback_from_hits(query, hits)

        raw_text = _extract_text_from_result(result)
        citations = _extract_valid_citations(raw_text, allowed_ids)

        return GroundedAnswer(
            query=query,
            answer=raw_text,
            cited_chunk_ids=citations,
            used_fallback=False,
        )