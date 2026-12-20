import re
from dataclasses import dataclass

from copilot.llm import LLMClient
from copilot.schemas import GroundedAnswer, RetrievalHit

SYSTEM_PROMPT = """You are Career Copilot, a strict, evidence-grounded career assistant.
Rules:
1. Answer ONLY using facts explicitly supported by the provided context chunks.
2. Cite supporting chunks inline using exact bracketed IDs like [doc_abc123_c000].
3. If the context does not contain enough information to answer a part of the question, state what is missing instead of inventing details.
4. Keep responses clear, concise, and actionable."""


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


@dataclass
class GroundedGenerator:
    llm_client: LLMClient
    temperature: float = 0.2
    max_tokens: int = 800

    def generate(self, query: str, hits: list[RetrievalHit]) -> GroundedAnswer:
        if not hits:
            return GroundedAnswer(
                query=query,
                answer=(
                    "I do not have enough indexed context (resume, job description, or project notes) "
                    "to answer this question reliably."
                ),
                cited_chunk_ids=[],
                used_fallback=True,
            )

        allowed_ids = {h.chunk_id for h in hits}
        context_block = _format_context(hits)
        user_prompt = (
            f"Question:\n{query}\n\n"
            f"Retrieved Context Chunks:\n{context_block}\n\n"
            "Provide a grounded response citing only the chunk_id values above."
        )

        result = self.llm_client.complete(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        raw_text = (result.text or "").strip()
        citations = _extract_valid_citations(raw_text, allowed_ids)

        return GroundedAnswer(
            query=query,
            answer=raw_text,
            cited_chunk_ids=citations,
            used_fallback=False,
        )