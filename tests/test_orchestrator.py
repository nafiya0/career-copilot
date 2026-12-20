from types import SimpleNamespace

from copilot.generation.answer import GroundedGenerator
from copilot.pipeline import CareerCopilot
from copilot.retrieval.hybrid import HybridRetriever
from copilot.retrieval.rerank import HybridReranker
from copilot.schemas import DocKind


class _StubLLM:
    def complete(self, messages, temperature=0.2, max_tokens=800, response_format=None):
        user_msg = messages[-1]["content"]
        # Grab the first chunk_id present in the formatted context block
        for token in user_msg.split():
            if token.startswith("chunk_id="):
                cid = token.split("=", 1)[1].strip()
                return SimpleNamespace(
                    text=f"Matched evidence found in [{cid}].",
                    cache_hit=True,
                )
        return SimpleNamespace(text="No citations available.", cache_hit=True)


def test_career_copilot_end_to_end_orchestrator(tmp_path):
    copilot = CareerCopilot(
        retriever=HybridRetriever(
            collection_name="test_orchestrator",
            persist_dir=tmp_path / "chroma",
        ),
        reranker=HybridReranker(),
        generator=GroundedGenerator(llm_client=_StubLLM()),
    )

    res_doc = copilot.add_text(
        "Built Python APIs with FastAPI and SQL; worked on BM25 and ChromaDB hybrid search.",
        title="My Resume",
        doc_kind=DocKind.RESUME,
    )
    jd_doc = copilot.add_text(
        "Looking for backend engineers skilled in FastAPI, Docker, and SQL.",
        title="Backend Engineer JD",
        doc_kind=DocKind.JOB_DESCRIPTION,
    )

    assert len(res_doc.chunks) >= 1
    assert len(jd_doc.chunks) >= 1

    response = copilot.ask("How does my FastAPI experience match the JD?", top_k=2)
    assert response.answer.used_fallback is False
    assert len(response.retrieved_hits) == 2
    assert len(response.answer.cited_chunk_ids) == 1