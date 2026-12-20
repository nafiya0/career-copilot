from types import SimpleNamespace

from copilot.generation.answer import GroundedGenerator
from copilot.schemas import DocKind, RetrievalHit


class _FakeLLMClient:
    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text
        self.last_messages = None

    def complete(self, messages, temperature=0.2, max_tokens=800, response_format=None):
        self.last_messages = messages
        return SimpleNamespace(text=self.reply_text, cache_hit=False)


def _sample_hit(cid: str, kind: DocKind, text: str) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=cid,
        doc_id="doc_test",
        title="Sample Doc",
        doc_kind=kind,
        text=text,
        score=0.85,
        skills=["Python", "FastAPI"],
        source_ranker="cross_encoder_rrf",
    )


def test_generate_without_hits_uses_fallback():
    fake_llm = _FakeLLMClient("Should not be called")
    gen = GroundedGenerator(llm_client=fake_llm)

    out = gen.generate("What skills am I missing?", [])
    assert out.used_fallback is True
    assert out.cited_chunk_ids == []
    assert fake_llm.last_messages is None


def test_generate_filters_unverified_citations():
    hit = _sample_hit("c_real_001", DocKind.RESUME, "Built REST APIs using Python and FastAPI.")
    fake_llm = _FakeLLMClient(
        "Your resume shows Python and FastAPI experience [c_real_001], "
        "and also mentions Kubernetes [c_fake_999]."
    )
    gen = GroundedGenerator(llm_client=fake_llm)

    out = gen.generate("Summarize my API skills", [hit])
    assert out.used_fallback is False
    assert out.cited_chunk_ids == ["c_real_001"]
    assert "c_real_001" in out.answer