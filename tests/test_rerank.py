from copilot.ingest.pipeline import ingest_text
from copilot.retrieval.hybrid import HybridRetriever
from copilot.retrieval.rerank import HybridReranker, apply_anti_starvation
from copilot.schemas import DocKind, RetrievalHit


def _make_hit(
    cid: str,
    kind: DocKind,
    score: float,
    text: str = "sample chunk text",
    title: str | None = None,
) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=cid,
        doc_id=f"doc_{cid}",
        title=title or f"Title {cid}",
        doc_kind=kind,
        text=text,
        score=score,
        skills=[],
        source_ranker="rrf_hybrid",
    )


def test_anti_starvation_empty_and_nonpositive_top_k():
    hits = [_make_hit("c1", DocKind.RESUME, 0.9)]
    assert apply_anti_starvation([], top_k=5) == []
    assert apply_anti_starvation(hits, top_k=0) == []
    assert apply_anti_starvation(hits, top_k=-2) == []


def test_anti_starvation_prevents_single_kind_monopoly():
    hits = [
        _make_hit("jd1", DocKind.JOB_DESCRIPTION, 0.95),
        _make_hit("jd2", DocKind.JOB_DESCRIPTION, 0.90),
        _make_hit("jd3", DocKind.JOB_DESCRIPTION, 0.85),
        _make_hit("jd4", DocKind.JOB_DESCRIPTION, 0.80),
        _make_hit("proj1", DocKind.PROJECT_NOTES, 0.75),
        _make_hit("res1", DocKind.RESUME, 0.70),
    ]
    selected = apply_anti_starvation(hits, top_k=4, max_per_doc_kind=2)
    kinds = [h.doc_kind for h in selected]

    assert len(selected) == 4
    assert kinds.count(DocKind.JOB_DESCRIPTION) <= 2
    assert DocKind.PROJECT_NOTES in kinds
    assert DocKind.RESUME in kinds


def test_anti_starvation_backfills_when_cap_is_tight():
    hits = [
        _make_hit("jd1", DocKind.JOB_DESCRIPTION, 0.95),
        _make_hit("jd2", DocKind.JOB_DESCRIPTION, 0.90),
        _make_hit("jd3", DocKind.JOB_DESCRIPTION, 0.85),
    ]
    selected = apply_anti_starvation(hits, top_k=3, max_per_doc_kind=1, ensure_diverse_kinds=False)
    assert len(selected) == 3
    assert [h.chunk_id for h in selected] == ["jd1", "jd2", "jd3"]


def test_hybrid_reranker_empty_candidates():
    reranker = HybridReranker()
    assert reranker.rerank("Python FastAPI", [], top_k=5) == []


def test_hybrid_reranker_orders_relevant_chunk_first():
    reranker = HybridReranker()
    candidates = [
        _make_hit(
            "c_irrelevant",
            DocKind.REFERENCE,
            0.50,
            text="Cooking recipes and weekend hiking trails in the hills.",
            title="Weekend Hobbies",
        ),
        _make_hit(
            "c_relevant",
            DocKind.PROJECT_NOTES,
            0.30,
            text="Implemented BM25 lexical search with Reciprocal Rank Fusion and FastAPI endpoints.",
            title="Hybrid Search Architecture",
        ),
    ]
    ranked = reranker.rerank("How does BM25 with RRF work in FastAPI?", candidates, top_k=2)

    assert len(ranked) == 2
    assert ranked[0].chunk_id == "c_relevant"
    assert ranked[0].source_ranker == "cross_encoder_rrf"
    assert ranked[0].score >= ranked[1].score


def test_end_to_end_hybrid_retrieve_and_rerank(tmp_path):
    retriever = HybridRetriever(
        collection_name="test_rerank_e2e",
        persist_dir=tmp_path / "chroma",
    )
    reranker = HybridReranker()

    jd_doc = ingest_text(
        "Seeking backend engineer with FastAPI, SQL, Docker, and BM25 + ChromaDB retrieval.",
        title="Backend Search Engineer JD",
        doc_kind=DocKind.JOB_DESCRIPTION,
    )
    resume_doc = ingest_text(
        "Built Python services with FastAPI and SQL; tuned hybrid BM25 and vector retrieval.",
        title="Candidate Resume",
        doc_kind=DocKind.RESUME,
    )
    notes_doc = ingest_text(
        "Evaluated cross-encoder reranking and anti-starvation caps across document types.",
        title="RAG Experiment Log",
        doc_kind=DocKind.PROJECT_NOTES,
    )

    retriever.index_chunks(jd_doc.chunks + resume_doc.chunks + notes_doc.chunks)
    candidates = retriever.search("FastAPI BM25 hybrid retrieval and reranking", top_k=6, candidate_k=10)
    final_hits = reranker.rerank(
        "FastAPI BM25 hybrid retrieval and reranking",
        candidates,
        top_k=3,
        max_per_doc_kind=2,
    )

    assert len(final_hits) >= 1
    assert all(h.source_ranker == "cross_encoder_rrf" for h in final_hits)