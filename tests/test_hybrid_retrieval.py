from copilot.ingest.pipeline import ingest_text
from copilot.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from copilot.schemas import DocKind


def test_reciprocal_rank_fusion_orders_consensus_highest():
    fused = reciprocal_rank_fusion(
        [
            ["c1", "c2", "c3"],
            ["c2", "c4", "c1"],
        ],
        k=60,
    )
    ids = [cid for cid, _ in fused]
    assert ids[0] == "c2"
    assert set(ids) == {"c1", "c2", "c3", "c4"}


def test_hybrid_retriever_indexes_and_searches(tmp_path):
    retriever = HybridRetriever(
        collection_name="test_career_copilot",
        persist_dir=tmp_path / "chroma",
    )

    jd_doc = ingest_text(
        "Looking for a Python engineer experienced with FastAPI, ChromaDB, and BM25 hybrid search.",
        title="AI Backend Role",
        doc_kind=DocKind.JOB_DESCRIPTION,
    )
    notes_doc = ingest_text(
        "Built a deterministic skill matcher using regex lookarounds and cached LLM calls for evals.",
        title="Architecture Notes",
        doc_kind=DocKind.PROJECT_NOTES,
    )

    indexed_count = retriever.index_chunks(jd_doc.chunks + notes_doc.chunks)
    assert indexed_count == len(jd_doc.chunks) + len(notes_doc.chunks)

    hits = retriever.search("FastAPI ChromaDB BM25 hybrid retrieval", top_k=3)
    assert len(hits) >= 1
    assert hits[0].title == "AI Backend Role"
    assert "FastAPI" in hits[0].skills