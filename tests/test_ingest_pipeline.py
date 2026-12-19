from copilot.ingest.pipeline import chunk_text, ingest_text
from copilot.schemas import DocKind


def test_chunk_text_respects_size_and_overlap():
    sample = "\n".join([f"Paragraph {i}: Python FastAPI SQL ChromaDB BM25 retrieval." for i in range(15)])
    chunks = chunk_text(sample, chunk_size=180, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 230 for c in chunks)


def test_ingest_job_description_extracts_doc_and_chunk_skills():
    jd = (
        "Backend Engineer Role\n"
        "We need Python and FastAPI experience along with SQL and Docker.\n"
        "Familiarity with ChromaDB and BM25 search is a plus."
    )
    doc = ingest_text(jd, title="Backend JD", doc_kind=DocKind.JOB_DESCRIPTION)
    assert doc.doc_kind == DocKind.JOB_DESCRIPTION
    assert {"Python", "FastAPI", "SQL", "Docker", "ChromaDB", "BM25"}.issubset(set(doc.skills))
    assert len(doc.chunks) >= 1
    assert doc.chunks[0].doc_id == doc.doc_id
    