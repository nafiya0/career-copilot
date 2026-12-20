import hashlib
from pathlib import Path
from typing import Any

from copilot.ingest.skill_matcher import SkillSpec, extract_skills, load_skills
from copilot.schemas import DocKind, DocumentChunk, IngestedDocument


def _make_doc_id(title: str, content: str) -> str:
    digest = hashlib.sha256(f"{title}\n{content}".encode("utf-8")).hexdigest()[:12]
    return f"doc_{digest}"


def chunk_text(
    text: str,
    *,
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[str]:
    """Split text along paragraph/sentence boundaries into bounded overlapping windows."""
    normalized = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not normalized:
        return []

    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    paragraphs = normalized.split("\n")
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        candidate = f"{current}\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = current[-overlap:] if overlap > 0 else ""
            current = f"{tail}\n{para}".strip() if tail else para
        else:
            # Single paragraph larger than chunk_size: slice cleanly
            start = 0
            while start < len(para):
                end = start + chunk_size
                chunks.append(para[start:end])
                start = max(start + 1, end - overlap)
            current = ""

    if current:
        chunks.append(current)

    return chunks


def ingest_text(
    text: str,
    *,
    title: str,
    doc_kind: DocKind = DocKind.REFERENCE,
    source_path: str | None = None,
    chunk_size: int = 600,
    overlap: int = 100,
    skills_catalog: list[SkillSpec] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> IngestedDocument:
    """Ingest raw text (resume, JD, notes, or reference doc) into skill-tagged chunks."""
    catalog = skills_catalog if skills_catalog is not None else load_skills()
    doc_id = _make_doc_id(title, text)
    doc_skills = extract_skills(text, skills=catalog)
    raw_chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    base_meta = dict(extra_metadata or {})

    chunk_models: list[DocumentChunk] = []
    for idx, piece in enumerate(raw_chunks):
        chunk_skills = extract_skills(piece, skills=catalog)
        chunk_models.append(
            DocumentChunk(
                chunk_id=f"{doc_id}_c{idx:03d}",
                doc_id=doc_id,
                doc_kind=doc_kind,
                title=title,
                text=piece,
                skills=chunk_skills,
                metadata={**base_meta, "chunk_index": idx, "source_path": source_path},
            )
        )

    return IngestedDocument(
        doc_id=doc_id,
        doc_kind=doc_kind,
        title=title,
        source_path=source_path,
        skills=doc_skills,
        chunks=chunk_models,
    )


def ingest_file(
    file_path: str | Path,
    *,
    doc_kind: DocKind = DocKind.REFERENCE,
    title: str | None = None,
) -> IngestedDocument:
    path = Path(file_path)
    if path.suffix.lower() == ".pdf":
        text = extract_text_from_pdf(path)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")

    if not text.strip():
        raise ValueError(f"No extractable text found in {path.name}.")

    return ingest_text(
        text,
        title=title or path.stem,
        doc_kind=doc_kind,
        source_path=str(path)
    )
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader


def extract_text_from_pdf(source: str | Path | bytes) -> str:
    """Extract readable text from a PDF path or raw bytes using pypdf."""
    reader = PdfReader(BytesIO(source) if isinstance(source, bytes) else str(source))
    pages: list[str] = []
    for page in reader.pages:
        page_text = (page.extract_text() or "").strip()
        if page_text:
            pages.append(page_text)
    return "\n\n".join(pages)