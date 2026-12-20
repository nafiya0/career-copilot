from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class DocKind(str, Enum):
    RESUME = "resume"
    JOB_DESCRIPTION = "job_description"
    PROJECT_NOTES = "project_notes"
    REFERENCE = "reference"


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_kind: DocKind
    title: str
    text: str
    skills: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestedDocument(BaseModel):
    doc_id: str
    doc_kind: DocKind
    title: str
    source_path: str | None = None
    skills: list[str] = Field(default_factory=list)
    chunks: list[DocumentChunk] = Field(default_factory=list)


class RetrievalHit(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    doc_kind: DocKind
    text: str
    score: float
    skills: list[str] = Field(default_factory=list)
    source_ranker: str = "hybrid"

class GroundedAnswer(BaseModel):
    query: str
    answer: str
    cited_chunk_ids: list[str] = Field(default_factory=list)
    used_fallback: bool = False