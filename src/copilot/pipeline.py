from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from copilot.config import load_config
from copilot.generation.answer import GroundedGenerator
from copilot.ingest.pipeline import ingest_file, ingest_text
from copilot.llm import LLMClient
from copilot.retrieval.hybrid import DEFAULT_CHROMA_DIR, HybridRetriever
from copilot.retrieval.rerank import HybridReranker
from copilot.schemas import DocKind, GroundedAnswer, IngestedDocument, RetrievalHit


@dataclass
class CareerCopilotResponse:
    answer: GroundedAnswer
    retrieved_hits: list[RetrievalHit] = field(default_factory=list)


@dataclass
class CareerCopilot:
    retriever: HybridRetriever
    reranker: HybridReranker
    generator: GroundedGenerator

    @classmethod
    def from_defaults(
        cls,
        *,
        collection_name: str = "career_copilot_chunks",
        persist_dir: Path = DEFAULT_CHROMA_DIR,
    ) -> "CareerCopilot":
        cfg = load_config()
        llm_client = LLMClient(cfg)
        return cls(
            retriever=HybridRetriever(
                collection_name=collection_name,
                persist_dir=persist_dir,
            ),
            reranker=HybridReranker(),
            generator=GroundedGenerator(llm_client=llm_client),
        )

    def add_text(
        self,
        text: str,
        *,
        title: str,
        doc_kind: DocKind = DocKind.REFERENCE,
    ) -> IngestedDocument:
        doc = ingest_text(text, title=title, doc_kind=doc_kind)
        self.retriever.index_chunks(doc.chunks)
        return doc

    def add_file(
        self,
        file_path: str | Path,
        *,
        doc_kind: DocKind = DocKind.REFERENCE,
    ) -> IngestedDocument:
        doc = ingest_file(file_path, doc_kind=doc_kind)
        self.retriever.index_chunks(doc.chunks)
        return doc

    def ask(
        self,
        query: str,
        *,
        top_k: int = 4,
        candidate_k: int = 12,
        max_per_doc_kind: int | None = 2,
        doc_kind: DocKind | None = None,
    ) -> CareerCopilotResponse:
        candidates = self.retriever.search(
            query,
            top_k=candidate_k,
            candidate_k=candidate_k,
            doc_kind=doc_kind,
        )
        ranked_hits = self.reranker.rerank(
            query,
            candidates,
            top_k=top_k,
            max_per_doc_kind=max_per_doc_kind,
        )
        grounded = self.generator.generate(query, ranked_hits)
        return CareerCopilotResponse(answer=grounded, retrieved_hits=ranked_hits)