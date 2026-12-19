from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import chromadb
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

from copilot.config import ROOT_DIR
from copilot.schemas import DocKind, DocumentChunk, RetrievalHit

DEFAULT_CHROMA_DIR = ROOT_DIR / ".chroma_db"
DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_+.#-]+", text.lower())


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    *,
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse multiple ordered lists of chunk_ids using weighted RRF."""
    effective_weights = weights if weights is not None else [1.0] * len(ranked_lists)
    scores: dict[str, float] = defaultdict(float)

    for weight, doc_ids in zip(effective_weights, ranked_lists):
        for rank_idx, chunk_id in enumerate(doc_ids):
            scores[chunk_id] += weight / (k + rank_idx + 1)

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


@dataclass
class HybridRetriever:
    collection_name: str = "career_copilot_chunks"
    persist_dir: Path = DEFAULT_CHROMA_DIR
    embed_model_name: str = DEFAULT_EMBED_MODEL
    rrf_k: int = 60

    def __post_init__(self) -> None:
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder = TextEmbedding(model_name=self.embed_model_name)
        self._chunks_by_id: dict[str, DocumentChunk] = {}
        self._bm25_ids: list[str] = []
        self._bm25: BM25Okapi | None = None
        self._rebuild_bm25_from_store()

    def _rebuild_bm25_from_store(self) -> None:
        existing = self._collection.get(include=["documents", "metadatas"])
        ids = existing.get("ids") or []
        docs = existing.get("documents") or []
        metas = existing.get("metadatas") or []

        rebuilt: dict[str, DocumentChunk] = {}
        for cid, doc_text, meta in zip(ids, docs, metas):
            m = meta or {}
            skills_raw = m.get("skills", "")
            skills = [s for s in skills_raw.split("|") if s] if isinstance(skills_raw, str) else list(skills_raw)
            rebuilt[cid] = DocumentChunk(
                chunk_id=cid,
                doc_id=str(m.get("doc_id", "")),
                doc_kind=DocKind(str(m.get("doc_kind", DocKind.REFERENCE.value))),
                title=str(m.get("title", "")),
                text=str(doc_text or ""),
                skills=skills,
                metadata={k: v for k, v in m.items() if k not in {"doc_id", "doc_kind", "title", "skills"}},
            )

        self._chunks_by_id = rebuilt
        self._bm25_ids = list(rebuilt.keys())
        corpus_tokens = [_tokenize(f"{c.title} {c.text}") for c in rebuilt.values()]
        self._bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None

    def index_chunks(self, chunks: Iterable[DocumentChunk]) -> int:
        chunk_list = list(chunks)
        if not chunk_list:
            return 0

        texts = [f"{c.title}\n{c.text}" for c in chunk_list]
        embeddings = [vec.tolist() for vec in self._embedder.embed(texts)]

        ids = [c.chunk_id for c in chunk_list]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "doc_kind": c.doc_kind.value,
                "title": c.title,
                "skills": "|".join(c.skills),
                **{k: v for k, v in c.metadata.items() if isinstance(v, (str, int, float, bool))},
            }
            for c in chunk_list
        ]

        self._collection.upsert(
            ids=ids,
            documents=[c.text for c in chunk_list],
            embeddings=embeddings,
            metadatas=metadatas,
        )
        self._rebuild_bm25_from_store()
        return len(chunk_list)

    def _dense_rank(self, query: str, top_k: int, doc_kind: DocKind | None = None) -> list[str]:
        count = self._collection.count()
        if count == 0:
            return []
        query_vec = next(iter(self._embedder.embed([query]))).tolist()
        where_filter = {"doc_kind": doc_kind.value} if doc_kind is not None else None
        results = self._collection.query(
            query_embeddings=[query_vec],
            n_results=min(top_k, count),
            where=where_filter,
        )
        ids_nested = results.get("ids") or [[]]
        return list(ids_nested[0])

    def _bm25_rank(self, query: str, top_k: int, doc_kind: DocKind | None = None) -> list[str]:
        if self._bm25 is None or not self._bm25_ids:
            return []
        tokens = _tokenize(query)
        scores = self._bm25.get_scores(tokens)
        ranked_pairs: list[tuple[str, float]] = []
        for cid, score in zip(self._bm25_ids, scores):
            chunk = self._chunks_by_id.get(cid)
            if chunk is None:
                continue
            if doc_kind is not None and chunk.doc_kind != doc_kind:
                continue
            ranked_pairs.append((cid, float(score)))
        ranked_pairs.sort(key=lambda item: item[1], reverse=True)
        return [cid for cid, _ in ranked_pairs[:top_k]]

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 12,
        doc_kind: DocKind | None = None,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> list[RetrievalHit]:
        dense_ids = self._dense_rank(query, top_k=candidate_k, doc_kind=doc_kind)
        bm25_ids = self._bm25_rank(query, top_k=candidate_k, doc_kind=doc_kind)

        fused = reciprocal_rank_fusion(
            [dense_ids, bm25_ids],
            k=self.rrf_k,
            weights=[dense_weight, bm25_weight],
        )

        hits: list[RetrievalHit] = []
        for cid, rrf_score in fused[:top_k]:
            chunk = self._chunks_by_id.get(cid)
            if chunk is None:
                continue
            hits.append(
                RetrievalHit(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    doc_kind=chunk.doc_kind,
                    text=chunk.text,
                    score=round(rrf_score, 6),
                    skills=chunk.skills,
                    source_ranker="rrf_hybrid",
                )
            )
        return hits