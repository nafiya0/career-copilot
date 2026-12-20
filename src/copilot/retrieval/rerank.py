from collections import defaultdict
from dataclasses import dataclass

from fastembed.reranking.cross_encoder import TextCrossEncoder

from copilot.schemas import DocKind, RetrievalHit

DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


def apply_anti_starvation(
    hits: list[RetrievalHit],
    *,
    top_k: int = 5,
    max_per_doc_kind: int | None = None,
    ensure_diverse_kinds: bool = True,
) -> list[RetrievalHit]:
    """Select top_k hits while preventing a single DocKind from starving other kinds."""
    if not hits or top_k <= 0:
        return []

    cap = max_per_doc_kind if max_per_doc_kind is not None else max(1, (top_k + 1) // 2)
    selected: list[RetrievalHit] = []
    used_ids: set[str] = set()
    kind_counts: dict[DocKind, int] = defaultdict(int)

    if ensure_diverse_kinds:
        available_kinds: list[DocKind] = []
        for hit in hits:
            if hit.doc_kind not in available_kinds:
                available_kinds.append(hit.doc_kind)

        if len(available_kinds) > 1:
            for kind in available_kinds:
                if len(selected) >= top_k:
                    break
                for hit in hits:
                    if hit.chunk_id not in used_ids and hit.doc_kind == kind and kind_counts[kind] < cap:
                        selected.append(hit)
                        used_ids.add(hit.chunk_id)
                        kind_counts[kind] += 1
                        break

    for hit in hits:
        if len(selected) >= top_k:
            break
        if hit.chunk_id in used_ids:
            continue
        if kind_counts[hit.doc_kind] >= cap:
            continue
        selected.append(hit)
        used_ids.add(hit.chunk_id)
        kind_counts[hit.doc_kind] += 1

    # Backfill if strict per-kind caps left fewer than top_k items
    if len(selected) < top_k:
        for hit in hits:
            if len(selected) >= top_k:
                break
            if hit.chunk_id not in used_ids:
                selected.append(hit)
                used_ids.add(hit.chunk_id)

    return selected


@dataclass
class HybridReranker:
    model_name: str = DEFAULT_RERANK_MODEL

    def __post_init__(self) -> None:
        self._model = TextCrossEncoder(model_name=self.model_name)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalHit],
        *,
        top_k: int = 5,
        max_per_doc_kind: int | None = None,
        ensure_diverse_kinds: bool = True,
    ) -> list[RetrievalHit]:
        if not candidates:
            return []

        docs = [f"{hit.title}\n{hit.text}" for hit in candidates]
        raw_scores = list(self._model.rerank(query, docs))

        rescored: list[RetrievalHit] = []
        for hit, score in zip(candidates, raw_scores):
            rescored.append(
                RetrievalHit(
                    chunk_id=hit.chunk_id,
                    doc_id=hit.doc_id,
                    title=hit.title,
                    doc_kind=hit.doc_kind,
                    text=hit.text,
                    score=round(float(score), 6),
                    skills=hit.skills,
                    source_ranker="cross_encoder_rrf",
                )
            )

        rescored.sort(key=lambda item: item.score, reverse=True)
        return apply_anti_starvation(
            rescored,
            top_k=top_k,
            max_per_doc_kind=max_per_doc_kind,
            ensure_diverse_kinds=ensure_diverse_kinds,
        )