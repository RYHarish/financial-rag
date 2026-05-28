"""Retrieval debugging and trace logging."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from typing import Any

logger = logging.getLogger("rag.trace")


@dataclass
class RankedHit:
    rank: int
    score: float
    year: str
    section: str
    chunk_id: str
    source: str
    citation_id: str
    preview: str
    semantic_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None


@dataclass
class RetrievalTrace:
    original_query: str
    rewritten_query: str | None = None
    finance_intents: list[str] = field(default_factory=list)
    retrieval_hits: list[RankedHit] = field(default_factory=list)
    reranked_hits: list[RankedHit] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def log_summary(self) -> None:
        logger.info(
            "RAG trace query=%r rewritten=%r intents=%s",
            self.original_query,
            self.rewritten_query,
            self.finance_intents,
        )
        for hit in self.reranked_hits:
            logger.info(
                "  rank=%s cite=%s score=%.4f %s/%s chunk=%s | %s",
                hit.rank,
                hit.citation_id,
                hit.score,
                hit.year,
                hit.section,
                hit.chunk_id,
                hit.preview[:80],
            )


def _preview(text: str, limit: int = 120) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."


def hit_from_doc(
    rank: int,
    item: dict[str, Any],
    *,
    score_key: str = "score",
) -> RankedHit:
    meta = item.get("metadata") or {}
    citation_id = meta.get("citation_id") or f"{meta.get('year', '?')}_{meta.get('section', '?')}_{meta.get('chunk_id', '?')}"

    return RankedHit(
        rank=rank,
        score=float(item.get(score_key) or item.get("rerank_score") or 0.0),
        year=str(meta.get("year", "?")),
        section=str(meta.get("section", "?")),
        chunk_id=str(meta.get("chunk_id", "?")),
        source=str(meta.get("source", "?")),
        citation_id=str(citation_id),
        preview=_preview(item.get("document", "")),
        semantic_score=item.get("semantic_score"),
        bm25_score=item.get("bm25_score"),
        rerank_score=item.get("rerank_score"),
    )


def build_trace(
    original_query: str,
    rewritten_query: str | None,
    intents: set[str],
    retrieval_results: list[dict[str, Any]],
    reranked_docs: list[dict[str, Any]],
) -> RetrievalTrace:
    return RetrievalTrace(
        original_query=original_query,
        rewritten_query=rewritten_query,
        finance_intents=sorted(intents),
        retrieval_hits=[
            hit_from_doc(i + 1, doc) for i, doc in enumerate(retrieval_results)
        ],
        reranked_hits=[
            hit_from_doc(i + 1, doc, score_key="rerank_score")
            for i, doc in enumerate(reranked_docs)
        ],
    )


def trace_to_json(trace: RetrievalTrace) -> str:
    return json.dumps(trace.to_dict(), indent=2)
