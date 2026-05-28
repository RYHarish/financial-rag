"""
Canonical RAG retrieval pipeline.

Used by qa_chain (Q&A), evaluate_rag (RAGAS), and tests so retrieval steps
(rewrite → hybrid search → guardrails → rerank) stay in one place.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from citations import build_context_with_citations, citations_for_ui, enrich_doc_with_citation
from finance_intent import detect_finance_intents
from guardrails import (
    INSUFFICIENT_CONTEXT_MESSAGE,
    OUT_OF_SCOPE_MESSAGE,
    has_sufficient_context,
    is_financial_query,
)
from hybrid_retriever import hybrid_retrieve
from perf_tracking import PipelineTimings, track_stage
from query_rewriter import rewrite_query
from rag_trace import build_trace
from reranker import rerank

logger = logging.getLogger("rag.pipeline")

RETRIEVAL_TOP_K = 8
RERANK_TOP_K = 4

PipelineStatus = Literal["success", "out_of_scope", "insufficient_context"]


@dataclass
class RetrievalPipelineResult:
    original_query: str
    rewritten_query: str | None
    status: PipelineStatus
    message: str | None = None
    retrieval_results: list[dict[str, Any]] = field(default_factory=list)
    reranked_docs: list[dict[str, Any]] = field(default_factory=list)
    contexts: list[str] = field(default_factory=list)
    source_metadata: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    context_text: str = ""
    finance_intents: list[str] = field(default_factory=list)
    trace: dict[str, Any] | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _enrich_ranked(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [enrich_doc_with_citation(doc, i + 1) for i, doc in enumerate(docs)]


def run_retrieval_pipeline(
    query: str,
    *,
    retrieval_top_k: int = RETRIEVAL_TOP_K,
    rerank_top_k: int = RERANK_TOP_K,
    skip_rewrite: bool = False,
    use_cache: bool = True,
    debug_trace: bool | None = None,
) -> RetrievalPipelineResult:
    """
    Canonical retrieval flow:
    1. Financial-domain guardrail
    2. Query rewrite (Azure OpenAI)
    3. Hybrid retrieval (semantic + BM25 + intent boosts)
    4. Context sufficiency guardrail
    5. Cross-encoder reranking
    """
    if debug_trace is None:
        debug_trace = os.getenv("RAG_DEBUG", "").lower() in ("1", "true", "yes")

    timings = PipelineTimings()
    pipeline_start = time.perf_counter()
    intents = sorted(detect_finance_intents(query))

    if not is_financial_query(query):
        timings.total_ms = (time.perf_counter() - pipeline_start) * 1000
        return RetrievalPipelineResult(
            original_query=query,
            rewritten_query=None,
            status="out_of_scope",
            message=OUT_OF_SCOPE_MESSAGE,
            finance_intents=intents,
            timings_ms=timings.to_dict(),
        )

    if skip_rewrite:
        rewritten_query = query
    else:
        with track_stage(timings, "rewrite_ms"):
            rewritten_query = rewrite_query(query) or query

    with track_stage(timings, "retrieval_ms"):
        retrieval_results = hybrid_retrieve(
            rewritten_query,
            top_k=retrieval_top_k,
            use_cache=use_cache,
        )

    if not has_sufficient_context(retrieval_results):
        timings.total_ms = (time.perf_counter() - pipeline_start) * 1000
        return RetrievalPipelineResult(
            original_query=query,
            rewritten_query=rewritten_query,
            status="insufficient_context",
            message=INSUFFICIENT_CONTEXT_MESSAGE,
            retrieval_results=retrieval_results,
            finance_intents=intents,
            timings_ms=timings.to_dict(),
        )

    with track_stage(timings, "rerank_ms"):
        reranked_docs = rerank(rewritten_query, retrieval_results, top_k=rerank_top_k)

    reranked_docs = _enrich_ranked(reranked_docs)
    contexts = [item["document"] for item in reranked_docs if item.get("document")]

    trace_obj = build_trace(
        query,
        rewritten_query,
        set(intents),
        retrieval_results,
        reranked_docs,
    )

    if debug_trace:
        trace_obj.log_summary()

    timings.total_ms = (time.perf_counter() - pipeline_start) * 1000

    return RetrievalPipelineResult(
        original_query=query,
        rewritten_query=rewritten_query,
        status="success",
        retrieval_results=retrieval_results,
        reranked_docs=reranked_docs,
        contexts=contexts,
        source_metadata=[item.get("metadata", {}) for item in reranked_docs],
        citations=citations_for_ui(reranked_docs),
        context_text=build_context_with_citations(reranked_docs),
        finance_intents=intents,
        trace=trace_obj.to_dict(),
        timings_ms=timings.to_dict(),
    )


# Backward-compatible alias
def build_context(docs: list[dict[str, Any]]) -> str:
    return build_context_with_citations(docs)
