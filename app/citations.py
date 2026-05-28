"""Chunk-level citation helpers for RAG context and answers."""

from __future__ import annotations

from typing import Any


DOC_STRUCTURE_LABELS = {
    "risk_factors": "Item 1A — Risk Factors",
    "management_discussion": "Item 7 — MD&A",
    "revenue": "Item 7 — MD&A (Revenue / Segments)",
    "financial_statements": "Item 8 — Financial Statements",
}


def make_citation_id(metadata: dict[str, Any]) -> str:
    year = metadata.get("year", "unknown")
    section = metadata.get("section", "general")
    chunk_id = metadata.get("chunk_id", 0)
    return f"{year}_{section}_{chunk_id}"


def enrich_doc_with_citation(item: dict[str, Any], rank: int) -> dict[str, Any]:
    meta = dict(item.get("metadata") or {})
    meta["citation_id"] = make_citation_id(meta)
    meta["citation_label"] = format_citation_label(meta)
    meta["doc_structure"] = meta.get("doc_structure") or meta.get("section", "unknown")

    enriched = dict(item)
    enriched["metadata"] = meta
    enriched["citation_id"] = meta["citation_id"]
    enriched["source_rank"] = rank
    return enriched


def format_citation_label(metadata: dict[str, Any]) -> str:
    year = metadata.get("year", "?")
    section = metadata.get("section", "?")
    chunk_id = metadata.get("chunk_id", "?")
    paragraph_index = metadata.get("paragraph_index", "?")
    source = metadata.get("source", "?")
    structure = DOC_STRUCTURE_LABELS.get(
        section, metadata.get("doc_structure", section)
    )
    return (
        f"{year} | {structure} | chunk {chunk_id} | ¶{paragraph_index} | {source}"
    )


def build_context_with_citations(docs: list[dict[str, Any]]) -> str:
    blocks = []

    for i, item in enumerate(docs):
        doc = item.get("document", "")
        meta = item.get("metadata") or {}
        cite_id = item.get("citation_id") or make_citation_id(meta)
        label = meta.get("citation_label") or format_citation_label(meta)

        blocks.append(
            f"""
[SOURCE {i + 1}] Citation ID: {cite_id}
Label: {label}
Year: {meta.get("year", "Unknown")}
Section: {meta.get("section", "Unknown")}
File: {meta.get("source", "Unknown")}
Chunk ID: {meta.get("chunk_id", "Unknown")}
Paragraph: {meta.get("paragraph_index", "Unknown")}
Doc structure: {meta.get("doc_structure", "Unknown")}

Content:
{doc}
"""
        )

    return "\n".join(blocks)


def citations_for_ui(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ui_citations = []

    for i, item in enumerate(docs):
        meta = item.get("metadata") or {}
        ui_citations.append({
            "source_num": i + 1,
            "citation_id": item.get("citation_id") or make_citation_id(meta),
            "citation_label": meta.get("citation_label") or format_citation_label(meta),
            "year": meta.get("year"),
            "section": meta.get("section"),
            "chunk_id": meta.get("chunk_id"),
            "paragraph_index": meta.get("paragraph_index"),
            "source_file": meta.get("source"),
            "doc_structure": meta.get("doc_structure"),
            "score": item.get("rerank_score") or item.get("score"),
            "semantic_score": item.get("semantic_score"),
            "bm25_score": item.get("bm25_score"),
            "rerank_score": item.get("rerank_score"),
            "text": item.get("document", ""),
        })

    return ui_citations
