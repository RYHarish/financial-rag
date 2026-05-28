"""Chunk metadata enrichment for indexing."""

from __future__ import annotations

DOC_STRUCTURE_MAP = {
    "risk_factors": "item_1a_risk_factors",
    "management_discussion": "item_7_mda",
    "revenue": "item_7_mda_revenue_tables",
    "financial_statements": "item_8_financial_statements",
}


def build_chunk_metadata(
    *,
    company: str,
    year: str,
    source: str,
    section: str,
    chunk_id: int,
    paragraph_index: int,
    global_chunk_id: int,
) -> dict:
    doc_structure = DOC_STRUCTURE_MAP.get(section, section)

    return {
        "company": company,
        "year": year,
        "source": source,
        "section": section,
        "chunk_id": chunk_id,
        "paragraph_index": paragraph_index,
        "doc_structure": doc_structure,
        "global_chunk_id": global_chunk_id,
        "citation_id": f"{year}_{section}_{chunk_id}",
    }
