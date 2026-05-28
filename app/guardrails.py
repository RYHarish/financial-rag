FINANCIAL_KEYWORDS = {
    "revenue", "profit", "income", "margin", "cash flow",
    "financial", "balance sheet", "expense", "expenses",
    "sales", "earnings", "growth", "quarter", "fiscal",
    "segment", "risk", "guidance", "operating",
    "apple", "10-k", "10-q", "filing", "company"
}

OUT_OF_SCOPE_MESSAGE = "Query is out of financial domain scope."
INSUFFICIENT_CONTEXT_MESSAGE = "Insufficient information in retrieved documents."


def is_financial_query(query: str) -> bool:
    if not query or not isinstance(query, str):
        return False

    q = query.lower()
    return any(keyword in q for keyword in FINANCIAL_KEYWORDS)


def _extract_score(item):
    if isinstance(item, dict):
        return (
            item.get("score")
            or item.get("rerank_score")
            or item.get("retrieval_score")
            or 0.0
        )

    if isinstance(item, (tuple, list)) and len(item) > 0:
        return item[0]

    return 0.0


def has_sufficient_context(retrieval_results, threshold: float = 0.25) -> bool:
    if not retrieval_results:
        return False

    scores = [_extract_score(item) for item in retrieval_results]

    if not scores:
        return False

    top_score = max(scores)

    return float(top_score) >= threshold