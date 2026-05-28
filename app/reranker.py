from functools import lru_cache


@lru_cache(maxsize=1)
def _get_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def _normalize_input(retrieved_docs):
    normalized = []

    for item in retrieved_docs:

        if isinstance(item, dict):
            doc = item.get("document")
            metadata = item.get("metadata", {})
            retrieval_score = item.get("score", 0.0)

        elif isinstance(item, (tuple, list)):
            if len(item) == 3:
                doc, metadata, retrieval_score = item
            elif len(item) == 2:
                doc, metadata = item
                retrieval_score = 0.0
            else:
                continue
        else:
            continue

        if not doc:
            continue

        normalized.append((doc, metadata, retrieval_score))

    return normalized


def rerank(query, retrieved_docs, top_k=4):

    if not query or not retrieved_docs:
        return []

    normalized_docs = _normalize_input(retrieved_docs)

    if not normalized_docs:
        return []

    reranker_model = _get_reranker()

    pairs = [(query, doc) for doc, _, _ in normalized_docs]

    scores = reranker_model.predict(pairs)

    reranked = []

    for ce_score, (doc, metadata, retrieval_score) in zip(scores, normalized_docs):

        reranked.append({
            "document": doc,
            "metadata": metadata,
            "retrieval_score": float(retrieval_score),
            "rerank_score": float(ce_score)
        })

    reranked.sort(key=lambda x: x["rerank_score"], reverse=True)

    return reranked[:top_k]
