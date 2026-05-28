import hashlib
from functools import lru_cache
from pathlib import Path

from chroma_client import create_persistent_client
from finance_intent import detect_finance_intents, get_intent_boost
from rank_bm25 import BM25Okapi
from retrieval_cache import get_cached_retrieval, set_cached_retrieval

ROOT_DIR = Path(__file__).resolve().parent.parent
VECTORSTORE_PATH = str(ROOT_DIR / "vectorstore")

EMBED_MODEL = "BAAI/bge-large-en-v1.5"

SEMANTIC_TOP_K = 50
FINAL_TOP_K = 8

SEMANTIC_WEIGHT = 0.8
BM25_WEIGHT = 0.2

_query_embedding_cache: dict[str, list[float]] = {}


def _encode_query(model, query: str) -> list[float]:
    key = hashlib.sha256(query.encode()).hexdigest()[:16]
    if key not in _query_embedding_cache:
        _query_embedding_cache[key] = model.encode(query).tolist()
    return _query_embedding_cache[key]


SECTION_BOOSTS = {
    "revenue": {
        "keywords": [
            "revenue", "sales", "growth", "segment", "iphone", "services",
        ],
        "boost": 1.25,
    },
    "risk_factors": {
        "keywords": [
            "risk", "uncertainty", "supply chain", "inflation", "macroeconomic",
        ],
        "boost": 1.25,
    },
    "management_discussion": {
        "keywords": [
            "margin", "operating", "cash flow", "guidance", "expenses",
        ],
        "boost": 1.15,
    },
    "financial_statements": {
        "keywords": [
            "balance sheet", "financial statement", "assets", "liabilities",
        ],
        "boost": 1.15,
    },
}


@lru_cache(maxsize=1)
def _get_retrieval_state():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL)
    client = create_persistent_client(VECTORSTORE_PATH)
    collection = client.get_collection("apple_financial_reports")
    all_docs = collection.get()

    documents = all_docs.get("documents", [])
    metadatas = all_docs.get("metadatas", [])
    ids = all_docs.get("ids", [])

    tokenized_docs = [doc.lower().split() for doc in documents]
    bm25 = BM25Okapi(tokenized_docs)

    return model, collection, documents, metadatas, ids, bm25


def get_section_boost(query: str, metadata: dict) -> float:
    query_lower = query.lower()
    section = metadata.get("section", "")

    boost = 1.0

    if section in SECTION_BOOSTS:
        config = SECTION_BOOSTS[section]
        if any(keyword in query_lower for keyword in config["keywords"]):
            boost = config["boost"]

    boost *= get_intent_boost(query, metadata)
    return boost


def hybrid_retrieve(
    query: str,
    top_k: int = FINAL_TOP_K,
    *,
    use_cache: bool = True,
) -> list[dict]:
    if not query:
        return []

    if use_cache:
        cached = get_cached_retrieval(query, top_k)
        if cached is not None:
            return cached

    model, collection, documents, metadatas, ids, bm25 = _get_retrieval_state()

    query_embedding = _encode_query(model, query)

    semantic_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=SEMANTIC_TOP_K,
    )

    sem_docs = semantic_results.get("documents", [[]])[0]
    sem_metas = semantic_results.get("metadatas", [[]])[0]
    sem_ids = semantic_results.get("ids", [[]])[0]
    sem_dists = semantic_results.get("distances", [[]])[0]

    semantic_map = {}

    for i, doc_id in enumerate(sem_ids):
        semantic_score = (
            1 / (1 + sem_dists[i]) if i < len(sem_dists) else 0.0
        )
        semantic_map[doc_id] = {
            "document": sem_docs[i],
            "metadata": sem_metas[i],
            "semantic_score": semantic_score,
            "chroma_id": doc_id,
        }

    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)
    max_bm25 = max(bm25_scores) if len(bm25_scores) > 0 else 1.0

    results = {}

    for i, doc_id in enumerate(ids):
        bm25_score = (
            bm25_scores[i] / max_bm25 if max_bm25 > 0 else 0.0
        )

        if doc_id in semantic_map:
            metadata = semantic_map[doc_id]["metadata"]
            combined_score = (
                SEMANTIC_WEIGHT * semantic_map[doc_id]["semantic_score"]
                + BM25_WEIGHT * bm25_score
            )
            combined_score *= get_section_boost(query, metadata)

            results[doc_id] = {
                "document": semantic_map[doc_id]["document"],
                "metadata": metadata,
                "score": combined_score,
                "semantic_score": semantic_map[doc_id]["semantic_score"],
                "bm25_score": bm25_score,
                "chroma_id": doc_id,
            }

        elif bm25_score > 0.1:
            metadata = metadatas[i] if i < len(metadatas) else {}
            boosted_score = BM25_WEIGHT * bm25_score
            boosted_score *= get_section_boost(query, metadata)

            results[doc_id] = {
                "document": documents[i],
                "metadata": metadata,
                "score": boosted_score,
                "semantic_score": 0.0,
                "bm25_score": bm25_score,
                "chroma_id": doc_id,
            }

    ranked = sorted(results.values(), key=lambda x: x["score"], reverse=True)
    final = ranked[:top_k]

    if use_cache:
        set_cached_retrieval(query, top_k, final)

    return final


def get_detected_intents(query: str) -> list[str]:
    return sorted(detect_finance_intents(query))
