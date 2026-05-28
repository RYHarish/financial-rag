import os
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"

ROOT_DIR = Path(__file__).resolve().parent.parent
VECTORSTORE_PATH = str(ROOT_DIR / "vectorstore")

EMBED_MODEL = "BAAI/bge-large-en-v1.5"

SEMANTIC_TOP_K = 50

FINAL_TOP_K = 8

SEMANTIC_WEIGHT = 0.8
BM25_WEIGHT = 0.2

SECTION_BOOSTS = {
    "revenue": {
        "keywords": [
            "revenue",
            "sales",
            "growth",
            "segment",
            "iphone",
            "services"
        ],
        "boost": 1.25
    },
    "risk_factors": {
        "keywords": [
            "risk",
            "uncertainty",
            "supply chain",
            "inflation",
            "macroeconomic"
        ],
        "boost": 1.25
    },
    "management_discussion": {
        "keywords": [
            "margin",
            "operating",
            "cash flow",
            "guidance",
            "expenses"
        ],
        "boost": 1.15
    }
}


@lru_cache(maxsize=1)
def _get_retrieval_state():
    import chromadb
    from chromadb.config import Settings
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL)

    client = chromadb.PersistentClient(
        path=VECTORSTORE_PATH,
        settings=Settings(anonymized_telemetry=False)
    )

    collection = client.get_collection("apple_financial_reports")

    all_docs = collection.get()

    documents = all_docs.get("documents", [])
    metadatas = all_docs.get("metadatas", [])
    ids = all_docs.get("ids", [])

    tokenized_docs = [doc.lower().split() for doc in documents]
    bm25 = BM25Okapi(tokenized_docs)

    return model, collection, documents, metadatas, ids, bm25


def get_section_boost(query, metadata):

    query_lower = query.lower()

    section = metadata.get(
        "section",
        ""
    )

    if section not in SECTION_BOOSTS:
        return 1.0

    config = SECTION_BOOSTS[section]

    if any(
        keyword in query_lower
        for keyword in config["keywords"]
    ):
        return config["boost"]

    return 1.0


def hybrid_retrieve(
    query,
    top_k=FINAL_TOP_K
):

    if not query:
        return []

    model, collection, documents, metadatas, ids, bm25 = _get_retrieval_state()

    query_embedding = model.encode(query).tolist()

    semantic_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=SEMANTIC_TOP_K
    )

    sem_docs = semantic_results.get("documents", [[]])[0]
    sem_metas = semantic_results.get("metadatas", [[]])[0]
    sem_ids = semantic_results.get("ids", [[]])[0]
    sem_dists = semantic_results.get("distances", [[]])[0]

    semantic_map = {}

    for i, doc_id in enumerate(sem_ids):

        semantic_score = (
            1 / (1 + sem_dists[i])
            if i < len(sem_dists)
            else 0.0
        )

        semantic_map[doc_id] = {
            "document": sem_docs[i],
            "metadata": sem_metas[i],
            "semantic_score": semantic_score
        }

    tokenized_query = query.lower().split()

    bm25_scores = bm25.get_scores(tokenized_query)

    max_bm25 = max(bm25_scores) if len(bm25_scores) > 0 else 1.0

    results = {}

    for i, doc_id in enumerate(ids):

        bm25_score = (
            bm25_scores[i] / max_bm25
            if max_bm25 > 0
            else 0.0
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
                "score": combined_score
            }

        elif bm25_score > 0.1:

            metadata = metadatas[i] if i < len(metadatas) else {}

            boosted_score = BM25_WEIGHT * bm25_score
            boosted_score *= get_section_boost(query, metadata)

            results[doc_id] = {
                "document": documents[i],
                "metadata": metadata,
                "score": boosted_score
            }

    ranked = sorted(
        results.values(),
        key=lambda x: x["score"],
        reverse=True
    )

    return ranked[:top_k]
