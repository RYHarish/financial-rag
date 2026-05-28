from pathlib import Path

from chroma_client import create_persistent_client
from sentence_transformers import SentenceTransformer

_ROOT_DIR = Path(__file__).resolve().parent.parent
VECTORSTORE_PATH = str(_ROOT_DIR / "vectorstore")

model = SentenceTransformer("BAAI/bge-large-en-v1.5")

client = create_persistent_client(VECTORSTORE_PATH)

collection = client.get_collection("apple_financial_reports")


def retrieve(query: str, top_k: int = 5):

    if not query:
        return []

    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    ids = results.get("ids", [[]])[0]
    distances = results.get("distances", [[]])[0]

    output = []

    for i in range(len(docs)):

        score = 1 / (1 + distances[i]) if i < len(distances) else 0.0

        output.append({
            "document": docs[i],
            "metadata": metas[i] if i < len(metas) else {},
            "id": ids[i] if i < len(ids) else "",
            "score": score
        })

    return output