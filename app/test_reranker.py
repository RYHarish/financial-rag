from hybrid_retriever import hybrid_retrieve
from reranker import rerank

results = hybrid_retrieve("Why did Apple's profit increase?", top_k=8)

reranked = rerank("Why did Apple's profit increase?", results, top_k=4)

for r in reranked:
    print(r["rerank_score"], r["metadata"])