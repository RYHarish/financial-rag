from rag_pipeline import run_retrieval_pipeline

query = "Why did Apple's profit increase?"
result = run_retrieval_pipeline(query)
reranked = result.reranked_docs

for r in reranked:
    print(r["rerank_score"], r["metadata"])