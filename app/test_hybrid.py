from hybrid_retriever import hybrid_retrieve

results = hybrid_retrieve("What was Apple's revenue growth in 2024?", top_k=5)

for r in results:
    print(r["score"])
    print(r["metadata"])
    print(r["document"][:200])
    print("----")