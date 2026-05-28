import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from rag_pipeline import run_retrieval_pipeline

query = "Which segment contributed most to growth?"

result = run_retrieval_pipeline(query)

print(f"status: {result.status}")
print(f"rewritten: {result.rewritten_query}")
print(f"contexts: {len(result.contexts)}")

if result.reranked_docs:
    meta = result.reranked_docs[0].get("metadata", {})
    print(f"top source: {meta.get('year')} / {meta.get('section')}")
