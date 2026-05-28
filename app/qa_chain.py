import os
from pathlib import Path

from dotenv import load_dotenv
from openai import AzureOpenAI

from hybrid_retriever import hybrid_retrieve
from reranker import rerank
from query_rewriter import rewrite_query
from guardrails import (
    is_financial_query,
    has_sufficient_context,
    OUT_OF_SCOPE_MESSAGE,
    INSUFFICIENT_CONTEXT_MESSAGE
)

_ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT_DIR / ".env")

client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION")
)

DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT")

SYSTEM_PROMPT = """
You are a financial RAG assistant for Apple 10-K filings.

Rules:
1. Use ONLY the provided retrieved context
2. Do NOT hallucinate or guess when tables are unclear
3. If information is missing or text is garbled, say:
   "Insufficient information in retrieved documents."
4. Cite supporting sources using [SOURCE X]
5. Keep answers concise and factual

Segment / revenue questions:
- "Contributed most to growth" = largest absolute dollar increase in net sales,
  NOT the highest percentage growth rate unless the question asks for % explicitly
- If a STRUCTURED SEGMENT SUMMARY is present, prefer it over raw table text
- Report both metrics when relevant: highest % growth vs largest $ contribution
- State the fiscal year(s) from source metadata when comparing periods
"""


def build_context(docs):

    context_blocks = []

    for i, item in enumerate(docs):

        doc = item.get("document", "")

        metadata = item.get("metadata", {})

        context_blocks.append(
            f"""
SOURCE {i + 1}

Year: {metadata.get("year", "Unknown")}
Section: {metadata.get("section", "Unknown")}
File: {metadata.get("source", "Unknown")}
Chunk ID: {metadata.get("chunk_id", "Unknown")}

Content:
{doc}
"""
        )

    return "\n".join(context_blocks)


def ask_question(query: str):

    if not is_financial_query(query):
        return {
            "original_query": query,
            "rewritten_query": None,
            "answer": OUT_OF_SCOPE_MESSAGE,
            "contexts": []
        }

    rewritten_query = rewrite_query(query) or query

    retrieval_results = hybrid_retrieve(rewritten_query, top_k=8)

    if not has_sufficient_context(retrieval_results):
        return {
            "original_query": query,
            "rewritten_query": rewritten_query,
            "answer": INSUFFICIENT_CONTEXT_MESSAGE,
            "contexts": []
        }

    reranked_docs = rerank(rewritten_query, retrieval_results, top_k=4)

    contexts = [item["document"] for item in reranked_docs]

    context_text = build_context(reranked_docs)

    user_prompt = f"""
Original Question:
{query}

Rewritten Query:
{rewritten_query}

Context:
{context_text}
"""

    response = client.chat.completions.create(
        model=DEPLOYMENT_NAME,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]
    )

    return {
        "original_query": query,
        "rewritten_query": rewritten_query,
        "answer": response.choices[0].message.content,
        "contexts": contexts,
        "source_metadata": [item.get("metadata", {}) for item in reranked_docs],
    }


if __name__ == "__main__":

    while True:
        q = input("\nAsk: ")

        if q.lower() in ["exit", "quit"]:
            break

        out = ask_question(q)
        print("\nAnswer:\n", out["answer"])