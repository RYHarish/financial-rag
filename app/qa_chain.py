import os
import time
from pathlib import Path

from dotenv import load_dotenv
from experiments import PROMPT_VERSION, experiment_metadata, log_experiment
from openai import AzureOpenAI
from perf_tracking import PipelineTimings, track_stage
from rag_pipeline import run_retrieval_pipeline

_ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT_DIR / ".env")

client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
)

DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT")

SYSTEM_PROMPT = """
You are a financial RAG assistant for Apple 10-K filings.

Rules:
1. Use ONLY the provided retrieved context
2. Do NOT hallucinate or guess when tables are unclear
3. If information is missing or text is garbled, say:
   "Insufficient information in retrieved documents."
4. Cite every factual claim using [SOURCE N] matching the context blocks
5. When possible, also reference Citation ID shown in the source header
6. Keep answers concise and factual

Segment / revenue questions:
- "Contributed most to growth" = largest absolute dollar increase in net sales,
  NOT the highest percentage growth rate unless the question asks for % explicitly
- If a STRUCTURED SEGMENT SUMMARY is present, prefer it over raw table text
- Report both metrics when relevant: highest % growth vs largest $ contribution
- State the fiscal year(s) from source metadata when comparing periods
"""


def _generate_answer(
    original_query: str,
    rewritten_query: str,
    context_text: str,
    timings: PipelineTimings,
) -> str:
    user_prompt = f"""
Original Question:
{original_query}

Rewritten Query:
{rewritten_query}

Context:
{context_text}
"""

    with track_stage(timings, "generation_ms"):
        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )

    return response.choices[0].message.content


def ask_question(
    query: str,
    *,
    use_cache: bool = True,
    log_experiment_run: bool = True,
) -> dict:
    """
    Full Q&A: canonical retrieval pipeline + grounded generation.
    """
    pipeline_start = time.perf_counter()
    pipeline = run_retrieval_pipeline(query, use_cache=use_cache)

    timings = PipelineTimings()
    timings.rewrite_ms = pipeline.timings_ms.get("rewrite_ms", 0.0)
    timings.retrieval_ms = pipeline.timings_ms.get("retrieval_ms", 0.0)
    timings.rerank_ms = pipeline.timings_ms.get("rerank_ms", 0.0)

    base_response = {
        "original_query": pipeline.original_query,
        "rewritten_query": pipeline.rewritten_query,
        "contexts": pipeline.contexts,
        "source_metadata": pipeline.source_metadata,
        "citations": pipeline.citations,
        "status": pipeline.status,
        "finance_intents": pipeline.finance_intents,
        "trace": pipeline.trace,
        "timings_ms": pipeline.timings_ms,
        "experiment": experiment_metadata({"prompt_version": PROMPT_VERSION}),
    }

    if pipeline.status != "success":
        timings.total_ms = (time.perf_counter() - pipeline_start) * 1000
        base_response["answer"] = pipeline.message
        base_response["timings_ms"] = timings.to_dict()

        if log_experiment_run:
            log_experiment({
                "query": query,
                "status": pipeline.status,
                "timings_ms": timings.to_dict(),
            })

        return base_response

    answer = _generate_answer(
        pipeline.original_query,
        pipeline.rewritten_query,
        pipeline.context_text,
        timings,
    )

    timings.total_ms = (time.perf_counter() - pipeline_start) * 1000
    base_response["answer"] = answer
    base_response["timings_ms"] = timings.to_dict()

    if log_experiment_run:
        log_experiment({
            "query": query,
            "rewritten_query": pipeline.rewritten_query,
            "status": pipeline.status,
            "finance_intents": pipeline.finance_intents,
            "citation_ids": [c.get("citation_id") for c in pipeline.citations],
            "timings_ms": timings.to_dict(),
        })

    return base_response


if __name__ == "__main__":

    while True:
        q = input("\nAsk: ")

        if q.lower() in ["exit", "quit"]:
            break

        out = ask_question(q)
        print("\nAnswer:\n", out["answer"])
        print("\nTimings:", out.get("timings_ms"))
