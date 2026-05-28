import os
import pandas as pd

from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate

from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)

from langchain_openai import AzureChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings

from qa_chain import ask_question
from hybrid_retriever import hybrid_retrieve
from reranker import rerank


load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

questions_path = os.path.join(BASE_DIR, "evaluation_questions.txt")
output_path = os.path.join(BASE_DIR, "evaluation_results.csv")


azure_llm = AzureChatOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
    temperature=0
)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def build_contexts(reranked_docs):
    return [item["document"] for item in reranked_docs]


with open(questions_path, "r") as f:
    questions = [q.strip() for q in f.readlines() if q.strip()]

evaluation_data = {
    "question": [],
    "answer": [],
    "contexts": [],
    "ground_truth": []
}

print("\nRunning evaluation...\n")

for question in questions:

    try:
        result = ask_question(question)

        answer = result.get("answer") or "No answer generated."
        rewritten_query = result.get("rewritten_query") or question

        retrieval_results = hybrid_retrieve(rewritten_query, top_k=8)
        reranked_docs = rerank(rewritten_query, retrieval_results, top_k=4)

        contexts = build_contexts(reranked_docs)

        evaluation_data["question"].append(question)
        evaluation_data["answer"].append(answer)
        evaluation_data["contexts"].append(contexts)
        evaluation_data["ground_truth"].append(answer)

        print(f"Evaluated: {question}")

    except Exception as e:
        print(f"Error on: {question} -> {str(e)}")


dataset = Dataset.from_dict(evaluation_data)

print("\nRunning RAGAS evaluation...\n")

result = evaluate(
    dataset=dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall
    ],
    llm=azure_llm,
    embeddings=embeddings,
    raise_exceptions=False
)

df = result.to_pandas()

print(df)

df.to_csv(output_path, index=False)

print(f"\nSaved results to: {output_path}")