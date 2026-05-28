import os
from pathlib import Path

import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
from ground_truth import get_ground_truth, load_ground_truth
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import AzureChatOpenAI
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from experiments import experiment_metadata, log_experiment
from qa_chain import ask_question

_ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT_DIR / ".env")

questions_path = _ROOT_DIR / "evaluation_questions.txt"
output_path = _ROOT_DIR / "evaluation_results.csv"

azure_llm = AzureChatOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
    temperature=0,
)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

labels = load_ground_truth()

with open(questions_path, "r") as f:
    questions = [q.strip() for q in f.readlines() if q.strip()]

evaluation_data = {
    "question": [],
    "answer": [],
    "contexts": [],
    "ground_truth": [],
    "rewritten_query": [],
    "status": [],
    "has_label": [],
}

print(f"\nRunning evaluation ({len(questions)} questions, {len(labels)} ground-truth labels)...\n")

for question in questions:

    try:
        result = ask_question(question, log_experiment_run=False)

        answer = result.get("answer") or "No answer generated."
        contexts = result.get("contexts") or []
        label = get_ground_truth(question)

        if not label:
            print(f"WARNING: no ground truth for: {question}")
            label = ""

        evaluation_data["question"].append(question)
        evaluation_data["answer"].append(answer)
        evaluation_data["contexts"].append(contexts)
        evaluation_data["ground_truth"].append(label)
        evaluation_data["rewritten_query"].append(
            result.get("rewritten_query") or question
        )
        evaluation_data["status"].append(result.get("status", "unknown"))
        evaluation_data["has_label"].append(bool(label))

        print(f"Evaluated: {question} [{result.get('status')}] label={'yes' if label else 'no'}")

    except Exception as e:
        print(f"Error on: {question} -> {str(e)}")

dataset = Dataset.from_dict({
    "question": evaluation_data["question"],
    "answer": evaluation_data["answer"],
    "contexts": evaluation_data["contexts"],
    "ground_truth": evaluation_data["ground_truth"],
})

print("\nRunning RAGAS evaluation...\n")

result = evaluate(
    dataset=dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ],
    llm=azure_llm,
    embeddings=embeddings,
    raise_exceptions=False,
)

df = result.to_pandas()
df.to_csv(output_path, index=False)

log_experiment({
    "event": "ragas_evaluation",
    "num_questions": len(evaluation_data["question"]),
    "labeled_questions": sum(evaluation_data["has_label"]),
    "mean_scores": df.mean(numeric_only=True).to_dict(),
})

print(df)
print(f"\nSaved results to: {output_path}")
