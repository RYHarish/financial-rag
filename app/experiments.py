"""Experiment tracking for prompt / model / pipeline versions."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
EXPERIMENTS_LOG = ROOT_DIR / "logs" / "experiments.jsonl"

PROMPT_VERSION = "v3-citations-trace"
PIPELINE_VERSION = "v2-unified-rag"
RETRIEVAL_VERSION = "hybrid-bm25-intent-v1"


def get_model_version() -> str:
    return os.getenv("AZURE_OPENAI_DEPLOYMENT", "unknown-deployment")


def experiment_metadata(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    meta = {
        "prompt_version": PROMPT_VERSION,
        "pipeline_version": PIPELINE_VERSION,
        "retrieval_version": RETRIEVAL_VERSION,
        "model_version": get_model_version(),
        "embedding_model": "BAAI/bge-large-en-v1.5",
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    }
    if extra:
        meta.update(extra)
    return meta


def log_experiment(record: dict[str, Any]) -> None:
    EXPERIMENTS_LOG.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **experiment_metadata(),
        **record,
    }
    with open(EXPERIMENTS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")
