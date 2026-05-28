"""Load evaluation ground-truth labels."""

from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
GROUND_TRUTH_PATH = ROOT_DIR / "evaluation_ground_truth.json"


def load_ground_truth() -> dict[str, str]:
    if not GROUND_TRUTH_PATH.exists():
        return {}

    with open(GROUND_TRUTH_PATH, encoding="utf-8") as f:
        records = json.load(f)

    return {
        item["question"].strip(): item["ground_truth"].strip()
        for item in records
        if item.get("question") and item.get("ground_truth")
    }


def get_ground_truth(question: str) -> str | None:
    return load_ground_truth().get(question.strip())
