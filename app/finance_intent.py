"""
Query-aware finance intent detection for conditional retrieval boosting.
"""

from __future__ import annotations

import re
from typing import Any

# Intent → preferred sections and boost multiplier when query matches
FINANCE_INTENTS: dict[str, dict[str, Any]] = {
    "revenue_segment": {
        "patterns": [
            r"\brevenue\b",
            r"\bsegment\b",
            r"\bgrowth\b",
            r"\biphone\b",
            r"\bservices\b",
            r"\bnet sales\b",
        ],
        "sections": {"revenue", "management_discussion"},
        "boost": 1.3,
    },
    "risk": {
        "patterns": [
            r"\brisk\b",
            r"\buncertaint",
            r"\bsupply chain\b",
            r"\binflation\b",
            r"\bcompetitive\b",
        ],
        "sections": {"risk_factors"},
        "boost": 1.3,
    },
    "margins_mda": {
        "patterns": [
            r"\bmargin\b",
            r"\bgross\b",
            r"\boperating expense\b",
            r"\bcash flow\b",
            r"\bguidance\b",
        ],
        "sections": {"management_discussion", "revenue"},
        "boost": 1.2,
    },
    "financial_statements": {
        "patterns": [
            r"\bbalance sheet\b",
            r"\bcash flow statement\b",
            r"\bfinancial statement\b",
            r"\bassets\b",
            r"\bliabilit",
        ],
        "sections": {"financial_statements"},
        "boost": 1.2,
    },
}


def detect_finance_intents(query: str) -> set[str]:
    if not query:
        return set()

    q = query.lower()
    matched = set()

    for intent_name, config in FINANCE_INTENTS.items():
        for pattern in config["patterns"]:
            if re.search(pattern, q):
                matched.add(intent_name)
                break

    return matched


def get_intent_boost(query: str, metadata: dict[str, Any]) -> float:
    """
    Multiply section boost when query intent aligns with chunk section.
    """
    intents = detect_finance_intents(query)
    if not intents:
        return 1.0

    section = metadata.get("section", "")
    multiplier = 1.0

    for intent_name in intents:
        config = FINANCE_INTENTS[intent_name]
        if section in config["sections"]:
            multiplier = max(multiplier, config["boost"])

    return multiplier
