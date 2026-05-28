"""
In-memory caches for query embeddings and hybrid retrieval results.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from typing import Any


def _cache_key(prefix: str, query: str, top_k: int) -> str:
    payload = json.dumps({"q": query, "k": top_k}, sort_keys=True)
    digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
    return f"{prefix}:{digest}"


@lru_cache(maxsize=256)
def _cached_retrieval_key(query: str, top_k: int) -> str:
    return _cache_key("retrieve", query, top_k)


_retrieval_result_store: dict[str, list[dict[str, Any]]] = {}


def get_cached_retrieval(query: str, top_k: int) -> list[dict[str, Any]] | None:
    key = _cached_retrieval_key(query, top_k)
    cached = _retrieval_result_store.get(key)
    if cached is None:
        return None
    return [dict(item) for item in cached]


def set_cached_retrieval(
    query: str,
    top_k: int,
    results: list[dict[str, Any]],
) -> None:
    key = _cached_retrieval_key(query, top_k)
    _retrieval_result_store[key] = [dict(item) for item in results]


def clear_retrieval_cache() -> None:
    _retrieval_result_store.clear()
    _cached_retrieval_key.cache_clear()
