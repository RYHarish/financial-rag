"""Latency tracking for pipeline stages."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Generator


@dataclass
class PipelineTimings:
    rewrite_ms: float = 0.0
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, float]:
        base = {
            "rewrite_ms": self.rewrite_ms,
            "retrieval_ms": self.retrieval_ms,
            "rerank_ms": self.rerank_ms,
            "generation_ms": self.generation_ms,
            "total_ms": self.total_ms,
        }
        base.update(self.extra)
        return base


@contextmanager
def track_stage(timings: PipelineTimings, field_name: str) -> Generator[None, None, None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000
        if hasattr(timings, field_name):
            setattr(timings, field_name, elapsed_ms)
        else:
            timings.extra[field_name] = elapsed_ms
