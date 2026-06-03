"""Shared data models for RAG, API, and UI responses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class SourceDocument:
    path: str
    title: str
    text: str
    doc_hash: str


@dataclass(slots=True)
class ChunkRecord:
    child_text: str
    parent_text: str
    parent_id: str
    chunk_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievedContext:
    text: str
    score: float
    metadata: dict[str, Any]

    def to_source_dict(self) -> dict[str, Any]:
        title = self.metadata.get("title") or "未命名资料"
        source_path = self.metadata.get("source_path") or ""
        return {
            "title": title,
            "source_path": source_path,
            "score": round(float(self.score), 4),
            "snippet": self.text[:360],
        }


@dataclass(slots=True)
class AnswerBundle:
    answer: str
    sources: list[dict[str, Any]]
    safety_notice: str
    used_context: bool
    answer_mode: str = "rag"
    fallback_reason: str = ""
