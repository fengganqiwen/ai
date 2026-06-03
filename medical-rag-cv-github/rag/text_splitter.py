"""Parent-child text splitting without external LangChain dependency."""

from __future__ import annotations

import re
import uuid

from .config import (
    CHILD_CHUNK_OVERLAP,
    CHILD_CHUNK_SIZE,
    PARENT_CHUNK_OVERLAP,
    PARENT_CHUNK_SIZE,
)
from .schemas import ChunkRecord, SourceDocument


PARENT_SEPARATORS = ["\n\n", "\n", "。", "；", "，", " "]
CHILD_SEPARATORS = ["\n\n", "\n", "。", "；", "，", "、", " "]


def _split_qa_blocks(text: str) -> list[str]:
    if "---" not in text:
        return []
    blocks = [part.strip() for part in re.split(r"(?:^|\n)\s*---\s*(?:\n|$)", text)]
    blocks = [block for block in blocks if block]
    return blocks if len(blocks) > 1 else []


def _split_once(text: str, chunk_size: int, chunk_overlap: int, separators: list[str]) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        window = text[start:end]
        split_at = -1
        if end < text_len:
            for sep in separators:
                idx = window.rfind(sep)
                if idx > max(80, chunk_size // 3):
                    split_at = idx + len(sep)
                    break
        if split_at > 0:
            end = start + split_at
            window = text[start:end]
        chunk = window.strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_len:
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks


def parent_child_chunking(document: SourceDocument) -> list[ChunkRecord]:
    qa_blocks = _split_qa_blocks(document.text)
    parent_chunks = qa_blocks or _split_once(
        document.text,
        chunk_size=PARENT_CHUNK_SIZE,
        chunk_overlap=PARENT_CHUNK_OVERLAP,
        separators=PARENT_SEPARATORS,
    )

    records: list[ChunkRecord] = []
    for parent_index, parent_text in enumerate(parent_chunks):
        parent_id = str(uuid.uuid4())
        if qa_blocks and len(parent_text) <= PARENT_CHUNK_SIZE:
            child_chunks = [parent_text]
        else:
            child_chunks = _split_once(
                parent_text,
                chunk_size=CHILD_CHUNK_SIZE,
                chunk_overlap=CHILD_CHUNK_OVERLAP,
                separators=CHILD_SEPARATORS,
            )
        for child_index, child_text in enumerate(child_chunks):
            records.append(
                ChunkRecord(
                    child_text=child_text,
                    parent_text=parent_text,
                    parent_id=parent_id,
                    chunk_id=f"{document.doc_hash}:{parent_index}:{child_index}",
                    metadata={
                        "source_path": document.path,
                        "title": document.title,
                        "doc_hash": document.doc_hash,
                        "parent_id": parent_id,
                        "chunk_id": f"{document.doc_hash}:{parent_index}:{child_index}",
                        "parent_text": parent_text,
                    },
                )
            )
    return records
