"""Load local markdown and text files into source documents."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .config import DOCS_DIR, SUPPORTED_DOC_SUFFIXES
from .schemas import SourceDocument


def calculate_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _read_text_file(path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gbk", "cp936"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def _title_from_text(path: Path, text: str) -> str:
    for line in text.splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        if cleaned.startswith("#"):
            cleaned = cleaned.lstrip("#").strip()
        return cleaned[:80] or path.stem
    return path.stem


def load_documents(docs_dir: Path = DOCS_DIR) -> list[SourceDocument]:
    docs_dir = Path(docs_dir)
    if not docs_dir.exists():
        return []

    documents: list[SourceDocument] = []
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_DOC_SUFFIXES:
            continue
        if path.name == "cMedQA2_qa.md":
            continue
        text = _read_text_file(path).strip()
        if not text:
            continue
        documents.append(
            SourceDocument(
                path=str(path),
                title=_title_from_text(path, text),
                text=text,
                doc_hash=calculate_hash(text),
            )
        )
    return documents
