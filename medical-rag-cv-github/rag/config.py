"""Configuration for the local medical RAG application."""

from __future__ import annotations

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BASE_DIR.parent
DOCS_DIR = Path(os.getenv("MEDICAL_RAG_DOCS_DIR", BASE_DIR / "docs"))
AUTO_INGEST_ON_STARTUP = os.getenv("MEDICAL_RAG_AUTO_INGEST", "0").lower() in {"1", "true", "yes", "on"}

COLLECTION_NAME = os.getenv("MEDICAL_RAG_COLLECTION", "medical_qa_rag")

MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
MILVUS_USER = os.getenv("MILVUS_USER", "")
MILVUS_PASSWORD = os.getenv("MILVUS_PASSWORD", "")
MILVUS_CONNECT_TIMEOUT = float(os.getenv("MILVUS_CONNECT_TIMEOUT", "10"))
MILVUS_SEARCH_TIMEOUT = float(os.getenv("MILVUS_SEARCH_TIMEOUT", "30"))
MILVUS_QUERY_TIMEOUT = float(os.getenv("MILVUS_QUERY_TIMEOUT", "10"))

EMBEDDING_MODEL_PATH = Path(
    os.getenv(
        "MEDICAL_RAG_EMBEDDING_MODEL",
        PROJECT_DIR / "models" / "models" / "Qwen" / "Qwen3-Embedding-0___6B",
    )
)
RERANK_MODEL_PATH = Path(
    os.getenv(
        "MEDICAL_RAG_RERANK_MODEL",
        PROJECT_DIR / "models" / "models" / "BAAI" / "bge-reranker-v2-m3",
    )
)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "ollama")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "deepseek-r1:7b")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))

PARENT_CHUNK_SIZE = int(os.getenv("MEDICAL_RAG_PARENT_CHUNK_SIZE", "1000"))
PARENT_CHUNK_OVERLAP = int(os.getenv("MEDICAL_RAG_PARENT_CHUNK_OVERLAP", "150"))
CHILD_CHUNK_SIZE = int(os.getenv("MEDICAL_RAG_CHILD_CHUNK_SIZE", "250"))
CHILD_CHUNK_OVERLAP = int(os.getenv("MEDICAL_RAG_CHILD_CHUNK_OVERLAP", "50"))
INGEST_BATCH_SIZE = int(os.getenv("MEDICAL_RAG_INGEST_BATCH_SIZE", "128"))

RETRIEVE_TOP_K_CHILDREN = int(os.getenv("MEDICAL_RAG_CHILD_TOP_K", "40"))
RERANK_TOP_K_PARENTS = int(os.getenv("MEDICAL_RAG_PARENT_TOP_K", "5"))
RERANK_THRESHOLD = float(os.getenv("MEDICAL_RAG_RERANK_THRESHOLD", "0.0"))
MAX_CONTEXT_CHARS = int(os.getenv("MEDICAL_RAG_MAX_CONTEXT_CHARS", "4500"))

SUPPORTED_DOC_SUFFIXES = {".md", ".txt"}
