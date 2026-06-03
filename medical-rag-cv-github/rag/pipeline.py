"""End-to-end local medical RAG pipeline."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from .config import (
    COLLECTION_NAME,
    DOCS_DIR,
    INGEST_BATCH_SIZE,
    MAX_CONTEXT_CHARS,
    RERANK_THRESHOLD,
    RERANK_TOP_K_PARENTS,
    RETRIEVE_TOP_K_CHILDREN,
)
from .document_loader import load_documents
from .embedding import EmbeddingEngine
from .logger import logger
from .llm_client import OllamaChatClient
from .milvus_store import MilvusStore
from .prompt import build_direct_messages, build_messages
from .rerank import RerankEngine
from .safety import build_safety_notice, detect_risk_categories
from .schemas import AnswerBundle, RetrievedContext
from .text_splitter import parent_child_chunking


class MedicalRAGPipeline:
    def __init__(self):
        logger.info("rag_init_start | collection=%s | docs_dir=%s", COLLECTION_NAME, DOCS_DIR)
        self.embedding = EmbeddingEngine()
        logger.info("embedding_ready | dimension=%s", self.embedding.dimension)
        self.rerank = RerankEngine()
        logger.info("rerank_status | active=%s | error=%s", self.rerank.is_active, self.rerank.error)
        self.store = MilvusStore(collection_name=COLLECTION_NAME, dimension=self.embedding.dimension)
        logger.info("milvus_store_ready | collection=%s", COLLECTION_NAME)
        self.llm = OllamaChatClient()
        self.last_ingest_stats: dict[str, Any] = {}
        self.last_error = ""
        logger.info("rag_init_complete")

    @staticmethod
    def check_milvus() -> tuple[bool, str]:
        return MilvusStore.check_connection()

    def ingest_docs(self, rebuild: bool = False) -> dict[str, Any]:
        logger.info("ingest_start | docs_dir=%s | rebuild=%s", DOCS_DIR, rebuild)
        try:
            documents = load_documents(DOCS_DIR)
            logger.info("docs_scanned | count=%s", len(documents))
            if rebuild:
                logger.warning("collection_rebuild_requested | collection=%s", COLLECTION_NAME)
                self.store.drop_collection()

            existing_hashes = set() if rebuild else self.store.existing_doc_hashes([doc.doc_hash for doc in documents])
            new_documents = [doc for doc in documents if doc.doc_hash not in existing_hashes]

            inserted_chunks = 0
            total_chunks = 0
            for document in new_documents:
                records = parent_child_chunking(document)
                total_chunks += len(records)
                logger.info(
                    "doc_chunked | title=%s | chunks=%s | path=%s",
                    document.title,
                    len(records),
                    document.path,
                )
                if not records:
                    continue
                document_inserted = 0
                total_batches = (len(records) + INGEST_BATCH_SIZE - 1) // INGEST_BATCH_SIZE
                for batch_index, start in enumerate(range(0, len(records), INGEST_BATCH_SIZE), 1):
                    batch_records = records[start : start + INGEST_BATCH_SIZE]
                    logger.info(
                        "embedding_batch_start | title=%s | batch=%s/%s | batch_size=%s",
                        document.title,
                        batch_index,
                        total_batches,
                        len(batch_records),
                    )
                    embeddings = self.embedding.get_embeddings([record.child_text for record in batch_records])
                    logger.info(
                        "embedding_batch_complete | title=%s | batch=%s/%s | vectors=%s",
                        document.title,
                        batch_index,
                        total_batches,
                        len(embeddings),
                    )
                    inserted = self.store.insert_records(batch_records, embeddings)
                    document_inserted += inserted
                    inserted_chunks += inserted
                    logger.info(
                        "ingest_progress | title=%s | batch=%s/%s | document_inserted=%s/%s | total_inserted=%s",
                        document.title,
                        batch_index,
                        total_batches,
                        document_inserted,
                        len(records),
                        inserted_chunks,
                    )
                logger.info("doc_inserted | title=%s | inserted_chunks=%s", document.title, document_inserted)

            stats = {
                "docs_dir": str(DOCS_DIR),
                "total_documents": len(documents),
                "new_documents": len(new_documents),
                "skipped_documents": len(documents) - len(new_documents),
                "total_chunks": total_chunks,
                "inserted_chunks": inserted_chunks,
                "batch_size": INGEST_BATCH_SIZE,
                "rebuild": rebuild,
                "rerank_active": self.rerank.is_active,
                "rerank_error": self.rerank.error,
            }
            self.last_ingest_stats = stats
            logger.info("ingest_complete | stats=%s", stats)
            return stats
        except Exception as exc:
            self.last_error = str(exc)
            logger.exception("ingest_failed | error=%s", exc)
            raise

    def retrieve(self, question: str) -> list[RetrievedContext]:
        logger.info("retrieve_start | question=%s", question[:120])
        embeddings = self.embedding.get_embeddings([question])
        if not embeddings:
            logger.warning("retrieve_no_embedding")
            return []
        logger.debug("query_embedding_ready | dimension=%s", len(embeddings[0]))
        raw_rows = self.store.search(embeddings[0], top_k=RETRIEVE_TOP_K_CHILDREN)
        logger.info("milvus_search_complete | raw_hits=%s", len(raw_rows))

        unique: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
        for row in raw_rows:
            metadata = row.get("metadata") or {}
            parent_text = metadata.get("parent_text") or row.get("text") or ""
            if not parent_text:
                continue
            key = parent_text
            if key not in unique:
                unique[key] = {
                    "text": parent_text,
                    "metadata": metadata,
                    "score": float(row.get("score") or 0.0),
                }

        candidates = list(unique.values())
        logger.info("parent_dedup_complete | parent_candidates=%s", len(candidates))
        if not candidates:
            return []

        candidate_texts = [item["text"] for item in candidates]
        logger.info("rerank_start | active=%s | candidates=%s", self.rerank.is_active, len(candidate_texts))
        reranked = self.rerank.rerank(
            question,
            candidate_texts,
            top_k=RERANK_TOP_K_PARENTS,
            threshold=RERANK_THRESHOLD,
        )
        text_to_candidate = {item["text"]: item for item in candidates}
        contexts: list[RetrievedContext] = []
        for text, score in reranked:
            original = text_to_candidate.get(text, {})
            contexts.append(
                RetrievedContext(
                    text=text,
                    score=score,
                    metadata=dict(original.get("metadata") or {}),
                )
            )
        logger.info("retrieve_complete | final_contexts=%s", len(contexts))
        return contexts

    def direct_answer(self, question: str, fallback_reason: str = "") -> AnswerBundle:
        categories = detect_risk_categories(question)
        logger.warning(
            "fallback_direct_answer_start | reason=%s | risk_categories=%s | question=%s",
            fallback_reason,
            categories,
            question[:120],
        )
        messages = build_direct_messages(question, fallback_reason)
        answer = self.llm.chat(messages)
        safety_notice = build_safety_notice(question)
        logger.info("fallback_direct_answer_complete | answer_chars=%s", len(answer))
        return AnswerBundle(
            answer=answer,
            sources=[],
            safety_notice=safety_notice,
            used_context=False,
            answer_mode="direct_fallback",
            fallback_reason=fallback_reason,
        )

    def answer(self, question: str) -> AnswerBundle:
        categories = detect_risk_categories(question)
        logger.info("answer_start | risk_categories=%s | question=%s", categories, question[:120])
        try:
            contexts = self.retrieve(question)
        except Exception as exc:
            self.last_error = str(exc)
            logger.exception("retrieve_failed_fallback | error=%s", exc)
            return self.direct_answer(question, f"RAG 检索失败：{exc}")

        if not contexts:
            logger.warning("retrieve_empty_fallback | question=%s", question[:120])
            return self.direct_answer(question, "本地知识库没有召回可用资料")

        messages = build_messages(question, contexts, MAX_CONTEXT_CHARS)
        logger.info("rag_answer_generation_start | contexts=%s", len(contexts))
        answer = self.llm.chat(messages)
        safety_notice = build_safety_notice(question)
        sources = [context.to_source_dict() for context in contexts]
        logger.info("rag_answer_generation_complete | answer_chars=%s | sources=%s", len(answer), len(sources))
        return AnswerBundle(
            answer=answer,
            sources=sources,
            safety_notice=safety_notice,
            used_context=bool(contexts),
            answer_mode="rag",
        )

    def health(self) -> dict[str, Any]:
        milvus_ok, milvus_error = self.check_milvus()
        ollama_ok, ollama_error = self.llm.health()
        return {
            "milvus_ok": milvus_ok,
            "milvus_error": milvus_error,
            "ollama_ok": ollama_ok,
            "ollama_error": ollama_error,
            "collection": COLLECTION_NAME,
            "docs_dir": str(DOCS_DIR),
            "embedding_dimension": getattr(self.embedding, "dimension", None),
            "rerank_active": self.rerank.is_active,
            "rerank_error": self.rerank.error,
            "last_ingest_stats": self.last_ingest_stats,
            "last_error": self.last_error,
        }
