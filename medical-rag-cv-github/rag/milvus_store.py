"""Milvus storage and retrieval for local medical RAG chunks."""

from __future__ import annotations

import time
from typing import Any

from .config import (
    COLLECTION_NAME,
    MILVUS_CONNECT_TIMEOUT,
    MILVUS_HOST,
    MILVUS_PASSWORD,
    MILVUS_PORT,
    MILVUS_QUERY_TIMEOUT,
    MILVUS_SEARCH_TIMEOUT,
    MILVUS_USER,
)
from .logger import logger
from .schemas import ChunkRecord


class MilvusStore:
    def __init__(self, collection_name: str = COLLECTION_NAME, dimension: int = 1024):
        try:
            from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, connections, utility
        except Exception as exc:
            raise RuntimeError("缺少 pymilvus，请先安装 requirements.txt 中的依赖。") from exc

        self.Collection = Collection
        self.CollectionSchema = CollectionSchema
        self.DataType = DataType
        self.FieldSchema = FieldSchema
        self.connections = connections
        self.utility = utility
        self.collection_name = collection_name
        self.dimension = dimension
        logger.info("milvus_connect_start | host=%s | port=%s | collection=%s", MILVUS_HOST, MILVUS_PORT, collection_name)

        connect_kwargs: dict[str, Any] = {
            "host": MILVUS_HOST,
            "port": MILVUS_PORT,
            "timeout": MILVUS_CONNECT_TIMEOUT,
        }
        if MILVUS_USER and MILVUS_PASSWORD:
            connect_kwargs.update({"user": MILVUS_USER, "password": MILVUS_PASSWORD})
        self.connections.connect("default", **connect_kwargs)
        self.collection = self._init_collection()
        self.collection.load()
        logger.info("milvus_connect_complete | collection=%s | dimension=%s", collection_name, dimension)

    @classmethod
    def check_connection(cls) -> tuple[bool, str]:
        try:
            from pymilvus import connections

            kwargs: dict[str, Any] = {
                "host": MILVUS_HOST,
                "port": MILVUS_PORT,
                "timeout": 5,
            }
            if MILVUS_USER and MILVUS_PASSWORD:
                kwargs.update({"user": MILVUS_USER, "password": MILVUS_PASSWORD})
            connections.connect("health_check", **kwargs)
            connections.disconnect("health_check")
            return True, ""
        except Exception as exc:
            return False, str(exc)

    def _init_collection(self):
        if self.utility.has_collection(self.collection_name):
            logger.info("milvus_collection_found | collection=%s", self.collection_name)
            return self.Collection(self.collection_name)

        logger.info("milvus_collection_create_start | collection=%s | dimension=%s", self.collection_name, self.dimension)
        fields = [
            self.FieldSchema(name="id", dtype=self.DataType.INT64, is_primary=True, auto_id=True),
            self.FieldSchema(name="text", dtype=self.DataType.VARCHAR, max_length=65535),
            self.FieldSchema(name="metadata", dtype=self.DataType.JSON),
            self.FieldSchema(name="embedding", dtype=self.DataType.FLOAT_VECTOR, dim=self.dimension),
        ]
        schema = self.CollectionSchema(fields, description="Local medical RAG knowledge base")
        collection = self.Collection(self.collection_name, schema)
        collection.create_index(
            field_name="embedding",
            index_params={
                "metric_type": "COSINE",
                "index_type": "HNSW",
                "params": {"M": 8, "efConstruction": 64},
            },
        )
        logger.info("milvus_collection_create_complete | collection=%s", self.collection_name)
        return collection

    def drop_collection(self) -> None:
        if self.utility.has_collection(self.collection_name):
            logger.warning("milvus_collection_drop | collection=%s", self.collection_name)
            self.utility.drop_collection(self.collection_name)
        self.collection = self._init_collection()
        self.collection.load()

    def existing_doc_hashes(self, doc_hashes: list[str]) -> set[str]:
        existing: set[str] = set()
        logger.debug("milvus_existing_hash_check_start | count=%s", len(doc_hashes))
        for doc_hash in doc_hashes:
            hits = self.collection.query(
                expr=f'metadata["doc_hash"] == "{doc_hash}"',
                output_fields=["id"],
                limit=1,
                timeout=MILVUS_QUERY_TIMEOUT,
            )
            if hits:
                existing.add(doc_hash)
        return existing

    def insert_records(self, records: list[ChunkRecord], embeddings: list[list[float]]) -> int:
        if not records:
            return 0
        now = time.time()
        texts = [record.child_text for record in records]
        metadatas = []
        for record in records:
            metadata = dict(record.metadata)
            metadata.setdefault("created_at", now)
            metadatas.append(metadata)
        self.collection.insert([texts, metadatas, embeddings])
        self.collection.flush()
        logger.info("milvus_insert_complete | records=%s", len(records))
        return len(records)

    def search(self, query_embedding: list[float], top_k: int) -> list[dict[str, Any]]:
        logger.debug("milvus_search_start | top_k=%s", top_k)
        self.collection.load()
        result = self.collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param={"metric_type": "COSINE", "params": {"ef": 64}},
            limit=top_k,
            output_fields=["text", "metadata"],
            timeout=MILVUS_SEARCH_TIMEOUT,
        )

        rows: list[dict[str, Any]] = []
        for hits in result:
            for hit in hits:
                entity = hit.entity
                rows.append(
                    {
                        "text": entity.get("text"),
                        "metadata": entity.get("metadata") or {},
                        "score": float(getattr(hit, "score", 0.0)),
                    }
                )
        logger.info("milvus_search_results | rows=%s", len(rows))
        return rows
