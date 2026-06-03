"""Embedding engine backed by the local ModelScope model."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .config import EMBEDDING_MODEL_PATH
from .logger import logger


class DependencyMissingError(RuntimeError):
    pass


class EmbeddingEngine:
    def __init__(self, model_path=EMBEDDING_MODEL_PATH):
        logger.info("embedding_load_start | model_path=%s", model_path)
        try:
            from modelscope.pipelines import pipeline
            from modelscope.utils.constant import Tasks
        except Exception as exc:
            raise DependencyMissingError(
                "缺少 modelscope，请先安装 requirements.txt 中的依赖。"
            ) from exc

        self.model_path = str(model_path)
        self.pipeline = pipeline(Tasks.sentence_embedding, model=self.model_path)
        sample = self.get_embeddings(["测试向量维度"])[0]
        self.dimension = len(sample)
        logger.info("embedding_load_complete | dimension=%s", self.dimension)

    def get_embeddings(self, texts: Iterable[str]) -> list[list[float]]:
        text_list = [str(text) for text in texts if str(text).strip()]
        if not text_list:
            return []

        logger.debug("embedding_infer_start | count=%s", len(text_list))
        result = self.pipeline(input={"source_sentence": text_list})
        embeddings = result["text_embedding"]
        if isinstance(embeddings, np.ndarray):
            vectors = embeddings.astype(float).tolist()
            logger.debug("embedding_infer_complete | count=%s", len(vectors))
            return vectors
        if hasattr(embeddings, "tolist"):
            vectors = embeddings.tolist()
            logger.debug("embedding_infer_complete | count=%s", len(vectors))
            return vectors
        logger.debug("embedding_infer_complete | count=%s", len(embeddings))
        return embeddings
