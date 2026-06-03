"""Optional reranking with a local CrossEncoder model."""

from __future__ import annotations

from .config import RERANK_MODEL_PATH
from .logger import logger


class RerankEngine:
    def __init__(self, model_path=RERANK_MODEL_PATH):
        self.model_path = str(model_path)
        self.model = None
        self.is_active = False
        self.error = ""
        self._load()

    def _load(self) -> None:
        if not RERANK_MODEL_PATH.exists():
            self.error = f"未找到 rerank 模型目录：{RERANK_MODEL_PATH}"
            logger.warning("rerank_model_missing | path=%s", RERANK_MODEL_PATH)
            return
        try:
            from sentence_transformers import CrossEncoder
        except Exception as exc:
            self.error = f"缺少 sentence_transformers，rerank 已降级：{exc}"
            logger.warning("rerank_dependency_missing | error=%s", exc)
            return
        try:
            logger.info("rerank_load_start | model_path=%s", self.model_path)
            self.model = CrossEncoder(self.model_path, max_length=1024, trust_remote_code=True)
            self.is_active = True
            logger.info("rerank_load_complete")
        except Exception as exc:
            self.error = f"rerank 模型加载失败，已降级：{exc}"
            logger.exception("rerank_load_failed | error=%s", exc)

    def rerank(self, query: str, documents: list[str], top_k: int, threshold: float = 0.0) -> list[tuple[str, float]]:
        if not documents:
            return []
        if not self.is_active or self.model is None:
            logger.info("rerank_bypass | reason=inactive | documents=%s | top_k=%s", len(documents), top_k)
            return [(doc, 1.0) for doc in documents[:top_k]]

        pairs = [[query, doc] for doc in documents]
        logger.debug("rerank_predict_start | pairs=%s", len(pairs))
        scores = self.model.predict(pairs)
        ranked = sorted(zip(documents, scores), key=lambda item: float(item[1]), reverse=True)
        results = [(doc, float(score)) for doc, score in ranked if float(score) >= threshold][:top_k]
        logger.info("rerank_predict_complete | results=%s | threshold=%s", len(results), threshold)
        return results
