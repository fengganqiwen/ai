"""Ollama OpenAI-compatible chat client using httpx."""

from __future__ import annotations

import json

import httpx

from .config import OLLAMA_API_KEY, OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT
from .logger import logger


class OllamaChatClient:
    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        api_key: str = OLLAMA_API_KEY,
        model: str = OLLAMA_MODEL,
        timeout: float = OLLAMA_TIMEOUT,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def chat(self, messages: list[dict[str, str]], temperature: float = 0.2) -> str:
        logger.info("ollama_chat_start | model=%s | message_count=%s", self.model, len(messages))
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
                response.raise_for_status()
                data = response.json()
            content = data["choices"][0]["message"]["content"].strip()
            logger.info("ollama_chat_complete | response_chars=%s", len(content))
            return content
        except Exception as exc:
            logger.exception("ollama_chat_failed | error=%s", exc)
            raise

    def health(self) -> tuple[bool, str]:
        try:
            with httpx.Client(timeout=5) as client:
                response = client.get(f"{self.base_url}/models")
            if response.status_code >= 400:
                error = f"Ollama 返回 HTTP {response.status_code}: {response.text[:200]}"
                logger.warning("ollama_health_failed | error=%s", error)
                return False, error
            data = response.json()
            serialized = json.dumps(data, ensure_ascii=False)
            if self.model not in serialized:
                warning = f"Ollama 可访问，但未在模型列表中确认 {self.model}"
                logger.warning("ollama_health_model_not_confirmed | model=%s", self.model)
                return True, warning
            logger.debug("ollama_health_ok | model=%s", self.model)
            return True, ""
        except Exception as exc:
            logger.warning("ollama_health_exception | error=%s", exc)
            return False, str(exc)
