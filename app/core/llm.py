from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI

from app.core.config import get_settings


class LLMClient:
    """DeepSeek-first LLM wrapper with a deterministic local fallback."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._chat: ChatOpenAI | None = None
        self._executor = ThreadPoolExecutor(max_workers=4)
        if self.settings.has_llm_key:
            self._chat = ChatOpenAI(
                api_key=self.settings.deepseek_api_key,
                base_url=self.settings.deepseek_base_url,
                model=self.settings.deepseek_model,
                temperature=0.2,
                timeout=self.settings.llm_timeout_seconds,
                max_retries=0,
            )

    def invoke(self, messages: list[BaseMessage] | str, fallback: str) -> str:
        if not self._chat:
            return fallback
        try:
            future = self._executor.submit(self._chat.invoke, messages)
            result = future.result(timeout=self.settings.llm_timeout_seconds)
            return str(result.content)
        except TimeoutError:
            return fallback
        except Exception:
            return fallback

    def invoke_json(self, messages: list[BaseMessage], fallback: dict[str, Any]) -> dict[str, Any]:
        text = self.invoke(messages, json.dumps(fallback, ensure_ascii=False))
        try:
            start = text.find("{")
            end = text.rfind("}") + 1
            return json.loads(text[start:end])
        except Exception:
            return fallback
