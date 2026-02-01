from __future__ import annotations

from typing import Any, Type

from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from loguru import logger
from pydantic import BaseModel

from research_assistant.config.settings import LLMConfig


class LLMService:
    def __init__(self, config: LLMConfig | None = None) -> None:
        self._config = config or LLMConfig()
        self._llm: ChatOpenAI | None = None

    @property
    def llm(self) -> ChatOpenAI:
        if self._llm is None:
            logger.debug("Initializing ChatOpenAI model={}", self._config.model)
            self._llm = ChatOpenAI(
                model=self._config.model,
                temperature=self._config.temperature,
            )
        return self._llm

    def invoke_with_system_message(
        self, system_content: str, messages: list
    ) -> Any:
        return self.llm.invoke([SystemMessage(content=system_content)] + messages)

    def invoke_structured(
        self, schema: Type[BaseModel], messages: list
    ) -> Any:
        structured_llm = self.llm.with_structured_output(schema)
        return structured_llm.invoke(messages)
