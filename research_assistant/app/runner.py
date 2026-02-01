from __future__ import annotations

from typing import Any, Generator

from loguru import logger

from research_assistant.app.factory import ResearchAssistantFactory
from research_assistant.config.settings import BaseConfig


class ResearchAssistantRunner:
    def __init__(self, config: BaseConfig | None = None) -> None:
        self._config = config or BaseConfig.from_env()
        builder = ResearchAssistantFactory.create(self._config)
        self._graph = builder.compile(interrupt_before=["human_feedback"])

    @property
    def graph(self):
        return self._graph

    def stream(
        self,
        topic: str,
        max_analysts: int | None = None,
        **kwargs: Any,
    ) -> Generator:
        if max_analysts is None:
            max_analysts = self._config.research.max_analysts

        initial_state = {
            "topic": topic,
            "max_analysts": max_analysts,
            "human_analyst_feedback": "",
        }
        logger.info("Starting research stream for topic: {}", topic)
        yield from self._graph.stream(initial_state, **kwargs)
