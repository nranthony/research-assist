from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from research_assistant.models.schemas import (
    GenerateAnalystsState,
    Perspectives,
)
from research_assistant.prompts.templates import ANALYST_INSTRUCTIONS
from research_assistant.services.llm import LLMService


class AnalystService:
    def __init__(self, llm_service: LLMService) -> None:
        self._llm = llm_service

    def create_analysts(self, state: GenerateAnalystsState) -> dict:
        topic = state["topic"]
        max_analysts = state["max_analysts"]
        human_analyst_feedback = state.get("human_analyst_feedback", "")

        system_message = ANALYST_INSTRUCTIONS.format(
            topic=topic,
            human_analyst_feedback=human_analyst_feedback,
            max_analysts=max_analysts,
        )

        logger.info("Creating {} analysts for topic: {}", max_analysts, topic)
        perspectives = self._llm.invoke_structured(
            Perspectives,
            [SystemMessage(content=system_message)]
            + [HumanMessage(content="Generate the set of analysts.")],
        )
        return {"analysts": perspectives.analysts}

    @staticmethod
    def human_feedback(state: GenerateAnalystsState) -> None:
        pass
