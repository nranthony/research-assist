from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, get_buffer_string
from loguru import logger

from research_assistant.models.schemas import InterviewState
from research_assistant.prompts.templates import (
    ANSWER_INSTRUCTIONS,
    QUESTION_INSTRUCTIONS,
    SECTION_WRITER_INSTRUCTIONS,
)
from research_assistant.services.llm import LLMService


class InterviewService:
    def __init__(self, llm_service: LLMService) -> None:
        self._llm = llm_service

    def generate_question(self, state: InterviewState) -> dict:
        analyst = state["analyst"]
        messages = state["messages"]

        system_message = QUESTION_INSTRUCTIONS.format(goals=analyst.persona)
        question = self._llm.invoke_with_system_message(system_message, messages)
        logger.debug("Generated question for analyst: {}", analyst.name)
        return {"messages": [question]}

    def generate_answer(self, state: InterviewState) -> dict:
        analyst = state["analyst"]
        messages = state["messages"]
        context = state["context"]

        system_message = ANSWER_INSTRUCTIONS.format(
            goals=analyst.persona, context=context
        )
        answer = self._llm.invoke_with_system_message(system_message, messages)
        answer.name = "expert"
        return {"messages": [answer]}

    @staticmethod
    def save_interview(state: InterviewState) -> dict:
        messages = state["messages"]
        interview = get_buffer_string(messages)
        return {"interview": interview}

    def write_section(self, state: InterviewState) -> dict:
        context = state["context"]
        analyst = state["analyst"]

        system_message = SECTION_WRITER_INSTRUCTIONS.format(focus=analyst.description)
        section = self._llm.invoke_with_system_message(
            system_message,
            [HumanMessage(content=f"Use this source to write your section: {context}")],
        )
        return {"sections": [section.content]}

    @staticmethod
    def should_continue_interview(
        state: InterviewState, name: str = "expert"
    ) -> str:
        messages = state["messages"]
        max_num_turns = state.get("max_num_turns", 2)

        num_responses = len(
            [m for m in messages if isinstance(m, AIMessage) and m.name == name]
        )

        if num_responses >= max_num_turns:
            return "save_interview"

        last_question = messages[-2]
        if "Thank you so much for your help" in last_question.content:
            return "save_interview"
        return "ask_question"
