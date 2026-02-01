from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from research_assistant.models.schemas import ResearchGraphState
from research_assistant.prompts.templates import (
    INTRO_CONCLUSION_INSTRUCTIONS,
    REPORT_WRITER_INSTRUCTIONS,
)
from research_assistant.services.llm import LLMService


class ReportService:
    def __init__(self, llm_service: LLMService) -> None:
        self._llm = llm_service

    def write_report_body(self, state: ResearchGraphState) -> dict:
        sections = state["sections"]
        topic = state["topic"]

        formatted_str_sections = "\n\n".join(
            [f"{section}" for section in sections]
        )

        system_message = REPORT_WRITER_INSTRUCTIONS.format(
            topic=topic, context=formatted_str_sections
        )
        logger.info("Writing report body for topic: {}", topic)
        report = self._llm.invoke_with_system_message(
            system_message,
            [HumanMessage(content="Write a report based upon these memos.")],
        )
        return {"content": report.content}

    def write_introduction(self, state: ResearchGraphState) -> dict:
        sections = state["sections"]
        topic = state["topic"]

        formatted_str_sections = "\n\n".join(
            [f"{section}" for section in sections]
        )

        instructions = INTRO_CONCLUSION_INSTRUCTIONS.format(
            topic=topic, formatted_str_sections=formatted_str_sections
        )
        intro = self._llm.llm.invoke(
            [instructions] + [HumanMessage(content="Write the report introduction")]
        )
        return {"introduction": intro.content}

    def write_conclusion(self, state: ResearchGraphState) -> dict:
        sections = state["sections"]
        topic = state["topic"]

        formatted_str_sections = "\n\n".join(
            [f"{section}" for section in sections]
        )

        instructions = INTRO_CONCLUSION_INSTRUCTIONS.format(
            topic=topic, formatted_str_sections=formatted_str_sections
        )
        conclusion = self._llm.llm.invoke(
            [instructions]
            + [HumanMessage(content="Write the report conclusion")]
        )
        return {"conclusion": conclusion.content}

    @staticmethod
    def finalize_report(state: ResearchGraphState) -> dict:
        content = state["content"]
        if content.startswith("## Insights"):
            content = content.strip("## Insights")
        if "## Sources" in content:
            try:
                content, sources = content.split("\n## Sources\n")
            except Exception:
                sources = None
        else:
            sources = None

        final_report = (
            state["introduction"]
            + "\n\n---\n\n"
            + content
            + "\n\n---\n\n"
            + state["conclusion"]
        )
        if sources is not None:
            final_report += "\n\n## Sources\n" + sources
        return {"final_report": final_report}
