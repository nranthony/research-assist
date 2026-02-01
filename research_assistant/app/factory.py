from __future__ import annotations

from research_assistant.config.settings import BaseConfig
from research_assistant.graphs.interview import InterviewGraphBuilder
from research_assistant.graphs.research import ResearchGraphBuilder
from research_assistant.services.analyst import AnalystService
from research_assistant.services.interview import InterviewService
from research_assistant.services.llm import LLMService
from research_assistant.services.report import ReportService
from research_assistant.services.search import SearchService


class ResearchAssistantFactory:
    @staticmethod
    def create(config: BaseConfig | None = None) -> ResearchGraphBuilder:
        if config is None:
            config = BaseConfig.from_env()

        llm_service = LLMService(config.llm)
        analyst_service = AnalystService(llm_service)
        search_service = SearchService(llm_service, config.search)
        interview_service = InterviewService(llm_service)
        report_service = ReportService(llm_service)

        interview_builder = InterviewGraphBuilder(interview_service, search_service)
        return ResearchGraphBuilder(analyst_service, report_service, interview_builder)
