from __future__ import annotations

from langchain_core.messages import HumanMessage
from langgraph.constants import Send
from langgraph.graph import END, START, StateGraph

from research_assistant.graphs.base import BaseGraphBuilder
from research_assistant.graphs.interview import InterviewGraphBuilder
from research_assistant.models.schemas import ResearchGraphState
from research_assistant.services.analyst import AnalystService
from research_assistant.services.report import ReportService


class ResearchGraphBuilder(BaseGraphBuilder):
    def __init__(
        self,
        analyst_service: AnalystService,
        report_service: ReportService,
        interview_builder: InterviewGraphBuilder,
    ) -> None:
        self._analyst = analyst_service
        self._report = report_service
        self._interview_builder = interview_builder

    def _create_state_graph(self) -> StateGraph:
        return StateGraph(ResearchGraphState)

    def _initiate_all_interviews(self, state: ResearchGraphState):
        human_analyst_feedback = state.get("human_analyst_feedback", "approve")
        if human_analyst_feedback.lower() != "approve":
            return "create_analysts"

        topic = state["topic"]
        return [
            Send(
                "conduct_interview",
                {
                    "analyst": analyst,
                    "messages": [
                        HumanMessage(
                            content=f"So you said you were writing an article on {topic}?"
                        )
                    ],
                },
            )
            for analyst in state["analysts"]
        ]

    def create_nodes(self, builder: StateGraph) -> None:
        builder.add_node("create_analysts", self._analyst.create_analysts)
        builder.add_node("human_feedback", self._analyst.human_feedback)
        builder.add_node(
            "conduct_interview", self._interview_builder.compile()
        )
        builder.add_node("write_report", self._report.write_report_body)
        builder.add_node("write_introduction", self._report.write_introduction)
        builder.add_node("write_conclusion", self._report.write_conclusion)
        builder.add_node("finalize_report", self._report.finalize_report)

    def create_edges(self, builder: StateGraph) -> None:
        builder.add_edge(START, "create_analysts")
        builder.add_edge("create_analysts", "human_feedback")
        builder.add_conditional_edges(
            "human_feedback",
            self._initiate_all_interviews,
            ["create_analysts", "conduct_interview"],
        )
        builder.add_edge("conduct_interview", "write_report")
        builder.add_edge("conduct_interview", "write_introduction")
        builder.add_edge("conduct_interview", "write_conclusion")
        builder.add_edge(
            ["write_conclusion", "write_report", "write_introduction"],
            "finalize_report",
        )
        builder.add_edge("finalize_report", END)
