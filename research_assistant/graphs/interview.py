from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from research_assistant.graphs.base import BaseGraphBuilder
from research_assistant.models.schemas import InterviewState
from research_assistant.services.interview import InterviewService
from research_assistant.services.search import SearchService


class InterviewGraphBuilder(BaseGraphBuilder):
    def __init__(
        self,
        interview_service: InterviewService,
        search_service: SearchService,
    ) -> None:
        self._interview = interview_service
        self._search = search_service

    def _create_state_graph(self) -> StateGraph:
        return StateGraph(InterviewState)

    def create_nodes(self, builder: StateGraph) -> None:
        builder.add_node("ask_question", self._interview.generate_question)
        builder.add_node("search_web", self._search.search_web)
        builder.add_node("search_wikipedia", self._search.search_wikipedia)
        builder.add_node("answer_question", self._interview.generate_answer)
        builder.add_node("save_interview", self._interview.save_interview)
        builder.add_node("write_section", self._interview.write_section)

    def create_edges(self, builder: StateGraph) -> None:
        builder.add_edge(START, "ask_question")
        builder.add_edge("ask_question", "search_web")
        builder.add_edge("ask_question", "search_wikipedia")
        builder.add_edge("search_web", "answer_question")
        builder.add_edge("search_wikipedia", "answer_question")
        builder.add_conditional_edges(
            "answer_question",
            self._interview.should_continue_interview,
            ["ask_question", "save_interview"],
        )
        builder.add_edge("save_interview", "write_section")
        builder.add_edge("write_section", END)
