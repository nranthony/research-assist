"""End-to-end verification script for the research assistant package."""

from dotenv import load_dotenv

load_dotenv()

from research_assistant.app.factory import ResearchAssistantFactory
from research_assistant.config.settings import BaseConfig


def main():
    print("=== Research Assistant Modular Package Test ===\n")

    # Test 1: Import check
    print("[1] Import check... ", end="")
    from research_assistant.models.schemas import (
        Analyst,
        GenerateAnalystsState,
        InterviewState,
        ResearchGraphState,
    )
    from research_assistant.prompts.templates import ANALYST_INSTRUCTIONS
    from research_assistant.services import (
        AnalystService,
        InterviewService,
        LLMService,
        ReportService,
        SearchService,
    )
    from research_assistant.graphs import InterviewGraphBuilder, ResearchGraphBuilder
    from research_assistant.app import ResearchAssistantFactory, ResearchAssistantRunner
    print("OK")

    # Test 2: Config from env
    print("[2] Config from env... ", end="")
    config = BaseConfig.from_env()
    print(f"OK (model={config.llm.model})")

    # Test 3: Build graph
    print("[3] Build graph... ", end="")
    builder = ResearchAssistantFactory.create(config)
    graph = builder.compile(interrupt_before=["human_feedback"])
    print("OK")

    # Test 4: Graph structure check
    print("[4] Graph node check... ", end="")
    node_names = set(graph.nodes.keys())
    expected = {
        "create_analysts",
        "human_feedback",
        "conduct_interview",
        "write_report",
        "write_introduction",
        "write_conclusion",
        "finalize_report",
        "__start__",
        "__end__",
    }
    missing = expected - node_names
    assert not missing, f"Missing nodes: {missing}"
    print(f"OK ({len(node_names)} nodes)")

    print("\n=== All checks passed ===")


if __name__ == "__main__":
    main()
