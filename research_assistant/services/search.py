from __future__ import annotations

from langchain_community.document_loaders import WikipediaLoader
from langchain_core.messages import SystemMessage
from langchain_tavily import TavilySearch
from loguru import logger

from research_assistant.config.settings import SearchConfig
from research_assistant.models.schemas import InterviewState, SearchQuery
from research_assistant.prompts.templates import SEARCH_INSTRUCTIONS
from research_assistant.services.llm import LLMService


class SearchService:
    def __init__(
        self, llm_service: LLMService, config: SearchConfig | None = None
    ) -> None:
        self._llm = llm_service
        self._config = config or SearchConfig()

    def _generate_search_query(self, messages: list) -> str:
        search_instructions = SystemMessage(content=SEARCH_INSTRUCTIONS)
        result = self._llm.invoke_structured(
            SearchQuery, [search_instructions] + messages
        )
        logger.debug("Generated search query: {}", result.search_query)
        return result.search_query

    def search_web(self, state: InterviewState) -> dict:
        tavily_search = TavilySearch(max_results=self._config.tavily_max_results)
        query = self._generate_search_query(state["messages"])

        logger.info("Searching web for: {}", query)
        data = tavily_search.invoke({"query": query})
        search_docs = data.get("results", data)

        formatted_search_docs = "\n\n---\n\n".join(
            [
                f'<Document href="{doc["url"]}"/>\n{doc["content"]}\n</Document>'
                for doc in search_docs
            ]
        )
        return {"context": [formatted_search_docs]}

    def search_wikipedia(self, state: InterviewState) -> dict:
        query = self._generate_search_query(state["messages"])

        logger.info("Searching Wikipedia for: {}", query)
        search_docs = WikipediaLoader(
            query=query, load_max_docs=self._config.wikipedia_max_docs
        ).load()

        formatted_search_docs = "\n\n---\n\n".join(
            [
                f'<Document source="{doc.metadata["source"]}" page="{doc.metadata.get("page", "")}"/>\n{doc.page_content}\n</Document>'
                for doc in search_docs
            ]
        )
        return {"context": [formatted_search_docs]}
