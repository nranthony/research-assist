from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv


@dataclass
class LLMConfig:
    model: str = "gpt-5-nano"
    temperature: float = 0

    @classmethod
    def from_env(cls) -> LLMConfig:
        load_dotenv()
        return cls(
            model=os.getenv("LLM_MODEL", "gpt-5-nano"),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
        )


@dataclass
class SearchConfig:
    tavily_max_results: int = 3
    wikipedia_max_docs: int = 2

    @classmethod
    def from_env(cls) -> SearchConfig:
        load_dotenv()
        return cls(
            tavily_max_results=int(os.getenv("TAVILY_MAX_RESULTS", "3")),
            wikipedia_max_docs=int(os.getenv("WIKIPEDIA_MAX_DOCS", "2")),
        )


@dataclass
class ResearchConfig:
    max_analysts: int = 3
    max_interview_turns: int = 2

    @classmethod
    def from_env(cls) -> ResearchConfig:
        load_dotenv()
        return cls(
            max_analysts=int(os.getenv("MAX_ANALYSTS", "3")),
            max_interview_turns=int(os.getenv("MAX_INTERVIEW_TURNS", "2")),
        )


@dataclass
class BaseConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    research: ResearchConfig = field(default_factory=ResearchConfig)

    @classmethod
    def from_env(cls) -> BaseConfig:
        return cls(
            llm=LLMConfig.from_env(),
            search=SearchConfig.from_env(),
            research=ResearchConfig.from_env(),
        )
