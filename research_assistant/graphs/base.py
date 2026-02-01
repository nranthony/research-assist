from __future__ import annotations

from abc import ABC, abstractmethod

from langgraph.graph import StateGraph


class BaseGraphBuilder(ABC):
    @abstractmethod
    def create_nodes(self, builder: StateGraph) -> None:
        ...

    @abstractmethod
    def create_edges(self, builder: StateGraph) -> None:
        ...

    def build(self) -> StateGraph:
        builder = self._create_state_graph()
        self.create_nodes(builder)
        self.create_edges(builder)
        return builder

    @abstractmethod
    def _create_state_graph(self) -> StateGraph:
        ...

    def compile(self, **kwargs):
        return self.build().compile(**kwargs)
