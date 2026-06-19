from typing import Any

from ragas_mcp.errors import PipelineAdapterError
from ragas_mcp.pipeline.adapters.example_generator import ClaudeGenerator
from ragas_mcp.pipeline.adapters.example_retriever import InMemoryRetriever
from ragas_mcp.pipeline.base import Generator, Retriever

RETRIEVERS: dict[str, type[Retriever]] = {
    "in_memory": InMemoryRetriever,
}

GENERATORS: dict[str, type[Generator]] = {
    "claude": ClaudeGenerator,
}


def build_retriever(key: str, config: dict[str, Any]) -> Retriever:
    cls = RETRIEVERS.get(key)
    if cls is None:
        raise PipelineAdapterError(f"unknown retriever '{key}', registered: {list(RETRIEVERS)}")
    return cls.from_config(config)


def build_generator(key: str, config: dict[str, Any]) -> Generator:
    cls = GENERATORS.get(key)
    if cls is None:
        raise PipelineAdapterError(f"unknown generator '{key}', registered: {list(GENERATORS)}")
    return cls.from_config(config)
