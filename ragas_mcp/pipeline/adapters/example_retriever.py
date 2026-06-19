import re
from typing import Any

from ragas_mcp.pipeline.base import Retriever


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class InMemoryRetriever(Retriever):
    """Keyword-overlap retriever over an in-request document list.

    Reference implementation showing the Retriever contract. Real deployments
    should subclass Retriever and register their own vector-store-backed
    adapter in pipeline/registry.py instead.
    """

    def __init__(self, documents: list[str], top_k: int = 3):
        self.documents = documents
        self.top_k = top_k

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "InMemoryRetriever":
        documents = config.get("documents")
        if not documents:
            raise ValueError("InMemoryRetriever requires a non-empty 'documents' list in retriever_config")
        return cls(documents=documents, top_k=config.get("top_k", 3))

    async def retrieve(self, question: str) -> list[str]:
        q_tokens = _tokenize(question)
        scored = sorted(self.documents, key=lambda d: len(q_tokens & _tokenize(d)), reverse=True)
        return scored[: self.top_k]
