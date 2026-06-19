"""Copy-paste-ready FAISS-backed Retriever for ragas_mcp end-to-end evaluation.

Install the one extra dependency this needs:
    pip install faiss-cpu

To use it for real, copy this class into ragas_mcp/pipeline/adapters/, then
register it in ragas_mcp/pipeline/registry.py:

    from ragas_mcp.pipeline.adapters.faiss_retriever import FaissRetriever
    RETRIEVERS["faiss"] = FaissRetriever

Then call the `run_end_to_end_eval` MCP tool with:
    {"retriever": "faiss", "retriever_config": {"documents": [...], "top_k": 3}, ...}
"""

import numpy as np
from sentence_transformers import SentenceTransformer

from ragas_mcp.pipeline.base import Retriever

try:
    import faiss
except ImportError as exc:
    raise ImportError("FaissRetriever requires faiss-cpu: pip install faiss-cpu") from exc


class FaissRetriever(Retriever):
    """Embeds `documents` once with a local sentence-transformer and serves
    nearest-neighbor lookups for each question via a FAISS inner-product index.
    """

    def __init__(self, documents: list[str], embedding_model: str = "BAAI/bge-small-en-v1.5", top_k: int = 3):
        self.documents = documents
        self.top_k = top_k
        self._encoder = SentenceTransformer(embedding_model)

        embeddings = self._encoder.encode(documents, normalize_embeddings=True)
        embeddings = np.asarray(embeddings, dtype="float32")
        self._index = faiss.IndexFlatIP(embeddings.shape[1])
        self._index.add(embeddings)

    @classmethod
    def from_config(cls, config: dict) -> "FaissRetriever":
        documents = config.get("documents")
        if not documents:
            raise ValueError("FaissRetriever requires a non-empty 'documents' list in retriever_config")
        return cls(
            documents=documents,
            embedding_model=config.get("embedding_model", "BAAI/bge-small-en-v1.5"),
            top_k=config.get("top_k", 3),
        )

    async def retrieve(self, question: str) -> list[str]:
        query_vec = self._encoder.encode([question], normalize_embeddings=True)
        query_vec = np.asarray(query_vec, dtype="float32")
        _, indices = self._index.search(query_vec, self.top_k)
        return [self.documents[i] for i in indices[0] if i != -1]
