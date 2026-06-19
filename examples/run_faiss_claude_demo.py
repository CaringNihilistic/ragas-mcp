"""Standalone demo: FaissRetriever + ClaudeGenerator over a tiny in-memory
corpus, run directly through RagPipeline (no MCP server needed).

    pip install faiss-cpu
    python examples/run_faiss_claude_demo.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from claude_generator import ClaudeGenerator  # noqa: E402
from faiss_retriever import FaissRetriever  # noqa: E402

from ragas_mcp.config import get_settings  # noqa: E402
from ragas_mcp.pipeline.base import RagPipeline  # noqa: E402

DOCUMENTS = [
    "The Eiffel Tower is located in Paris, France, and was completed in 1889.",
    "Mount Everest is the tallest mountain above sea level, located in the Himalayas.",
    "Python is a high-level programming language created by Guido van Rossum.",
    "The Great Wall of China stretches over 13,000 miles across northern China.",
]

QUESTIONS = [
    "Where is the Eiffel Tower located?",
    "Who created the Python programming language?",
]


async def main():
    settings = get_settings()
    retriever = FaissRetriever.from_config({"documents": DOCUMENTS, "top_k": 2})
    generator = ClaudeGenerator.from_config({"model": settings.judge_model})
    pipeline = RagPipeline(retriever, generator)

    results = await pipeline.run_many(QUESTIONS, [None] * len(QUESTIONS))
    for r in results:
        print(f"\nQ: {r.question}")
        print(f"  contexts: {r.retrieved_contexts}")
        print(f"  answer:   {r.answer}")


if __name__ == "__main__":
    asyncio.run(main())
