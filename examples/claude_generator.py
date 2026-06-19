"""Copy-paste-ready Anthropic-backed Generator for ragas_mcp end-to-end evaluation.

Mirrors ragas_mcp/pipeline/adapters/example_generator.py -- duplicated here so
it's a self-contained reference alongside faiss_retriever.py. To use it for
real, copy this class into ragas_mcp/pipeline/adapters/, then register it in
ragas_mcp/pipeline/registry.py:

    from ragas_mcp.pipeline.adapters.claude_generator import ClaudeGenerator
    GENERATORS["claude"] = ClaudeGenerator   # already registered by default

Then call the `run_end_to_end_eval` MCP tool with:
    {"generator": "claude", "generator_config": {"model": "claude-sonnet-4-6"}, ...}
"""

import anthropic

from ragas_mcp.config import get_settings
from ragas_mcp.pipeline.base import Generator

DEFAULT_SYSTEM_PROMPT = (
    "Answer the question using only the provided context. "
    "If the context doesn't contain the answer, say you don't know."
)


class ClaudeGenerator(Generator):
    def __init__(self, model: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT, max_tokens: int = 1024):
        self.model = model
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self._client = anthropic.AsyncAnthropic(api_key=get_settings().anthropic_api_key)

    @classmethod
    def from_config(cls, config: dict) -> "ClaudeGenerator":
        return cls(
            model=config.get("model", get_settings().judge_model),
            system_prompt=config.get("system_prompt", DEFAULT_SYSTEM_PROMPT),
            max_tokens=config.get("max_tokens", 1024),
        )

    async def generate(self, question: str, contexts: list[str]) -> str:
        context_block = "\n\n".join(contexts)
        message = await self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system_prompt,
            messages=[{"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {question}"}],
        )
        return "".join(block.text for block in message.content if block.type == "text")
