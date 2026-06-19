# Examples

Copy-paste-ready `Retriever`/`Generator` implementations for `run_end_to_end_eval`.

- `faiss_retriever.py` — `FaissRetriever`: embeds documents with a local sentence-transformer and serves nearest-neighbor lookups via FAISS. Requires `pip install faiss-cpu`.
- `claude_generator.py` — `ClaudeGenerator`: answers questions from retrieved context using the Anthropic API directly (same as the one shipped in `ragas_mcp/pipeline/adapters/`, duplicated here as a standalone reference).
- `run_faiss_claude_demo.py` — runs both directly through `RagPipeline`, no MCP server needed:

```
pip install faiss-cpu
.venv/Scripts/python examples/run_faiss_claude_demo.py
```

## Wiring into the MCP server

To make `FaissRetriever` available to the `run_end_to_end_eval` tool:

1. Copy `faiss_retriever.py` into `ragas_mcp/pipeline/adapters/`.
2. Register it in `ragas_mcp/pipeline/registry.py`:
   ```python
   from ragas_mcp.pipeline.adapters.faiss_retriever import FaissRetriever
   RETRIEVERS["faiss"] = FaissRetriever
   ```
3. Call the tool with `{"retriever": "faiss", "retriever_config": {"documents": [...]}, ...}`.

`ClaudeGenerator` is already registered by default under the key `"claude"`.
