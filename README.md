# ragas-mcp

An MCP server that evaluates RAG pipelines with [RAGAS](https://github.com/explodinggradients/ragas), using Claude as the judge LLM. Supports scoring pre-generated RAG outputs and (optionally) running your own retriever + generator end-to-end. Every run is persisted to SQLite for history/regression comparison across pipeline versions.

## Quick Start (Claude Desktop)

1. Follow [Setup](#setup) below to create `.venv` and fill in `.env`.
2. Open your Claude Desktop config file:
   - Windows: `%APPDATA%\Claude\claude_desktop_config.json`
   - macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
3. Add a `ragas` entry under `mcpServers` (adjust the path to match your clone):

```json
{
  "mcpServers": {
    "ragas": {
      "command": "C:\\MCP\\.venv\\Scripts\\python.exe",
      "args": ["-m", "ragas_mcp.server"],
      "env": {
        "ANTHROPIC_API_KEY": "sk-ant-..."
      }
    }
  }
}
```

> Claude Desktop launches MCP servers without inheriting your shell environment,
> so the `env` block above is the reliable way to pass `ANTHROPIC_API_KEY` (and
> any other `.env` values you want overridden) when running this way — the
> server's own `.env` file is also read as a fallback if present in the cwd.

4. Restart Claude Desktop. The `ragas` tools (`list_metrics`, `score_rag_output`, etc.) should now show up in the tool picker.

## Setup

```
python -m venv .venv
.venv/Scripts/activate          # or .venv/bin/activate on macOS/Linux
pip install -e ".[dev]"
cp .env.example .env             # then fill in ANTHROPIC_API_KEY
```

> **Dependency note:** `ragas==0.2.15` is still built against the pre-1.0
> LangChain generation. `pyproject.toml` pins `langchain-core<1.0`,
> `langchain-community<0.4`, `langchain-anthropic<0.4`, `langchain-openai<0.4`,
> and `langchain-huggingface<0.2` for this reason — letting any of those float
> to their current majors breaks `ragas`'s imports at startup.

## Run standalone (stdio)

```
.venv/Scripts/python -m ragas_mcp.server
```

See [Quick Start](#quick-start-claude-desktop) above for wiring this into Claude Desktop/Code instead.

## Manual smoke test (real Claude API call)

```
.venv/Scripts/python scripts/smoke_test.py
```

This calls `score_rag_output` for real, which costs a small amount against your Anthropic key.

## Tools

- `list_metrics` — available RAGAS metrics and their requirements.
- `score_rag_output` — score pre-generated `{question, retrieved_contexts, answer, ground_truth?}` samples.
- `run_end_to_end_eval` — run a registered retriever + generator over questions, then score the result. Requires a `retriever`/`generator` key (see `ragas_mcp/pipeline/registry.py`) or `DEFAULT_RETRIEVER`/`DEFAULT_GENERATOR` env vars.
- `get_run_history` — list past runs, filterable by label/pipeline_version/mode.
- `get_run_detail` — full per-sample scores for one run.
- `compare_runs_tool` — diff two runs and flag regressions/improvements.

## Tests

```
.venv/Scripts/python -m pytest tests/ -v
```

All tests run offline (no real Anthropic calls) using a mocked `ragas.evaluate` and an in-memory SQLite DB.

## Extending end-to-end mode

Add your own retriever/generator by subclassing `Retriever`/`Generator` in `ragas_mcp/pipeline/base.py` and registering it in `ragas_mcp/pipeline/registry.py`. The shipped `in_memory` retriever and `claude` generator in `ragas_mcp/pipeline/adapters/` are reference implementations, not production adapters.
