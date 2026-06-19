"""Manual end-to-end check against a real Anthropic API key.

Requires a real ANTHROPIC_API_KEY in .env (or the environment) -- this makes
a real, billed call to Claude for the `score_rag_output` step. Run with:
    .venv/Scripts/python scripts/smoke_test.py
"""

import asyncio

from mcp.shared.memory import create_connected_server_and_client_session

from ragas_mcp.server import mcp


async def main():
    async with create_connected_server_and_client_session(mcp._mcp_server) as client:
        tools = await client.list_tools()
        print("TOOLS:", [t.name for t in tools.tools])

        resources = await client.list_resources()
        print("RESOURCES:", [str(r.uri) for r in resources.resources])

        result = await client.call_tool("list_metrics", {})
        print("list_metrics ->", result.structuredContent)

        config = await client.read_resource("ragas://config")
        print("config ->", config.contents[0].text)

        history = await client.call_tool("get_run_history", {"req": {}})
        print("get_run_history ->", history.structuredContent)

        score_result = await client.call_tool(
            "score_rag_output",
            {
                "req": {
                    "samples": [
                        {
                            "question": "What is the capital of France?",
                            "retrieved_contexts": ["Paris is the capital of France."],
                            "answer": "Paris",
                        }
                    ],
                    "metrics": ["faithfulness"],
                }
            },
        )
        print("score_rag_output isError:", score_result.isError)
        print("score_rag_output ->", score_result.structuredContent or [c.text for c in score_result.content])


if __name__ == "__main__":
    asyncio.run(main())
