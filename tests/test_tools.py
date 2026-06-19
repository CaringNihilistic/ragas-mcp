import os

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

os.environ.setdefault("ANTHROPIC_API_KEY", "sk-test-dummy")

from ragas_mcp.server import mcp  # noqa: E402


@pytest.mark.anyio
async def test_list_metrics_and_history_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test_runs.db"))

    async with create_connected_server_and_client_session(mcp._mcp_server) as client:
        tools = await client.list_tools()
        names = {t.name for t in tools.tools}
        assert {"list_metrics", "score_rag_output", "get_run_history", "compare_runs_tool"} <= names

        resources = await client.list_resources()
        uris = {str(r.uri) for r in resources.resources}
        assert "ragas://metrics" in uris
        assert "ragas://config" in uris

        result = await client.call_tool("list_metrics", {})
        assert not result.isError
        metric_names = {m["name"] for m in result.structuredContent["result"]}
        assert "faithfulness" in metric_names

        history = await client.call_tool("get_run_history", {"req": {}})
        assert not history.isError
        assert history.structuredContent["result"] == []


@pytest.fixture
def anyio_backend():
    return "asyncio"
