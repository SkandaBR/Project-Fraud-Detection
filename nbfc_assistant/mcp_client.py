"""MCP client wrapper connecting System 2 to `transactions-mcp` and `policy-mcp`."""
from __future__ import annotations

import asyncio
import json
from contextlib import AsyncExitStack
from typing import Any, Dict, List

import anyio
from mcp import ClientSession
from mcp.shared.memory import create_client_server_memory_streams

from nbfc_assistant.mcp_servers.policy_server import mcp as policy_mcp
from nbfc_assistant.mcp_servers.transactions_server import mcp as tx_mcp


class DualMCPClient:
    """Connects to both `transactions-mcp` and `policy-mcp` over MCP `ClientSession`."""

    def __init__(self) -> None:
        self._stack = AsyncExitStack()
        self._sessions: Dict[str, ClientSession] = {}
        self._tool_to_server: Dict[str, str] = {}
        self.tool_schemas: List[Dict[str, Any]] = []

    async def __aenter__(self) -> "DualMCPClient":
        await self._connect_server("transactions-mcp", tx_mcp)
        await self._connect_server("policy-mcp", policy_mcp)
        return self

    async def _connect_server(self, name: str, server) -> None:
        client_streams, server_streams = await self._stack.enter_async_context(create_client_server_memory_streams())
        tg = await self._stack.enter_async_context(anyio.create_task_group())
        tg.start_soon(
            server._lowlevel_server.run,
            server_streams[0],
            server_streams[1],
            server._lowlevel_server.create_initialization_options(),
        )
        session = await self._stack.enter_async_context(ClientSession(client_streams[0], client_streams[1]))
        await session.initialize()
        listed = await session.list_tools()
        self._sessions[name] = session
        for t in listed.tools:
            self._tool_to_server[t.name] = name
            self.tool_schemas.append(
                {
                    "server": name,
                    "name": t.name,
                    "description": t.description or "",
                    "input_schema": t.input_schema,
                }
            )

    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        server_name = self._tool_to_server.get(name)
        if not server_name:
            return {"error": f"Unknown MCP tool '{name}'."}
        try:
            res = await self._sessions[server_name].call_tool(name, arguments)
            if getattr(res, "isError", False):
                txt = "".join(getattr(c, "text", str(c)) for c in (res.content or []))
                return {"error": txt or f"Tool {name} returned error"}
            txt = "".join(getattr(c, "text", "") for c in (res.content or []))
            try:
                return json.loads(txt)
            except json.JSONDecodeError:
                return {"raw": txt}
        except Exception as exc:  # noqa: BLE001 - tool errors become observations, never crashes
            return {"error": f"{type(exc).__name__}: {exc}"}

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self._stack.aclose()


def run_sync(coro):
    """Run an async MCP operation cleanly from synchronous code."""
    return asyncio.run(coro)
