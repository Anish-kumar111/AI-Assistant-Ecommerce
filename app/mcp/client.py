"""MCP (Model Context Protocol) client manager.

Connects to one or more MCP servers (Git, Filesystem, Database, internal HTTP
APIs) described in ``mcp_servers.json``, discovers their tools, and exposes a
uniform ``call_tool`` interface to skills.

Each server runs in its own session. Connections are established lazily and held
open for the lifetime of the manager (closed on app shutdown). Servers marked
``"enabled": false`` are skipped so the system boots cleanly before any MCP
backends are provisioned.
"""

from __future__ import annotations

import json
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path

from app.config import Settings, get_settings
from app.observability.logging import get_logger

logger = get_logger(__name__)


@dataclass(slots=True)
class MCPTool:
    server: str
    name: str
    description: str
    input_schema: dict

    @property
    def qualified_name(self) -> str:
        return f"{self.server}.{self.name}"


@dataclass
class MCPManager:
    settings: Settings = field(default_factory=get_settings)
    _sessions: dict = field(default_factory=dict)       # server name -> ClientSession
    _tools: dict[str, MCPTool] = field(default_factory=dict)  # qualified_name -> tool
    _stack: AsyncExitStack | None = None

    # ── Lifecycle ──────────────────────────────────────────────
    def _load_config(self) -> dict:
        path = Path(self.settings.mcp_config_path)
        if not path.exists():
            logger.warning("mcp.config_missing", path=str(path))
            return {"servers": {}}
        return json.loads(path.read_text(encoding="utf-8"))

    async def connect(self) -> None:
        """Connect to every enabled MCP server and discover its tools."""
        config = self._load_config()
        servers = config.get("servers", {})
        enabled = {n: c for n, c in servers.items() if c.get("enabled")}

        if not enabled:
            logger.info("mcp.no_enabled_servers")
            return

        self._stack = AsyncExitStack()
        for name, spec in enabled.items():
            try:
                await self._connect_one(name, spec)
            except Exception as exc:  # never let one bad server break startup
                logger.error("mcp.connect_failed", server=name, error=str(exc))

    async def _connect_one(self, name: str, spec: dict) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        transport = spec.get("transport", "stdio")
        if transport == "stdio":
            params = StdioServerParameters(
                command=spec["command"],
                args=spec.get("args", []),
                env=spec.get("env"),
            )
            read, write = await self._stack.enter_async_context(stdio_client(params))
        elif transport == "sse":
            from mcp.client.sse import sse_client

            read, write = await self._stack.enter_async_context(sse_client(spec["url"]))
        else:
            raise ValueError(f"Unknown MCP transport: {transport}")

        session = await self._stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        self._sessions[name] = session

        listed = await session.list_tools()
        for t in listed.tools:
            tool = MCPTool(
                server=name,
                name=t.name,
                description=t.description or "",
                input_schema=t.inputSchema or {},
            )
            self._tools[tool.qualified_name] = tool
        logger.info("mcp.connected", server=name, tools=len(listed.tools))

    async def aclose(self) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None
        self._sessions.clear()
        self._tools.clear()

    # ── Introspection / invocation ─────────────────────────────
    def list_tools(self, server: str | None = None) -> list[MCPTool]:
        tools = list(self._tools.values())
        return [t for t in tools if server is None or t.server == server]

    async def call_tool(self, server: str, tool: str, arguments: dict) -> str:
        """Invoke a tool on a connected server; returns concatenated text content."""
        session = self._sessions.get(server)
        if session is None:
            raise RuntimeError(f"MCP server '{server}' is not connected.")

        logger.info("mcp.call_tool", server=server, tool=tool)
        result = await session.call_tool(tool, arguments)

        parts: list[str] = []
        for block in result.content:
            text = getattr(block, "text", None)
            if text is not None:
                parts.append(text)
        return "\n".join(parts)


_manager: MCPManager | None = None


def get_mcp_manager() -> MCPManager:
    global _manager
    if _manager is None:
        _manager = MCPManager()
    return _manager
