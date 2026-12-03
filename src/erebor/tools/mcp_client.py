"""External MCP server client manager for worker agents (`[tools.<name>]` with `type = "mcp"` in agent.toml).

Discovers tools from configured Streamable HTTP and stdio MCP servers, converts their
JSON schemas to OpenAI function-calling format (`mcp__<server>__<tool>`), formats a
usage guide for the agent's system prompt, and dispatches runtime tool calls.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import ssl
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

from ..config import ToolConfig
from ..logging import get_logger
from ._http import MAX_TOOL_OUTPUT_CHARS

log = get_logger()

_SAFE_IDENT_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _safe_ident(raw: str) -> str:
    return _SAFE_IDENT_RE.sub("_", (raw or "").strip()).strip("_") or "tool"


def make_mcp_tool_name(server_name: str, tool_name: str) -> str:
    """Return a collision-free OpenAI tool name for an external MCP server tool."""
    return f"mcp__{_safe_ident(server_name)}__{_safe_ident(tool_name)}"


def _normalize_parameters(input_schema: Any) -> dict[str, Any]:
    """Ensure an MCP tool's `inputSchema` is a valid OpenAI JSON Schema object."""
    if isinstance(input_schema, dict):
        schema = dict(input_schema)
        if schema.get("type") != "object":
            schema["type"] = "object"
        if "properties" not in schema or not isinstance(schema["properties"], dict):
            schema["properties"] = {}
        return schema
    return {"type": "object", "properties": {}}


def _format_mcp_result(result: Any) -> str:
    """Extract readable text/JSON from an MCP `CallToolResult` and bound its length."""
    parts: list[str] = []
    for item in getattr(result, "content", None) or []:
        ctype = getattr(item, "type", "")
        if ctype == "text" and getattr(item, "text", None):
            parts.append(str(item.text))
        elif getattr(item, "data", None) is not None:
            parts.append(f"[{ctype or 'binary'} data: {len(str(item.data))} chars]")
        else:
            parts.append(str(item))
    if not parts and getattr(result, "structuredContent", None) is not None:
        parts.append(json.dumps(result.structuredContent, indent=2, default=str))
    text = "\n".join(parts).strip() or "(empty response)"
    if getattr(result, "isError", False) and not text.startswith("ERROR:"):
        text = f"ERROR: {text}"
    if len(text) > MAX_TOOL_OUTPUT_CHARS:
        text = text[:MAX_TOOL_OUTPUT_CHARS] + "\n...[truncated]"
    return text


@dataclass
class DiscoveredMCPTool:
    qualified_name: str
    server_name: str
    remote_name: str
    description: str
    parameters: dict[str, Any]
    allowed_types: list[str]

    def openai_schema(self) -> dict[str, Any]:
        desc = f"[MCP:{self.server_name}] {self.description}".strip()
        return {
            "type": "function",
            "function": {
                "name": self.qualified_name,
                "description": desc,
                "parameters": self.parameters,
            },
        }

    def is_allowed_for(
        self,
        agent_type_id: str | None,
        *,
        agent_type_tools: list[str] | set[str] | None = None,
        referenced_servers: set[str] | None = None,
    ) -> bool:
        """Check whether this MCP tool is available to `agent_type_id`.

        - If the agent type explicitly lists `self.server_name` in its `tools = [...]`, always allowed.
        - Else if `allowed_types` is set on `[tools.<server>]`, allowed iff `agent_type_id` is in it.
        - Else if *any* configured agent type explicitly lists `self.server_name` in its `tools = [...]`,
          only those agent types receive it (matching `[tools.<name>]` `type = "http"` gating).
        - Else (not restricted by `allowed_types` or role allowlists), available to all agent types.
        """
        type_tools = set(agent_type_tools or ())
        if self.server_name in type_tools or self.qualified_name in type_tools:
            return True
        if self.allowed_types:
            return bool(agent_type_id and agent_type_id.strip().lower() in self.allowed_types)
        if referenced_servers and self.server_name in referenced_servers:
            return False
        return True


class ExternalMCPManager:
    """Manages discovery, prompt guidance, and invocation of `[tools.<name>]` (`type = "mcp"`) servers."""

    def __init__(self, tools: dict[str, ToolConfig] | None = None) -> None:
        self.servers: dict[str, ToolConfig] = {
            name: tc for name, tc in (tools or {}).items() if getattr(tc, "type", "") == "mcp"
        }
        self.tools: dict[str, DiscoveredMCPTool] = {}

    @asynccontextmanager
    async def _connect_server(self, cfg: ToolConfig) -> AsyncIterator[ClientSession]:
        transport = (cfg.transport or ("stdio" if (cfg.command and not cfg.url) else "http")).lower()
        if transport == "stdio":
            merged_env = dict(os.environ)
            merged_env.update(cfg.env)
            params = StdioServerParameters(
                command=cfg.command,
                args=list(cfg.args),
                env=merged_env,
                cwd=cfg.cwd or None,
            )
            async with stdio_client(params) as (read_s, write_s):
                async with ClientSession(read_s, write_s) as session:
                    await session.initialize()
                    yield session
            return

        verify: bool | ssl.SSLContext = True
        if cfg.ca_file:
            ca_path = Path(cfg.ca_file).expanduser()
            if not ca_path.is_file():
                raise FileNotFoundError(f"[tools.{cfg.name}] ca_file not found: {ca_path}")
            verify = ssl.create_default_context(cafile=str(ca_path))

        async with httpx.AsyncClient(
            headers=cfg.headers or None,
            verify=verify,
            timeout=float(cfg.timeout or 30.0),
            follow_redirects=True,
        ) as http_client:
            async with streamable_http_client(cfg.url, http_client=http_client) as streams:
                async with ClientSession(streams[0], streams[1]) as session:
                    await session.initialize()
                    yield session

    async def discover_server(self, name: str) -> list[DiscoveredMCPTool]:
        """Connect to one configured MCP server and register its filtered tools."""
        cfg = self.servers[name]
        include = set(cfg.include_tools)
        exclude = set(cfg.exclude_tools)
        discovered: list[DiscoveredMCPTool] = []

        async def _list() -> Any:
            async with self._connect_server(cfg) as session:
                return await session.list_tools()

        res = await asyncio.wait_for(_list(), timeout=float(cfg.timeout or 30.0))
        for raw_tool in getattr(res, "tools", None) or []:
            remote_name = str(getattr(raw_tool, "name", "") or "").strip()
            if not remote_name:
                continue
            if include and remote_name not in include:
                continue
            if remote_name in exclude:
                continue
            qname = make_mcp_tool_name(name, remote_name)
            raw_schema = getattr(raw_tool, "inputSchema", None) or getattr(raw_tool, "input_schema", None)
            dt = DiscoveredMCPTool(
                qualified_name=qname,
                server_name=name,
                remote_name=remote_name,
                description=str(getattr(raw_tool, "description", "") or "").strip(),
                parameters=_normalize_parameters(raw_schema),
                allowed_types=list(cfg.allowed_types),
            )
            self.tools[qname] = dt
            discovered.append(dt)
        return discovered

    async def discover_all(self) -> dict[str, int]:
        """Discover tools from all configured MCP servers. Returns `{server_name: tool_count}`."""
        counts: dict[str, int] = {}
        for name, cfg in self.servers.items():
            try:
                found = await self.discover_server(name)
                counts[name] = len(found)
                log.info(
                    "external MCP server '%s' (%s): discovered %d tool(s): %s",
                    name,
                    cfg.transport,
                    len(found),
                    [t.qualified_name for t in found],
                )
            except Exception as exc:  # noqa: BLE001
                counts[name] = 0
                log.warning(
                    "failed to discover tools from MCP server '%s' (%s): %s: %s",
                    name,
                    cfg.url or cfg.command,
                    type(exc).__name__,
                    exc,
                )
        return counts

    def has_tool(self, qualified_name: str) -> bool:
        return qualified_name in self.tools

    def tools_for(
        self,
        agent_type_id: str | None,
        *,
        agent_type_tools: list[str] | set[str] | None = None,
        referenced_servers: set[str] | None = None,
    ) -> list[DiscoveredMCPTool]:
        return [
            t
            for t in self.tools.values()
            if t.is_allowed_for(
                agent_type_id,
                agent_type_tools=agent_type_tools,
                referenced_servers=referenced_servers,
            )
        ]

    def schemas_for(
        self,
        agent_type_id: str | None,
        *,
        agent_type_tools: list[str] | set[str] | None = None,
        referenced_servers: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return OpenAI function-calling tool schemas allowed for `agent_type_id`."""
        return [
            t.openai_schema()
            for t in self.tools_for(
                agent_type_id,
                agent_type_tools=agent_type_tools,
                referenced_servers=referenced_servers,
            )
        ]

    def prompt_guide_for(
        self,
        agent_type_id: str | None,
        *,
        agent_type_tools: list[str] | set[str] | None = None,
        referenced_servers: set[str] | None = None,
    ) -> str:
        """Format a system-prompt usage guide telling the agent what external MCP tools exist and how to use them."""
        avail = self.tools_for(
            agent_type_id,
            agent_type_tools=agent_type_tools,
            referenced_servers=referenced_servers,
        )
        if not avail:
            return ""
        by_server: dict[str, list[DiscoveredMCPTool]] = {}
        for t in avail:
            by_server.setdefault(t.server_name, []).append(t)

        lines = [
            "AVAILABLE EXTERNAL MCP TOOLS",
            "You have access to external MCP server tools below. Call them directly by their exact tool name whenever relevant to your task:",
        ]
        for sname, stool_list in by_server.items():
            sdesc = (self.servers.get(sname).description if sname in self.servers else "") or ""
            header = f"\nServer `{sname}`" + (f" — {sdesc}" if sdesc else "") + ":"
            lines.append(header)
            for t in stool_list:
                req = t.parameters.get("required") or []
                props = list((t.parameters.get("properties") or {}).keys())
                arg_hint = ""
                if props:
                    formatted_args = [f"{p}*" if p in req else p for p in props[:8]]
                    arg_hint = f" (args: {', '.join(formatted_args)})"
                desc = t.description or "External MCP tool."
                lines.append(f"- `{t.qualified_name}`{arg_hint}: {desc}")
        return "\n".join(lines)

    async def call_tool(self, qualified_name: str, args: dict[str, Any] | None = None) -> str:
        """Invoke a discovered external MCP tool and return its text/JSON output."""
        dt = self.tools.get(qualified_name)
        if dt is None:
            return f"ERROR: Unknown external MCP tool '{qualified_name}'."
        cfg = self.servers.get(dt.server_name)
        if cfg is None:
            return f"ERROR: MCP server '{dt.server_name}' is not configured."

        async def _invoke() -> Any:
            async with self._connect_server(cfg) as session:
                return await session.call_tool(dt.remote_name, args or {})

        try:
            res = await asyncio.wait_for(_invoke(), timeout=float(cfg.timeout or 30.0))
            return _format_mcp_result(res)
        except Exception as exc:  # noqa: BLE001
            log.warning("external MCP tool '%s' failed: %s: %s", qualified_name, type(exc).__name__, exc)
            return f"ERROR: MCP tool '{qualified_name}' failed ({type(exc).__name__}: {exc})"
