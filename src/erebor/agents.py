"""Agent-type definitions from agent.toml and LLM-facing tool schema helpers."""
from __future__ import annotations

from typing import Any

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "search_context": {
        "type": "function",
        "function": {
            "name": "search_context",
            "description": "Semantic search over previously verified research context (optionally filtered by agent_type).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "k": {"type": "integer"},
                    "agent_type": {"type": "string", "description": "Optional filter (e.g. 'code', 'planner', 'research')."},
                },
                "required": ["query"],
            },
        },
    },
}


def spec_for(agent_type, tool_configs=None) -> list[dict[str, Any]]:
    """Return the LLM-facing tool schemas available to a given agent type.

    Considers: the always-available ``search_context``, tools listed on the agent
    type that resolve to built-ins or config-defined ([tools.<name>]) tools.
    """
    from .tools import BUILTIN_TOOLS, config_schema

    tool_configs = tool_configs or {}
    tools = getattr(agent_type, "tools", None) or []
    names = ["search_context"] + [t for t in tools if t != "search_context"]
    out: list[dict[str, Any]] = []
    for name in names:
        if name in TOOL_SCHEMAS:
            out.append(TOOL_SCHEMAS[name])
        elif name in BUILTIN_TOOLS:
            out.append(BUILTIN_TOOLS[name][0])
        elif name in tool_configs:
            out.append(config_schema(tool_configs[name]))
    return out


