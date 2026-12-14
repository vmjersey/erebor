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
    "query_graph": {
        "type": "function",
        "function": {
            "name": "query_graph",
            "description": (
                "Query the verified Research Knowledge Graph for canonical symbols, theorems, assumptions, "
                "algorithms, experiments, citations, and their 1-hop typed relations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Optional keyword/symbol/name filter (empty lists recent canonical entities)."},
                    "kind": {
                        "type": "string",
                        "description": "Optional entity kind filter: Symbol, Theorem, Algorithm, Assumption, Experiment, Citation.",
                    },
                    "limit": {"type": "integer", "description": "Max entities to return (default 15)."},
                },
                "required": [],
            },
        },
    },
    "load_skill": {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": (
                "Load the full instructions and verification gates for an on-demand skill listed in "
                "AVAILABLE ON-DEMAND SKILLS. Call this on your first turn (in parallel if multiple skills "
                "apply) before writing code, running benchmarks, or proving theorems whenever a task matches "
                "a skill's scope."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Exact skill name from the AVAILABLE ON-DEMAND SKILLS catalog.",
                    },
                },
                "required": ["name"],
            },
        },
    },
}


def spec_for(agent_type, tool_configs=None, *, include_load_skill: bool = False) -> list[dict[str, Any]]:
    """Return the LLM-facing tool schemas available to a given agent type.

    Considers: the always-available ``search_context`` and ``query_graph``, optional ``load_skill``
    when on-demand skills are present, and tools listed on the agent type that resolve to built-ins
    or config-defined ([tools.<name>]) tools.
    """
    from .tools import BUILTIN_TOOLS, config_schema

    tool_configs = tool_configs or {}
    tools = getattr(agent_type, "tools", None) or []
    universal = ["search_context", "query_graph"]
    if include_load_skill:
        universal.append("load_skill")
    names = universal + [t for t in tools if t not in universal]
    out: list[dict[str, Any]] = []
    for name in names:
        if name in TOOL_SCHEMAS:
            out.append(TOOL_SCHEMAS[name])
        elif name in BUILTIN_TOOLS:
            out.append(BUILTIN_TOOLS[name][0])
        elif name in tool_configs:
            tc = tool_configs[name]
            if getattr(tc, "type", "") != "mcp":
                out.append(config_schema(tc))
    return out


