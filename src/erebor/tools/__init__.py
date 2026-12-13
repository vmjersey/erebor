"""Runtime tool registry and dispatcher for agent harnesses.

Two kinds of tools exist:

- **builtin**: a name (``arxiv_search``, ``web_search``, ``execute``) that maps to a
  Python implementation in this package via ``BUILTIN_TOOLS``.
- **http**: a fully config-driven tool defined in ``agent.toml`` under
  ``[tools.<name>]`` with ``type = "http"``; ``run_tool`` executes it directly.

``run_tool(name, config, ctx, args)`` is the single entry point the agent harness
calls to carry out a tool the LLM requested.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from ..config import PodmanConfig, ToolConfig
from ..podman_runner import PodmanError
from ._http import MAX_TOOL_OUTPUT_CHARS
from .arxiv import run_arxiv_search, run_fetch_arxiv
from .execute import run_execute
from .http import run_http
from .readwrite import run_read, run_write
from .web_search import run_web_search


@dataclass
class ToolContext:
    """Everything a tool implementation may need, supplied by the agent harness."""

    podman: PodmanConfig | None = None
    agent_type: str | None = None
    difficulty: str | None = None
    workdir: str | None = None
    parent_workdirs: dict[str, str] = field(default_factory=dict)
    daemon_url: str | None = None
    client: Any = None
    extra: dict[str, Any] = field(default_factory=dict)
    runner: Any = None


# Name -> (LLM-facing JSON schema, runtime function)
BUILTIN_TOOLS: dict[str, tuple[dict[str, Any], Callable[[ToolContext, dict[str, Any]], str]]] = {
    "arxiv_search": (
        {
            "type": "function",
            "function": {
                "name": "arxiv_search",
                "description": "Search the arXiv API by query (title/abstract) and return up to max_results papers with id, title, and abstract snippet.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query, e.g. 'variational Hodge conjecture'"},
                        "max_results": {"type": "integer", "description": "Max papers to return (default 5)."},
                    },
                    "required": ["query"],
                },
            },
        },
        run_arxiv_search,
    ),
    "fetch_arxiv": (
        {
            "type": "function",
            "function": {
                "name": "fetch_arxiv",
                "description": (
                    "Fetch full paper text for an arXiv ID via ar5iv HTML with automatic arXiv PDF download/parse fallback. "
                    "Pass an optional `query` (e.g. 'Theorem 1' or 'Algorithm 1') to extract matching passages."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "arxiv_id": {"type": "string", "description": "arXiv identifier, e.g. '2202.13415' or '2106.00170'."},
                        "query": {"type": "string", "description": "Optional keywords or theorem/section name to focus excerpts."},
                    },
                    "required": ["arxiv_id"],
                },
            },
        },
        run_fetch_arxiv,
    ),
    "web_search": (
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web (DuckDuckGo) for the given query and return matching result titles, URLs, and snippets.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query."},
                        "max_results": {"type": "integer", "description": "Max results (default 5)."},
                    },
                    "required": ["query"],
                },
            },
        },
        run_web_search,
    ),
    "execute": (
        {
            "type": "function",
            "function": {
                "name": "execute",
                "description": "Execute Python code inside a sandboxed Podman container and return stdout/stderr/exit code.",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string", "description": "Python source to run in the container."}},
                    "required": ["code"],
                },
            },
        },
        run_execute,
    ),
    "read": (
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": (
                    "Read a file from this task's working directory (artefacts/task-<id>), or read an exact "
                    "parent task artefact file via `/work/parents/task-<pid>/<filename>`."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Relative path in task workdir, or exact `/work/parents/task-<pid>/<filename>`.",
                        }
                    },
                    "required": ["path"],
                },
            },
        },
        run_read,
    ),
    "write": (
        {
            "type": "function",
            "function": {
                "name": "write",
                "description": "Write text to a file in this task's working directory (artefacts/task-<id>).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path relative to the task workdir (parent dirs created)."},
                        "content": {"type": "string", "description": "Text content to write."},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        run_write,
    ),
}


def builtin_schemas() -> dict[str, dict[str, Any]]:
    return {name: spec for name, (spec, _fn) in BUILTIN_TOOLS.items()}


def config_schema(tc: ToolConfig) -> dict[str, Any]:
    """Build an LLM-facing JSON schema for a config-defined HTTP tool."""
    props: dict[str, dict[str, Any]] = {}
    required: list[str] = []
    for p in tc.params:
        t = p.default
        jtype = "number" if isinstance(t, (int, float)) and not isinstance(t, bool) else ("boolean" if isinstance(t, bool) else "string")
        props[p.name] = {"type": jtype, "description": f"Parameter '{p.name}' ({p.kind})."}
        if p.required:
            required.append(p.name)
    return {
        "type": "function",
        "function": {
            "name": tc.name,
            "description": tc.description or f"Call the configured endpoint {tc.url}.",
            "parameters": {"type": "object", "properties": props, "required": required or None},
        },
    }


def is_tool_configured(tool_name: str, cfg_tools: dict[str, ToolConfig], agent_type_tools: list[str]) -> bool:
    """Does this tool resolve for an agent type (either builtin or config-defined)?"""
    return tool_name in agent_type_tools and (tool_name in BUILTIN_TOOLS or tool_name in cfg_tools)


def run_tool(tc: ToolConfig, ctx: ToolContext, args: dict[str, Any]) -> str:
    """Execute a single requested tool; always returns a string for the LLM."""
    try:
        if tc.type == "http":
            out = run_http(tc, args)
        elif tc.name in BUILTIN_TOOLS:
            out = BUILTIN_TOOLS[tc.name][1](ctx, args)
        else:
            out = f"ERROR: tool '{tc.name}' is not a known builtin (available: {sorted(BUILTIN_TOOLS)}) and not type='http'."
        return _fmt(out)
    except PodmanError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface any tool failure to the model
        return f"ERROR ({tc.name}): {type(exc).__name__}: {exc}"


def _fmt(out: Any) -> str:
    if out is None:
        return "(no output)"
    if isinstance(out, str):
        return out[:MAX_TOOL_OUTPUT_CHARS]
    try:
        text = json.dumps(out, default=str, indent=2)[:MAX_TOOL_OUTPUT_CHARS]
    except Exception:  # noqa: BLE001
        text = str(out)[:MAX_TOOL_OUTPUT_CHARS]
    return text