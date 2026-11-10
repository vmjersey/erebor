"""Agent-type definitions from agent.toml and LLM-facing tool schema helpers."""
from __future__ import annotations

from typing import Any

from .store.db import Task

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "web_search": {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for information relevant to the task.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        },
    },
    "read": {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a local file's contents.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    "write": {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write text to a local file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    "execute": {
        "type": "function",
        "function": {
            "name": "execute",
            "description": "Execute Python code inside a sandboxed container and return output.",
            "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
        },
    },
    "search_context": {
        "type": "function",
        "function": {
            "name": "search_context",
            "description": "Semantic search over previously completed research context.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "k": {"type": "integer"}},
                "required": ["query"],
            },
        },
    },
}


def spec_for(agent_type) -> list[dict[str, Any]]:
    tools = getattr(agent_type, "tools", None) or []
    tools = ["search_context"] + [t for t in tools if t != "search_context"]
    return [TOOL_SCHEMAS[t] for t in tools if t in TOOL_SCHEMAS]


def task_prompt(task: Task, agent_types) -> str:
    types = "\n".join(f"- {t.id}: {t.description}" for t in agent_types)
    return (
        f"Research task #{task.id}: {task.title}\n\nDescription:\n{task.description}\n\n"
        f"Available agent types:\n{types}\n\n"
        "Complete the task and write your final answer as the result."
    )