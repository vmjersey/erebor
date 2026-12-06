"""Thin async + sync client wrapper over the daemon's Streamable HTTP MCP endpoint.

Agents and the orchestrator use this to call queue tools and read resources. Sync methods
wrap the async session via asyncio.run for convenience in CLI task loops.
"""
from __future__ import annotations

import asyncio
import json
import os
import queue
import threading
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


def normalize_workdir(workdir: str | None = None) -> str:
    return str(workdir or os.getcwd()).rstrip(os.sep) or os.sep


def load_or_create_uid(workdir: str, filename: str) -> str:
    """Load or create a persistent process UUID stored in `{workdir}/{filename}`."""
    path = os.path.join(workdir, filename)
    try:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line and not line.startswith("agent_id="):
                        return line
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        fresh = str(uuid.uuid4())
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(fresh)
        return fresh
    except Exception:  # noqa: BLE001 - never block startup on identity persistence
        return str(uuid.uuid4())


def persist_uid(workdir: str, filename: str, uid: str, agent_id: int | None = None) -> None:
    """Record the daemon-assigned numeric id alongside the uid in the identity file."""
    if agent_id is None:
        return
    try:
        path = os.path.join(workdir, filename)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(f"{uid}\nagent_id={int(agent_id)}\n")
    except Exception:  # noqa: BLE001
        pass


def _content_text(result: Any) -> Any:
    try:
        for c in result.content or []:
            if getattr(c, "type", "") == "text":
                return c.text
    except Exception:
        pass
    try:
        if result and getattr(result, "structuredContent", None):
            return result.structuredContent
    except Exception:
        pass
    return None


class EreborClient:
    """Async MCP client; use `async with EreborClient(url) as c:`."""

    # Server-sent events cap in the MCP streamable-http transport (default 1 MiB). Raises the
    # ceiling well above the default so a large queue listing can't break the transport; the
    # lean `erebor://tasks` view keeps real events small regardless.
    MAX_SSE_EVENT_SIZE = 8 * 1024 * 1024

    def __init__(self, url: str, max_sse_event_size: int | None = MAX_SSE_EVENT_SIZE, api_key: str = "") -> None:
        self.url = url
        self.max_sse_event_size = max_sse_event_size
        self.api_key = (api_key or "").strip()
        self.session: ClientSession | None = None

    @staticmethod
    def _build_http_client(api_key: str) -> Any:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "X-API-Key": api_key,
        }
        try:
            from mcp.shared._httpx_utils import create_mcp_http_client

            return create_mcp_http_client(headers=headers)
        except Exception:  # noqa: BLE001
            import httpx

            return httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(30.0, read=300.0))

    @asynccontextmanager
    async def connect(self) -> AsyncIterator["EreborClient"]:
        if self.api_key:
            async with self._build_http_client(self.api_key) as http_client:
                async with streamable_http_client(
                    self.url,
                    http_client=http_client,
                    max_sse_event_size=self.max_sse_event_size,
                ) as streams:
                    async with ClientSession(streams[0], streams[1]) as session:
                        await session.initialize()
                        self.session = session
                        try:
                            yield self
                        finally:
                            self.session = None
        else:
            async with streamable_http_client(self.url, max_sse_event_size=self.max_sse_event_size) as streams:
                async with ClientSession(streams[0], streams[1]) as session:
                    await session.initialize()
                    self.session = session
                    try:
                        yield self
                    finally:
                        self.session = None

    async def tool(self, tool_name: str, **kwargs: Any) -> Any:
        assert self.session is not None, "client not connected"
        res = await self.session.call_tool(tool_name, kwargs or None)
        return _content_text(res)

    async def read_tool(self, tool_name: str, **kwargs: Any) -> Any:
        return await self.tool(tool_name, **kwargs)

    async def resource(self, uri: str) -> Any:
        assert self.session is not None, "client not connected"
        res = await self.session.read_resource(uri)
        contents = getattr(res, "contents", None) or []
        try:
            return contents[0].text
        except (IndexError, AttributeError):
            return None


def call_tool_sync(url: str, tool_name: str, *, api_key: str = "", **kwargs: Any) -> Any:
    async def _run() -> Any:
        async with EreborClient(url, api_key=api_key).connect() as c:
            return await c.tool(tool_name, **kwargs)

    return asyncio.run(_run())


def read_resource_sync(url: str, uri: str, *, api_key: str = "") -> Any:
    async def _run() -> Any:
        async with EreborClient(url, api_key=api_key).connect() as c:
            return await c.resource(uri)

    return asyncio.run(_run())


class UsageReporter:
    """Best-effort background pusher that persists token/cost deltas to the daemon.

    put() from any context (including inside a running asyncio event loop) enqueues a delta;
    a dedicated daemon thread (with its own event loop) drains the queue and calls the
    daemon's report_usage tool, so every LLM call lands in SQLite almost immediately without
    ever calling asyncio.run() on the hot path.
    """

    def __init__(self, url: str, api_key: str = "") -> None:
        self._url = url
        self._api_key = (api_key or "").strip()
        self._q: "queue.Queue[tuple[int, int, float, str, int | None]]" = queue.Queue()
        self._stop_flag = False
        self._thread = threading.Thread(target=self._run, name="usage-reporter", daemon=True)
        self._thread.start()

    def push(self, inp: int, out: int, cost: float, model: str = "", task_id: int | None = None) -> None:
        try:
            self._q.put_nowait((int(inp), int(out), float(cost), model, task_id))
        except Exception:  # noqa: BLE001
            pass

    def _run(self) -> None:
        while True:
            if self._stop_flag and self._q.empty():
                return
            try:
                inp, out, cost, model, task_id = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            self._send(inp, out, cost, model, task_id)

    def _send(self, inp: int, out: int, cost: float, model: str, task_id: int | None) -> None:
        try:
            call_tool_sync(
                self._url,
                "report_usage",
                api_key=self._api_key,
                input_tokens=inp,
                output_tokens=out,
                cost=cost,
                model=model,
                task_id=task_id,
            )
        except Exception:  # noqa: BLE001
            # One shot only: don't spin on a persistently-unreachable daemon.
            pass

    def stop(self) -> None:
        """Stop the reporter, draining any queued deltas first."""
        self._stop_flag = True
        self._thread.join(timeout=5.0)


def _loads(text: str | None) -> Any:
    if text is None:
        return None
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text