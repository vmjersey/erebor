"""execute: run Python code in a Podman container via the programmatic runner."""
from __future__ import annotations


from ._http import MAX_TOOL_OUTPUT_CHARS


def _head_tail(text: str, limit: int) -> str:
    """Keep both the head and tail when truncating long command output so summary tables at the end are preserved."""
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    omitted = len(text) - limit
    return f"{text[:head]}\n...[truncated {omitted} chars; showing head and tail]...\n{text[-tail:]}"


def run_execute(ctx, args: dict) -> str:
    code = str(args.get("code", ""))
    if not code.strip():
        return "ERROR: execute requires a 'code' argument."
    from ..config import PodmanConfig
    from ..podman_runner import PodmanRunner

    if ctx.runner is None:
        ctx.podman = ctx.podman or PodmanConfig()
        ctx.runner = PodmanRunner(ctx.podman)
    runner = ctx.runner
    res = runner.run_script(
        code,
        ctx.agent_type,
        workdir=ctx.workdir or None,
        parent_workdirs=ctx.parent_workdirs or None,
    )
    parts = [f"exit_code: {res.exit_code}"]
    if res.stdout.strip():
        parts.append(f"stdout:\n{_head_tail(res.stdout, MAX_TOOL_OUTPUT_CHARS)}")
    if res.stderr.strip():
        parts.append(f"stderr:\n{_head_tail(res.stderr, MAX_TOOL_OUTPUT_CHARS)}")
    return "\n".join(parts)