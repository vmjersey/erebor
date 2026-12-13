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
    from ..podman_runner import (
        PodmanError,
        PodmanImageError,
        PodmanRunner,
        _format_podman_error,
        is_image_failure,
        is_podman_failure,
    )

    if ctx.runner is None:
        ctx.podman = ctx.podman or PodmanConfig()
        ctx.runner = PodmanRunner(ctx.podman)
    runner = ctx.runner
    cfg = getattr(runner, "config", None) or ctx.podman
    eff_timeout = (
        cfg.timeout_for_difficulty(getattr(ctx, "difficulty", None))
        if (cfg is not None and hasattr(cfg, "timeout_for_difficulty"))
        else None
    )
    run_kw: dict = {
        "workdir": ctx.workdir or None,
        "parent_workdirs": ctx.parent_workdirs or None,
    }
    if eff_timeout is not None:
        import inspect

        try:
            if "timeout" in inspect.signature(runner.run_script).parameters:
                run_kw["timeout"] = eff_timeout
        except (TypeError, ValueError):
            pass
    res = runner.run_script(code, ctx.agent_type, **run_kw)
    if res.exit_code != 0:
        image = getattr(res, "image", "") or ""
        if is_image_failure(res.exit_code, res.stderr):
            raise PodmanImageError(
                _format_podman_error("Podman image failure", image, res.exit_code, res.stderr),
                exit_code=res.exit_code,
                image=image,
                stdout=res.stdout,
                stderr=res.stderr,
            )
        if is_podman_failure(res.exit_code, res.stderr):
            raise PodmanError(
                _format_podman_error("Podman execution failure", image, res.exit_code, res.stderr),
                exit_code=res.exit_code,
                image=image,
                stdout=res.stdout,
                stderr=res.stderr,
                is_infra_error=True,
            )
    parts = [f"exit_code: {res.exit_code}"]
    if res.stdout.strip():
        parts.append(f"stdout:\n{_head_tail(res.stdout, MAX_TOOL_OUTPUT_CHARS)}")
    if res.stderr.strip():
        parts.append(f"stderr:\n{_head_tail(res.stderr, MAX_TOOL_OUTPUT_CHARS)}")
    return "\n".join(parts)