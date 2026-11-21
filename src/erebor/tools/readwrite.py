"""read/write: file access scoped to the task's working directory.

These paths sit under the run's artefacts/task-<id> directory (passed via
ToolContext.workdir). They intentionally refuse anything outside it so a model can't
read or overwrite the host or other tasks' files.
"""
from __future__ import annotations

from pathlib import Path

from ._http import MAX_TOOL_OUTPUT_CHARS


def _resolve_base(ctx) -> Path:
    base = Path(ctx.workdir or ".")
    # Be defensive: ensure the base is an absolute path that exists.
    return base.resolve()


def _resolve_path(ctx, path: str) -> Path:
    base = _resolve_base(ctx)
    p = (base / str(path)).resolve()
    if base not in p.parents and p != base:
        raise ValueError(f"path outside task workdir not allowed: {path}")
    return p


def run_read(ctx, args: dict) -> str:
    path = str(args.get("path", "")).strip()
    if not path:
        return "ERROR: read requires a 'path' argument."
    p = _resolve_path(ctx, path)
    if not p.exists():
        return f"ERROR: file not found: {path}"
    if p.is_dir():
        try:
            return "\n".join(sorted(x.name for x in p.iterdir()))
        except OSError as exc:  # noqa: BLE001
            return f"ERROR: cannot list directory: {exc}"
    content = p.read_text(encoding="utf-8", errors="replace")
    return content[:MAX_TOOL_OUTPUT_CHARS]


def run_write(ctx, args: dict) -> str:
    path = str(args.get("path", "")).strip()
    content = str(args.get("content", ""))
    if not path:
        return "ERROR: write requires a 'path' argument."
    p = _resolve_path(ctx, path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    except OSError as exc:  # noqa: BLE001
        return f"ERROR: could not write {path}: {exc}"
    return f"wrote {len(content)} chars to {path}"