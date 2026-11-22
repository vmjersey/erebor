"""read/write: file access scoped to the task's working directory.

These paths sit under the run's artefacts/task-<id> directory (passed via
ToolContext.workdir). They intentionally refuse anything outside it so a model can't
read or overwrite the host or other tasks' files.
"""
from __future__ import annotations

import re
from pathlib import Path

from ._http import MAX_TOOL_OUTPUT_CHARS

_PARENT_PREFIX_RE = re.compile(r"^(?:/work/)?parents/task-(\d+)/(.+)$")


def _resolve_base(ctx) -> Path:
    base = Path(ctx.workdir or ".")
    # Be defensive: ensure the base is an absolute path that exists.
    return base.resolve()


def _resolve_path(ctx, path: str, allow_parents: bool = False) -> Path:
    raw = str(path).strip()
    if allow_parents:
        m = _PARENT_PREFIX_RE.match(raw)
        if m:
            pid, rel = m.group(1), m.group(2)
            pdirs = getattr(ctx, "parent_workdirs", None) or {}
            pbase_str = pdirs.get(pid) or pdirs.get(int(pid))
            if not pbase_str:
                raise ValueError(f"parent task #{pid} directory is not mounted/available: {path}")
            pbase = Path(pbase_str).resolve()
            p = (pbase / rel).resolve()
            if pbase not in p.parents:
                raise ValueError(f"path outside parent task #{pid} workdir not allowed: {path}")
            return p
    base = _resolve_base(ctx)
    p = (base / raw).resolve()
    if base not in p.parents and p != base:
        raise ValueError(f"path outside task workdir not allowed: {path}")
    return p


def run_read(ctx, args: dict) -> str:
    path = str(args.get("path", "")).strip()
    if not path:
        return "ERROR: read requires a 'path' argument."
    try:
        p = _resolve_path(ctx, path, allow_parents=True)
    except ValueError as exc:
        return f"ERROR: {exc}"
    if not p.exists():
        return f"ERROR: file not found: {path}"
    if p.is_dir():
        if _PARENT_PREFIX_RE.match(path):
            return f"ERROR: exact file path required under /work/parents/task-<id>/<filename>: {path}"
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
    try:
        p = _resolve_path(ctx, path, allow_parents=False)
    except ValueError as exc:
        return f"ERROR: {exc}"
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    except OSError as exc:  # noqa: BLE001
        return f"ERROR: could not write {path}: {exc}"
    return f"wrote {len(content)} chars to {path}"