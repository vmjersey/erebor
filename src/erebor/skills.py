"""Reusable agent skills loaded into system prompts via `skills = [...]` in agent.toml."""
from __future__ import annotations

from pathlib import Path

from .prompts.skills import BUILTIN_SKILLS


def load_skills(skill_refs: list, base_dir: str | Path | None = None) -> str:
    """Resolve built-in skill names, inline skill dicts (`{name, content}`), or markdown file paths into a prompt block."""
    if not skill_refs:
        return ""
    blocks: list[str] = []
    seen: set[str] = set()
    base = Path(base_dir) if base_dir else None
    for raw in skill_refs:
        if isinstance(raw, dict):
            key = str(raw.get("name") or "").strip() or str(hash(raw.get("content") or ""))
            text = str(raw.get("content") or "").strip()
            if text and key not in seen:
                seen.add(key)
                blocks.append(text)
            continue
        ref = str(raw or "").strip()
        if not ref or ref in seen:
            continue
        seen.add(ref)
        if ref in BUILTIN_SKILLS:
            blocks.append(BUILTIN_SKILLS[ref])
            continue
        p = Path(ref)
        if not p.is_absolute() and base is not None:
            p = base / p
        if p.is_file():
            text = p.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                blocks.append(text)
    return "\n\n".join(blocks)
