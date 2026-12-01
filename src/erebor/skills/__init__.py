"""Reusable agent skills loaded from Markdown files in `src/erebor/skills/` (or custom `.md` paths)."""
from __future__ import annotations

from pathlib import Path

_SKILLS_DIR = Path(__file__).resolve().parent


def _load_builtin_skills() -> dict[str, str]:
    skills: dict[str, str] = {}
    for md in sorted(_SKILLS_DIR.glob("*.md")):
        text = md.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            skills[md.stem] = text
    return skills


BUILTIN_SKILLS: dict[str, str] = _load_builtin_skills()


def load_skills(skill_refs: list, base_dir: str | Path | None = None) -> str:
    """Resolve built-in skill names (`.md` files in `src/erebor/skills/`), inline skill dicts
    (`{name, content}`), or custom markdown file paths into a prompt block."""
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
            cand = base / p
            if cand.is_file():
                p = cand
        if p.is_file():
            text = p.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                blocks.append(text)
    return "\n\n".join(blocks)
