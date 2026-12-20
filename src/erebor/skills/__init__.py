"""Reusable agent skills loaded from `<name>/SKILL.md` directories or flat `*.md` files."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_SKILLS_DIR = Path(__file__).resolve().parent
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)


def _unquote_yaml_scalar(raw: str) -> str:
    val = raw.strip()
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        try:
            parsed = json.loads(val)
            if isinstance(parsed, str):
                return parsed.strip()
        except json.JSONDecodeError:
            return val[1:-1].replace('\\"', '"').strip()
    if len(val) >= 2 and val[0] == "'" and val[-1] == "'":
        return val[1:-1].replace("''", "'").strip()
    return val


def parse_skill_markdown(
    raw_text: str,
    fallback_name: str = "",
    *,
    strict: bool = False,
    source_path: str | Path | None = None,
) -> tuple[str, str, str]:
    """Parse YAML frontmatter (`name`, `description`) from a skill markdown file.

    When `strict=True` (enforced for all `SKILL.md` files), raises `ValueError` if
    frontmatter, `name`, `description`, or body is missing.
    Returns `(name, description, body)`.
    """
    loc = str(source_path) if source_path else (fallback_name or "SKILL.md")
    text = (raw_text or "").strip()
    fm_name = ""
    description = ""
    body = text

    m = _FRONTMATTER_RE.match(text)
    if not m:
        if strict:
            raise ValueError(
                f"{loc}: SKILL.md must start with YAML frontmatter ('---') containing 'name' and 'description'."
            )
    else:
        fm = m.group(1)
        body = text[m.end() :].strip()
        for line in fm.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k = k.strip().lower()
            v = _unquote_yaml_scalar(v)
            if k == "name" and v:
                fm_name = v
            elif k == "description" and v:
                description = v

    if strict:
        missing = [f for f, val in (("name", fm_name), ("description", description)) if not val]
        if missing:
            raise ValueError(
                f"{loc}: SKILL.md YAML frontmatter is missing required field(s): {', '.join(missing)}."
            )
        if not body:
            raise ValueError(f"{loc}: SKILL.md body after frontmatter cannot be empty.")
        return fm_name, description, body

    name = fm_name or fallback_name.strip()
    if not description:
        for line in body.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            description = re.sub(r"^[-*+]\s+", "", s)[:160]
            break
    if not description and body:
        description = body.splitlines()[0].lstrip("#").strip()[:160]

    return name or fallback_name, description, body


def _scan_dir_skills(directory: Path) -> list[tuple[str, str, str, Path]]:
    """Scan a directory for skills: `<name>/SKILL.md` (preferred) and flat `<name>.md`."""
    found: dict[str, tuple[str, str, str, Path]] = {}
    if not directory.is_dir():
        return []

    # 1. Flat *.md files (lower precedence than <name>/SKILL.md)
    for md in sorted(directory.glob("*.md")):
        raw = md.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            continue
        name, desc, body = parse_skill_markdown(raw, fallback_name=md.stem)
        if body:
            found[md.stem] = (name or md.stem, desc, body, md)

    # 2. Subdirectory <name>/SKILL.md (primary standard; strict frontmatter required; overrides flat <name>.md)
    for sub in sorted(directory.iterdir()):
        if not sub.is_dir():
            continue
        skill_md = sub / "SKILL.md"
        if not skill_md.is_file():
            continue
        raw = skill_md.read_text(encoding="utf-8", errors="replace").strip()
        name, desc, body = parse_skill_markdown(raw, fallback_name=sub.name, strict=True, source_path=skill_md)
        key = sub.name
        found[key] = (name or key, desc, body, skill_md)

    return [(k, v[1], v[2], v[3]) for k, v in sorted(found.items())]


def _load_builtin_skills() -> dict[str, str]:
    skills: dict[str, str] = {}
    for key, _desc, body, _path in _scan_dir_skills(_SKILLS_DIR):
        skills[key] = body
    return skills


BUILTIN_SKILLS: dict[str, str] = _load_builtin_skills()


def resolve_skills_dir(skills_dir: str | Path | None = None, base_dir: str | Path | None = None) -> Path | None:
    """Resolve the user skills directory (explicit `skills_dir` or default `<base_dir>/skills`)."""
    base = Path(base_dir) if base_dir else Path.cwd()
    if skills_dir:
        p = Path(skills_dir).expanduser()
        cand = p if p.is_absolute() else (base / p)
        return cand if cand.is_dir() else None
    default_dir = base / "skills"
    return default_dir if default_dir.is_dir() else None


def discover_skills(
    skills_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, dict[str, str]]:
    """Return all available skills keyed by name with `{name, description, content, source, path}`.

    Supports `<skills_dir>/<name>/SKILL.md` (primary) and `<skills_dir>/<name>.md` (legacy).
    User skills override built-in skills of the same name.
    """
    catalog: dict[str, dict[str, str]] = {}
    for key, desc, body, path in _scan_dir_skills(_SKILLS_DIR):
        catalog[key] = {
            "name": key,
            "description": desc,
            "content": body,
            "source": "built-in",
            "path": str(path),
        }

    user_dir = resolve_skills_dir(skills_dir=skills_dir, base_dir=base_dir)
    if user_dir is not None:
        for key, desc, body, path in _scan_dir_skills(user_dir):
            src = "override" if key in catalog else "custom"
            catalog[key] = {
                "name": key,
                "description": desc,
                "content": body,
                "source": src,
                "path": str(path),
            }
    return catalog


def resolve_skill_entry(
    raw: Any,
    *,
    base_dir: str | Path | None = None,
    skills_dir: str | Path | None = None,
) -> tuple[str, str, bool] | None:
    """Resolve a single skill reference into `(key, content, is_custom_or_override)`.

    Priority order:
    1. Inline `{name, content}` dict (already resolved, e.g. synced from orchestrator).
    2. User `<skills_dir>/<name>/SKILL.md` or `<skills_dir>/<name>.md` (overrides built-in).
    3. Built-in `BUILTIN_SKILLS[<name>]`.
    4. Explicit directory path containing `SKILL.md` or explicit `.md` file path.
    """
    if isinstance(raw, dict):
        raw_content = str(raw.get("content") or "").strip()
        if not raw_content:
            return None
        key = str(raw.get("name") or "").strip() or str(hash(raw_content))
        _n, _d, body = parse_skill_markdown(raw_content, fallback_name=key)
        return key, body, True

    ref = str(raw or "").strip()
    if not ref:
        return None

    user_dir = resolve_skills_dir(skills_dir=skills_dir, base_dir=base_dir)
    if user_dir is not None:
        dir_skill = user_dir / ref / "SKILL.md"
        if dir_skill.is_file():
            raw_text = dir_skill.read_text(encoding="utf-8", errors="replace").strip()
            _n, _d, body = parse_skill_markdown(raw_text, fallback_name=ref, strict=True, source_path=dir_skill)
            return ref, body, True
        stem_file = user_dir / (ref if ref.endswith(".md") else f"{ref}.md")
        if stem_file.is_file():
            raw_text = stem_file.read_text(encoding="utf-8", errors="replace").strip()
            _n, _d, body = parse_skill_markdown(raw_text, fallback_name=ref)
            if body:
                return ref, body, True

    if ref in BUILTIN_SKILLS:
        return ref, BUILTIN_SKILLS[ref], False

    p = Path(ref).expanduser()
    base = Path(base_dir) if base_dir else None
    if not p.is_absolute() and base is not None:
        cand = base / p
        if cand.exists():
            p = cand
    if p.is_dir() and (p / "SKILL.md").is_file():
        p = p / "SKILL.md"
    if p.is_file():
        raw_text = p.read_text(encoding="utf-8", errors="replace").strip()
        is_skill_md = p.name == "SKILL.md"
        _n, _d, body = parse_skill_markdown(
            raw_text,
            fallback_name=p.parent.name if is_skill_md else p.stem,
            strict=is_skill_md,
            source_path=p,
        )
        if body:
            return ref, body, True
    return None


def load_skills(
    skill_refs: list,
    base_dir: str | Path | None = None,
    *,
    skills_dir: str | Path | None = None,
    disabled_skills: list[str] | set[str] | None = None,
) -> str:
    """Resolve built-in skill names, user `<name>/SKILL.md` or `*.md` files, inline dicts,
    or explicit paths into a single prompt block (excluding any `disabled_skills`)."""
    if not skill_refs:
        return ""
    disabled = {str(s).strip() for s in (disabled_skills or []) if str(s).strip()}
    blocks: list[str] = []
    seen: set[str] = set()
    for raw in skill_refs:
        resolved = resolve_skill_entry(raw, base_dir=base_dir, skills_dir=skills_dir)
        if resolved is None:
            continue
        key, text, _is_custom = resolved
        if key in disabled or Path(key).stem in disabled:
            continue
        if key not in seen:
            seen.add(key)
            blocks.append(text)
    return "\n\n".join(blocks)


def collect_on_demand_skills(
    *,
    base_dir: str | Path | None = None,
    skills_dir: str | Path | None = None,
    synced_skills: list[dict[str, str]] | None = None,
    wired_skills: list[Any] | None = None,
    disabled_skills: list[str] | set[str] | None = None,
    scan_local: bool = True,
) -> dict[str, dict[str, str]]:
    """Collect the merged catalog of on-demand skills available to an agent via `load_skill`.

    Excludes skills already eagerly wired into the system prompt and any `disabled_skills`.
    When `scan_local=False` (worker agents), only built-ins and orchestrator-synced skills are used.
    """
    excluded: set[str] = {str(s).strip() for s in (disabled_skills or []) if str(s).strip()}
    for w in wired_skills or []:
        if isinstance(w, dict):
            n = str(w.get("name") or "").strip()
            if n:
                excluded.add(n)
                excluded.add(Path(n).stem)
        else:
            s = str(w or "").strip()
            if s:
                excluded.add(s)
                excluded.add(Path(s).stem)

    merged: dict[str, dict[str, str]] = {}
    # Start with built-ins
    for key, desc, body, path in _scan_dir_skills(_SKILLS_DIR):
        merged[key] = {"name": key, "description": desc, "content": body, "source": "built-in", "path": str(path)}
    # Overlay orchestrator-synced skills
    for item in synced_skills or []:
        if not isinstance(item, dict):
            continue
        key = str(item.get("name") or "").strip()
        content = str(item.get("content") or "").strip()
        if not key or not content:
            continue
        desc = str(item.get("description") or "").strip()
        if not desc:
            _n, desc, content = parse_skill_markdown(content, fallback_name=key)
        merged[key] = {"name": key, "description": desc, "content": content, "source": "synced", "path": ""}
    # Overlay local user skills directory only when explicitly enabled
    if scan_local:
        user_dir = resolve_skills_dir(skills_dir=skills_dir, base_dir=base_dir)
        if user_dir is not None:
            for key, desc, body, path in _scan_dir_skills(user_dir):
                merged[key] = {"name": key, "description": desc, "content": body, "source": "local", "path": str(path)}

    return {k: v for k, v in sorted(merged.items()) if k not in excluded}


def format_skill_catalog(catalog: dict[str, dict[str, str]]) -> str:
    """Format a compact progressive-disclosure catalog of on-demand skills for the system prompt."""
    if not catalog:
        return ""
    lines = [
        "AVAILABLE ON-DEMAND SKILLS",
        "Call `load_skill(name)` ONLY when a skill adds non-trivial methodology not already covered by your "
        "role rules (typically 0 skills on straightforward `easy` tasks, and at most 1–2 matching skills on "
        "`medium`/`hard` tasks — avoid loading redundant skills). If an `execute` script fails repeatedly or "
        "this task was requeued, call `load_skill('root-cause-debugger')` before editing again:",
    ]
    for name, info in catalog.items():
        desc = (info.get("description") or "").strip()
        lines.append(f"- `{name}`: {desc}" if desc else f"- `{name}`")
    return "\n".join(lines)
