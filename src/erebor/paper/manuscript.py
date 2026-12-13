"""Markdown sanitization, reference extraction, and mutable manuscript state for paper generation."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import re
from typing import Any

_REF_SKIP_PREFIXES = (
    "result:",
    "foundational paper:",
    "textbook treatment:",
    "modern reference:",
    "foundational reference:",
    "tool limit:",
    "supporting sentence:",
    "note:",
    "verdict:",
)

_PROMPT_INSTRUCTION_PREFIXES = (
    "Report ",
    "State ",
    "Search ",
    "Audit ",
    "Check ",
    "Find ",
    "Using only",
    "From tasks",
)


def _clean_scaffolding(text: str) -> str:
    """Remove agent task prompts, orchestrator notes, and audit chatter from text."""
    lines = text.splitlines()
    cleaned: list[str] = []
    skip = False

    for line in lines:
        s = line.strip()
        if s.startswith("[orchestrator note:") or s.startswith("[orchestrator:"):
            skip = True
            if "]" in s:
                skip = False
            continue
        if skip:
            if "]" in s:
                skip = False
            continue

        if re.match(r"^(Success criterion|Success):", s, re.IGNORECASE):
            continue
        if re.match(r"^REPLACES failed task", s, re.IGNORECASE):
            continue
        if re.match(
            r"^(Report the exact statement|Search arXiv and the web|Run at least|Spot-check|Audit the|Audit checklist)",
            s,
            re.IGNORECASE,
        ):
            continue
        if re.match(r"^##\s*\d+\.\d+", s):
            continue
        if "ERROR: file not found" in s:
            continue

        cleaned.append(line)

    return "\n".join(cleaned)


def _detect_scaffolding_leaks(text: str) -> list[str]:
    """Return a list of leaked prompt/orchestrator scaffolding strings found in text."""
    leaks: list[str] = []
    checks = [
        (r"\[orchestrator note:", "Leaked '[orchestrator note:' block"),
        (r"Success criterion:", "Leaked 'Success criterion:' prompt instructions"),
        (r"REPLACES failed task", "Leaked 'REPLACES failed task' marker"),
        (r"ERROR:\s*file not found", "Leaked 'ERROR: file not found' tool failure log"),
        (r"\bTask\s+#\d+\b", "Internal task ID reference (e.g., 'Task #123')"),
        (r"\bParent\s+Task\s+#\d+\b", "Internal parent task ID reference"),
    ]
    for pattern, label in checks:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            leaks.append(f"{label} (matched '{m.group(0)}')")
    return leaks


def _clean_and_dedupe_references(
    raw_refs: list[str],
    *,
    min_length: int = 1,
    skip_commentary: bool = False,
) -> list[str]:
    """Normalize list markers, repair unbalanced bold prefixes, and deduplicate bibliography entries."""
    refs: list[str] = []
    seen: set[str] = set()
    for raw in raw_refs:
        cleaned = re.sub(r"^(?:\d+\.|\[\d+\]|[*+-]\s+)\s*", "", (raw or "").strip()).strip()
        if re.match(r"^\*[^*]+\*\*", cleaned):
            cleaned = "*" + cleaned
        if not cleaned or len(cleaned) < min_length:
            continue
        if skip_commentary:
            plain_lower = re.sub(r"[*_`]", "", cleaned).strip().lower()
            if any(plain_lower.startswith(p) for p in _REF_SKIP_PREFIXES):
                continue
        norm_key = re.sub(r"[^a-zA-Z0-9]", "", cleaned.lower())[:60]
        if norm_key and norm_key not in seen:
            seen.add(norm_key)
            refs.append(cleaned)
    return refs


def _extract_references(text: str) -> list[str]:
    """Extract and deduplicate references from text."""
    raw_entries: list[str] = []
    ref_section = False
    for line in text.splitlines():
        s = line.strip()
        if re.match(r"^#+\s*(References|Sources|Cited Sources)", s, re.IGNORECASE):
            ref_section = True
            continue
        if ref_section and s.startswith("#"):
            ref_section = False
            continue
        if ref_section and s:
            raw_entries.append(s)
    return _clean_and_dedupe_references(raw_entries, min_length=16, skip_commentary=True)


def _parse_report_sections(report_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse report markdown into (abstract_intro, list of section dicts)."""
    clean_text = _clean_scaffolding(report_text)
    lines = clean_text.splitlines()
    body_start_idx = 0
    summary_paras: list[str] = []

    for idx, line in enumerate(lines[:40]):
        if line.startswith("# Research Report") or line.startswith("Question:"):
            continue
        if line.startswith("## "):
            body_start_idx = idx
            break
        if line.strip():
            summary_paras.append(line.strip())

    intro = " ".join(summary_paras)
    parsed_sections: list[dict[str, Any]] = []
    sec_id = 1

    body_text = "\n".join(lines[body_start_idx:])
    for block in re.split(r"\n(?=##\s+)", body_text):
        b_lines = block.strip().splitlines()
        if not b_lines:
            continue
        header = b_lines[0].lstrip("#").strip()
        content = "\n".join(b_lines[1:]).strip()
        if not content:
            continue

        c_lines = content.splitlines()
        while c_lines and any(c_lines[0].strip().startswith(p) for p in _PROMPT_INSTRUCTION_PREFIXES):
            c_lines.pop(0)
        cleaned_content = "\n".join(c_lines).strip()
        if not cleaned_content:
            continue

        parsed_sections.append(
            {
                "id": sec_id,
                "title": header,
                "content": cleaned_content,
                "is_audit": any(
                    w in header.lower()
                    for w in ("audit", "search queries", "exact-phrase sweep", "locate")
                ),
            }
        )
        sec_id += 1

    return intro, parsed_sections


def _norm_heading_key(h: str) -> str:
    """Normalize a section heading for matching (strips leading section numbers like '1.', '§2.1')."""
    s = h.strip().lstrip("#").strip()
    s = re.sub(r"^(?:§\s*)?\d+(?:\.\d+)*[\.\)\s:\-]+\s*", "", s).strip()
    return s.lower()


@dataclass
class PaperManuscript:
    """Mutable working state of the research paper during the agentic loop."""

    title: str = ""
    abstract: str = ""
    outline: list[str] = field(default_factory=list)
    sections: dict[str, str] = field(default_factory=dict)
    references: list[str] = field(default_factory=list)
    audited: bool = False
    critique_rounds: int = 0
    finalized: bool = False

    def _resolve_heading(self, heading: str) -> str:
        """Map a candidate heading to its canonical outline entry if one matches."""
        clean = heading.strip().lstrip("#").strip()
        if clean in self.outline:
            return clean
        norm = _norm_heading_key(clean)
        if norm:
            for existing in self.outline:
                if _norm_heading_key(existing) == norm:
                    return existing
        return clean

    @staticmethod
    def _is_framing_section(heading: str) -> bool:
        low = _norm_heading_key(heading)
        return "introduction" in low or "conclusion" in low

    def pending_body_sections(self) -> list[str]:
        return [
            s for s in self.outline
            if not self._is_framing_section(s) and not self.sections.get(s, "").strip()
        ]

    def pending_sections(self) -> list[str]:
        """Return undrafted outline sections ordered body-first, then Introduction, then Conclusion."""
        body: list[str] = []
        intro: list[str] = []
        concl: list[str] = []
        for s in self.outline:
            if self.sections.get(s, "").strip():
                continue
            low = _norm_heading_key(s)
            if "introduction" in low:
                intro.append(s)
            elif "conclusion" in low:
                concl.append(s)
            else:
                body.append(s)
        return body + intro + concl

    def has_conclusion(self) -> bool:
        return any("conclusion" in h.lower() and body.strip() for h, body in self.sections.items())

    def is_complete(self) -> bool:
        return bool(self.title.strip() and self.outline and not self.pending_sections() and self.has_conclusion())

    def set_outline(self, title: str, abstract: str = "", sections: list[str] | None = None) -> str:
        if title.strip():
            self.title = _clean_scaffolding(title.strip())
        if (abstract or "").strip():
            self.abstract = _clean_scaffolding(abstract.strip())
        cleaned_secs = [s.strip().lstrip("#").strip() for s in (sections or []) if s and s.strip()]
        if cleaned_secs:
            new_sections: dict[str, str] = {}
            for old_h, body in self.sections.items():
                matched = next(
                    (cand for cand in cleaned_secs if _norm_heading_key(cand) == _norm_heading_key(old_h)),
                    None,
                )
                new_sections[matched or old_h] = body
            self.sections = new_sections
            self.outline = cleaned_secs
        self.audited = False
        return json.dumps(
            {
                "ok": True,
                "title": self.title,
                "outline_sections": self.outline,
                "pending_body_sections": self.pending_body_sections(),
                "pending_sections": self.pending_sections(),
            }
        )

    def set_abstract(self, abstract: str) -> str:
        clean = _clean_scaffolding((abstract or "").strip())
        if not clean:
            return json.dumps({"ok": False, "error": "Abstract cannot be empty"})
        self.abstract = clean
        self.audited = False
        return json.dumps(
            {
                "ok": True,
                "chars_written": len(clean),
                "pending_sections": self.pending_sections(),
            }
        )

    def write_section(self, heading: str, content: str) -> str:
        raw_heading = heading.strip().lstrip("#").strip()
        if not raw_heading:
            return json.dumps({"ok": False, "error": "Section heading cannot be empty"})
        clean_heading = self._resolve_heading(raw_heading)
        clean_body = _clean_scaffolding(content.strip())
        b_lines = clean_body.splitlines()
        while b_lines and not b_lines[0].strip():
            b_lines.pop(0)
        if b_lines and re.match(r"^#{1,3}\s+", b_lines[0].strip()):
            first_h = b_lines[0].strip().lstrip("#").strip()
            if (
                _norm_heading_key(first_h) == _norm_heading_key(clean_heading)
                or _norm_heading_key(first_h) == _norm_heading_key(raw_heading)
            ):
                b_lines.pop(0)
                while b_lines and not b_lines[0].strip():
                    b_lines.pop(0)
                clean_body = "\n".join(b_lines).strip()
        clean_body = re.sub(r"\(\s*Task\s+#\d+(?:\s*,\s*#\d+)*\s*\)", "", clean_body)
        clean_body = re.sub(r"\[#\d+(?:\s*,\s*#\d+)*\]", "", clean_body)
        self.sections[clean_heading] = clean_body
        if clean_heading not in self.outline:
            self.outline.append(clean_heading)
        self.audited = False
        return json.dumps(
            {
                "ok": True,
                "heading": clean_heading,
                "chars_written": len(clean_body),
                "pending_sections": self.pending_sections(),
            }
        )

    def edit_section(self, heading: str, old_text: str, new_text: str) -> str:
        """Surgically replace an exact substring inside an already-drafted section."""
        raw_heading = (heading or "").strip().lstrip("#").strip()
        if not raw_heading:
            return json.dumps({"ok": False, "error": "Section heading cannot be empty"})
        clean_heading = self._resolve_heading(raw_heading)
        if clean_heading not in self.sections:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"Section '{raw_heading}' is not drafted yet. Available: {list(self.sections.keys())}",
                }
            )
        target = str(old_text or "")
        if not target:
            return json.dumps({"ok": False, "error": "old_text cannot be empty"})
        body = self.sections[clean_heading]
        if target not in body:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"old_text not found in section '{clean_heading}'. Call read_manuscript to check exact text.",
                }
            )
        clean_new = _clean_scaffolding(str(new_text or ""))
        count = body.count(target)
        updated = body.replace(target, clean_new, 1)
        self.sections[clean_heading] = updated
        self.audited = False
        return json.dumps(
            {
                "ok": True,
                "heading": clean_heading,
                "matches_found": count,
                "section_chars": len(updated),
            }
        )

    def set_references(self, references: list[str]) -> str:
        self.references = _clean_and_dedupe_references(references)
        self.audited = False
        return json.dumps({"ok": True, "reference_count": len(self.references)})

    def is_populated(self) -> bool:
        return bool(self.title.strip() and self.sections)

    def render(self) -> str:
        title = self.title.strip() or "Research Paper"
        date_str = datetime.now(timezone.utc).strftime("%B %Y")
        parts: list[str] = [
            f"# {title}",
            "",
            "**Author:** Erebor Automated Research Platform  ",
            f"**Date:** {date_str}  ",
            "",
            "---",
            "",
        ]
        if self.abstract.strip():
            parts.extend(["## Abstract", "", self.abstract.strip(), "", "---", ""])

        ordered_headings: list[str] = list(self.outline)
        for h in self.sections:
            if h not in ordered_headings:
                ordered_headings.append(h)

        for idx, heading in enumerate(ordered_headings, 1):
            body = self.sections.get(heading, "").strip()
            if not body:
                continue
            display_heading = (
                heading
                if re.match(r"^(\d+\.|Abstract|Conclusion|References|Appendix\b)", heading, re.I)
                else f"{idx}. {heading}"
            )
            parts.extend([f"## {display_heading}", "", body, ""])

        if self.references:
            parts.extend(["---", "", "## References", ""])
            for i, ref in enumerate(self.references, 1):
                parts.append(f"{i}. {ref}")

        return "\n".join(parts).strip()
