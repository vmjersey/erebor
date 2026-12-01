"""Agentic paper generation subpackage: manuscript state, tool dispatcher, and authoring loop."""
from __future__ import annotations

from ..tools.arxiv import run_arxiv_search
from ..tools.web_search import run_web_search
from .loop import (
    PaperAgentLoop,
    ProgressCallback,
    generate_paper_deterministic,
    generate_research_paper,
    write_paper_markdown,
)
from .manuscript import (
    PaperManuscript,
    _clean_and_dedupe_references,
    _clean_scaffolding,
    _detect_scaffolding_leaks,
    _extract_references,
    _norm_heading_key,
    _parse_report_sections,
)
from .tools import PAPER_TOOLS, PaperToolDispatcher

__all__ = [
    "PAPER_TOOLS",
    "PaperAgentLoop",
    "PaperManuscript",
    "PaperToolDispatcher",
    "ProgressCallback",
    "generate_paper_deterministic",
    "generate_research_paper",
    "run_arxiv_search",
    "run_web_search",
    "write_paper_markdown",
    "_clean_and_dedupe_references",
    "_clean_scaffolding",
    "_detect_scaffolding_leaks",
    "_extract_references",
    "_norm_heading_key",
    "_parse_report_sections",
]
