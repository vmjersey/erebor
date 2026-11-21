"""Curated LLM system prompts, one module per actor.

Edit prompts here — they are imported verbatim by the agent loop and orchestrator.
"""
from .agent import AGENT_SYSTEM  # noqa: F401
from .orchestrator import (  # noqa: F401
    APPROVE_SYSTEM,
    DECIDE_COMPLETE_SYSTEM,
    DECOMPOSE_SYSTEM,
    EXPAND_SYSTEM,
    REPORT_INTRO_SYSTEM,
    REWRITE_SYSTEM,
    VERIFY_SYSTEM,
)