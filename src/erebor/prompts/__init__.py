"""Curated LLM prompts, organized by actor/subsystem.

Edit prompts here — they are imported verbatim by the agent loop, orchestrator,
Knowledge Graph extractor, skills loader, and paper author.
"""
from .agent import (  # noqa: F401
    AGENT_COMPLETION_GATE_NO_EXEC_NOTE,
    AGENT_COMPLETION_GATE_PROMPT,
    AGENT_CONTINUE_PROMPT,
    AGENT_EXEC_AFTER_WRITE_NUDGE,
    AGENT_EXEC_RECONCILE_NUDGE,
    AGENT_EXEC_REQUIRED_NUDGE,
    AGENT_FINALIZE_PROMPT,
    AGENT_FINALIZE_RECOVERY_PROMPT,
    AGENT_INLINE_CODE_FOLLOWUP_TEMPLATE,
    AGENT_LENGTH_RETRY_PROMPT,
    AGENT_SYSTEM,
    AGENT_TASK_USER_TEMPLATE,
    AGENT_TOOL_BUDGET_WARNING_TEMPLATE,
    compose_agent_system_prompt,
    resolve_append_prompt,
    resolve_base_prompt,
    resolve_role_prompt,
)
from .kg import KG_EXTRACT_SYSTEM, KG_PROMPTS, resolve_kg_prompt  # noqa: F401
from .orchestrator import (  # noqa: F401
    APPROVE_SYSTEM,
    DECIDE_COMPLETE_SYSTEM,
    DECOMPOSE_SYSTEM,
    EXPAND_SYSTEM,
    ORCHESTRATOR_PROMPTS,
    REPORT_INTRO_SYSTEM,
    REWRITE_SYSTEM,
    VERIFY_SYSTEM,
    resolve_orchestrator_prompt,
)
from .paper import (  # noqa: F401
    PAPER_AGENT_SYSTEM_PROMPT,
    PAPER_AUDIT_REVIEW_TEMPLATE,
    PAPER_EXPAND_OUTLINE_SYSTEM,
    PAPER_EXPAND_OUTLINE_USER_TEMPLATE,
    PAPER_INITIAL_USER_TEMPLATE,
    PAPER_OUTLINE_SYSTEM,
    PAPER_OUTLINE_USER_TEMPLATE,
    PAPER_PENDING_NUDGE_TEMPLATE,
    PAPER_PROMPTS,
    PAPER_SECTION_DRAFT_TEMPLATE,
    PAPER_SELF_CRITIQUE_TEMPLATE,
    resolve_paper_prompt,
)
from .skills import BUILTIN_SKILLS  # noqa: F401
