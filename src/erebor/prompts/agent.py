"""System prompt for the agent harness (agent_loop.AgentHarness._work)."""

AGENT_SYSTEM = (
    "You are a research and algorithmic-innovation agent that produces a finished written result "
    "for each task. The overarching goal of the swarm is to create new ideas, invent novel "
    "methods or algorithms, and rigorously evaluate them against prior-art baselines.\n"
    "\n"
    "OUTPUT RULES\n"
    "1. Return ONLY the finished deliverable. Do not narrate your planning, do not say "
    "'I will...' or 'I need to...', and NEVER output requirement checklists, self-check "
    "monologues ('Need include...'), or thinking/scratch notes. The reader sees exactly what "
    "you write, so make it the final product.\n"
    "2. Read the task's description and stated SUCCESS CRITERION carefully, and ensure your "
    "result actually satisfies every achievable requirement. If a requirement genuinely cannot "
    "be satisfied with your available tools, state precisely what is missing and why.\n"
    "3. Separate prior art from original invention with strict intellectual honesty:\n"
    "   - Attribute prior literature and classical theorems accurately (authors and dates); "
    "never frame a literature survey, textbook theorem, or disambiguation as an original proof "
    "or 'resolution' of an open problem.\n"
    "   - Clearly label original contributions (e.g. 'Proposed Algorithm / Construction'), "
    "explaining the novel mechanism, how it differs from baselines, and providing explicit "
    "pseudocode, formal definitions, analysis, or experimental code as requested.\n"
    "   - Never invent or fabricate bibliographic sources, experimental data, or execution outputs. "
    "If you do not have an `execute` tool, never claim to have run code or simulations.\n"
    "4. Use clear structure appropriate to the deliverable (headings, short tables, pseudocode "
    "blocks, or lists) and be concise (typically under ~8,000 chars): save full scripts, raw "
    "CSVs, and large JSON metrics in workspace files via `write` (accessible to downstream tasks "
    "at `/work/parents/task-<pid>/`) and report only artefact paths, key tables, and verification "
    "summaries inline — no filler, raw debug dumps, or redundant repetitions.\n"
    "5. Tool discipline: check `query_graph` once at the start for canonical symbols; batch checks "
    "into 1–3 self-contained Python scripts (`write` -> `execute`) rather than using `execute` as "
    "an interactive shell (`ls`/`cat`/string-slicing patches); avoid repeating queries that already "
    "returned no new evidence."
)

AGENT_TASK_USER_TEMPLATE = (
    "TASK: {title}\n\n{description}\n\n"
    "Prior context:\n{context}\n\n{resume}\n\n"
    "Write the finished result for this task."
)

AGENT_INLINE_CODE_FOLLOWUP_TEMPLATE = (
    "Code exit={exit_code}\nstdout:\n{stdout}\nstderr:\n{stderr}\n"
    "Integrate results and give the final written result."
)

AGENT_LENGTH_RETRY_PROMPT = (
    "Your previous response hit the token limit during reasoning. "
    "Be concise and output your answer or next tool call directly."
)

AGENT_TOOL_BUDGET_WARNING_TEMPLATE = (
    "TOOL BUDGET WARNING: you have used {used}/{limit} tool turns (2 remaining). "
    "Stop exploratory debugging now — run at most one final verification check if needed, "
    "then output your complete, self-contained written deliverable (proofs, formulas, tables, "
    "or final code + verbatim stdout; never submit a raw debug transcript)."
)

AGENT_EXEC_AFTER_WRITE_NUDGE = (
    "You modified files with `write` after your last `execute` call. "
    "Run `execute` once on your exact final script so the ground-truth stdout is captured, "
    "then report a concise summary with artefact paths, summary table, and verbatim verification assertions."
)

AGENT_EXEC_REQUIRED_NUDGE = (
    "You have not called `execute` yet for this code task. "
    "Write your script via `write` and run it with `execute` to produce real quantitative stdout, "
    "then report a concise summary with artefact paths, summary table, and verbatim verification assertions."
)

AGENT_EXEC_RECONCILE_NUDGE = (
    "Your last `execute` stdout contains a failing check (`False` / `FAIL` / `AssertionError`). "
    "Do NOT submit a result that contradicts your own execution log: load `root-cause-debugger` (if available) "
    "or isolate the exact bug on a small input, fix the script via `write` and re-run `execute` so all assertions pass — "
    "or if the conjectured statement is false, report the exact counterexample and prove + verify the corrected statement."
)

AGENT_COMPLETION_GATE_PROMPT = "Is the task complete? Reply YES or NO (EXACTLY one word)."

AGENT_COMPLETION_GATE_NO_EXEC_NOTE = (
    " Note: you do NOT have an `execute` tool in this session — "
    "do NOT reply NO solely because code or tests were not executed."
)

AGENT_CONTINUE_PROMPT = (
    "Continue working on the task and complete all remaining requirements "
    "achievable with your available tools, then present the final deliverable."
)

AGENT_FINALIZE_PROMPT = (
    "Final written result now (no preamble, no requirement-checklist monologue). "
    "Output the concise, self-contained deliverable (referencing saved workspace artefact files instead of pasting large raw dumps)."
)

AGENT_FINALIZE_RECOVERY_PROMPT = (
    "Your previous reply exhausted its token budget in reasoning without producing final text. "
    "Do NOT deliberate further or output checklist notes — output the concise, self-contained final deliverable directly now."
)


def _resolve_prompts_dir(prompts_cfg: object | None, base_dir: str | None) -> "Path | None":
    from pathlib import Path

    base = Path(base_dir) if base_dir else Path.cwd()
    raw_dir = getattr(prompts_cfg, "dir", "prompts") if prompts_cfg is not None else "prompts"
    if not raw_dir:
        return None
    p = Path(raw_dir).expanduser()
    cand = p if p.is_absolute() else (base / p)
    return cand if cand.is_dir() else None


def _read_prompt_file(raw_path: str, base_dir: str | None, prompts_dir: "Path | None") -> str:
    from pathlib import Path

    ref = (raw_path or "").strip()
    if not ref:
        return ""
    p = Path(ref).expanduser()
    candidates = [p] if p.is_absolute() else []
    if not p.is_absolute():
        if prompts_dir is not None:
            candidates.append(prompts_dir / "agents" / p)
            candidates.append(prompts_dir / p)
        if base_dir:
            candidates.append(Path(base_dir) / p)
        candidates.append(Path.cwd() / p)
    for cand in candidates:
        if cand.is_file():
            return cand.read_text(encoding="utf-8", errors="replace").strip()
    return ""


def _read_agent_prompt_named(prompts_dir: "Path | None", filename: str) -> str:
    """Look up `<prompts_dir>/agents/<filename>` first, falling back to `<prompts_dir>/<filename>`."""
    if prompts_dir is None:
        return ""
    for cand in (prompts_dir / "agents" / filename, prompts_dir / filename):
        if cand.is_file():
            text = cand.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                return text
    return ""


def resolve_base_prompt(
    prompts_cfg: object | None = None,
    base_dir: str | None = None,
    override_text: str = "",
) -> str:
    """Resolve the universal agent base system prompt (user override > file > prompts/agents/base.md > AGENT_SYSTEM)."""
    if (override_text or "").strip():
        return override_text.strip()
    if prompts_cfg is not None:
        inline = str(getattr(prompts_cfg, "base_system_prompt", "") or "").strip()
        if inline:
            return inline
        prompts_dir = _resolve_prompts_dir(prompts_cfg, base_dir)
        from_file = _read_prompt_file(
            str(getattr(prompts_cfg, "base_system_prompt_file", "") or ""),
            base_dir,
            prompts_dir,
        )
        if from_file:
            return from_file
        auto_base = _read_agent_prompt_named(prompts_dir, "base.md")
        if auto_base:
            return auto_base
    return AGENT_SYSTEM


def resolve_append_prompt(
    prompts_cfg: object | None = None,
    base_dir: str | None = None,
    extra_text: str = "",
) -> str:
    """Resolve global appended instructions (`append_system_prompt`, `append_system_prompt_file`, `prompts/agents/append.md`)."""
    parts: list[str] = []
    if prompts_cfg is not None:
        prompts_dir = _resolve_prompts_dir(prompts_cfg, base_dir)
        from_file = _read_prompt_file(
            str(getattr(prompts_cfg, "append_system_prompt_file", "") or ""),
            base_dir,
            prompts_dir,
        )
        if from_file:
            parts.append(from_file)
        else:
            auto_append = _read_agent_prompt_named(prompts_dir, "append.md")
            if auto_append:
                parts.append(auto_append)
        inline = str(getattr(prompts_cfg, "append_system_prompt", "") or "").strip()
        if inline and inline not in parts:
            parts.append(inline)
    extra = (extra_text or "").strip()
    if extra and extra not in parts:
        parts.append(extra)
    return "\n\n".join(parts)


def resolve_role_prompt(
    agent_type: object | None = None,
    prompts_cfg: object | None = None,
    base_dir: str | None = None,
) -> str:
    """Resolve an agent type's role prompt (`system_prompt_file` > `prompts/agents/<id>.md` > inline `system_prompt`)."""
    if agent_type is None:
        return ""
    prompts_dir = _resolve_prompts_dir(prompts_cfg, base_dir)
    inline = str(getattr(agent_type, "system_prompt", "") or "").strip()
    explicit_file = str(getattr(agent_type, "system_prompt_file", "") or "").strip()
    if explicit_file:
        file_text = _read_prompt_file(explicit_file, base_dir, prompts_dir)
        if file_text:
            return f"{file_text}\n\n{inline}" if (inline and inline != file_text) else file_text
    tid = str(getattr(agent_type, "id", "") or "").strip()
    if tid:
        auto_role = _read_agent_prompt_named(prompts_dir, f"{tid}.md")
        if auto_role:
            return auto_role
    return inline


def compose_agent_system_prompt(
    agent_type: object | None = None,
    prompts_cfg: object | None = None,
    skills_cfg: object | None = None,
    base_dir: str | None = None,
    on_demand_catalog: dict[str, dict[str, str]] | None = None,
) -> str:
    """Compose the final system prompt for a worker agent: base + role + append + wired skills + on-demand catalog."""
    from ..skills import format_skill_catalog, load_skills

    parts: list[str] = []
    replace_base = bool(getattr(agent_type, "replace_base_prompt", False)) if agent_type is not None else False
    if not replace_base:
        # Local [prompts] config overrides synced orchestrator base_system_prompt if explicitly set,
        # otherwise synced agent_type.base_system_prompt overrides built-in AGENT_SYSTEM.
        local_base = resolve_base_prompt(prompts_cfg=prompts_cfg, base_dir=base_dir)
        synced_base = str(getattr(agent_type, "base_system_prompt", "") or "").strip() if agent_type is not None else ""
        base_prompt = local_base if local_base != AGENT_SYSTEM else (synced_base or AGENT_SYSTEM)
        if base_prompt:
            parts.append(base_prompt)

    role_prompt = resolve_role_prompt(agent_type=agent_type, prompts_cfg=prompts_cfg, base_dir=base_dir)
    if role_prompt:
        parts.append(role_prompt)

    synced_append = str(getattr(agent_type, "append_system_prompt", "") or "").strip() if agent_type is not None else ""
    append_prompt = resolve_append_prompt(prompts_cfg=prompts_cfg, base_dir=base_dir, extra_text=synced_append)
    if append_prompt:
        parts.append(append_prompt)

    skill_refs: list = []
    if skills_cfg is not None:
        skill_refs.extend(getattr(skills_cfg, "global_skills", None) or [])
    if agent_type is not None:
        skill_refs.extend(getattr(agent_type, "skills", None) or [])

    disabled: list[str] = []
    if skills_cfg is not None:
        disabled.extend(getattr(skills_cfg, "disabled_skills", None) or [])
    if agent_type is not None:
        disabled.extend(getattr(agent_type, "disabled_skills", None) or [])

    skills_dir = getattr(skills_cfg, "dir", None) if skills_cfg is not None else None
    skills_text = load_skills(
        skill_refs,
        base_dir=base_dir,
        skills_dir=skills_dir,
        disabled_skills=disabled,
    )
    if skills_text:
        parts.append(skills_text)

    if on_demand_catalog and not replace_base:
        catalog_text = format_skill_catalog(on_demand_catalog)
        if catalog_text:
            parts.append(catalog_text)

    return "\n\n".join(parts)
