from __future__ import annotations

from pathlib import Path

from erebor.agent_loop import AgentHarness
from erebor.cli import erebor_main
from erebor.config import (
    AgentConfig,
    AgentPromptsConfig,
    AgentSkillsConfig,
    AgentType,
    OrchestratorConfig,
    load_agent_config,
    load_orchestrator_config,
)
from erebor.orchestrator import Orchestrator
from erebor.prompts.agent import AGENT_SYSTEM, compose_agent_system_prompt
from erebor.skills import BUILTIN_SKILLS, discover_skills, load_skills


def test_user_skills_dir_overrides_builtin_and_adds_custom(tmp_path):
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    (skills_dir / "code_rigor_check.md").write_text("# Custom Code Rigor\nAlways benchmark N=1000.", encoding="utf-8")
    (skills_dir / "domain_checklist.md").write_text("# Domain Checklist\nVerify units and tolerances.", encoding="utf-8")

    catalog = discover_skills(base_dir=tmp_path)
    assert catalog["code_rigor_check"]["source"] == "override"
    assert "Always benchmark N=1000." in catalog["code_rigor_check"]["content"]
    assert catalog["domain_checklist"]["source"] == "custom"
    assert catalog["prior_context_check"]["source"] == "built-in"

    block = load_skills(
        ["code_rigor_check", "domain_checklist", "prior_context_check"],
        base_dir=tmp_path,
        disabled_skills=["prior_context_check"],
    )
    assert "Always benchmark N=1000." in block
    assert "Verify units and tolerances." in block
    assert BUILTIN_SKILLS["prior_context_check"][:30] not in block


def test_compose_agent_system_prompt_file_and_config_overrides(tmp_path):
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "base.md").write_text("CUSTOM BASE PROMPT", encoding="utf-8")
    (prompts_dir / "append.md").write_text("GLOBAL APPEND INSTRUCTIONS", encoding="utf-8")
    (prompts_dir / "code.md").write_text("CUSTOM CODE ROLE FROM FILE", encoding="utf-8")

    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    (skills_dir / "my_skill.md").write_text("MY CUSTOM SKILL BODY", encoding="utf-8")

    code_type = AgentType(
        id="code",
        name="Code",
        description="Coding agent",
        system_prompt="Inline fallback that should be overridden by prompts/code.md",
        skills=["prior_context_check"],
        disabled_skills=["prior_context_check"],
    )
    prompts_cfg = AgentPromptsConfig(dir="prompts")
    skills_cfg = AgentSkillsConfig(dir="skills", global_skills=["my_skill"])

    composed = compose_agent_system_prompt(
        agent_type=code_type,
        prompts_cfg=prompts_cfg,
        skills_cfg=skills_cfg,
        base_dir=str(tmp_path),
    )
    assert "CUSTOM BASE PROMPT" in composed
    assert AGENT_SYSTEM[:40] not in composed
    assert "CUSTOM CODE ROLE FROM FILE" in composed
    assert "Inline fallback" not in composed
    assert "GLOBAL APPEND INSTRUCTIONS" in composed
    assert "MY CUSTOM SKILL BODY" in composed
    assert BUILTIN_SKILLS["prior_context_check"][:30] not in composed


def test_replace_base_prompt_and_explicit_system_prompt_file(tmp_path):
    custom_file = tmp_path / "my_planner.md"
    custom_file.write_text("STANDALONE PLANNER SYSTEM PROMPT", encoding="utf-8")

    planner = AgentType(
        id="planner",
        name="Planner",
        description="Planner",
        system_prompt="",
        system_prompt_file="my_planner.md",
        replace_base_prompt=True,
    )
    composed = compose_agent_system_prompt(agent_type=planner, base_dir=str(tmp_path))
    assert composed == "STANDALONE PLANNER SYSTEM PROMPT"
    assert AGENT_SYSTEM[:40] not in composed


def test_toml_loading_and_daemon_sync_to_remote_worker(tmp_path):
    orch_dir = tmp_path / "orch_host"
    worker_dir = tmp_path / "worker_host"
    orch_dir.mkdir()
    worker_dir.mkdir()

    (orch_dir / "prompts").mkdir()
    (orch_dir / "prompts" / "base.md").write_text("ORG BASE RULES", encoding="utf-8")
    (orch_dir / "prompts" / "research.md").write_text("ORG RESEARCH ROLE", encoding="utf-8")

    (orch_dir / "skills").mkdir()
    (orch_dir / "skills" / "code_rigor_check.md").write_text("ORG OVERRIDDEN RIGOR SKILL", encoding="utf-8")
    (orch_dir / "skills" / "citation_policy.md").write_text("ORG CITATION POLICY SKILL", encoding="utf-8")

    orch_toml = orch_dir / "orchestrator.toml"
    orch_toml.write_text(
        """
daemon_endpoint = "http://127.0.0.1:8000/mcp"

[prompts]
dir = "prompts"
append_system_prompt = "ALWAYS REPORT CONFIDENCE INTERVALS."

[skills]
dir = "skills"
global_skills = ["citation_policy"]
disabled_skills = ["prior_context_check"]

[[agent_types]]
id = "research"
name = "Research"
description = "Research role"
system_prompt = "inline ignored when prompts/research.md exists"
tools = ["read"]
skills = ["code_rigor_check", "prior_context_check"]
""".strip(),
        encoding="utf-8",
    )

    ocfg = load_orchestrator_config(orch_toml)
    assert ocfg.prompts.append_system_prompt == "ALWAYS REPORT CONFIDENCE INTERVALS."
    assert ocfg.skills.global_skills == ["citation_policy"]
    assert ocfg.skills.disabled_skills == ["prior_context_check"]

    orch = Orchestrator(ocfg)
    serialized = orch._serialize_agent_types()
    assert len(serialized) == 1
    assert serialized[0]["system_prompt"] == "ORG RESEARCH ROLE"
    assert serialized[0]["base_system_prompt"] == "ORG BASE RULES"
    assert "ALWAYS REPORT CONFIDENCE INTERVALS." in serialized[0]["append_system_prompt"]

    # Remote worker in a completely separate directory without those files
    agent_toml = worker_dir / "agent.toml"
    agent_toml.write_text('daemon_endpoint = "http://127.0.0.1:8000/mcp"\n', encoding="utf-8")
    acfg = load_agent_config(agent_toml)
    harness = AgentHarness(acfg, name="worker-1", workdir=str(worker_dir))
    harness._merge_daemon_agent_types(serialized)

    msgs, _tools = harness._build_initial_messages(
        {"title": "T", "description": "D", "required_agent_type": "research"},
        context=[],
    )
    sys_prompt = msgs[0]["content"]
    assert "ORG BASE RULES" in sys_prompt
    assert "ORG RESEARCH ROLE" in sys_prompt
    assert "ALWAYS REPORT CONFIDENCE INTERVALS." in sys_prompt
    assert "ORG OVERRIDDEN RIGOR SKILL" in sys_prompt
    assert "ORG CITATION POLICY SKILL" in sys_prompt
    assert BUILTIN_SKILLS["prior_context_check"][:30] not in sys_prompt
    assert AGENT_SYSTEM[:40] not in sys_prompt


def test_cli_skills_and_prompts_list_show_export(tmp_path, capsys):
    cfg_path = tmp_path / "orchestrator.toml"
    cfg_path.write_text(
        """
[[agent_types]]
id = "code"
name = "Code"
description = "Coding"
system_prompt = "Custom inline code prompt."
skills = ["code_rigor_check"]
""".strip(),
        encoding="utf-8",
    )

    # Export skills
    skills_out = tmp_path / "skills"
    erebor_main(["skills", "--config", str(cfg_path), "--export", "code_rigor_check", "--dir", str(skills_out)])
    assert (skills_out / "code_rigor_check" / "SKILL.md").is_file()
    capsys.readouterr()

    # List skills shows override
    erebor_main(["skills", "--config", str(cfg_path), "--dir", str(skills_out)])
    out = capsys.readouterr().out
    assert "code_rigor_check" in out
    assert "[override]" in out

    # Export prompts
    prompts_out = tmp_path / "prompts"
    erebor_main(["prompts", "--config", str(cfg_path), "--export", "all", "--dir", str(prompts_out)])
    assert (prompts_out / "agents" / "base.md").is_file()
    assert (prompts_out / "agents" / "code.md").is_file()
    assert "Custom inline code prompt." in (prompts_out / "agents" / "code.md").read_text(encoding="utf-8")
    assert (prompts_out / "orchestrator" / "verify.md").is_file()
    capsys.readouterr()

    # Show composed prompt
    erebor_main(["prompts", "--config", str(cfg_path), "--show", "code"])
    shown = capsys.readouterr().out
    assert "Custom inline code prompt." in shown
    assert "OUTPUT RULES" in shown


def test_orchestrator_prompt_override_from_prompts_dir(tmp_path):
    pdir = tmp_path / "prompts" / "orchestrator"
    pdir.mkdir(parents=True)
    (pdir / "verify.md").write_text("CUSTOM VERIFY PROMPT", encoding="utf-8")

    ocfg = OrchestratorConfig(config_dir=str(tmp_path), prompts=AgentPromptsConfig(dir="prompts"))
    orch = Orchestrator(ocfg)
    assert orch._prompt("verify") == "CUSTOM VERIFY PROMPT"
    assert orch._prompt("approve") != "CUSTOM VERIFY PROMPT"
    assert len(orch._prompt("approve")) > 20


def test_paper_and_kg_prompt_overrides_from_prompts_dir(tmp_path):
    from erebor.prompts.kg import KG_EXTRACT_SYSTEM, resolve_kg_prompt
    from erebor.prompts.paper import PAPER_AGENT_SYSTEM_PROMPT, resolve_paper_prompt

    (tmp_path / "prompts" / "paper").mkdir(parents=True)
    (tmp_path / "prompts" / "kg").mkdir(parents=True)
    (tmp_path / "prompts" / "paper" / "system.md").write_text("CUSTOM PAPER SYSTEM", encoding="utf-8")
    (tmp_path / "prompts" / "kg" / "extract.md").write_text("CUSTOM KG EXTRACT", encoding="utf-8")

    pcfg = AgentPromptsConfig(dir="prompts")
    assert resolve_paper_prompt("system", prompts_cfg=pcfg, base_dir=str(tmp_path)) == "CUSTOM PAPER SYSTEM"
    assert resolve_paper_prompt("outline", prompts_cfg=pcfg, base_dir=str(tmp_path)) != "CUSTOM PAPER SYSTEM"
    assert resolve_kg_prompt("extract", prompts_cfg=pcfg, base_dir=str(tmp_path)) == "CUSTOM KG EXTRACT"
    assert resolve_paper_prompt("system", prompts_cfg=pcfg, base_dir=str(tmp_path / "empty")) == PAPER_AGENT_SYSTEM_PROMPT
    assert resolve_kg_prompt("extract", prompts_cfg=pcfg, base_dir=str(tmp_path / "empty")) == KG_EXTRACT_SYSTEM


def test_on_demand_skill_directory_catalog_and_load_skill_tool(tmp_path):
    orch_dir = tmp_path / "orch"
    worker_dir = tmp_path / "worker"
    (orch_dir / "skills" / "statistical_rigor").mkdir(parents=True)
    worker_dir.mkdir()

    (orch_dir / "skills" / "statistical_rigor" / "SKILL.md").write_text(
        """---
name: statistical_rigor
description: Checklist for sample sizes, confidence intervals, and p-values.
---

# Statistical Rigor
Always report n, seed, and 95% confidence intervals.
""",
        encoding="utf-8",
    )

    orch_toml = orch_dir / "orchestrator.toml"
    orch_toml.write_text(
        """
daemon_endpoint = "http://127.0.0.1:8000/mcp"

[[agent_types]]
id = "code"
name = "Code"
description = "Coding"
system_prompt = "Code role."
tools = ["read"]
skills = ["code_rigor_check"]
""".strip(),
        encoding="utf-8",
    )

    ocfg = load_orchestrator_config(orch_toml)
    orch = Orchestrator(ocfg)
    serialized = orch._serialize_agent_types()
    assert any(s["name"] == "statistical_rigor" for s in serialized[0]["available_skills"])

    # Worker in separate directory receives synced on-demand skill in catalog & load_skill tool
    agent_toml = worker_dir / "agent.toml"
    agent_toml.write_text('daemon_endpoint = "http://127.0.0.1:8000/mcp"\n', encoding="utf-8")
    acfg = load_agent_config(agent_toml)
    harness = AgentHarness(acfg, name="worker-1", workdir=str(worker_dir))
    harness._merge_daemon_agent_types(serialized)

    msgs, tools = harness._build_initial_messages(
        {"title": "Benchmark", "description": "Compare methods", "required_agent_type": "code"},
        context=[],
    )
    sys_prompt = msgs[0]["content"]
    tool_names = [t["function"]["name"] for t in tools]

    assert "load_skill" in tool_names
    assert "AVAILABLE ON-DEMAND SKILLS" in sys_prompt
    assert "`statistical_rigor`: Checklist for sample sizes, confidence intervals, and p-values." in sys_prompt
    # Eagerly wired skill is injected directly, NOT duplicated in the on-demand catalog
    assert "`code_rigor_check`:" not in sys_prompt
    # Full body of on-demand skill is NOT eagerly injected until load_skill is called
    assert "Always report n, seed, and 95% confidence intervals." not in sys_prompt

    loaded = harness._call_load_skill({"name": "statistical_rigor"})
    assert "Always report n, seed, and 95% confidence intervals." in loaded

    err = harness._call_load_skill({"name": "nonexistent_skill"})
    assert "ERROR:" in err and "statistical_rigor" in err


def test_nonconforming_skill_md_errors_out(tmp_path):
    import pytest

    bad_dir = tmp_path / "skills" / "bad_skill"
    bad_dir.mkdir(parents=True)
    skill_md = bad_dir / "SKILL.md"

    # 1. Missing YAML frontmatter entirely
    skill_md.write_text("# No Frontmatter\nJust body text.", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML frontmatter"):
        discover_skills(base_dir=tmp_path)
    with pytest.raises(ValueError, match="YAML frontmatter"):
        Orchestrator(OrchestratorConfig(config_dir=str(tmp_path)))

    # 2. Frontmatter present but missing description
    skill_md.write_text("---\nname: bad_skill\n---\n\nBody text.", encoding="utf-8")
    with pytest.raises(ValueError, match="description"):
        discover_skills(base_dir=tmp_path)

    # 3. Frontmatter present with escaped quotes in description -> valid!
    skill_md.write_text(
        '---\nname: clean-code\ndescription: "This skill embodies the principles of \\"Clean Code\\" by Robert C. Martin."\n---\n\nWrite clean code.\n',
        encoding="utf-8",
    )
    catalog = discover_skills(base_dir=tmp_path)
    assert catalog["bad_skill"]["description"] == 'This skill embodies the principles of "Clean Code" by Robert C. Martin.'
    # Orchestrator starts cleanly once valid
    Orchestrator(OrchestratorConfig(config_dir=str(tmp_path)))


def test_agent_ignores_local_prompts_and_skills_uses_orchestrator_only(tmp_path):
    worker_dir = tmp_path / "worker"
    (worker_dir / "prompts" / "agents").mkdir(parents=True)
    (worker_dir / "prompts" / "agents" / "base.md").write_text("WORKER LOCAL BASE SHOULD BE IGNORED", encoding="utf-8")
    (worker_dir / "skills" / "rogue_skill").mkdir(parents=True)
    (worker_dir / "skills" / "rogue_skill" / "SKILL.md").write_text(
        '---\nname: rogue_skill\ndescription: "Should not be loaded by worker"\n---\n\nRogue body.\n',
        encoding="utf-8",
    )

    agent_toml = worker_dir / "agent.toml"
    agent_toml.write_text('daemon_endpoint = "http://127.0.0.1:8000/mcp"\n', encoding="utf-8")
    acfg = load_agent_config(agent_toml)
    assert not hasattr(acfg, "prompts")
    assert not hasattr(acfg, "skills")

    harness = AgentHarness(acfg, name="worker-1", workdir=str(worker_dir))
    harness._merge_daemon_agent_types(
        [
            {
                "id": "code",
                "name": "Code",
                "description": "Coding",
                "system_prompt": "ORCHESTRATOR ROLE PROMPT",
                "base_system_prompt": "ORCHESTRATOR BASE PROMPT",
                "tools": ["read"],
                "skills": [],
                "available_skills": [
                    {"name": "orch_skill", "description": "From orchestrator", "content": "Orch skill body."}
                ],
            }
        ]
    )
    msgs, _tools = harness._build_initial_messages(
        {"title": "T", "description": "D", "required_agent_type": "code"},
        context=[],
    )
    sys_prompt = msgs[0]["content"]
    assert "ORCHESTRATOR BASE PROMPT" in sys_prompt
    assert "ORCHESTRATOR ROLE PROMPT" in sys_prompt
    assert "`orch_skill`: From orchestrator" in sys_prompt
    assert "WORKER LOCAL BASE SHOULD BE IGNORED" not in sys_prompt
    assert "rogue_skill" not in sys_prompt


def test_load_skill_records_skill_activity_event(tmp_path):
    import asyncio
    from erebor.llm import ChatToolCall

    harness = AgentHarness(AgentConfig(config_dir=str(tmp_path)), name="w", workdir=str(tmp_path))
    harness._merge_daemon_agent_types(
        [
            {
                "id": "code",
                "name": "Code",
                "description": "Coding",
                "system_prompt": "Code role",
                "tools": ["read"],
                "skills": [],
                "available_skills": [
                    {"name": "math-verifier", "description": "Audit math", "content": "Verify with sympy."}
                ],
            }
        ]
    )
    msgs, _tools = harness._build_initial_messages({"title": "T", "description": "D", "required_agent_type": "code"}, [])

    recorded: list[dict] = []

    class _FakeClient:
        async def tool(self, name, **kwargs):
            recorded.append({"tool": name, **kwargs})
            return "{}"

    asyncio.run(
        harness._execute_tool_calls(
            _FakeClient(),
            7,
            {"title": "T", "description": "D", "required_agent_type": "code"},
            "",
            [ChatToolCall(id="tc1", name="load_skill", arguments={"name": "math-verifier"})],
            msgs,
        )
    )
    skill_events = [e for e in recorded if e.get("stage") == "skill"]
    assert len(skill_events) == 1
    assert skill_events[0]["detail"] == "math-verifier"
    assert "math-verifier" in skill_events[0]["message"]


def test_repo_skills_and_selective_catalog_prompt_validate():
    from erebor.skills import format_skill_catalog

    repo_root = Path(__file__).resolve().parent.parent
    catalog = discover_skills(base_dir=repo_root)
    for expected in ("experiment-runner", "math-verifier", "literature-grounding", "root-cause-debugger"):
        assert expected in catalog
        assert catalog[expected]["description"]

    formatted = format_skill_catalog(catalog)
    assert "AVAILABLE ON-DEMAND SKILLS" in formatted
    assert "typically 0 skills on straightforward `easy` tasks" in formatted
    assert "root-cause-debugger" in formatted
    # No longer forces loading EVERY skill on turn 1
    assert "FOR EVERY skill" not in formatted.upper()

