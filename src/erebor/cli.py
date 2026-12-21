"""Entry points. A single `erebor` binary with subcommands:
  daemon, orchestrator, agent, status, budget, agents, publish, paper, end.
Also available as separate scripts: erebor-orchestrator, erebor-agent.
Module use: `python -m erebor.cli <subcommand>`.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from .agent_loop import AgentHarness
from .client import _loads, call_tool_sync, read_resource_sync
from .config import (
    TASK_DIFFICULTIES,
    load_agent_config,
    load_erebor_config,
    load_orchestrator_config,
    load_problem,
    normalize_difficulty,
)
from .daemon import Daemon
from .logging import setup_logging
from .orchestrator import Orchestrator
from .supervisor import (
    daemon_live_workdirs as _supervisor_daemon_live_workdirs,
    remove_pid_file,
    spawn_multi_agents,
    write_pid_file,
)


def default_log_file(role: str, name: str = "", uid: str = "") -> str:
    """Default per-process log filename (in the process working directory).

    daemon -> daemon.log; orchestrator -> orchestrator.log; each agent gets a unique
    `agent-<name>-<uid8>.log` so distinct agent processes sharing a directory don't collide.
    """
    if role == "agent":
        return f"agent-{name}-{uid[:8]}.log"
    return f"{role}.log"


def _daemon_live_workdirs(daemon_endpoint: str) -> set[str]:
    """Compatibility wrapper forwarding `cli.read_resource_sync` for test monkeypatching."""
    return _supervisor_daemon_live_workdirs(daemon_endpoint, reader=read_resource_sync)


def _add_daemon_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    p.add_argument("--config", default=os.environ.get("EREBOR_CONFIG", "erebor.toml"))
    p.add_argument("--problem", help="problem.toml with the research question to arm the run.")
    p.add_argument("--log-file", default="", help="path to this daemon's log file (default: [logging].file or daemon.log in the working directory)")
    return p


def _default_orchestrator_config() -> str:
    env = os.environ.get("EREBOR_ORCHESTRATOR_CONFIG")
    if env:
        return env
    if os.path.exists("orchestrator.toml"):
        return "orchestrator.toml"
    return os.environ.get("EREBOR_CONFIG", "orchestrator.toml")


def _add_orchestrator_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    p.add_argument("--config", default=_default_orchestrator_config())
    p.add_argument("--log-file", default="", help="path to the orchestrator's log file (default: orchestrator.log in the working directory)")
    p.add_argument("--reset-running", action="store_true", help="force-reset all currently running tasks back to queued on startup (default: only reclaim expired leases)")
    return p


def _add_agent_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    p.add_argument("--config", default=os.environ.get("EREBOR_AGENT_CONFIG", "agent.toml"))
    p.add_argument("--name", default="agent")
    p.add_argument("-n", "--count", type=int, default=1, help="number of parallel agent processes to launch (default: 1)")
    p.add_argument("--workdir", default="", help="run/identity directory (default: config workdir or process cwd)")
    p.add_argument("--types", default="", help="comma-separated agent types this worker may claim (e.g. code,planner)")
    p.add_argument("--difficulties", default="", help="comma-separated task difficulties this worker may claim (e.g. easy,medium)")
    p.add_argument("--log-file", default="", help="path to this agent's log file (default: agent-<name>-<uid8>.log in the working directory)")
    return p


def _run_daemon(args: argparse.Namespace) -> None:
    if not getattr(args, "problem", None):
        print(
            'erebor daemon: ERROR — --problem <path> is required '
            '(pass a problem.toml file with a root-level `question = "..."` field).',
            file=sys.stderr,
        )
        sys.exit(1)
    try:
        load_problem(args.problem)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"erebor daemon: ERROR — {exc}", file=sys.stderr)
        sys.exit(1)
    cfg = load_erebor_config(args.config)
    cfg.logging.file = args.log_file or cfg.logging.file or default_log_file("daemon")
    daemon = Daemon(cfg)
    daemon.load_problem(args.problem)
    daemon.run()


def _run_agent(args: argparse.Namespace, parser: argparse.ArgumentParser | None = None) -> None:
    if args.count < 1:
        if parser is not None:
            parser.error("-n / --count must be >= 1")
        raise SystemExit("error: -n / --count must be >= 1")
    cfg = load_agent_config(args.config)
    if getattr(args, "types", ""):
        cfg.allowed_types = [t.strip().lower() for t in args.types.split(",") if t.strip()]
    if getattr(args, "difficulties", ""):
        cfg.allowed_difficulties = [normalize_difficulty(d) for d in args.difficulties.split(",") if d.strip()]
    base_workdir = os.path.abspath(args.workdir or cfg.workdir or os.getcwd())
    if args.count > 1:
        spawn_multi_agents(args, base_workdir, daemon_endpoint=cfg.daemon_endpoint, reader=read_resource_sync)
        return
    harness = AgentHarness(cfg, name=args.name, workdir=args.workdir or cfg.workdir or None)
    setup_logging(args.log_file or default_log_file("agent", harness.name, harness.agent_uid), "INFO")
    write_pid_file(harness.workdir, os.getpid())
    try:
        asyncio.run(harness.run_forever())
    finally:
        remove_pid_file(harness.workdir, os.getpid())


def _run_orchestrator(args: argparse.Namespace) -> None:
    cfg = load_orchestrator_config(args.config)
    setup_logging(args.log_file or cfg.logging.file or default_log_file("orchestrator"), cfg.logging.level)
    try:
        asyncio.run(Orchestrator(cfg, reset_running=bool(getattr(args, "reset_running", False))).run_forever())
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)


def daemon_main(argv: list[str] | None = None) -> None:
    """erebor daemon [--config erebor.toml] [--problem problem.toml] [--log-file PATH]"""
    p = _add_daemon_args(argparse.ArgumentParser(prog="erebor daemon", description="Run the Erebor MCP server, queue, and dashboard."))
    _run_daemon(p.parse_args(argv))


def agent_main(argv: list[str] | None = None) -> None:
    p = _add_agent_args(argparse.ArgumentParser(prog="erebor agent", description="Launch an agent harness client process."))
    _run_agent(p.parse_args(argv), parser=p)


def orchestrator_main(argv: list[str] | None = None) -> None:
    p = _add_orchestrator_args(argparse.ArgumentParser(prog="erebor orchestrator", description="Run the orchestrator as a standalone MCP client."))
    _run_orchestrator(p.parse_args(argv))


def _endpoint(cfg_path: str) -> str:
    cfg = load_erebor_config(cfg_path)
    return f"http://{cfg.mcp.host}:{cfg.mcp.port}/mcp"


def _endpoint_and_key(cfg_path: str) -> tuple[str, str]:
    cfg = load_erebor_config(cfg_path)
    return f"http://{cfg.mcp.host}:{cfg.mcp.port}/mcp", cfg.mcp.api_key


def _print_usage(usage: dict, prefix: str = "", indent: str = "  ") -> None:
    total_cost = float(usage.get("cost") or 0.0)
    print(f"{prefix}tokens_in={usage.get('tokens_in')} tokens_out={usage.get('tokens_out')} cost={total_cost:.4f}")
    for m in usage.get("by_model") or []:
        model_cost = float(m.get("cost") or 0.0)
        print(f"{indent}{m.get('model')}: in={m.get('tokens_in')} out={m.get('tokens_out')} cost={model_cost:.4f}")
    for d in usage.get("by_daemon") or []:
        d_cost = float(d.get("cost") or 0.0)
        cat = str(d.get("category") or "other")
        mdl = str(d.get("model") or "-")
        print(
            f"{indent}daemon/{cat} ({mdl}): in={d.get('tokens_in')} out={d.get('tokens_out')} "
            f"cost={d_cost:.4f} calls={d.get('calls', 0)}"
        )


def ctl_status(args) -> None:
    ep, key = _endpoint_and_key(args.daemon_config)
    tasks = _loads(read_resource_sync(ep, "erebor://tasks", api_key=key)) or []
    run = _loads(read_resource_sync(ep, "erebor://run", api_key=key)) or {}
    usage = _loads(read_resource_sync(ep, "erebor://usage", api_key=key)) or {}
    print(f"Run: status={run.get('status')} question={run.get('question')!r}")
    _print_usage(usage, prefix="Usage: ", indent="    ")
    print(f"Tasks: {len(tasks)}")
    if tasks:
        by_state: dict[str, int] = {}
        by_diff: dict[str, int] = {d: 0 for d in TASK_DIFFICULTIES}
        for t in tasks:
            st = str(t.get("state") or "unknown")
            by_state[st] = by_state.get(st, 0) + 1
            if st != "removed":
                d = str(t.get("difficulty") or "medium")
                by_diff[d] = by_diff.get(d, 0) + 1
        st_str = " ".join(f"{k}={v}" for k, v in sorted(by_state.items()))
        df_str = " ".join(f"{k}={by_diff.get(k, 0)}" for k in TASK_DIFFICULTIES)
        print(f"  States: {st_str} | Difficulty: {df_str}")
    for t in tasks:
        diff = t.get("difficulty") or "medium"
        print(f"  #{t['id']} [{t['state']}] [{diff}] p={t['priority']} {t['title']}")


def ctl_budget(args) -> None:
    ep, key = _endpoint_and_key(args.daemon_config)
    usage = _loads(read_resource_sync(ep, "erebor://usage", api_key=key)) or {}
    _print_usage(usage, prefix="", indent="  ")


def ctl_agents(args) -> None:
    ep, key = _endpoint_and_key(args.daemon_config)
    agents = _loads(read_resource_sync(ep, "erebor://agents", api_key=key)) or []
    for a in agents:
        print(f"  #{a['id']} {a['name']} ({a['agent_type']}) status={a['status']} workdir={a.get('workdir') or '-'}")


def ctl_end(args) -> None:
    ep, key = _endpoint_and_key(args.daemon_config)
    call_tool_sync(ep, "end_erebor", api_key=key, reason=args.reason or "ended")
    print("erebor ended")


def ctl_publish(args) -> None:
    ep, key = _endpoint_and_key(args.daemon_config)
    res = _loads(call_tool_sync(ep, "finalize_report", api_key=key)) or {}
    print(f"run status: {res.get('status')} (tasks_verified: {res.get('tasks_verified')})")


def ctl_paper(args) -> None:
    ep, key = _endpoint_and_key(args.daemon_config)
    res = _loads(call_tool_sync(ep, "create_paper", api_key=key)) or {}
    if res.get("ok"):
        print(f"Research paper generated (length: {res.get('paper_length')} chars). View at /paper on the dashboard.")
    else:
        print(f"Error generating paper: {res.get('error', 'unknown error')}")


def _load_prompt_skill_cfg(config_path: str | None):
    """Load OrchestratorConfig (or AgentConfig fallback) if the config file exists."""
    cand = config_path or _default_orchestrator_config()
    p = Path(cand)
    if not p.is_file():
        return None, str(Path.cwd())
    try:
        cfg = load_orchestrator_config(p)
        return cfg, cfg.config_dir or str(p.resolve().parent)
    except Exception:
        cfg = load_agent_config(p)
        return cfg, cfg.config_dir or str(p.resolve().parent)


def ctl_skills(args) -> None:
    import json

    from .skills import _SKILLS_DIR, _scan_dir_skills, discover_skills

    cfg, base_dir = _load_prompt_skill_cfg(args.config)
    skills_dir = args.dir or (cfg.skills.dir if cfg is not None else "skills")
    if args.export:
        builtins = {key: (desc, body) for key, desc, body, _p in _scan_dir_skills(_SKILLS_DIR)}
        target_dir = Path(skills_dir)
        names = sorted(builtins) if args.export == "all" else [args.export]
        for name in names:
            if name not in builtins:
                print(f"Unknown built-in skill '{name}'. Available: {', '.join(sorted(builtins))}")
                sys.exit(1)
            dest = target_dir / name / "SKILL.md"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and not args.force:
                print(f"  skipped (exists): {dest} (pass --force to overwrite)")
                continue
            desc, body = builtins[name]
            content = f"---\nname: {name}\ndescription: {json.dumps(desc)}\n---\n\n{body}\n"
            dest.write_text(content, encoding="utf-8")
            print(f"  exported: {dest}")
        return

    catalog = discover_skills(skills_dir=skills_dir, base_dir=base_dir)
    if not catalog:
        print("No skills found.")
        return
    for name, info in catalog.items():
        print(f"  {name:30s} [{info['source']:8s}] {info['path']}")


def ctl_prompts(args) -> None:
    from .prompts.agent import AGENT_SYSTEM, compose_agent_system_prompt, resolve_base_prompt, resolve_role_prompt
    from .prompts.kg import KG_PROMPTS, resolve_kg_prompt
    from .prompts.orchestrator import ORCHESTRATOR_PROMPTS, resolve_orchestrator_prompt
    from .prompts.paper import PAPER_PROMPTS, resolve_paper_prompt

    cfg, base_dir = _load_prompt_skill_cfg(args.config)
    prompts_cfg = cfg.prompts if cfg is not None else None
    skills_cfg = cfg.skills if cfg is not None else None
    agent_types = list(cfg.agent_types) if cfg is not None else []
    prompts_dir = args.dir or (prompts_cfg.dir if prompts_cfg is not None else "prompts")

    if args.export:
        target_dir = Path(prompts_dir)
        items: list[tuple[Path, str]] = []
        norm_orch = args.export.removeprefix("orchestrator/").removeprefix("orchestrator_")
        norm_paper = args.export.removeprefix("paper/").removeprefix("paper_")
        norm_kg = args.export.removeprefix("kg/").removeprefix("kg_")
        if args.export == "all":
            items.append((target_dir / "agents" / "base.md", AGENT_SYSTEM))
            for at in agent_types:
                text = resolve_role_prompt(agent_type=at, prompts_cfg=prompts_cfg, base_dir=base_dir)
                if text:
                    items.append((target_dir / "agents" / f"{at.id}.md", text))
            for k, v in ORCHESTRATOR_PROMPTS.items():
                items.append((target_dir / "orchestrator" / f"{k}.md", v))
            for k, v in PAPER_PROMPTS.items():
                items.append((target_dir / "paper" / f"{k}.md", v))
            for k, v in KG_PROMPTS.items():
                items.append((target_dir / "kg" / f"{k}.md", v))
        elif args.export == "base":
            items = [(target_dir / "agents" / "base.md", AGENT_SYSTEM)]
        elif args.export == "agents":
            items.append((target_dir / "agents" / "base.md", AGENT_SYSTEM))
            for at in agent_types:
                text = resolve_role_prompt(agent_type=at, prompts_cfg=prompts_cfg, base_dir=base_dir)
                if text:
                    items.append((target_dir / "agents" / f"{at.id}.md", text))
        elif args.export == "orchestrator":
            items = [(target_dir / "orchestrator" / f"{k}.md", v) for k, v in ORCHESTRATOR_PROMPTS.items()]
        elif args.export == "paper":
            items = [(target_dir / "paper" / f"{k}.md", v) for k, v in PAPER_PROMPTS.items()]
        elif args.export == "kg":
            items = [(target_dir / "kg" / f"{k}.md", v) for k, v in KG_PROMPTS.items()]
        elif norm_orch in ORCHESTRATOR_PROMPTS:
            items = [(target_dir / "orchestrator" / f"{norm_orch}.md", ORCHESTRATOR_PROMPTS[norm_orch])]
        elif norm_paper in PAPER_PROMPTS:
            items = [(target_dir / "paper" / f"{norm_paper}.md", PAPER_PROMPTS[norm_paper])]
        elif norm_kg in KG_PROMPTS:
            items = [(target_dir / "kg" / f"{norm_kg}.md", KG_PROMPTS[norm_kg])]
        else:
            matched = next((at for at in agent_types if at.id == args.export), None)
            if matched is None:
                ids = ", ".join(
                    ["base", "agents", "orchestrator", "paper", "kg"]
                    + [at.id for at in agent_types]
                    + [f"orchestrator/{k}" for k in ORCHESTRATOR_PROMPTS]
                    + [f"paper/{k}" for k in PAPER_PROMPTS]
                    + [f"kg/{k}" for k in KG_PROMPTS]
                )
                print(f"Unknown prompt target '{args.export}'. Available: {ids}")
                sys.exit(1)
            items = [
                (
                    target_dir / "agents" / f"{matched.id}.md",
                    resolve_role_prompt(agent_type=matched, prompts_cfg=prompts_cfg, base_dir=base_dir),
                )
            ]
        for dest, text in items:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and not args.force:
                print(f"  skipped (exists): {dest} (pass --force to overwrite)")
                continue
            dest.write_text(text.strip() + "\n", encoding="utf-8")
            print(f"  exported: {dest}")
        return

    if args.show:
        if args.show == "base":
            print(resolve_base_prompt(prompts_cfg=prompts_cfg, base_dir=base_dir))
            return
        norm_orch = args.show.removeprefix("orchestrator/").removeprefix("orchestrator_")
        if norm_orch in ORCHESTRATOR_PROMPTS:
            print(resolve_orchestrator_prompt(norm_orch, prompts_cfg=prompts_cfg, base_dir=base_dir))
            return
        norm_paper = args.show.removeprefix("paper/").removeprefix("paper_")
        if norm_paper in PAPER_PROMPTS:
            print(resolve_paper_prompt(norm_paper, prompts_cfg=prompts_cfg, base_dir=base_dir))
            return
        norm_kg = args.show.removeprefix("kg/").removeprefix("kg_")
        if norm_kg in KG_PROMPTS:
            print(resolve_kg_prompt(norm_kg, prompts_cfg=prompts_cfg, base_dir=base_dir))
            return
        matched = next((at for at in agent_types if at.id == args.show), None)
        if matched is None:
            ids = ", ".join(
                ["base"]
                + [at.id for at in agent_types]
                + [f"orchestrator/{k}" for k in ORCHESTRATOR_PROMPTS]
                + [f"paper/{k}" for k in PAPER_PROMPTS]
                + [f"kg/{k}" for k in KG_PROMPTS]
            )
            print(f"Unknown prompt target '{args.show}'. Available: {ids}")
            sys.exit(1)
        print(
            compose_agent_system_prompt(
                agent_type=matched,
                prompts_cfg=prompts_cfg,
                skills_cfg=skills_cfg,
                base_dir=base_dir,
            )
        )
        return

    base_text = resolve_base_prompt(prompts_cfg=prompts_cfg, base_dir=base_dir)
    base_src = "custom" if base_text != AGENT_SYSTEM else "built-in"
    print(f"Base system prompt: [{base_src}] ({len(base_text)} chars)")
    for at in agent_types:
        composed = compose_agent_system_prompt(
            agent_type=at,
            prompts_cfg=prompts_cfg,
            skills_cfg=skills_cfg,
            base_dir=base_dir,
        )
        mode = "replace-base" if at.replace_base_prompt else "extend-base"
        print(f"  agents/{at.id:21s} [{mode:12s}] skills={len(at.skills)} total={len(composed)} chars")
    for k, default in ORCHESTRATOR_PROMPTS.items():
        resolved = resolve_orchestrator_prompt(k, prompts_cfg=prompts_cfg, base_dir=base_dir)
        src = "custom" if resolved != default else "built-in"
        print(f"  orchestrator/{k:15s} [{src:12s}] total={len(resolved)} chars")
    for k, default in PAPER_PROMPTS.items():
        resolved = resolve_paper_prompt(k, prompts_cfg=prompts_cfg, base_dir=base_dir)
        src = "custom" if resolved != default else "built-in"
        print(f"  paper/{k:22s} [{src:12s}] total={len(resolved)} chars")
    for k, default in KG_PROMPTS.items():
        resolved = resolve_kg_prompt(k, prompts_cfg=prompts_cfg, base_dir=base_dir)
        src = "custom" if resolved != default else "built-in"
        print(f"  kg/{k:25s} [{src:12s}] total={len(resolved)} chars")


def _add_daemon_config() -> argparse.ArgumentParser:
    sp = argparse.ArgumentParser(add_help=False)
    sp.add_argument("--daemon-config", default=os.environ.get("EREBOR_CONFIG", "erebor.toml"))
    return sp


def erebor_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="erebor", description="Erebor Automated Research Platform.")
    sub = p.add_subparsers(dest="cmd", required=True)

    _add_daemon_args(sub.add_parser("daemon", help="Run the MCP server, queue, and dashboard.")).set_defaults(func=_run_daemon)
    _add_orchestrator_args(sub.add_parser("orchestrator", help="Run the orchestrator as a standalone MCP client.")).set_defaults(func=_run_orchestrator)
    agent_parser = _add_agent_args(sub.add_parser("agent", help="Launch an agent harness client process."))
    agent_parser.set_defaults(func=lambda a: _run_agent(a, parser=agent_parser))

    sub.add_parser("status", help="Show queue, run, and budget.", parents=[_add_daemon_config()]).set_defaults(func=ctl_status)
    sub.add_parser("budget", help="Show token and cost usage.", parents=[_add_daemon_config()]).set_defaults(func=ctl_budget)
    sub.add_parser("agents", help="List registered agents.", parents=[_add_daemon_config()]).set_defaults(func=ctl_agents)

    se = sub.add_parser("end", help="End Erebor.", parents=[_add_daemon_config()])
    se.add_argument("--reason", default="ended")
    se.set_defaults(func=ctl_end)

    sub.add_parser("publish", help="Build and publish the final report and mark the run answered.", parents=[_add_daemon_config()]).set_defaults(func=ctl_publish)
    sub.add_parser("paper", help="Compile the final report into a publication-grade research paper.", parents=[_add_daemon_config()]).set_defaults(func=ctl_paper)

    ssk = sub.add_parser("skills", help="List available agent skills or export built-in skill .md templates for editing.")
    ssk.add_argument("--config", default=None, help="Path to orchestrator.toml or agent.toml (optional).")
    ssk.add_argument("--export", default="", help="Export a built-in skill by name or 'all' into --dir.")
    ssk.add_argument("--dir", default="", help="Target/lookup skills directory (default: skills).")
    ssk.add_argument("--force", action="store_true", help="Overwrite existing files when exporting.")
    ssk.set_defaults(func=ctl_skills)

    spr = sub.add_parser("prompts", help="Inspect effective agent system prompts or export .md prompt templates for editing.")
    spr.add_argument("--config", default=None, help="Path to orchestrator.toml or agent.toml (optional).")
    spr.add_argument("--show", default="", help="Print the full composed prompt for 'base' or an agent type id (e.g. 'code').")
    spr.add_argument("--export", default="", help="Export 'base', an agent type id, or 'all' into --dir.")
    spr.add_argument("--dir", default="", help="Target/lookup prompts directory (default: prompts).")
    spr.add_argument("--force", action="store_true", help="Overwrite existing files when exporting.")
    spr.set_defaults(func=ctl_prompts)

    args = p.parse_args(argv)
    args.func(args)


def main() -> None:
    if len(sys.argv) > 1:
        erebor_main(sys.argv[1:])
    else:
        p = argparse.ArgumentParser(prog="erebor")
        p.print_help()


if __name__ == "__main__":
    main()
