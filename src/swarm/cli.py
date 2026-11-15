"""Entry points. A single `swarm` binary with subcommands:
  daemon, orchestrator, agent, status, budget, agents, publish, end.
Also available as separate scripts: swarm-orchestrator, swarm-agent.
Module use: `python -m swarm.cli <subcommand>`.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys

from .agent_loop import AgentHarness
from .client import _loads, call_tool_sync, read_resource_sync
from .config import load_agent_config, load_swarm_config
from .daemon import Daemon


def default_log_file(role: str, name: str = "", uid: str = "") -> str:
    """Default per-process log filename (in the process working directory).

    daemon -> daemon.log; orchestrator -> orchestrator.log; each agent gets a unique
    `agent-<name>-<uid8>.log` so distinct agent processes sharing a directory don't collide.
    """
    if role == "agent":
        return f"agent-{name}-{uid[:8]}.log"
    return f"{role}.log"


def daemon_main(argv: list[str] | None = None) -> None:
    """swarm daemon [--config swarm.toml] [--problem problem.toml] [--log-file PATH]"""
    p = argparse.ArgumentParser(prog="swarm daemon", description="Run the Swarm MCP server, queue, and dashboard.")
    p.add_argument("--config", default=os.environ.get("SWARM_CONFIG", "swarm.toml"))
    p.add_argument("--problem", help="problem.toml with the research question to arm the run.")
    p.add_argument("--log-file", default="", help="path to this daemon's log file (default: [logging].file or daemon.log in the working directory)")
    args = p.parse_args(argv)
    cfg = load_swarm_config(args.config)
    # --log-file overrides the config file path; otherwise fall back to config or a local default.
    cfg.logging.file = args.log_file or cfg.logging.file or default_log_file("daemon")
    daemon = Daemon(cfg)
    if args.problem:
        daemon.load_problem(args.problem)
    daemon.run()


def agent_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="swarm agent", description="Launch an agent harness client process.")
    p.add_argument("--config", default=os.environ.get("SWARM_AGENT_CONFIG", "agent.toml"))
    p.add_argument("--name", default="agent")
    p.add_argument("--workdir", default="", help="run/identity directory (default: config workdir or process cwd)")
    p.add_argument("--log-file", default="", help="path to this agent's log file (default: agent-<name>-<uid8>.log in the working directory)")
    args = p.parse_args(argv)
    cfg = load_agent_config(args.config)
    harness = AgentHarness(cfg, name=args.name, workdir=args.workdir or cfg.workdir or None)
    from .logging import setup_logging

    setup_logging(args.log_file or default_log_file("agent", harness.name, harness.agent_uid), "INFO")
    asyncio.run(harness.run_forever())


def orchestrator_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="swarm orchestrator", description="Run the orchestrator as a standalone MCP client.")
    p.add_argument("--config", default=os.environ.get("SWARM_CONFIG", "swarm.toml"))
    p.add_argument("--log-file", default="", help="path to the orchestrator's log file (default: orchestrator.log in the working directory)")
    args = p.parse_args(argv)
    cfg = load_swarm_config(args.config)
    from .logging import setup_logging
    from .orchestrator import Orchestrator

    setup_logging(args.log_file or default_log_file("orchestrator"), cfg.logging.level)
    asyncio.run(Orchestrator(cfg).run_forever())


def _endpoint(cfg_path: str) -> str:
    cfg = load_swarm_config(cfg_path)
    return f"http://{cfg.mcp.host}:{cfg.mcp.port}/mcp"


def ctl_status(args) -> None:
    ep = _endpoint(args.daemon_config)
    tasks = _loads(read_resource_sync(ep, "swarm://tasks")) or []
    run = _loads(read_resource_sync(ep, "swarm://run")) or {}
    usage = _loads(read_resource_sync(ep, "swarm://usage")) or {}
    print(f"Run: status={run.get('status')} question={run.get('question')!r}")
    print(f"Usage: tokens_in={usage.get('tokens_in')} tokens_out={usage.get('tokens_out')} cost={usage.get('cost'):.4f}")
    for m in usage.get("by_model") or []:
        print(f"    {m.get('model')}: in={m.get('tokens_in')} out={m.get('tokens_out')} cost={m.get('cost'):.4f}")
    print(f"Tasks: {len(tasks)}")
    for t in tasks:
        print(f"  #{t['id']} [{t['state']}] p={t['priority']} {t['title']}")


def ctl_budget(args) -> None:
    ep = _endpoint(args.daemon_config)
    usage = _loads(read_resource_sync(ep, "swarm://usage")) or {}
    print(f"tokens_in={usage.get('tokens_in')} tokens_out={usage.get('tokens_out')} cost={usage.get('cost'):.4f}")
    for m in usage.get("by_model") or []:
        print(f"  {m.get('model')}: in={m.get('tokens_in')} out={m.get('tokens_out')} cost={m.get('cost'):.4f}")


def ctl_agents(args) -> None:
    ep = _endpoint(args.daemon_config)
    agents = _loads(read_resource_sync(ep, "swarm://agents")) or []
    for a in agents:
        print(f"  #{a['id']} {a['name']} ({a['agent_type']}) status={a['status']} workdir={a.get('workdir') or '-'}")


def ctl_end(args) -> None:
    ep = _endpoint(args.daemon_config)
    call_tool_sync(ep, "end_swarm", reason=args.reason or "ended")
    print("swarm ended")


def ctl_publish(args) -> None:
    ep = _endpoint(args.daemon_config)
    res = _loads(call_tool_sync(ep, "finalize_report")) or {}
    print(f"run status: {res.get('status')} (tasks_verified: {res.get('tasks_verified')})")


def _add_daemon_config() -> argparse.ArgumentParser:
    sp = argparse.ArgumentParser(add_help=False)
    sp.add_argument("--daemon-config", default=os.environ.get("SWARM_CONFIG", "swarm.toml"))
    return sp


def swarm_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="swarm", description="Swarm Automated Research Platform.")
    sub = p.add_subparsers(dest="cmd", required=True)

    _d = sub.add_parser("daemon", help="Run the MCP server, queue, and dashboard.")
    _d.add_argument("--config", default=os.environ.get("SWARM_CONFIG", "swarm.toml"))
    _d.add_argument("--problem", help="problem.toml with the research question to arm the run.")
    _d.add_argument("--log-file", default="", help="path to this daemon's log file (default: [logging].file or daemon.log in the working directory)")

    _o = sub.add_parser("orchestrator", help="Run the orchestrator as a standalone MCP client.")
    _o.add_argument("--config", default=os.environ.get("SWARM_CONFIG", "swarm.toml"))
    _o.add_argument("--log-file", default="", help="path to the orchestrator's log file (default: orchestrator.log in the working directory)")

    _a = sub.add_parser("agent", help="Launch an agent harness client process.")
    _a.add_argument("--config", default=os.environ.get("SWARM_AGENT_CONFIG", "agent.toml"))
    _a.add_argument("--name", default="agent")
    _a.add_argument("--workdir", default="", help="run/identity directory (default: config workdir or process cwd)")
    _a.add_argument("--log-file", default="", help="path to this agent's log file (default: agent-<name>-<uid8>.log in the working directory)")

    sub.add_parser("status", help="Show queue, run, and budget.", parents=[_add_daemon_config()]).set_defaults(func=ctl_status)
    sub.add_parser("budget", help="Show token and cost usage.", parents=[_add_daemon_config()]).set_defaults(func=ctl_budget)
    sub.add_parser("agents", help="List registered agents.", parents=[_add_daemon_config()]).set_defaults(func=ctl_agents)

    se = sub.add_parser("end", help="End the swarm.", parents=[_add_daemon_config()])
    se.add_argument("--reason", default="ended")
    se.set_defaults(func=ctl_end)

    sub.add_parser("publish", help="Build and publish the final report and mark the run answered.", parents=[_add_daemon_config()]).set_defaults(func=ctl_publish)

    args = p.parse_args(argv)
    cmd = args.cmd
    if cmd == "daemon":
        daemon_main(_rest(argv))
    elif cmd == "orchestrator":
        orchestrator_main(_rest(argv))
    elif cmd == "agent":
        agent_main(_rest(argv))
    else:
        args.func(args)


def _rest(argv: list[str] | None) -> list[str]:
    """Return the args after the first token, falling back to sys.argv when argv is None."""
    src = argv if argv is not None else sys.argv[1:]
    return src[1:] if src else []


def main() -> None:
    if len(sys.argv) > 1:
        swarm_main(sys.argv[1:])
    else:
        p = argparse.ArgumentParser(prog="swarm")
        p.print_help()


if __name__ == "__main__":
    main()