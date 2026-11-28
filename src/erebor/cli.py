"""Entry points. A single `erebor` binary with subcommands:
  daemon, orchestrator, agent, status, budget, agents, publish, end.
Also available as separate scripts: erebor-orchestrator, erebor-agent.
Module use: `python -m erebor.cli <subcommand>`.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import signal
import subprocess
import sys
import time

from .agent_loop import AgentHarness
from .client import _loads, call_tool_sync, read_resource_sync
from .config import load_agent_config, load_erebor_config, load_orchestrator_config
from .daemon import Daemon


def default_log_file(role: str, name: str = "", uid: str = "") -> str:
    """Default per-process log filename (in the process working directory).

    daemon -> daemon.log; orchestrator -> orchestrator.log; each agent gets a unique
    `agent-<name>-<uid8>.log` so distinct agent processes sharing a directory don't collide.
    """
    if role == "agent":
        return f"agent-{name}-{uid[:8]}.log"
    return f"{role}.log"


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


def daemon_main(argv: list[str] | None = None) -> None:
    """erebor daemon [--config erebor.toml] [--problem problem.toml] [--log-file PATH]"""
    p = _add_daemon_args(argparse.ArgumentParser(prog="erebor daemon", description="Run the Erebor MCP server, queue, and dashboard."))
    args = p.parse_args(argv)
    cfg = load_erebor_config(args.config)
    # --log-file overrides the config file path; otherwise fall back to config or a local default.
    cfg.logging.file = args.log_file or cfg.logging.file or default_log_file("daemon")
    daemon = Daemon(cfg)
    if args.problem:
        daemon.load_problem(args.problem)
    daemon.run()


_PID_FILE = ".erebor_agent.pid"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _workdir_has_live_agent(worker_dir: str) -> bool:
    pid_path = os.path.join(worker_dir, _PID_FILE)
    if not os.path.isfile(pid_path):
        return False
    try:
        with open(pid_path, encoding="utf-8") as fh:
            pid = int(fh.read().strip())
        return _pid_alive(pid)
    except Exception:  # noqa: BLE001
        return False


def _write_pid_file(workdir: str, pid: int) -> None:
    try:
        os.makedirs(workdir, exist_ok=True)
        with open(os.path.join(workdir, _PID_FILE), "w", encoding="utf-8") as fh:
            fh.write(f"{int(pid)}\n")
    except Exception:  # noqa: BLE001
        pass


def _remove_pid_file(workdir: str, expected_pid: int | None = None) -> None:
    pid_path = os.path.join(workdir, _PID_FILE)
    try:
        if expected_pid is not None and os.path.isfile(pid_path):
            with open(pid_path, encoding="utf-8") as fh:
                cur = int(fh.read().strip())
            if cur != int(expected_pid):
                return
        if os.path.isfile(pid_path):
            os.remove(pid_path)
    except Exception:  # noqa: BLE001
        pass


def _daemon_live_workdirs(daemon_endpoint: str) -> set[str]:
    """Query `erebor://agents` on the daemon for workdirs on THIS host whose registered PID is currently alive."""
    import socket

    live: set[str] = set()
    if not daemon_endpoint:
        return live
    local_host = socket.gethostname()
    try:
        agents = _loads(read_resource_sync(daemon_endpoint, "erebor://agents")) or []
        for a in agents:
            host = str(a.get("hostname") or "").strip()
            if host and host != local_host:
                continue
            wdir = a.get("workdir")
            pid = a.get("pid")
            if wdir and pid and _pid_alive(int(pid)):
                live.add(os.path.abspath(str(wdir)))
    except Exception:  # noqa: BLE001
        pass
    return live


def _next_available_worker_slots(
    base_workdir: str, base_name: str, count: int, daemon_endpoint: str = ""
) -> list[tuple[int, str, str]]:
    """Return `count` (index, worker_name, worker_dir) slots skipping any directory with a live agent PID
    (either from `.erebor_agent.pid` on disk or from `erebor://agents` on the daemon)."""
    daemon_live = _daemon_live_workdirs(daemon_endpoint)
    slots: list[tuple[int, str, str]] = []
    idx = 1
    while len(slots) < count:
        worker_name = f"{base_name}-{idx}"
        worker_dir = os.path.abspath(os.path.join(base_workdir, worker_name))
        if not _workdir_has_live_agent(worker_dir) and worker_dir not in daemon_live:
            slots.append((idx, worker_name, worker_dir))
        idx += 1
    return slots


def _spawn_multi_agents(args: argparse.Namespace, base_workdir: str, daemon_endpoint: str = "") -> None:
    """Spawn and supervise `args.count` worker agent subprocesses, each in its own workdir."""
    count = int(args.count)
    procs: list[tuple[subprocess.Popen, str]] = []
    stopping = False

    def _forward_signal(signum, _frame):  # noqa: ANN001
        nonlocal stopping
        stopping = True
        for proc, _wdir in procs:
            if proc.poll() is None:
                try:
                    proc.send_signal(signum)
                except Exception:  # noqa: BLE001
                    pass

    try:
        signal.signal(signal.SIGINT, _forward_signal)
        signal.signal(signal.SIGTERM, _forward_signal)
    except ValueError:
        pass  # not main thread

    slots = _next_available_worker_slots(base_workdir, args.name, count, daemon_endpoint=daemon_endpoint)
    for idx, worker_name, worker_dir in slots:
        os.makedirs(worker_dir, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "erebor.cli",
            "agent",
            "--config",
            os.path.abspath(args.config),
            "--name",
            worker_name,
            "--workdir",
            worker_dir,
        ]
        if args.log_file:
            base, ext = os.path.splitext(args.log_file)
            worker_log = f"{base}-{idx}{ext or '.log'}"
            cmd.extend(["--log-file", worker_log])
        if getattr(args, "types", ""):
            cmd.extend(["--types", args.types])
        if getattr(args, "difficulties", ""):
            cmd.extend(["--difficulties", args.difficulties])
        proc = subprocess.Popen(cmd, start_new_session=True)
        if getattr(proc, "pid", None):
            _write_pid_file(worker_dir, proc.pid)
        procs.append((proc, worker_dir))

    try:
        while any(proc.poll() is None for proc, _wdir in procs):
            time.sleep(0.2)
    except KeyboardInterrupt:
        _forward_signal(signal.SIGINT, None)
        for proc, _wdir in procs:
            try:
                proc.wait(timeout=10.0)
            except Exception:  # noqa: BLE001
                proc.kill()
    finally:
        for proc, wdir in procs:
            _remove_pid_file(wdir, getattr(proc, "pid", None))


def agent_main(argv: list[str] | None = None) -> None:
    p = _add_agent_args(argparse.ArgumentParser(prog="erebor agent", description="Launch an agent harness client process."))
    args = p.parse_args(argv)
    if args.count < 1:
        p.error("-n / --count must be >= 1")
    cfg = load_agent_config(args.config)
    if getattr(args, "types", ""):
        cfg.allowed_types = [t.strip().lower() for t in args.types.split(",") if t.strip()]
    if getattr(args, "difficulties", ""):
        from .config import normalize_difficulty
        cfg.allowed_difficulties = [normalize_difficulty(d) for d in args.difficulties.split(",") if d.strip()]
    base_workdir = os.path.abspath(args.workdir or cfg.workdir or os.getcwd())
    if args.count > 1:
        _spawn_multi_agents(args, base_workdir, daemon_endpoint=cfg.daemon_endpoint)
        return
    harness = AgentHarness(cfg, name=args.name, workdir=args.workdir or cfg.workdir or None)
    from .logging import setup_logging

    setup_logging(args.log_file or default_log_file("agent", harness.name, harness.agent_uid), "INFO")
    _write_pid_file(harness.workdir, os.getpid())
    try:
        asyncio.run(harness.run_forever())
    finally:
        _remove_pid_file(harness.workdir, os.getpid())


def orchestrator_main(argv: list[str] | None = None) -> None:
    p = _add_orchestrator_args(argparse.ArgumentParser(prog="erebor orchestrator", description="Run the orchestrator as a standalone MCP client."))
    args = p.parse_args(argv)
    cfg = load_orchestrator_config(args.config)
    from .logging import setup_logging
    from .orchestrator import Orchestrator

    setup_logging(args.log_file or cfg.logging.file or default_log_file("orchestrator"), cfg.logging.level)
    asyncio.run(Orchestrator(cfg, reset_running=bool(getattr(args, "reset_running", False))).run_forever())


def _endpoint(cfg_path: str) -> str:
    cfg = load_erebor_config(cfg_path)
    return f"http://{cfg.mcp.host}:{cfg.mcp.port}/mcp"


def _print_usage(usage: dict, prefix: str = "", indent: str = "  ") -> None:
    print(f"{prefix}tokens_in={usage.get('tokens_in')} tokens_out={usage.get('tokens_out')} cost={usage.get('cost'):.4f}")
    for m in usage.get("by_model") or []:
        print(f"{indent}{m.get('model')}: in={m.get('tokens_in')} out={m.get('tokens_out')} cost={m.get('cost'):.4f}")


def ctl_status(args) -> None:
    ep = _endpoint(args.daemon_config)
    tasks = _loads(read_resource_sync(ep, "erebor://tasks")) or []
    run = _loads(read_resource_sync(ep, "erebor://run")) or {}
    usage = _loads(read_resource_sync(ep, "erebor://usage")) or {}
    print(f"Run: status={run.get('status')} question={run.get('question')!r}")
    _print_usage(usage, prefix="Usage: ", indent="    ")
    print(f"Tasks: {len(tasks)}")
    if tasks:
        by_state: dict[str, int] = {}
        by_diff: dict[str, int] = {"easy": 0, "medium": 0, "hard": 0}
        for t in tasks:
            st = str(t.get("state") or "unknown")
            by_state[st] = by_state.get(st, 0) + 1
            if st != "removed":
                d = str(t.get("difficulty") or "medium")
                by_diff[d] = by_diff.get(d, 0) + 1
        st_str = " ".join(f"{k}={v}" for k, v in sorted(by_state.items()))
        df_str = " ".join(f"{k}={by_diff.get(k, 0)}" for k in ("easy", "medium", "hard"))
        print(f"  States: {st_str} | Difficulty: {df_str}")
    for t in tasks:
        diff = t.get("difficulty") or "medium"
        print(f"  #{t['id']} [{t['state']}] [{diff}] p={t['priority']} {t['title']}")


def ctl_budget(args) -> None:
    ep = _endpoint(args.daemon_config)
    usage = _loads(read_resource_sync(ep, "erebor://usage")) or {}
    _print_usage(usage, prefix="", indent="  ")


def ctl_agents(args) -> None:
    ep = _endpoint(args.daemon_config)
    agents = _loads(read_resource_sync(ep, "erebor://agents")) or []
    for a in agents:
        print(f"  #{a['id']} {a['name']} ({a['agent_type']}) status={a['status']} workdir={a.get('workdir') or '-'}")


def ctl_end(args) -> None:
    ep = _endpoint(args.daemon_config)
    call_tool_sync(ep, "end_erebor", reason=args.reason or "ended")
    print("erebor ended")


def ctl_publish(args) -> None:
    ep = _endpoint(args.daemon_config)
    res = _loads(call_tool_sync(ep, "finalize_report")) or {}
    print(f"run status: {res.get('status')} (tasks_verified: {res.get('tasks_verified')})")


def ctl_paper(args) -> None:
    ep = _endpoint(args.daemon_config)
    res = _loads(call_tool_sync(ep, "create_paper")) or {}
    if res.get("ok"):
        print(f"Research paper generated (length: {res.get('paper_length')} chars). View at /paper on the dashboard.")
    else:
        print(f"Error generating paper: {res.get('error', 'unknown error')}")


def _add_daemon_config() -> argparse.ArgumentParser:
    sp = argparse.ArgumentParser(add_help=False)
    sp.add_argument("--daemon-config", default=os.environ.get("EREBOR_CONFIG", "erebor.toml"))
    return sp


def erebor_main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="erebor", description="Erebor Automated Research Platform.")
    sub = p.add_subparsers(dest="cmd", required=True)

    _add_daemon_args(sub.add_parser("daemon", help="Run the MCP server, queue, and dashboard."))
    _add_orchestrator_args(sub.add_parser("orchestrator", help="Run the orchestrator as a standalone MCP client."))
    _add_agent_args(sub.add_parser("agent", help="Launch an agent harness client process."))

    sub.add_parser("status", help="Show queue, run, and budget.", parents=[_add_daemon_config()]).set_defaults(func=ctl_status)
    sub.add_parser("budget", help="Show token and cost usage.", parents=[_add_daemon_config()]).set_defaults(func=ctl_budget)
    sub.add_parser("agents", help="List registered agents.", parents=[_add_daemon_config()]).set_defaults(func=ctl_agents)

    se = sub.add_parser("end", help="End Erebor.", parents=[_add_daemon_config()])
    se.add_argument("--reason", default="ended")
    se.set_defaults(func=ctl_end)

    sub.add_parser("publish", help="Build and publish the final report and mark the run answered.", parents=[_add_daemon_config()]).set_defaults(func=ctl_publish)
    sub.add_parser("paper", help="Compile the final report into a publication-grade research paper.", parents=[_add_daemon_config()]).set_defaults(func=ctl_paper)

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
        erebor_main(sys.argv[1:])
    else:
        p = argparse.ArgumentParser(prog="erebor")
        p.print_help()


if __name__ == "__main__":
    main()