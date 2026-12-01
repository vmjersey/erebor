"""PID-file tracking and multi-worker subprocess supervision for `erebor agent -n N`."""
from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
from typing import Callable

from .client import _loads, read_resource_sync

PID_FILE = ".erebor_agent.pid"


def pid_alive(pid: int) -> bool:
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


def workdir_has_live_agent(worker_dir: str) -> bool:
    pid_path = os.path.join(worker_dir, PID_FILE)
    if not os.path.isfile(pid_path):
        return False
    try:
        with open(pid_path, encoding="utf-8") as fh:
            pid = int(fh.read().strip())
        return pid_alive(pid)
    except (OSError, ValueError):
        return False


def write_pid_file(workdir: str, pid: int) -> None:
    try:
        os.makedirs(workdir, exist_ok=True)
        with open(os.path.join(workdir, PID_FILE), "w", encoding="utf-8") as fh:
            fh.write(f"{int(pid)}\n")
    except OSError:
        pass


def remove_pid_file(workdir: str, expected_pid: int | None = None) -> None:
    pid_path = os.path.join(workdir, PID_FILE)
    try:
        if expected_pid is not None and os.path.isfile(pid_path):
            with open(pid_path, encoding="utf-8") as fh:
                cur = int(fh.read().strip())
            if cur != int(expected_pid):
                return
        if os.path.isfile(pid_path):
            os.remove(pid_path)
    except (OSError, ValueError):
        pass


def daemon_live_workdirs(
    daemon_endpoint: str,
    *,
    reader: Callable[[str, str], str] = read_resource_sync,
) -> set[str]:
    """Query `erebor://agents` on the daemon for workdirs on THIS host whose registered PID is alive."""
    live: set[str] = set()
    if not daemon_endpoint:
        return live
    local_host = socket.gethostname()
    try:
        agents = _loads(reader(daemon_endpoint, "erebor://agents")) or []
        for agent in agents:
            host = str(agent.get("hostname") or "").strip()
            if host and host != local_host:
                continue
            wdir = agent.get("workdir")
            pid = agent.get("pid")
            if wdir and pid and pid_alive(int(pid)):
                live.add(os.path.abspath(str(wdir)))
    except Exception:  # noqa: BLE001
        pass
    return live


def next_available_worker_slots(
    base_workdir: str,
    base_name: str,
    count: int,
    daemon_endpoint: str = "",
    *,
    reader: Callable[[str, str], str] = read_resource_sync,
) -> list[tuple[int, str, str]]:
    """Return `count` (index, worker_name, worker_dir) slots skipping live agent workdirs."""
    daemon_live = daemon_live_workdirs(daemon_endpoint, reader=reader)
    slots: list[tuple[int, str, str]] = []
    idx = 1
    while len(slots) < count:
        worker_name = f"{base_name}-{idx}"
        worker_dir = os.path.abspath(os.path.join(base_workdir, worker_name))
        if not workdir_has_live_agent(worker_dir) and worker_dir not in daemon_live:
            slots.append((idx, worker_name, worker_dir))
        idx += 1
    return slots


def _build_worker_cmd(args: argparse.Namespace, idx: int, worker_name: str, worker_dir: str) -> list[str]:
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
        cmd.extend(["--log-file", f"{base}-{idx}{ext or '.log'}"])
    if getattr(args, "types", ""):
        cmd.extend(["--types", args.types])
    if getattr(args, "difficulties", ""):
        cmd.extend(["--difficulties", args.difficulties])
    return cmd


def _forward_signal_to(procs: list[tuple[subprocess.Popen, str]], signum: int) -> None:
    for proc, _wdir in procs:
        if proc.poll() is None:
            try:
                proc.send_signal(signum)
            except OSError:
                pass


def spawn_multi_agents(
    args: argparse.Namespace,
    base_workdir: str,
    daemon_endpoint: str = "",
    *,
    reader: Callable[[str, str], str] = read_resource_sync,
) -> None:
    """Spawn and supervise `args.count` worker agent subprocesses, each in its own workdir."""
    count = int(args.count)
    procs: list[tuple[subprocess.Popen, str]] = []

    def _on_signal(signum, _frame):  # noqa: ANN001
        _forward_signal_to(procs, signum)

    try:
        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)
    except ValueError:
        pass  # not main thread

    slots = next_available_worker_slots(
        base_workdir,
        args.name,
        count,
        daemon_endpoint=daemon_endpoint,
        reader=reader,
    )
    for idx, worker_name, worker_dir in slots:
        os.makedirs(worker_dir, exist_ok=True)
        cmd = _build_worker_cmd(args, idx, worker_name, worker_dir)
        proc = subprocess.Popen(cmd, start_new_session=True)
        if getattr(proc, "pid", None):
            write_pid_file(worker_dir, proc.pid)
        procs.append((proc, worker_dir))

    try:
        while any(proc.poll() is None for proc, _wdir in procs):
            time.sleep(0.2)
    except KeyboardInterrupt:
        _forward_signal_to(procs, signal.SIGINT)
        for proc, _wdir in procs:
            try:
                proc.wait(timeout=10.0)
            except Exception:  # noqa: BLE001
                proc.kill()
    finally:
        for proc, wdir in procs:
            remove_pid_file(wdir, getattr(proc, "pid", None))
