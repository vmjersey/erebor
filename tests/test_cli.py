from __future__ import annotations

import importlib.metadata as m


def test_entry_points_exist():
    eps = m.entry_points(group="console_scripts")
    swarm = {e.name: e.value for e in eps if e.name.startswith("erebor")}
    assert swarm["erebor"] == "erebor.cli:erebor_main"
    assert swarm["erebor-orchestrator"] == "erebor.cli:orchestrator_main"
    assert swarm["erebor-agent"] == "erebor.cli:agent_main"
    # old merged binaries are gone
    assert "erebor-daemon" not in swarm
    assert "erebor-ctl" not in swarm


def test_orchestrator_importable_and_parse():
    import erebor.cli as cli

    assert callable(cli.orchestrator_main)
    try:
        cli.orchestrator_main(["--help"])
    except SystemExit as e:
        assert e.code == 0


def test_subcommand_parse_help(capsys):
    import erebor.cli as cli

    for args in (
        ["daemon", "--help"],
        ["daemon", "--log-file", "d.log", "--help"],
        ["orchestrator", "--log-file", "o.log", "--help"],
        ["agent", "--log-file", "a.log", "--help"],
        ["status", "--help"],
        ["budget", "--help"],
    ):
        capsys.readouterr()
        try:
            cli.erebor_main(args)
        except SystemExit as e:
            assert e.code == 0
        out = capsys.readouterr().out
        assert "usage" in out


def test_daemon_accepts_problem_flag(tmp_path):
    import erebor.cli as cli

    probs = tmp_path / "problem.toml"
    probs.write_text('question = "test question"\n')
    try:
        # --help should win over --problem and exit 0 without connecting
        cli.erebor_main(["daemon", "--problem", str(probs), "--help"])
    except SystemExit as e:
        assert e.code == 0


def test_erebor_daemon_problem_arms_run_via_cli(tmp_path, monkeypatch):
    """`erebor daemon --config ... --problem ...` must arm the run from problem.toml."""
    import erebor.cli as cli
    from erebor.daemon import Daemon

    cfg = tmp_path / "erebor.toml"
    cfg.write_text(f"sqlite_path = \"stest.db\"\nvector_db = {{ path = \"svs\" }}\n")
    prob = tmp_path / "problem.toml"
    prob.write_text('question = "What is X?"\n')

    called_run = []

    def fake_run(self):
        called_run.append(True)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Daemon, "run", fake_run)
    cli.erebor_main(["daemon", "--config", str(cfg), "--problem", str(prob)])

    assert called_run == [True]
    # the store used by Daemon is at cfg's resolved path
    from erebor.store.db import TaskStore

    store = TaskStore(str(tmp_path / "stest.db"))
    rs = store.get_run()
    assert rs.status == "running"
    assert rs.question == "What is X?"
    # the daemon arms the run; the orchestrator decomposes the question into tasks
    assert store.get_tasks(["proposed"]) == []


def test_erebor_daemon_errors_without_valid_problem(tmp_path, capsys):
    import pytest
    import erebor.cli as cli

    cfg = tmp_path / "erebor.toml"
    cfg.write_text('sqlite_path = "stest.db"\n')

    # 1. Missing --problem flag -> exits 1 with clear error
    with pytest.raises(SystemExit) as exc1:
        cli.erebor_main(["daemon", "--config", str(cfg)])
    assert exc1.value.code == 1
    assert "--problem" in capsys.readouterr().err

    # 2. Bad format problem file -> exits 1 explaining why
    bad = tmp_path / "bad_problem.toml"
    bad.write_text("Not valid TOML at all\n")
    with pytest.raises(SystemExit) as exc2:
        cli.erebor_main(["daemon", "--config", str(cfg), "--problem", str(bad)])
    assert exc2.value.code == 1
    err = capsys.readouterr().err
    assert "Invalid TOML syntax" in err and 'question = "..."' in err


def test_erebor_agent_multi_count_spawns_n_workers(tmp_path, monkeypatch):
    """`erebor agent -n 8 --config ...` spawns 8 worker subprocesses with distinct names and workdirs."""
    import subprocess
    import erebor.cli as cli

    cfg = tmp_path / "agent.toml"
    cfg.write_text('daemon_endpoint = "http://127.0.0.1:8000/mcp"\n')

    spawned_cmds: list[list[str]] = []

    class FakePopen:
        def __init__(self, cmd, *args, **kwargs):
            spawned_cmds.append(list(cmd))

        def poll(self):
            return 0

        def send_signal(self, sig):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    cli.erebor_main(["agent", "-n", "8", "--config", str(cfg), "--workdir", str(tmp_path)])

    assert len(spawned_cmds) == 8
    names = [cmd[cmd.index("--name") + 1] for cmd in spawned_cmds]
    workdirs = [cmd[cmd.index("--workdir") + 1] for cmd in spawned_cmds]
    assert names == [f"agent-{i}" for i in range(1, 9)]
    assert len(set(workdirs)) == 8
    for i, wd in enumerate(workdirs, 1):
        assert wd == str(tmp_path / f"agent-{i}")
        assert (tmp_path / f"agent-{i}").is_dir()


def test_erebor_agent_multi_count_skips_live_agent_slots(tmp_path, monkeypatch):
    """Running a second `erebor agent -n 8` while `agent-1..8` are alive automatically spawns `agent-9..16`."""
    import os
    import subprocess
    import erebor.cli as cli

    cfg = tmp_path / "agent.toml"
    cfg.write_text('daemon_endpoint = "http://127.0.0.1:8000/mcp"\n')

    # Simulate agent-1..8 currently running (using our own live os.getpid()), and agent-9 having a dead PID
    for i in range(1, 9):
        wdir = tmp_path / f"agent-{i}"
        wdir.mkdir()
        (wdir / ".erebor_agent.pid").write_text(f"{os.getpid()}\n")
    dead_dir = tmp_path / "agent-9"
    dead_dir.mkdir()
    (dead_dir / ".erebor_agent.pid").write_text("99999999\n")

    spawned_cmds: list[list[str]] = []

    class FakePopen:
        _next_pid = 50000

        def __init__(self, cmd, *args, **kwargs):
            FakePopen._next_pid += 1
            self.pid = FakePopen._next_pid
            spawned_cmds.append(list(cmd))

        def poll(self):
            return 0

        def send_signal(self, sig):
            pass

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    cli.erebor_main(["agent", "-n", "8", "--config", str(cfg), "--workdir", str(tmp_path)])

    assert len(spawned_cmds) == 8
    names = [cmd[cmd.index("--name") + 1] for cmd in spawned_cmds]
    assert names == [f"agent-{i}" for i in range(9, 17)]
    # Live slots 1..8 still have their original PID files untouched
    for i in range(1, 9):
        assert (tmp_path / f"agent-{i}" / ".erebor_agent.pid").read_text().strip() == str(os.getpid())


def test_orchestrator_accepts_reset_running_flag():
    import erebor.cli as cli

    p = cli._add_orchestrator_args(__import__("argparse").ArgumentParser())
    assert p.parse_args([]).reset_running is False
    assert p.parse_args(["--reset-running"]).reset_running is True


def test_daemon_live_workdirs_filters_by_hostname(monkeypatch):
    import json
    import os
    import socket
    import erebor.cli as cli

    local_host = socket.gethostname()
    fake_agents = [
        {"workdir": "/tmp/local-w", "pid": os.getpid(), "hostname": local_host},
        {"workdir": "/tmp/remote-w", "pid": os.getpid(), "hostname": "other-remote-host"},
    ]
    monkeypatch.setattr(cli, "read_resource_sync", lambda ep, uri: json.dumps(fake_agents))
    live = cli._daemon_live_workdirs("http://127.0.0.1:8000/mcp")
    assert os.path.abspath("/tmp/local-w") in live
    assert os.path.abspath("/tmp/remote-w") not in live


def test_print_usage_handles_none_cost(capsys):
    import erebor.cli as cli

    cli._print_usage(
        {
            "tokens_in": 100,
            "tokens_out": 50,
            "cost": None,
            "by_model": [{"model": "m1", "tokens_in": 100, "tokens_out": 50, "cost": None}],
            "by_daemon": [{"category": "kg", "model": "kg-m", "tokens_in": 40, "tokens_out": 10, "cost": 0.0025, "calls": 2}],
        }
    )
    out = capsys.readouterr().out
    assert "cost=0.0000" in out
    assert "m1: in=100 out=50 cost=0.0000" in out
    assert "daemon/kg (kg-m): in=40 out=10 cost=0.0025 calls=2" in out


