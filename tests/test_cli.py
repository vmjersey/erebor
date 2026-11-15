from __future__ import annotations

import importlib.metadata as m


def test_entry_points_exist():
    eps = m.entry_points(group="console_scripts")
    swarm = {e.name: e.value for e in eps if e.name.startswith("swarm")}
    assert swarm["swarm"] == "swarm.cli:swarm_main"
    assert swarm["swarm-orchestrator"] == "swarm.cli:orchestrator_main"
    assert swarm["swarm-agent"] == "swarm.cli:agent_main"
    # old merged binaries are gone
    assert "swarm-daemon" not in swarm
    assert "swarm-ctl" not in swarm


def test_orchestrator_importable_and_parse():
    import swarm.cli as cli

    assert callable(cli.orchestrator_main)
    try:
        cli.orchestrator_main(["--help"])
    except SystemExit as e:
        assert e.code == 0


def test_subcommand_parse_help(capsys):
    import swarm.cli as cli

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
            cli.swarm_main(args)
        except SystemExit as e:
            assert e.code == 0
        out = capsys.readouterr().out
        assert "usage" in out


def test_daemon_accepts_problem_flag(tmp_path):
    import swarm.cli as cli

    probs = tmp_path / "problem.toml"
    probs.write_text('question = "test question"\n')
    try:
        # --help should win over --problem and exit 0 without connecting
        cli.swarm_main(["daemon", "--problem", str(probs), "--help"])
    except SystemExit as e:
        assert e.code == 0


def test_swarm_daemon_problem_arms_run_via_cli(tmp_path, monkeypatch):
    """`swarm daemon --config ... --problem ...` must arm the run from problem.toml."""
    import swarm.cli as cli
    from swarm.daemon import Daemon

    cfg = tmp_path / "swarm.toml"
    cfg.write_text(f"sqlite_path = \"stest.db\"\nvector_db = {{ path = \"svs\" }}\n")
    prob = tmp_path / "problem.toml"
    prob.write_text('question = "What is X?"\n')

    called_run = []

    def fake_run(self):
        called_run.append(True)

    monkeypatch.setattr(Daemon, "run", fake_run)
    cli.swarm_main(["daemon", "--config", str(cfg), "--problem", str(prob)])

    assert called_run == [True]
    # the store used by Daemon is at cfg's resolved path
    from swarm.store.db import TaskStore

    store = TaskStore(str(tmp_path / "stest.db"))
    rs = store.get_run()
    assert rs.status == "running"
    assert rs.question == "What is X?"
    # the daemon arms the run; the orchestrator decomposes the question into tasks
    assert store.get_tasks(["proposed"]) == []