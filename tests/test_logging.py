from __future__ import annotations

import sys
from contextlib import redirect_stderr
from io import StringIO

from erebor.cli import default_log_file
from erebor.logging import setup_logging


def test_console_mirrored_into_configured_log_file(tmp_path):
    log_path = tmp_path / "daemon.log"
    setup_logging(str(log_path), "INFO")

    err = StringIO()
    with redirect_stderr(err):
        from erebor.logging import console

        console("hello progress")

    text = log_path.read_text(encoding="utf-8")
    assert "hello progress" in text
    # still on stderr with the [HH:MM:SS] prefix
    assert "hello progress" in err.getvalue()
    assert any(line.startswith("[") for line in err.getvalue().splitlines())


def test_console_without_setup_is_stderr_only(tmp_path):
    # Reset the module-level target first so no stale file is configured.
    import erebor.logging as m

    m._LOG_FILE = None
    target = tmp_path / "should_not_exist.log"
    assert not target.exists()

    err = StringIO()
    with redirect_stderr(err):
        m.console("early line")

    assert "early line" in err.getvalue()
    assert not target.exists()


def test_default_log_file_naming():
    assert default_log_file("daemon") == "daemon.log"
    assert default_log_file("orchestrator") == "orchestrator.log"
    agent = default_log_file("agent", "alice", "a1b2c3d4e5f6")
    assert agent == "agent-alice-a1b2c3d4.log"
    # two agents in the same directory don't collide (distinct uids)
    assert default_log_file("agent", "alice", "11111111") != default_log_file("agent", "alice", "22222222")