"""Run Python code (or agent harness commands) inside a Podman container.

Code produced by the LLM is never executed on the host; it is written to a file and
executed in a container using the configured image + run flags.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .config import PodmanConfig


@dataclass
class RunResult:
    exit_code: int
    stdout: str
    stderr: str


class PodmanRunner:
    def __init__(self, config: PodmanConfig) -> None:
        self.config = config

    def _image_for(self, agent_type: str | None) -> str:
        if not self.config.images:
            return "python:3.12-slim"
        return self.config.images.get(agent_type or "", self.config.images.get("default", "python:3.12-slim"))

    def run_script(self, code: str, agent_type: str | None = None) -> RunResult:
        """Run Python source inside a container; returns stdout/stderr/exit code."""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
            fh.write(code)
            tmp = Path(fh.name)
        os.chmod(tmp, 0o644)
        try:
            cmd = ["podman", "run", "--rm", "-v", f"{tmp}:/work/script.py:z"]
            cmd += self.config.run_flags
            cmd += [self._image_for(agent_type), "python", "/work/script.py"]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            return RunResult(proc.returncode, proc.stdout, proc.stderr)
        except subprocess.TimeoutExpired:
            return RunResult(-1, "", "container execution timed out")
        except FileNotFoundError:
            return RunResult(-2, "", "podman binary not found")
        finally:
            tmp.unlink(missing_ok=True)

    def run_container(self, agent_type: str | None = None, args: list[str] | None = None) -> RunResult:
        cmd = ["podman", "run", "--rm"] + self.config.run_flags + [self._image_for(agent_type)] + (args or [])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return RunResult(proc.returncode, proc.stdout, proc.stderr)

    def available(self) -> bool:
        try:
            subprocess.run(["podman", "info"], capture_output=True, text=True, timeout=20)
            return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False