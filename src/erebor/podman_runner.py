"""Run Python code (or agent harness commands) inside a Podman container.

Code produced by the LLM is never executed on the host; it is written to a file and
executed in a container using the configured image + run flags.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .config import PodmanConfig
from .logging import console, get_logger

log = get_logger()


DEFAULT_SANDBOX_FLAGS: tuple[str, ...] = ("--network=none", "--memory=512m", "--cpus=1")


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

    def _effective_flags(self) -> list[str]:
        flags = list(self.config.run_flags or [])
        prefixes = {f.split("=", 1)[0] for f in flags}
        for default_flag in DEFAULT_SANDBOX_FLAGS:
            if default_flag.split("=", 1)[0] not in prefixes:
                flags.append(default_flag)
        return flags

    def run_script(
        self,
        code: str,
        agent_type: str | None = None,
        workdir: str | None = None,
        parent_workdirs: dict[str, str] | None = None,
    ) -> RunResult:
        """Run Python source inside a container; returns stdout/stderr/exit code.

        When `workdir` is provided, it is bind-mounted at `/work` (with `-w /work`) so scripts can
        read/write task artefacts alongside the mounted script at `/tmp/script.py`.
        Any `parent_workdirs` (`{parent_id: host_dir}`) are mounted read-only at
        `/work/parents/task-<parent_id>` so downstream `code` tasks can import parent modules
        or read parent datasets directly.
        """
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
            fh.write(code)
            tmp = Path(fh.name)
        os.chmod(tmp, 0o644)
        try:
            cmd = ["podman", "run", "--rm"]
            if workdir:
                wpath = Path(workdir).resolve()
                wpath.mkdir(parents=True, exist_ok=True)
                cmd += ["-v", f"{wpath}:/work:z", "-w", "/work", "-v", f"{tmp}:/tmp/script.py:ro,z"]
                script_target = "/tmp/script.py"
            else:
                cmd += ["-v", f"{tmp}:/work/script.py:ro,z", "-w", "/work"]
                script_target = "/work/script.py"
            for pid, pdir in sorted((parent_workdirs or {}).items()):
                ppath = Path(pdir).resolve()
                if ppath.is_dir():
                    cmd += ["-v", f"{ppath}:/work/parents/task-{pid}:ro,z"]
            image = self._image_for(agent_type)
            flags = self._effective_flags()
            cmd += flags
            cmd += [image, "python", script_target]
            timeout = int(getattr(self.config, "timeout", 120) or 120)
            t0 = time.monotonic()
            log.info("podman run %s (flags=%s workdir=%s timeout=%ss)", image, " ".join(flags), workdir or "-", timeout)
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            elapsed = time.monotonic() - t0
            msg = (
                f"podman run {image} -> exit={proc.returncode} "
                f"(stdout={len(proc.stdout)}B stderr={len(proc.stderr)}B in {elapsed:.1f}s)"
            )
            console(f"  -> {msg}", to_log=False)
            log.info(msg)
            return RunResult(proc.returncode, proc.stdout, proc.stderr)
        except subprocess.TimeoutExpired:
            timeout = int(getattr(self.config, "timeout", 120) or 120)
            log.warning("podman run %s timed out after %ss", self._image_for(agent_type), timeout)
            console(f"  -> podman run {self._image_for(agent_type)} timed out ({timeout}s)", to_log=False)
            return RunResult(-1, "", f"container execution timed out after {timeout}s")
        except FileNotFoundError:
            log.error("podman binary not found")
            console("  -> podman binary not found", to_log=False)
            return RunResult(-2, "", "podman binary not found")
        finally:
            tmp.unlink(missing_ok=True)

    def run_container(self, agent_type: str | None = None, args: list[str] | None = None) -> RunResult:
        cmd = ["podman", "run", "--rm"] + self._effective_flags() + [self._image_for(agent_type)] + (args or [])
        timeout = int(getattr(self.config, "timeout", 120) or 120)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return RunResult(proc.returncode, proc.stdout, proc.stderr)

    def available(self) -> bool:
        try:
            subprocess.run(["podman", "info"], capture_output=True, text=True, timeout=20)
            return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False