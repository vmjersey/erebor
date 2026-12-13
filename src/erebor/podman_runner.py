"""Run Python code (or agent harness commands) inside a Podman container.

Code produced by the LLM is never executed on the host; it is written to a file and
executed in a container using the configured image + run flags.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .config import PodmanConfig
from .logging import console, get_logger

log = get_logger()


DEFAULT_SANDBOX_FLAGS: tuple[str, ...] = ("--network=none", "--memory=512m", "--cpus=1")

_IMAGE_ERROR_RE = re.compile(
    r"(?:"
    r"short-name\b[^\n]*\bdid not resolve"
    r"|unqualified-search registries"
    r"|resolving\b[^\n]*\busing unqualified-search"
    r"|initializing source"
    r"|unable to copy from source"
    r"|unable to pull"
    r"|error pulling"
    r"|trying to pull"
    r"|pinging container registry"
    r"|manifest unknown"
    r"|image not known"
    r"|no such image"
    r"|failed to find image"
    r"|error getting image"
    r"|unable to find image"
    r"|could not find image"
    r"|image\s+[\"']?[^\s\"']+[\"']?\s+not found"
    r"|pull access denied"
    r"|repository does not exist"
    r"|requested access to the resource is denied"
    r"|authentication required"
    r"|invalid reference format"
    r"|invalid image name"
    r"|error reading image"
    r"|blob unknown"
    r"|layer not known"
    r"|no image found in image index"
    r"|no matching manifest"
    r"|image's architecture\b[^\n]*\bdoes not match"
    r"|executable file\s+[\"']?python[^\s\"']*[\"']?\s+not found"
    r"|python\d*(?:\.\d+)?:\s*not found"
    r")",
    re.IGNORECASE,
)

_PODMAN_RUNTIME_ERROR_RE = re.compile(
    r"(?:"
    r"podman binary not found"
    r"|(?:cannot|unable to) connect to podman"
    r"|error:\s*(?:crun|runc):"
    r"|oci runtime\b"
    r"|conmon\b[^\n]*(?:error|failed)"
    r"|error creating container"
    r"|error mounting"
    r"|error creating (?:overlay|storage|buildah)"
    r"|storage-driver"
    r"|newuidmap|newgidmap"
    r"|rootless\b[^\n]*(?:error|failed|denied)"
    r"|error:\s*(?:statfs|lsetxattr|relabel|unknown flag|invalid argument)"
    r"|error:\s*[^\n]*permission denied[^\n]*(?:/work|/tmp/script\.py|overlay|storage|cgroups|seccomp)"
    r")",
    re.IGNORECASE,
)


class PodmanError(RuntimeError):
    """Raised when Podman fails due to container/runtime/image errors or unrecovered non-zero exit."""

    def __init__(
        self,
        message: str,
        *,
        exit_code: int = -1,
        image: str = "",
        stdout: str = "",
        stderr: str = "",
        is_image_error: bool = False,
        is_infra_error: bool = False,
    ) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.image = image
        self.stdout = stdout
        self.stderr = stderr
        self.is_image_error = is_image_error
        self.is_infra_error = is_infra_error or is_image_error


class PodmanImageError(PodmanError):
    """Raised when Podman fails to resolve, pull, load, or invoke the configured container image."""

    def __init__(
        self,
        message: str,
        *,
        exit_code: int = 125,
        image: str = "",
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        super().__init__(
            message,
            exit_code=exit_code,
            image=image,
            stdout=stdout,
            stderr=stderr,
            is_image_error=True,
            is_infra_error=True,
        )


def is_image_failure(exit_code: int, stderr: str) -> bool:
    """Return True if a non-zero Podman exit indicates an image resolution/pull/missing-runtime failure."""
    if exit_code == 0:
        return False
    err = stderr or ""
    if _IMAGE_ERROR_RE.search(err):
        return True
    if exit_code == 127 and "Traceback (most recent call last)" not in err:
        return True
    return False


def is_podman_failure(exit_code: int, stderr: str) -> bool:
    """Return True if a non-zero exit came from Podman/OCI/image infrastructure rather than user Python code."""
    if exit_code == 0:
        return False
    if is_image_failure(exit_code, stderr):
        return True
    err = stderr or ""
    if exit_code in (-2, 125):
        return True
    if exit_code in (126, 127) and "Traceback (most recent call last)" not in err:
        return True
    return bool(_PODMAN_RUNTIME_ERROR_RE.search(err))


def _format_podman_error(kind: str, image: str, exit_code: int, stderr: str) -> str:
    detail = " ".join((stderr or "").strip().split())
    if len(detail) > 400:
        detail = detail[:400] + "..."
    base = f"{kind} (image={image!r}, exit_code={exit_code})"
    return f"{base}: {detail}" if detail else base


@dataclass
class RunResult:
    exit_code: int
    stdout: str
    stderr: str
    image: str = ""
    is_image_error: bool = False
    is_podman_error: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0

    @property
    def failed(self) -> bool:
        return self.exit_code != 0


class PodmanRunner:
    def __init__(self, config: PodmanConfig) -> None:
        self.config = config

    def _image_for(self, agent_type: str | None) -> str:
        if not self.config.images:
            return "python:3.12-slim"
        img = self.config.images.get(agent_type or "", self.config.images.get("default", "python:3.12-slim"))
        return str(img or "").strip() or "python:3.12-slim"

    def _effective_flags(self) -> list[str]:
        flags = list(self.config.run_flags or [])
        prefixes = {f.split("=", 1)[0] for f in flags}
        for default_flag in DEFAULT_SANDBOX_FLAGS:
            if default_flag.split("=", 1)[0] not in prefixes:
                flags.append(default_flag)
        return flags

    @staticmethod
    def _classify_and_raise(image: str, exit_code: int, stdout: str, stderr: str) -> RunResult:
        """Inspect a completed `podman run` result; raise on image/Podman infrastructure failures."""
        if exit_code != 0:
            if is_image_failure(exit_code, stderr):
                msg = _format_podman_error("Podman image failure", image, exit_code, stderr)
                log.error(msg)
                console(f"  -> {msg}", to_log=False)
                raise PodmanImageError(msg, exit_code=exit_code, image=image, stdout=stdout, stderr=stderr)
            if is_podman_failure(exit_code, stderr):
                msg = _format_podman_error("Podman execution failure", image, exit_code, stderr)
                log.error(msg)
                console(f"  -> {msg}", to_log=False)
                raise PodmanError(
                    msg,
                    exit_code=exit_code,
                    image=image,
                    stdout=stdout,
                    stderr=stderr,
                    is_infra_error=True,
                )
        return RunResult(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            image=image,
            is_image_error=False,
            is_podman_error=False,
        )

    def check_image(self, agent_type: str | None = None) -> None:
        """Verify the configured container image exists locally; raise PodmanImageError/PodmanError on failure."""
        image = self._image_for(agent_type)
        try:
            proc = subprocess.run(["podman", "image", "exists", image], capture_output=True, text=True, timeout=20)
        except FileNotFoundError as exc:
            raise PodmanError(
                _format_podman_error("Podman binary not found", image, -2, "podman binary not found"),
                exit_code=-2,
                image=image,
                stderr="podman binary not found",
                is_infra_error=True,
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise PodmanImageError(
                _format_podman_error("Podman image check timed out", image, -1, "podman image exists timed out"),
                exit_code=-1,
                image=image,
                stderr="podman image exists timed out",
            ) from exc
        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip() or f"image {image!r} does not exist locally"
            raise PodmanImageError(
                _format_podman_error("Podman image failure", image, proc.returncode, stderr),
                exit_code=proc.returncode,
                image=image,
                stdout=proc.stdout,
                stderr=stderr,
            )

    @staticmethod
    def _new_container_name() -> str:
        return f"erebor-{uuid.uuid4().hex[:12]}"

    @staticmethod
    def _force_remove_container(name: str) -> None:
        """Force-kill and remove a container by name (prevents orphan containers after TimeoutExpired/SIGINT)."""
        if not name:
            return
        try:
            subprocess.run(
                ["podman", "rm", "-f", name],
                capture_output=True,
                text=True,
                timeout=15,
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("podman rm -f %s failed: %s", name, exc)

    def run_script(
        self,
        code: str,
        agent_type: str | None = None,
        workdir: str | None = None,
        parent_workdirs: dict[str, str] | None = None,
        timeout: int | None = None,
    ) -> RunResult:
        """Run Python source inside a container; returns stdout/stderr/exit code.

        Raises `PodmanImageError` on image resolution/pull/missing-runtime failures and
        `PodmanError` on Podman/OCI infrastructure failures (including missing binary or
        exit codes 125/126/127). Script-level non-zero exit codes are returned in `RunResult`
        with `failed=True` so the agent can debug in-loop.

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
        image = self._image_for(agent_type)
        timeout = max(1, int(timeout)) if (timeout is not None and int(timeout) > 0) else int(getattr(self.config, "timeout", 120) or 120)
        cname = self._new_container_name()
        try:
            cmd = ["podman", "run", "--rm", "--name", cname]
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
            flags = self._effective_flags()
            if not any(f == "--timeout" or f.startswith("--timeout=") for f in flags):
                flags.append(f"--timeout={timeout + 10}")
            cmd += flags
            cmd += [image, "python", script_target]
            t0 = time.monotonic()
            log.info("podman run %s (name=%s flags=%s workdir=%s timeout=%ss)", image, cname, " ".join(flags), workdir or "-", timeout)
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            elapsed = time.monotonic() - t0
            msg = (
                f"podman run {image} -> exit={proc.returncode} "
                f"(stdout={len(proc.stdout)}B stderr={len(proc.stderr)}B in {elapsed:.1f}s)"
            )
            console(f"  -> {msg}", to_log=False)
            if proc.returncode != 0:
                log.warning(msg)
            else:
                log.info(msg)
            return self._classify_and_raise(image, proc.returncode, proc.stdout, proc.stderr)
        except subprocess.TimeoutExpired:
            self._force_remove_container(cname)
            log.warning("podman run %s (%s) timed out after %ss; force-removed container", image, cname, timeout)
            console(f"  -> podman run {image} timed out ({timeout}s; container killed)", to_log=False)
            return RunResult(-1, "", f"container execution timed out after {timeout}s", image=image)
        except FileNotFoundError as exc:
            log.error("podman binary not found")
            console("  -> podman binary not found", to_log=False)
            raise PodmanError(
                _format_podman_error("Podman binary not found", image, -2, "podman binary not found"),
                exit_code=-2,
                image=image,
                stderr="podman binary not found",
                is_infra_error=True,
            ) from exc
        except BaseException:
            self._force_remove_container(cname)
            raise
        finally:
            tmp.unlink(missing_ok=True)

    def run_container(self, agent_type: str | None = None, args: list[str] | None = None) -> RunResult:
        image = self._image_for(agent_type)
        timeout = int(getattr(self.config, "timeout", 120) or 120)
        cname = self._new_container_name()
        flags = self._effective_flags()
        if not any(f == "--timeout" or f.startswith("--timeout=") for f in flags):
            flags.append(f"--timeout={timeout + 10}")
        cmd = ["podman", "run", "--rm", "--name", cname] + flags + [image] + (args or [])
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            self._force_remove_container(cname)
            log.warning("podman run %s (%s) timed out after %ss; force-removed container", image, cname, timeout)
            return RunResult(-1, "", f"container execution timed out after {timeout}s", image=image)
        except FileNotFoundError as exc:
            log.error("podman binary not found")
            raise PodmanError(
                _format_podman_error("Podman binary not found", image, -2, "podman binary not found"),
                exit_code=-2,
                image=image,
                stderr="podman binary not found",
                is_infra_error=True,
            ) from exc
        except BaseException:
            self._force_remove_container(cname)
            raise
        return self._classify_and_raise(image, proc.returncode, proc.stdout, proc.stderr)

    def available(self) -> bool:
        try:
            proc = subprocess.run(["podman", "info"], capture_output=True, text=True, timeout=20)
            return proc.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False