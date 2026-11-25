"""App logger and JSONL audit log for every task state change."""
from __future__ import annotations

import json
import logging
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

# The log file the current process writes its console() lines to. Set up by setup_logging();
# None before/without configuration means console() only goes to the terminal.
_LOG_FILE: Path | None = None
_lock = threading.Lock()


def console(msg: str, to_log: bool = True) -> None:
    """Unconditional terminal progress line (stderr), never suppressed by log levels.

    Uses local time (matching Python logging timestamps) and optionally mirrors into
    the process's configured log file. Pass `to_log=False` when the caller already logs
    the same event via `get_logger()` to avoid duplicate lines in the log file.
    """
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, file=sys.stderr, flush=True)
    if to_log and _LOG_FILE is not None:
        try:
            with _lock:
                with open(_LOG_FILE, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
        except OSError:  # never let a log write take the process down
            pass


class AuditLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, actor: str, task_id: int | None, from_state: str | None, to_state: str | None, detail: str = "") -> None:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "actor": actor,
            "task_id": task_id,
            "from": from_state,
            "to": to_state,
            "detail": detail,
        }
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")


def setup_logging(file: str | None, level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("erebor")
    logger.setLevel(level.upper())
    formatter = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    global _LOG_FILE
    if file:
        if not Path(file).is_absolute():
            file = str(Path.cwd() / file)
        _LOG_FILE = Path(file)

    if logger.handlers:
        return logger

    # Always mirror logs to the terminal (stderr) so CLI runs aren't silent.
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    logger.addHandler(stream)

    if file:
        Path(file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(file, encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger("erebor")