"""App logger and JSONL audit log for every task state change."""
from __future__ import annotations

import json
import logging
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path


def console(msg: str) -> None:
    """Unconditional terminal progress line (stderr), never suppressed by log levels."""
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", file=sys.stderr, flush=True)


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
    logger = logging.getLogger("swarm")
    logger.setLevel(level.upper())
    formatter = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")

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
    return logging.getLogger("swarm")