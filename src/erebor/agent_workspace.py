"""Worker-side workspace staging (MCP artefact sync) and per-task tool deduplication guard."""
from __future__ import annotations

import base64
import hashlib
import os
from pathlib import PurePosixPath
import re
from typing import Any, Iterator

from .client import EreborClient, _loads
from .logging import get_logger

log = get_logger()

MAX_UPLOAD_BYTES = 2 * 1024 * 1024
_SKIP_UPLOAD_FILES = frozenset({"result.md", "last_execute.log", "partial_result.md"})
_MAX_FETCH_ARXIV_PER_PAPER = 3


def iter_staged_files(stage_dir: str) -> Iterator[tuple[str, str]]:
    """Yield sorted `(rel_posix_path, abs_path)` pairs inside `stage_dir`, skipping dotfiles and `_parents`."""
    for root, dirs, files in os.walk(stage_dir):
        dirs[:] = sorted(d for d in dirs if d != "_parents" and not d.startswith("."))
        for fn in sorted(files):
            if fn.startswith("."):
                continue
            fp = os.path.join(root, fn)
            rel = os.path.relpath(fp, stage_dir).replace(os.sep, "/")
            yield rel, fp


class WorkspaceStager:
    """Syncs prior and parent artefacts between daemon MCP and a local worker staging directory."""

    def __init__(self, base_workdir: str) -> None:
        self.base_workdir = base_workdir

    async def download_artefact(self, c: EreborClient, task_id: int, name: str, dest_dir: str) -> bool:
        """Fetch a single artefact over MCP and write it into `dest_dir` preserving safe subpaths."""
        raw = str(name or "").replace("\\", "/").strip().lstrip("/")
        parts = [p for p in PurePosixPath(raw).parts if p not in ("", ".", "..", "/")]
        if not parts:
            return False
        rel_name = "/".join(parts)
        try:
            resp = _loads(await c.tool("get_artefact", task_id=int(task_id), name=rel_name)) or {}
        except Exception as exc:  # noqa: BLE001
            log.debug("download_artefact(%s, %s) failed: %s", task_id, rel_name, exc)
            return False
        if not resp.get("ok"):
            return False
        dest = os.path.join(dest_dir, *parts)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        enc = str(resp.get("encoding") or "utf-8").lower()
        content = resp.get("content") or ""
        try:
            if enc == "base64":
                with open(dest, "wb") as fh:
                    fh.write(base64.b64decode(content.encode("ascii")))
            else:
                with open(dest, "w", encoding="utf-8") as fh:
                    fh.write(str(content))
            return True
        except Exception as exc:  # noqa: BLE001
            log.debug("download_artefact write(%s) failed: %s", dest, exc)
            return False

    async def stage(
        self, c: EreborClient, tid: int, claimed: dict[str, Any]
    ) -> tuple[str, dict[str, str], dict[str, float]]:
        """Create local staging dir for task `tid`, download prior + parent artefacts, and snapshot mtimes."""
        stage_root = os.path.join(self.base_workdir, "staged", f"task-{tid}")
        os.makedirs(stage_root, exist_ok=True)

        for aname in claimed.get("prior_artefacts") or []:
            await self.download_artefact(c, tid, str(aname), stage_root)

        initial_mtimes: dict[str, float] = {}
        try:
            for rel, fp in iter_staged_files(stage_root):
                initial_mtimes[rel] = os.path.getmtime(fp)
        except OSError as exc:
            log.debug("stage_workspace mtime snapshot failed: %s", exc)

        local_parent_dirs: dict[str, str] = {}
        parents_root = os.path.join(stage_root, "_parents")
        for pid_str, pnames in (claimed.get("parent_artefacts") or {}).items():
            if not pnames:
                continue
            pdir = os.path.join(parents_root, f"task-{pid_str}")
            downloaded = 0
            for pname in pnames:
                if await self.download_artefact(c, int(pid_str), str(pname), pdir):
                    downloaded += 1
            if downloaded > 0:
                local_parent_dirs[str(pid_str)] = os.path.abspath(pdir)

        return os.path.abspath(stage_root), local_parent_dirs, initial_mtimes

    async def upload_modified(
        self, c: EreborClient, tid: int, stage_dir: str, initial_mtimes: dict[str, float]
    ) -> None:
        """Upload newly created or modified files from `stage_dir` back to the daemon over MCP."""
        try:
            found = [(rel, fp) for rel, fp in iter_staged_files(stage_dir) if rel not in _SKIP_UPLOAD_FILES]
        except OSError as exc:
            log.debug("upload_staged_artefacts walk failed: %s", exc)
            return

        for rel, fp in found:
            if not os.path.isfile(fp):
                continue
            try:
                mtime = os.path.getmtime(fp)
                if rel in initial_mtimes and mtime <= initial_mtimes[rel]:
                    continue
                if os.path.getsize(fp) > MAX_UPLOAD_BYTES:
                    continue
                with open(fp, "rb") as f:
                    raw = f.read()
            except OSError:
                continue
            ext = os.path.splitext(rel)[1].lower()
            kind = (
                "image" if ext in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")
                else "code" if ext in (".py", ".sh", ".js", ".ts")
                else "markdown" if ext == ".md"
                else "text"
            )
            try:
                text = raw.decode("utf-8")
                await c.tool("save_artefact", task_id=tid, name=rel, content=text, kind=kind, encoding="utf-8")
            except UnicodeDecodeError:
                b64 = base64.b64encode(raw).decode("ascii")
                await c.tool("save_artefact", task_id=tid, name=rel, content=b64, kind=kind, encoding="base64")
            except Exception as exc:  # noqa: BLE001
                log.debug("upload_staged_artefacts(%s) failed: %s", rel, exc)


class ToolDedupGuard:
    """Blocks redundant identical tool calls within a single task run to prevent LLM loops."""

    def __init__(self) -> None:
        self.seen_queries: set[tuple[str, str]] = set()
        self.seen_writes: set[tuple[str, str]] = set()
        self.seen_reads: set[tuple[str, str]] = set()
        self.seen_execs: set[tuple[str, str]] = set()
        self._dup_write_counts: dict[str, int] = {}
        self.consecutive_blocked: int = 0
        self.last_blocked: bool = False

    def reset(self) -> None:
        self.seen_queries.clear()
        self.seen_writes.clear()
        self.seen_reads.clear()
        self.seen_execs.clear()
        self._dup_write_counts.clear()
        self.consecutive_blocked = 0
        self.last_blocked = False

    def check_and_record(self, tid: int, name: str, args: dict[str, Any]) -> str | None:
        """Return a guard message if the call is a duplicate/capped, else record it and return None."""
        msg: str | None = None
        if name == "write":
            msg = self._check_write(tid, args)
        elif name == "read":
            msg = self._check_read(tid, args)
        elif name == "execute":
            msg = self._check_execute(tid, args)
        elif name in ("web_search", "arxiv_search"):
            msg = self._check_search(tid, name, args)
        elif name == "fetch_arxiv":
            msg = self._check_fetch_arxiv(tid, args)
        elif name == "query_graph":
            msg = self._check_query_graph(tid, args)
        elif name == "search_context":
            msg = self._check_search_context(tid, args)
        self.last_blocked = msg is not None
        if msg is not None:
            self.consecutive_blocked += 1
        else:
            self.consecutive_blocked = 0
        return msg

    def _check_write(self, tid: int, args: dict[str, Any]) -> str | None:
        w_path = str(args.get("path") or args.get("filename") or "").strip()
        if not w_path:
            return None
        w_content = str(args.get("content") or "")
        w_hash = hashlib.sha256(w_content.encode("utf-8", errors="replace")).hexdigest()[:16]
        key = (w_path, w_hash)
        if key in self.seen_writes:
            cnt = self._dup_write_counts.get(w_path, 0) + 1
            self._dup_write_counts[w_path] = cnt
            log.info("task #%s [dup_guard] blocked duplicate write(%s) (#%d)", tid, w_path, cnt)
            if cnt >= 2:
                return (
                    f"REPEATED NO-OP WRITE ({w_path}, attempt #{cnt}): you tried to write identical bytes "
                    "without changing any line. Do NOT create v2/v3 copies or repeat this call — inspect the "
                    "failing stderr line, make an actual edit to the logic, or report the counterexample/failure "
                    "and finalize now."
                )
            return (
                f"ALREADY WRITTEN ({w_path}): you already wrote these exact file contents in this task. "
                "Do NOT rewrite the same file again — run `execute` (if available), make a genuine edit, "
                "or finalize your deliverable now."
            )
        self._dup_write_counts.pop(w_path, None)
        self.seen_writes.add(key)
        self.seen_reads = {k for k in self.seen_reads if k[0] != w_path}
        self.seen_execs.clear()
        return None

    def _check_execute(self, tid: int, args: dict[str, Any]) -> str | None:
        code = str(args.get("code") or "").strip()
        lang = str(args.get("language") or "python").strip().lower()
        if code:
            code_hash = hashlib.sha256(code.encode("utf-8", errors="replace")).hexdigest()[:16]
            key = (lang, code_hash)
            if key in self.seen_execs:
                log.info("task #%s [dup_guard] blocked duplicate execute(%s, %d chars)", tid, lang, len(code))
                return (
                    "ALREADY EXECUTED: you already ran this exact code in this task and no workspace files "
                    "changed since. Use the output already in context, modify the existing file via `write` "
                    "(do not create numbered v2/v3 copies), or if the check falsified your formula, report the "
                    "counterexample and finalize now."
                )
            self.seen_execs.add(key)
        self.seen_reads.clear()
        return None

    def _check_read(self, tid: int, args: dict[str, Any]) -> str | None:
        r_path = str(args.get("path") or args.get("filename") or "").strip()
        if not r_path:
            return None
        r_range = f"{args.get('start_line', '')}:{args.get('end_line', '')}:{args.get('max_chars', '')}"
        key = (r_path, r_range)
        if key in self.seen_reads:
            log.info("task #%s [dup_guard] blocked duplicate read(%s)", tid, r_path)
            return (
                f"ALREADY READ ({r_path}): you already read this exact file/range and it has not changed. "
                "Use the contents already in context and proceed to your next step."
            )
        self.seen_reads.add(key)
        return None

    def _check_search(self, tid: int, name: str, args: dict[str, Any]) -> str | None:
        norm_q = " ".join(str(args.get("query", "")).lower().split())
        if not norm_q:
            return None
        if (name, norm_q) in self.seen_queries:
            log.info("task #%s [dup_guard] blocked duplicate %s(%s)", tid, name, norm_q[:80])
            return (
                f"ALREADY SEARCHED ({name}): you already ran this exact query in this task. "
                "Use `fetch_arxiv` if you need full paper equations/theorems, try a distinct query, "
                "or synthesize from the results already returned."
            )
        self.seen_queries.add((name, norm_q))
        return None

    def _check_fetch_arxiv(self, tid: int, args: dict[str, Any]) -> str | None:
        raw_id = str(args.get("arxiv_id", "")).strip().lower()
        norm_id = re.sub(r"v\d+$", "", re.sub(r"^arxiv:\s*", "", raw_id)).strip()
        if not norm_id:
            return None
        norm_q = " ".join(str(args.get("query", "")).lower().split())
        key = ("fetch_arxiv", f"{norm_id}|{norm_q}")
        if key in self.seen_queries:
            log.info("task #%s [dup_guard] blocked duplicate fetch_arxiv(%s, %s)", tid, norm_id, norm_q[:60])
            return (
                f"ALREADY FETCHED (fetch_arxiv {norm_id}): you already fetched this paper with this query. "
                "Use a more specific `query` (e.g. 'Theorem 1') or synthesize from the excerpt already returned."
            )
        prior_for_id = sum(
            1 for tname, qval in self.seen_queries
            if tname == "fetch_arxiv" and qval.startswith(f"{norm_id}|")
        )
        if prior_for_id >= _MAX_FETCH_ARXIV_PER_PAPER:
            log.info("task #%s [dup_guard] blocked excess fetch_arxiv(%s) (%d/%d)", tid, norm_id, prior_for_id, _MAX_FETCH_ARXIV_PER_PAPER)
            return (
                f"FETCH CAP REACHED (fetch_arxiv {norm_id}): you have already fetched {prior_for_id} excerpts "
                "from this paper in this task. Do not fetch it again — synthesize your answer from the "
                "excerpts already returned."
            )
        self.seen_queries.add(key)
        return None

    def _check_query_graph(self, tid: int, args: dict[str, Any]) -> str | None:
        norm_q = " ".join(str(args.get("query", "")).lower().split())
        norm_k = str(args.get("kind") or "").strip().lower()
        gkey = ("query_graph", f"{norm_k}|{norm_q}")
        if gkey in self.seen_queries:
            log.info("task #%s [dup_guard] blocked duplicate query_graph(%s, %s)", tid, norm_k, norm_q[:60])
            return (
                "ALREADY QUERIED (query_graph): you already ran this exact knowledge graph query in this task. "
                "Use a different `query`/`kind` or synthesize from the canonical entities already returned."
            )
        self.seen_queries.add(gkey)
        return None

    def _check_search_context(self, tid: int, args: dict[str, Any]) -> str | None:
        norm_q = " ".join(str(args.get("query", "")).lower().split())
        if not norm_q:
            return None
        norm_at = str(args.get("agent_type") or "").strip().lower()
        skey = ("search_context", f"{norm_at}|{norm_q}")
        if skey in self.seen_queries:
            log.info("task #%s [dup_guard] blocked duplicate search_context(%s)", tid, norm_q[:80])
            return (
                "ALREADY SEARCHED (search_context): you already ran this exact context search in this task. "
                "Synthesize from the verified context already returned or proceed with your implementation."
            )
        self.seen_queries.add(skey)
        return None
