"""Embedded ChromaDB vector store for semantic search over verified task descriptions and results."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import chromadb

from ..config import EmbeddingsConfig
from ..llm import embeddings_client

DEFAULT_CHUNK_CHARS = 3000
DEFAULT_CHUNK_OVERLAP = 300
DEFAULT_MAX_DISTANCE = 0.55


def _line_fence_map(text: str) -> list[tuple[int, int, bool, bool]]:
    """Return `(line_start, line_end, in_fence_after_line, is_blank)` for each line of `text`."""
    entries: list[tuple[int, int, bool, bool]] = []
    fence_tok = ""
    pos = 0
    for line in text.splitlines(keepends=True):
        nxt = pos + len(line)
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            tok = "```" if stripped.startswith("```") else "~~~"
            if not fence_tok:
                fence_tok = tok
            elif fence_tok == tok:
                fence_tok = ""
        entries.append((pos, nxt, bool(fence_tok), not stripped))
        pos = nxt
    return entries


def _choose_split_point(
    line_map: list[tuple[int, int, bool, bool]],
    start: int,
    end: int,
    min_split: int,
) -> int:
    """Pick the latest boundary in `(min_split, end)`, preferring paragraph breaks outside code fences."""
    outside_par = -1
    outside_ln = -1
    any_par = -1
    any_ln = -1
    for _lstart, lend, in_fence, is_blank in line_map:
        if lend <= min_split:
            continue
        if lend >= end:
            break
        any_ln = lend
        if is_blank:
            any_par = lend
        if not in_fence:
            outside_ln = lend
            if is_blank:
                outside_par = lend
    for cand in (outside_par, outside_ln, any_par, any_ln):
        if cand > start:
            return cand
    return end


def chunk_text(text: str, chunk_chars: int = DEFAULT_CHUNK_CHARS, overlap: int = DEFAULT_CHUNK_OVERLAP) -> list[str]:
    """Split long task outputs into overlapping chunks aligned on paragraph/line boundaries outside code fences."""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= chunk_chars:
        return [text]
    line_map = _line_fence_map(text)
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_chars)
        if end < n:
            end = _choose_split_point(line_map, start, end, start + chunk_chars // 2)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


class VectorStore:
    def __init__(
        self,
        path: str | Path,
        embeddings: EmbeddingsConfig | None = None,
        embedder: Any = None,
        chunk_chars: int = DEFAULT_CHUNK_CHARS,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        max_distance: float | None = DEFAULT_MAX_DISTANCE,
        budget: Any = None,
    ) -> None:
        self._lock = threading.RLock()
        self._client = chromadb.PersistentClient(path=str(path))
        self._col = self._client.get_or_create_collection("task_context", metadata={"hnsw:space": "cosine"})
        self._emb = embeddings
        self._ef = embedder or (embeddings_client(embeddings, budget=budget) if embeddings else None)
        self.chunk_chars = int(chunk_chars)
        self.chunk_overlap = int(chunk_overlap)
        self.max_distance = max_distance

    @property
    def enabled(self) -> bool:
        return self._ef is not None

    def _embed(self, text: str) -> list[float]:
        if self._ef is None:
            raise RuntimeError("no embeddings config; cannot embed")
        return self._ef.embed_query(text) if hasattr(self._ef, "embed_query") else self._ef(text)

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        if self._ef is None:
            raise RuntimeError("no embeddings config; cannot embed")
        if hasattr(self._ef, "embed_documents"):
            return list(self._ef.embed_documents(texts))
        return [self._embed(t) for t in texts]

    def upsert(self, chroma_id: str, text: str, metadata: dict[str, Any] | None = None) -> list[float]:
        """Upsert a single document or chunked document set (clearing prior chunks for the same task_id)."""
        chunks = chunk_text(text, chunk_chars=self.chunk_chars, overlap=self.chunk_overlap)
        if not chunks:
            return []
        base_md = dict(metadata or {})
        if len(chunks) == 1:
            vec = self._embed(chunks[0])
            md = {**base_md, "chunk_idx": 0}
            with self._lock:
                self._col.upsert(ids=[chroma_id], documents=[chunks[0]], embeddings=[vec], metadatas=[md])
            return vec
        ids: list[str] = [chroma_id if idx == 0 else f"{chroma_id}#c{idx}" for idx in range(len(chunks))]
        vecs: list[list[float]] = self._embed_batch(chunks)
        metas: list[dict[str, Any]] = [{**base_md, "chunk_idx": idx} for idx in range(len(chunks))]
        with self._lock:
            if "task_id" in base_md:
                try:
                    self._col.delete(where={"task_id": base_md["task_id"]})
                except Exception:  # noqa: BLE001
                    pass
            self._col.upsert(ids=ids, documents=chunks, embeddings=vecs, metadatas=metas)
        return vecs[0]

    def delete(self, chroma_id: str, task_id: int | None = None) -> None:
        with self._lock:
            if task_id is not None:
                try:
                    self._col.delete(where={"task_id": int(task_id)})
                    return
                except Exception:  # noqa: BLE001
                    pass
            self._col.delete(ids=[chroma_id])

    def search(
        self,
        query: str,
        k: int = 5,
        max_distance: float | None = None,
        agent_type: str | None = None,
    ) -> list[dict[str, Any]]:
        eff_max_dist = self.max_distance if max_distance is None else max_distance
        total = self._col.count()
        if total == 0:
            return []
        n_results = min(max(1, int(k)), total)
        where = {"agent_type": agent_type} if agent_type else None
        kwargs: dict[str, Any] = {"n_results": n_results}
        if where:
            kwargs["where"] = where
        if self._ef is not None:
            qvec = self._embed(query)
            res = self._col.query(query_embeddings=[qvec], **kwargs)
        else:
            res = self._col.query(query_texts=[query], **kwargs)
        hits: list[dict[str, Any]] = []
        metas = (res.get("metadatas") or [[]])[0] or []
        ids = (res.get("ids") or [[]])[0] or []
        docs = (res.get("documents") or [[]])[0] or []
        dists = (res.get("distances") or [[]])[0] or []
        for i in range(len(metas)):
            dist = dists[i] if i < len(dists) else None
            if eff_max_dist is not None and dist is not None and float(dist) > eff_max_dist:
                continue
            md = metas[i] or {}
            hits.append(
                {
                    "id": ids[i] if i < len(ids) else None,
                    "task_id": md.get("task_id"),
                    "title": md.get("title"),
                    "agent_type": md.get("agent_type"),
                    "chunk_idx": md.get("chunk_idx", 0),
                    "text": docs[i] if i < len(docs) else "",
                    "distance": dist,
                }
            )
        return hits

    def count(self) -> int:
        with self._lock:
            return self._col.count()

    def close(self) -> None:
        self._client = None