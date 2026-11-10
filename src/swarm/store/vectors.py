"""Embedded ChromaDB vector store for semantic search over completed task descriptions and results."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import chromadb

from ..config import EmbeddingsConfig
from ..llm import embeddings_client


class VectorStore:
    def __init__(
        self,
        path: str | Path,
        embeddings: EmbeddingsConfig | None = None,
        embedder: Any = None,
    ) -> None:
        self._lock = threading.RLock()
        self._client = chromadb.PersistentClient(path=str(path))
        self._col = self._client.get_or_create_collection("task_context", metadata={"hnsw:space": "cosine"})
        self._emb = embeddings
        self._ef = embedder or (embeddings_client(embeddings) if embeddings else None)

    def _embed(self, text: str) -> list[float]:
        if self._ef is None:
            raise RuntimeError("no embeddings config; cannot embed")
        return self._ef.embed_query(text) if hasattr(self._ef, "embed_query") else self._ef(text)

    def upsert(self, chroma_id: str, text: str, metadata: dict[str, Any] | None = None) -> list[float]:
        vec = self._embed(text)
        md = metadata or {}
        with self._lock:
            self._col.upsert(ids=[chroma_id], documents=[text], embeddings=[vec], metadatas=[md])
        return vec

    def delete(self, chroma_id: str) -> None:
        with self._lock:
            self._col.delete(ids=[chroma_id])

    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        if self._col.count() == 0:
            return []
        if self._ef is not None:
            qvec = self._embed(query)
            res = self._col.query(query_embeddings=[qvec], n_results=k)
        else:
            res = self._col.query(query_texts=[query], n_results=k)
        return [
            {
                "id": (res["ids"][0][i] if res.get("ids") else None),
                "task_id": (res["metadatas"][0][i].get("task_id") if res.get("metadatas") else None),
                "text": (res["documents"][0][i] if res.get("documents") else ""),
                "distance": (res["distances"][0][i] if res.get("distances") else None),
            }
            for i in range(len(res.get("metadatas", [[]])[0] or []))
        ]

    def count(self) -> int:
        with self._lock:
            return self._col.count()

    def close(self) -> None:
        self._client = None