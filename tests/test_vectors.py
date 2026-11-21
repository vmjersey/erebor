from __future__ import annotations

from erebor.store.vectors import VectorStore


class FakeEmbed:
    """Deterministic tiny vector per token count."""

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), float(len(text.split()))]


def test_vector_roundtrip_and_search(tmp_path):
    vs = VectorStore(tmp_path / "vs", embedder=FakeEmbed())
    vs.upsert("task-1", "causal inference in clinical trials", {"task_id": 1})
    vs.upsert("task-2", "synthetic control methods for policy evaluation", {"task_id": 2})

    assert vs.count() == 2

    hits = vs.search("causal clinical trials", k=2)
    assert len(hits) >= 1
    assert any(h.get("task_id") == 1 for h in hits)

    vs.delete("task-1")
    assert vs.count() == 1