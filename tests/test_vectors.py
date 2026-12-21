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


def test_vector_chunking_metadata_filter_and_distance_cutoff(tmp_path):
    vs = VectorStore(tmp_path / "vs", embedder=FakeEmbed())
    long_doc = "\n\n".join(f"Section {i}: " + ("word " * 120) for i in range(6))
    vs.upsert("task-10", long_doc, {"task_id": 10, "agent_type": "code", "title": "Benchmark"})
    vs.upsert("task-11", "Short survey result", {"task_id": 11, "agent_type": "research", "title": "Survey"})

    # Long document was split into multiple chunks
    assert vs.count() > 2

    code_hits = vs.search("Section 1 benchmark", k=5, agent_type="code", max_distance=None)
    assert code_hits and all(h["agent_type"] == "code" and h["task_id"] == 10 for h in code_hits)

    # Deleting by task_id removes all chunks belonging to that task
    vs.delete("task-10", task_id=10)
    assert vs.count() == 1
    assert vs.enabled is True
    vs_disabled = VectorStore(tmp_path / "vs2")
    assert vs_disabled.enabled is False


def test_vector_defaults_and_fence_aware_chunking():
    from erebor.config import EreborConfig
    from erebor.store.vectors import (
        DEFAULT_CHUNK_CHARS,
        DEFAULT_CHUNK_OVERLAP,
        DEFAULT_MAX_DISTANCE,
        chunk_text,
    )

    cfg = EreborConfig()
    assert DEFAULT_CHUNK_CHARS == cfg.vector_chunk_chars == 3000
    assert DEFAULT_CHUNK_OVERLAP == cfg.vector_chunk_overlap == 300
    assert DEFAULT_MAX_DISTANCE == cfg.vector_max_distance == 0.55

    doc = (
        "Intro paragraph.\n\n"
        + ("Context background line.\n" * 6)
        + "\n```python\n"
        + "\n".join(f"line_{i} = {i}" for i in range(12))
        + "\n```\n\n"
        + "Closing summary paragraph.\n"
    )
    chunks = chunk_text(doc, chunk_chars=260, overlap=30)
    assert len(chunks) >= 2
    assert all(c.count("```") % 2 == 0 for c in chunks)
