"""SQLite-backed Research Knowledge Graph repository (verified entities & typed relations)."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import sqlite3
import threading
from typing import Any

from .kg import normalize_entity_name, normalize_node_kind, normalize_relation


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _placeholders(count: int) -> str:
    return ",".join("?" * count)


def _merge_summaries(existing_summary: str, incoming_summary: str, max_len: int = 300) -> str:
    """Preserve an existing canonical summary instead of clobbering it with later task snippets."""
    old = " ".join((existing_summary or "").split())
    inc = " ".join((incoming_summary or "").split())
    if not old:
        return inc[:max_len]
    if not inc:
        return old[:max_len]
    if inc.lower() in old.lower():
        return old[:max_len]
    if old.lower() in inc.lower():
        return inc[:max_len]
    sep = " | "
    room = max_len - len(old) - len(sep)
    if room >= 30:
        return f"{old}{sep}{inc[:room].rstrip()}"
    return old[:max_len]


class KnowledgeGraphStore:
    """Thread-safe repository for verified Knowledge Graph nodes and typed edges."""

    def __init__(self, conn: sqlite3.Connection, lock: threading.RLock) -> None:
        self._conn = conn
        self._lock = lock

    def upsert_node(
        self,
        name: str,
        kind: str,
        summary: str = "",
        metadata: dict[str, Any] | None = None,
        source_task_id: int | None = None,
    ) -> dict[str, Any]:
        clean_name = " ".join(str(name or "").split())[:120]
        if not clean_name:
            raise ValueError("kg node name cannot be empty")
        norm_kind = normalize_node_kind(kind)
        norm_name = normalize_entity_name(clean_name, kind=norm_kind)
        clean_summary = " ".join(str(summary or "").split())[:300]
        now = _now_iso()
        meta_json = json.dumps(metadata or {}, default=str)

        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM kg_nodes WHERE norm_name=? AND kind=?",
                (norm_name, norm_kind),
            ).fetchone()
            if existing:
                new_name = (existing["name"] or "").strip() or clean_name
                new_summary = _merge_summaries(existing["summary"] or "", clean_summary, max_len=300)
                new_meta = meta_json if metadata else (existing["metadata_json"] or "{}")
                new_tid = (
                    existing["source_task_id"]
                    if existing["source_task_id"] is not None
                    else (int(source_task_id) if source_task_id is not None else None)
                )
                self._conn.execute(
                    "UPDATE kg_nodes SET name=?, summary=?, metadata_json=?, source_task_id=?, updated_at=? WHERE id=?",
                    (new_name, new_summary, new_meta, new_tid, now, existing["id"]),
                )
                self._conn.commit()
                node_id = int(existing["id"])
            else:
                cur = self._conn.execute(
                    "INSERT INTO kg_nodes(name, norm_name, kind, summary, metadata_json, source_task_id, created_at, updated_at) "
                    "VALUES(?,?,?,?,?,?,?,?)",
                    (clean_name, norm_name, norm_kind, clean_summary, meta_json, source_task_id, now, now),
                )
                self._conn.commit()
                node_id = int(cur.lastrowid)
            row = self._conn.execute("SELECT * FROM kg_nodes WHERE id=?", (node_id,)).fetchone()
        return self._row_to_node(row)

    def upsert_edge(
        self,
        src_name: str,
        src_kind: str,
        relation: str,
        dst_name: str,
        dst_kind: str,
        detail: str = "",
        source_task_id: int | None = None,
    ) -> dict[str, Any] | None:
        if not src_name.strip() or not dst_name.strip():
            return None
        s_kind = normalize_node_kind(src_kind)
        d_kind = normalize_node_kind(dst_kind)
        if s_kind == d_kind and normalize_entity_name(src_name, kind=s_kind) == normalize_entity_name(dst_name, kind=d_kind):
            return None
        src_node = self.upsert_node(src_name, s_kind, source_task_id=source_task_id)
        dst_node = self.upsert_node(dst_name, d_kind, source_task_id=source_task_id)
        norm_rel = normalize_relation(relation)
        clean_detail = " ".join(str(detail or "").split())[:180]
        now = _now_iso()

        with self._lock:
            existing = self._conn.execute(
                "SELECT id, detail FROM kg_edges WHERE src_id=? AND relation=? AND dst_id=?",
                (src_node["id"], norm_rel, dst_node["id"]),
            ).fetchone()
            if existing:
                if clean_detail and not existing["detail"]:
                    self._conn.execute("UPDATE kg_edges SET detail=? WHERE id=?", (clean_detail, existing["id"]))
                    self._conn.commit()
                edge_id = int(existing["id"])
            else:
                cur = self._conn.execute(
                    "INSERT INTO kg_edges(src_id, relation, dst_id, detail, source_task_id, created_at) VALUES(?,?,?,?,?,?)",
                    (src_node["id"], norm_rel, dst_node["id"], clean_detail, source_task_id, now),
                )
                self._conn.commit()
                edge_id = int(cur.lastrowid)
        return {
            "id": edge_id,
            "src_id": src_node["id"],
            "src": src_node["name"],
            "src_kind": src_node["kind"],
            "relation": norm_rel,
            "dst_id": dst_node["id"],
            "dst": dst_node["name"],
            "dst_kind": dst_node["kind"],
            "detail": clean_detail,
            "source_task_id": source_task_id,
        }

    def ingest_payload(self, task_id: int, payload: dict[str, Any]) -> dict[str, int]:
        """Upsert extracted nodes & edges for a verified task; returns counts."""
        n_nodes = 0
        n_edges = 0
        for raw in (payload or {}).get("nodes") or []:
            try:
                self.upsert_node(
                    raw.get("name", ""),
                    raw.get("kind", "Symbol"),
                    summary=raw.get("summary", ""),
                    metadata=raw.get("metadata"),
                    source_task_id=task_id,
                )
                n_nodes += 1
            except Exception:  # noqa: BLE001
                continue
        for raw in (payload or {}).get("edges") or []:
            try:
                edge = self.upsert_edge(
                    raw.get("src", ""),
                    raw.get("src_kind", "Symbol"),
                    raw.get("relation", "DEFINES"),
                    raw.get("dst", ""),
                    raw.get("dst_kind", "Symbol"),
                    detail=raw.get("detail", ""),
                    source_task_id=task_id,
                )
                if edge is not None:
                    n_edges += 1
            except Exception:  # noqa: BLE001
                continue
        return {"nodes": n_nodes, "edges": n_edges}

    def delete_for_task(self, task_id: int) -> None:
        """Remove KG edges/nodes sourced solely from `task_id` (used on requeue/fail)."""
        tid = int(task_id)
        with self._lock:
            self._conn.execute("DELETE FROM kg_edges WHERE source_task_id=?", (tid,))
            self._conn.execute(
                "DELETE FROM kg_nodes WHERE source_task_id=? "
                "AND id NOT IN (SELECT src_id FROM kg_edges UNION SELECT dst_id FROM kg_edges)",
                (tid,),
            )
            self._conn.commit()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            n_nodes = int(self._conn.execute("SELECT COUNT(*) FROM kg_nodes").fetchone()[0])
            n_edges = int(self._conn.execute("SELECT COUNT(*) FROM kg_edges").fetchone()[0])
            rows = self._conn.execute("SELECT kind, COUNT(*) AS cnt FROM kg_nodes GROUP BY kind").fetchall()
            rel_rows = self._conn.execute("SELECT relation, COUNT(*) AS cnt FROM kg_edges GROUP BY relation").fetchall()
        by_kind = {str(r["kind"]): int(r["cnt"]) for r in rows}
        by_relation = {str(r["relation"]): int(r["cnt"]) for r in rel_rows}
        return {"nodes": n_nodes, "edges": n_edges, "by_kind": by_kind, "by_relation": by_relation}

    def list_canonical_nodes(
        self,
        limit: int = 50,
        *,
        exclude_kinds: tuple[str, ...] = ("Experiment",),
    ) -> list[dict[str, Any]]:
        """Return top KG nodes ordered by degree then recency for entity reuse during extraction.

        Excludes `Experiment` nodes by default so distinct tasks do not collapse their runs
        into a single generic experiment node (e.g., `Verification run`).
        """
        lim = max(1, min(200, int(limit or 50)))
        excluded = {k.strip().lower() for k in exclude_kinds if k and k.strip()}
        with self._lock:
            deg_map = self._degree_map()
            rows = self._conn.execute("SELECT id, name, kind, updated_at FROM kg_nodes").fetchall()
        items = [
            {
                "id": int(r["id"]),
                "name": str(r["name"] or ""),
                "kind": str(r["kind"] or ""),
                "degree": deg_map.get(int(r["id"]), 0),
                "updated_at": str(r["updated_at"] or ""),
            }
            for r in rows
            if str(r["kind"] or "").strip().lower() not in excluded
        ]
        items.sort(key=lambda x: (x["updated_at"], x["id"]), reverse=True)
        items.sort(key=lambda x: x["degree"], reverse=True)
        return items[:lim]

    @staticmethod
    def _build_query_filter(query: str, kind: str, task_id: int | None) -> tuple[str, list[Any], str, list[str]]:
        clauses: list[str] = []
        params: list[Any] = []
        if (kind or "").strip():
            clauses.append("LOWER(kind) = ?")
            params.append(kind.strip().lower())
        if task_id is not None:
            clauses.append("source_task_id = ?")
            params.append(int(task_id))
        q_clean = (query or "").strip().lower()
        tokens = [tok for tok in q_clean.split() if len(tok) >= 2][:10] if q_clean else []
        if q_clean and not tokens:
            tokens = [q_clean]
        if tokens:
            or_clauses = []
            for tok in tokens:
                like = f"%{tok}%"
                or_clauses.append("(LOWER(name) LIKE ? OR LOWER(summary) LIKE ? OR LOWER(metadata_json) LIKE ?)")
                params.extend([like, like, like])
            clauses.append("(" + " OR ".join(or_clauses) + ")")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        return where, params, q_clean, tokens

    @staticmethod
    def _rank_nodes(nodes: list[dict[str, Any]], q_clean: str, tokens: list[str], limit: int) -> list[dict[str, Any]]:
        def _score(node: dict[str, Any]) -> tuple[int, str, int]:
            name_low = (node.get("name") or "").lower()
            summ_low = (node.get("summary") or "").lower()
            meta_low = str(node.get("metadata") or "").lower()
            score = 6 if q_clean in name_low else 0
            for tok in tokens:
                if tok in name_low:
                    score += 3
                elif tok in summ_low or tok in meta_low:
                    score += 1
            return (score, str(node.get("updated_at") or ""), int(node.get("id") or 0))

        nodes.sort(key=_score, reverse=True)
        return nodes[:limit]

    def _attach_1hop_edges(self, nodes: list[dict[str, Any]]) -> None:
        node_ids = [n["id"] for n in nodes]
        out_map: dict[int, list[dict[str, Any]]] = {nid: [] for nid in node_ids}
        in_map: dict[int, list[dict[str, Any]]] = {nid: [] for nid in node_ids}
        if node_ids:
            marks = _placeholders(len(node_ids))
            edge_rows = self._conn.execute(
                f"SELECT e.id, e.src_id, e.relation, e.dst_id, e.detail, e.source_task_id, "
                f"s.name AS src_name, s.kind AS src_kind, d.name AS dst_name, d.kind AS dst_kind "
                f"FROM kg_edges e "
                f"JOIN kg_nodes s ON s.id = e.src_id "
                f"JOIN kg_nodes d ON d.id = e.dst_id "
                f"WHERE e.src_id IN ({marks}) OR e.dst_id IN ({marks}) "
                f"ORDER BY e.id DESC LIMIT 200",
                (*node_ids, *node_ids),
            ).fetchall()
            for er in edge_rows:
                sid, did = int(er["src_id"]), int(er["dst_id"])
                if sid in out_map:
                    out_map[sid].append(
                        {
                            "relation": er["relation"],
                            "target": er["dst_name"],
                            "target_kind": er["dst_kind"],
                            "detail": er["detail"] or "",
                            "task_id": er["source_task_id"],
                        }
                    )
                if did in in_map:
                    in_map[did].append(
                        {
                            "relation": er["relation"],
                            "source": er["src_name"],
                            "source_kind": er["src_kind"],
                            "detail": er["detail"] or "",
                            "task_id": er["source_task_id"],
                        }
                    )
        for node in nodes:
            node["outgoing"] = out_map.get(node["id"], [])
            node["incoming"] = in_map.get(node["id"], [])

    def _fetch_matching_triple_edges(
        self,
        *,
        query: str = "",
        src_kind: str = "",
        relation: str = "",
        dst_kind: str = "",
        kind: str = "",
        task_id: int | None = None,
        limit: int = 600,
    ) -> list[sqlite3.Row]:
        """Fetch directed edges matching optional `(src_kind) --[relation]--> (dst_kind)` and text filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if (src_kind or "").strip():
            clauses.append("LOWER(s.kind) = ?")
            params.append(src_kind.strip().lower())
        if (relation or "").strip():
            clauses.append("UPPER(e.relation) = ?")
            params.append(normalize_relation(relation))
        if (dst_kind or "").strip():
            clauses.append("LOWER(d.kind) = ?")
            params.append(dst_kind.strip().lower())
        if (kind or "").strip():
            kl = kind.strip().lower()
            clauses.append("(LOWER(s.kind) = ? OR LOWER(d.kind) = ?)")
            params.extend([kl, kl])
        if task_id is not None:
            clauses.append("e.source_task_id = ?")
            params.append(int(task_id))
        q_clean = (query or "").strip().lower()
        tokens = [tok for tok in q_clean.split() if len(tok) >= 2][:10] if q_clean else []
        if q_clean and not tokens:
            tokens = [q_clean]
        if tokens:
            or_clauses = []
            for tok in tokens:
                like = f"%{tok}%"
                or_clauses.append(
                    "(LOWER(s.name) LIKE ? OR LOWER(s.summary) LIKE ? "
                    "OR LOWER(d.name) LIKE ? OR LOWER(d.summary) LIKE ? "
                    "OR LOWER(e.detail) LIKE ?)"
                )
                params.extend([like, like, like, like, like])
            clauses.append("(" + " OR ".join(or_clauses) + ")")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        return self._conn.execute(
            f"SELECT e.id, e.src_id, e.relation, e.dst_id, e.detail, e.source_task_id, "
            f"s.name AS src_name, s.kind AS src_kind, d.name AS dst_name, d.kind AS dst_kind "
            f"FROM kg_edges e "
            f"JOIN kg_nodes s ON s.id = e.src_id "
            f"JOIN kg_nodes d ON d.id = e.dst_id "
            f"{where} "
            f"ORDER BY e.id DESC LIMIT ?",
            (*params, int(limit)),
        ).fetchall()

    def _attach_2hop_bridges(self, nodes: list[dict[str, Any]], max_per_node: int = 12) -> None:
        """Attach compact 2-hop neighbor links to each node, prioritizing cross-task bridges."""
        if not nodes:
            return
        seed_ids = [int(n["id"]) for n in nodes]
        marks = _placeholders(len(seed_ids))
        hop1_rows = self._conn.execute(
            f"SELECT e.src_id, e.relation, e.dst_id, e.source_task_id, "
            f"s.name AS src_name, s.kind AS src_kind, d.name AS dst_name, d.kind AS dst_kind "
            f"FROM kg_edges e "
            f"JOIN kg_nodes s ON s.id = e.src_id "
            f"JOIN kg_nodes d ON d.id = e.dst_id "
            f"WHERE e.src_id IN ({marks}) OR e.dst_id IN ({marks}) "
            f"LIMIT 400",
            (*seed_ids, *seed_ids),
        ).fetchall()
        seed_set = set(seed_ids)
        mid_ids: set[int] = set()
        # seed_id -> list of (mid_id, mid_label, rel1, dir1, tid1)
        hop1_map: dict[int, list[tuple[int, str, str, str, int | None]]] = {sid: [] for sid in seed_ids}
        for r in hop1_rows:
            s_id, d_id = int(r["src_id"]), int(r["dst_id"])
            if s_id in seed_set and d_id not in seed_set:
                mid_ids.add(d_id)
                hop1_map[s_id].append((d_id, f"{r['dst_kind']}:{r['dst_name']}", r["relation"], "-->", r["source_task_id"]))
            if d_id in seed_set and s_id not in seed_set:
                mid_ids.add(s_id)
                hop1_map[d_id].append((s_id, f"{r['src_kind']}:{r['src_name']}", r["relation"], "<--", r["source_task_id"]))
        if not mid_ids:
            for n in nodes:
                n["two_hop"] = []
            return
        mid_list = list(mid_ids)[:200]
        m_marks = _placeholders(len(mid_list))
        hop2_rows = self._conn.execute(
            f"SELECT e.src_id, e.relation, e.dst_id, e.source_task_id, "
            f"s.name AS src_name, s.kind AS src_kind, d.name AS dst_name, d.kind AS dst_kind "
            f"FROM kg_edges e "
            f"JOIN kg_nodes s ON s.id = e.src_id "
            f"JOIN kg_nodes d ON d.id = e.dst_id "
            f"WHERE e.src_id IN ({m_marks}) OR e.dst_id IN ({m_marks}) "
            f"LIMIT 600",
            (*mid_list, *mid_list),
        ).fetchall()
        mid_adj: dict[int, list[tuple[int, str, str, str, int | None]]] = {mid: [] for mid in mid_list}
        for r in hop2_rows:
            s_id, d_id = int(r["src_id"]), int(r["dst_id"])
            if s_id in mid_adj:
                mid_adj[s_id].append((d_id, f"{r['dst_kind']}:{r['dst_name']}", r["relation"], "-->", r["source_task_id"]))
            if d_id in mid_adj:
                mid_adj[d_id].append((s_id, f"{r['src_kind']}:{r['src_name']}", r["relation"], "<--", r["source_task_id"]))

        for n in nodes:
            sid = int(n["id"])
            seed_tid = n.get("source_task_id")
            candidates: list[tuple[int, dict[str, Any]]] = []
            seen_targets: set[tuple[int, int]] = set()
            for mid_id, mid_label, rel1, dir1, tid1 in hop1_map.get(sid, []):
                for end_id, end_label, rel2, dir2, tid2 in mid_adj.get(mid_id, []):
                    if end_id == sid or (mid_id, end_id) in seen_targets:
                        continue
                    seen_targets.add((mid_id, end_id))
                    cross_task = int(
                        bool(tid1 is not None and tid2 is not None and tid1 != tid2)
                        or bool(seed_tid is not None and tid2 is not None and seed_tid != tid2)
                    )
                    candidates.append(
                        (
                            cross_task,
                            {
                                "via": mid_label,
                                "target": end_label,
                                "path": f"{dir1}[{rel1}] {mid_label} {dir2}[{rel2}] {end_label}",
                                "cross_task": bool(cross_task),
                                "task_ids": sorted({t for t in (tid1, tid2) if t is not None}),
                            },
                        )
                    )
            candidates.sort(key=lambda x: x[0], reverse=True)
            n["two_hop"] = [item for _, item in candidates[:max_per_node]]

    def query(
        self,
        query: str = "",
        kind: str = "",
        task_id: int | None = None,
        limit: int = 25,
        *,
        src_kind: str = "",
        relation: str = "",
        dst_kind: str = "",
        hops: int = 1,
    ) -> dict[str, Any]:
        """Query verified KG nodes with 1-hop (and optional 2-hop) typed edges attached."""
        lim = max(1, min(100, int(limit or 25)))
        hop_depth = max(1, min(2, int(hops or 1)))
        has_triple = bool((src_kind or "").strip() or (relation or "").strip() or (dst_kind or "").strip())
        if has_triple:
            with self._lock:
                edge_rows = self._fetch_matching_triple_edges(
                    query=query,
                    src_kind=src_kind,
                    relation=relation,
                    dst_kind=dst_kind,
                    kind=kind,
                    task_id=task_id,
                    limit=400,
                )
                part_ids: list[int] = []
                seen_ids: set[int] = set()
                for er in edge_rows:
                    for nid in (int(er["src_id"]), int(er["dst_id"])):
                        if nid not in seen_ids:
                            seen_ids.add(nid)
                            part_ids.append(nid)
                if not part_ids:
                    return {"stats": self.stats(), "count": 0, "nodes": []}
                marks = _placeholders(len(part_ids))
                node_rows = self._conn.execute(
                    f"SELECT * FROM kg_nodes WHERE id IN ({marks}) ORDER BY updated_at DESC, id DESC",
                    tuple(part_ids),
                ).fetchall()
                nodes = [self._row_to_node(r) for r in node_rows]
                q_clean = (query or "").strip().lower()
                tokens = [tok for tok in q_clean.split() if len(tok) >= 2][:10] if q_clean else []
                if q_clean and not tokens:
                    tokens = [q_clean]
                if tokens:
                    nodes = self._rank_nodes(nodes, q_clean, tokens, lim)
                else:
                    nodes = nodes[:lim]
                kept_ids = {n["id"] for n in nodes}
                out_map: dict[int, list[dict[str, Any]]] = {nid: [] for nid in kept_ids}
                in_map: dict[int, list[dict[str, Any]]] = {nid: [] for nid in kept_ids}
                for er in edge_rows:
                    sid, did = int(er["src_id"]), int(er["dst_id"])
                    if sid in out_map:
                        out_map[sid].append(
                            {
                                "relation": er["relation"],
                                "target": er["dst_name"],
                                "target_kind": er["dst_kind"],
                                "detail": er["detail"] or "",
                                "task_id": er["source_task_id"],
                            }
                        )
                    if did in in_map:
                        in_map[did].append(
                            {
                                "relation": er["relation"],
                                "source": er["src_name"],
                                "source_kind": er["src_kind"],
                                "detail": er["detail"] or "",
                                "task_id": er["source_task_id"],
                            }
                        )
                for node in nodes:
                    node["outgoing"] = out_map.get(node["id"], [])
                    node["incoming"] = in_map.get(node["id"], [])
                if hop_depth >= 2:
                    self._attach_2hop_bridges(nodes)
            return {"stats": self.stats(), "count": len(nodes), "nodes": nodes}

        where, params, q_clean, tokens = self._build_query_filter(query, kind, task_id)
        with self._lock:
            fetch_lim = max(lim * 4, 100) if tokens else lim
            node_rows = self._conn.execute(
                f"SELECT * FROM kg_nodes {where} ORDER BY updated_at DESC, id DESC LIMIT ?",
                (*params, fetch_lim),
            ).fetchall()
            nodes = [self._row_to_node(r) for r in node_rows]
            if tokens:
                nodes = self._rank_nodes(nodes, q_clean, tokens, lim)
            self._attach_1hop_edges(nodes)
            if hop_depth >= 2:
                self._attach_2hop_bridges(nodes)
        return {"stats": self.stats(), "count": len(nodes), "nodes": nodes}

    def _degree_map(self) -> dict[int, int]:
        rows = self._conn.execute(
            "SELECT id, COUNT(*) AS deg FROM ("
            "  SELECT src_id AS id FROM kg_edges UNION ALL SELECT dst_id AS id FROM kg_edges"
            ") GROUP BY id"
        ).fetchall()
        return {int(r["id"]): int(r["deg"]) for r in rows}

    def _expand_1hop_neighbors(
        self,
        node_map: dict[int, dict[str, Any]],
        deg_map: dict[int, int],
        limit: int,
    ) -> None:
        if not node_map or len(node_map) >= limit:
            return
        seed_ids = list(node_map.keys())
        marks = _placeholders(len(seed_ids))
        nb_rows = self._conn.execute(
            f"SELECT DISTINCT CASE WHEN src_id IN ({marks}) THEN dst_id ELSE src_id END AS nid "
            f"FROM kg_edges WHERE src_id IN ({marks}) OR dst_id IN ({marks})",
            (*seed_ids, *seed_ids, *seed_ids),
        ).fetchall()
        missing = [int(r["nid"]) for r in nb_rows if int(r["nid"]) not in node_map]
        missing.sort(key=lambda nid: -deg_map.get(nid, 0))
        missing = missing[: max(0, limit - len(node_map))]
        if not missing:
            return
        marks_missing = _placeholders(len(missing))
        for nr in self._conn.execute(f"SELECT * FROM kg_nodes WHERE id IN ({marks_missing})", tuple(missing)).fetchall():
            node = self._row_to_node(nr)
            node_map[node["id"]] = node

    def _fetch_induced_edges(self, node_ids: list[int]) -> list[dict[str, Any]]:
        if not node_ids:
            return []
        marks = _placeholders(len(node_ids))
        rows = self._conn.execute(
            f"SELECT id, src_id, relation, dst_id, detail, source_task_id "
            f"FROM kg_edges WHERE src_id IN ({marks}) AND dst_id IN ({marks}) "
            f"ORDER BY id DESC LIMIT 600",
            (*node_ids, *node_ids),
        ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "src_id": int(r["src_id"]),
                "dst_id": int(r["dst_id"]),
                "relation": r["relation"],
                "detail": r["detail"] or "",
                "source_task_id": r["source_task_id"],
            }
            for r in rows
        ]

    def get_graph(
        self,
        query: str = "",
        kind: str = "",
        limit: int = 140,
        *,
        src_kind: str = "",
        relation: str = "",
        dst_kind: str = "",
    ) -> dict[str, Any]:
        """Return a graph payload (`nodes`, `edges`, `stats`) sized for interactive visualization."""
        lim = max(1, min(300, int(limit or 140)))
        has_triple = bool((src_kind or "").strip() or (relation or "").strip() or (dst_kind or "").strip())
        if has_triple:
            with self._lock:
                edge_rows = self._fetch_matching_triple_edges(
                    query=query,
                    src_kind=src_kind,
                    relation=relation,
                    dst_kind=dst_kind,
                    kind=kind,
                    limit=600,
                )
                part_ids = list({int(er["src_id"]) for er in edge_rows} | {int(er["dst_id"]) for er in edge_rows})
                if not part_ids:
                    return {"stats": self.stats(), "nodes": [], "edges": []}
                deg_map: dict[int, int] = {}
                for er in edge_rows:
                    sid, did = int(er["src_id"]), int(er["dst_id"])
                    deg_map[sid] = deg_map.get(sid, 0) + 1
                    deg_map[did] = deg_map.get(did, 0) + 1
                marks = _placeholders(len(part_ids))
                node_rows = self._conn.execute(
                    f"SELECT * FROM kg_nodes WHERE id IN ({marks})",
                    tuple(part_ids),
                ).fetchall()
                nodes_all = [self._row_to_node(r) for r in node_rows]
                nodes_all.sort(key=lambda x: (-deg_map.get(x["id"], 0), -x["id"]))
                node_map = {n["id"]: n for n in nodes_all[:lim]}
                edges = [
                    {
                        "id": int(r["id"]),
                        "src_id": int(r["src_id"]),
                        "dst_id": int(r["dst_id"]),
                        "relation": r["relation"],
                        "detail": r["detail"] or "",
                        "source_task_id": r["source_task_id"],
                    }
                    for r in edge_rows
                    if int(r["src_id"]) in node_map and int(r["dst_id"]) in node_map
                ]
            nodes_out = [{**n, "degree": deg_map.get(n["id"], 0)} for n in node_map.values()]
            nodes_out.sort(key=lambda x: (-x["degree"], -x["id"]))
            return {"stats": self.stats(), "nodes": nodes_out, "edges": edges}

        clauses: list[str] = []
        params: list[Any] = []
        if (kind or "").strip():
            clauses.append("LOWER(n.kind) = ?")
            params.append(kind.strip().lower())
        q_clean = (query or "").strip().lower()
        if q_clean:
            for tok in [t for t in q_clean.split() if t][:6]:
                like = f"%{tok}%"
                clauses.append("(LOWER(n.name) LIKE ? OR LOWER(n.summary) LIKE ?)")
                params.extend([like, like])
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""

        with self._lock:
            deg_map = self._degree_map()
            seed_rows = self._conn.execute(
                f"SELECT n.* FROM kg_nodes n {where} ORDER BY n.updated_at DESC, n.id DESC",
                tuple(params),
            ).fetchall()
            seed_nodes = [self._row_to_node(r) for r in seed_rows]
            seed_nodes.sort(key=lambda x: (-deg_map.get(x["id"], 0), -x["id"]))
            node_map = {n["id"]: n for n in seed_nodes[:lim]}
            if clauses:
                self._expand_1hop_neighbors(node_map, deg_map, lim)
            edges = self._fetch_induced_edges(list(node_map.keys()))

        nodes_out = [{**n, "degree": deg_map.get(n["id"], 0)} for n in node_map.values()]
        nodes_out.sort(key=lambda x: (-x["degree"], -x["id"]))
        return {"stats": self.stats(), "nodes": nodes_out, "edges": edges}

    def find_paths(
        self,
        source: str,
        target: str,
        *,
        max_hops: int = 4,
        limit: int = 8,
    ) -> dict[str, Any]:
        """Find shortest undirected multi-hop paths between two concepts/symbols/theorems in the KG."""
        from collections import deque

        src_q = (source or "").strip().lower()
        dst_q = (target or "").strip().lower()
        if not src_q or not dst_q:
            return {"source": source, "target": target, "count": 0, "paths": []}
        max_h = max(1, min(5, int(max_hops or 4)))
        lim = max(1, min(20, int(limit or 8)))

        with self._lock:
            node_rows = self._conn.execute("SELECT id, name, kind, summary, source_task_id FROM kg_nodes").fetchall()
            edge_rows = self._conn.execute("SELECT src_id, dst_id, relation, detail, source_task_id FROM kg_edges").fetchall()

        nodes_by_id: dict[int, dict[str, Any]] = {
            int(r["id"]): {
                "id": int(r["id"]),
                "name": r["name"],
                "kind": r["kind"],
                "summary": r["summary"] or "",
                "task_id": r["source_task_id"],
            }
            for r in node_rows
        }

        def _match_nodes(q: str) -> list[int]:
            toks = [t for t in q.split() if len(t) >= 2] or [q]
            scored: list[tuple[int, int]] = []
            for nid, n in nodes_by_id.items():
                nl = n["name"].lower()
                sl = n["summary"].lower()
                sc = 10 if q == nl else (6 if q in nl else 0)
                for tok in toks:
                    if tok in nl:
                        sc += 3
                    elif tok in sl:
                        sc += 1
                if sc > 0:
                    scored.append((sc, nid))
            scored.sort(key=lambda x: (-x[0], x[1]))
            return [nid for _, nid in scored[:12]]

        src_ids = _match_nodes(src_q)
        dst_ids = set(_match_nodes(dst_q))
        if not src_ids or not dst_ids:
            return {"source": source, "target": target, "count": 0, "paths": []}

        # Build undirected adjacency keeping directed edge metadata
        adj: dict[int, list[tuple[int, str, str, str, int | None]]] = {}
        for er in edge_rows:
            s_id, d_id = int(er["src_id"]), int(er["dst_id"])
            rel = str(er["relation"] or "")
            det = str(er["detail"] or "")
            tid = er["source_task_id"]
            adj.setdefault(s_id, []).append((d_id, rel, "-->", det, tid))
            adj.setdefault(d_id, []).append((s_id, rel, "<--", det, tid))

        def _lbl(nid: int) -> str:
            n = nodes_by_id[nid]
            return f"{n['kind']}:{n['name']}"

        paths_out: list[dict[str, Any]] = []
        seen_sigs: set[tuple[int, ...]] = set()
        # BFS from all source matches simultaneously
        queue: deque[tuple[int, list[int], list[dict[str, Any]]]] = deque()
        for sid in src_ids:
            queue.append((sid, [sid], []))

        visited_depth: dict[int, int] = {sid: 0 for sid in src_ids}
        while queue and len(paths_out) < lim:
            curr, node_path, step_path = queue.popleft()
            depth = len(step_path)
            if depth > 0 and curr in dst_ids:
                sig = tuple(node_path)
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    chain_parts = [_lbl(node_path[0])]
                    for st in step_path:
                        arrow = f"--[{st['relation']}]-->" if st["direction"] == "-->" else f"<--[{st['relation']}]--"
                        chain_parts.append(f"{arrow} {st['to']}")
                    paths_out.append(
                        {
                            "hops": depth,
                            "chain": " ".join(chain_parts),
                            "task_ids": sorted({st["task_id"] for st in step_path if st["task_id"] is not None}),
                            "steps": step_path,
                        }
                    )
                continue
            if depth >= max_h:
                continue
            for nxt, rel, direction, det, tid in adj.get(curr, []):
                if nxt in node_path:
                    continue
                prev_d = visited_depth.get(nxt)
                if prev_d is not None and prev_d < depth + 1 and nxt not in dst_ids:
                    continue
                visited_depth[nxt] = depth + 1
                step = {
                    "from": _lbl(curr),
                    "relation": rel,
                    "direction": direction,
                    "to": _lbl(nxt),
                    "detail": det[:100],
                    "task_id": tid,
                }
                queue.append((nxt, node_path + [nxt], step_path + [step]))

        return {"source": source, "target": target, "count": len(paths_out), "paths": paths_out}

    def cross_task_bridges(self, limit: int = 12, *, max_hops: int = 2) -> dict[str, Any]:
        """Compute deterministic cross-task bridges (up to `max_hops`), contradiction chains, and theory-vs-empirical links."""
        lim = max(1, min(30, int(limit or 12)))
        eff_hops = max(1, min(5, int(max_hops or 2)))
        with self._lock:
            node_rows = self._conn.execute("SELECT id, name, kind, summary, source_task_id FROM kg_nodes").fetchall()
            edge_rows = self._conn.execute("SELECT src_id, dst_id, relation, detail, source_task_id FROM kg_edges").fetchall()

        if not node_rows or not edge_rows:
            return {"shared_bridges": [], "contradiction_chains": [], "theory_vs_empirical": {}}

        nodes: dict[int, dict[str, Any]] = {
            int(r["id"]): {
                "id": int(r["id"]),
                "name": r["name"],
                "kind": r["kind"],
                "summary": r["summary"] or "",
                "task_id": r["source_task_id"],
            }
            for r in node_rows
        }
        # Undirected incident edges per node: (neighbor_id, relation, direction, detail, task_id)
        inc: dict[int, list[tuple[int, str, str, str, int | None]]] = {}
        contradicts_edges: list[tuple[int, int, str, int | None]] = []
        for er in edge_rows:
            s_id, d_id = int(er["src_id"]), int(er["dst_id"])
            if s_id not in nodes or d_id not in nodes:
                continue
            rel = str(er["relation"] or "").upper()
            det = str(er["detail"] or "")
            tid = er["source_task_id"]
            inc.setdefault(s_id, []).append((d_id, rel, "-->", det, tid))
            inc.setdefault(d_id, []).append((s_id, rel, "<--", det, tid))
            if rel == "CONTRADICTS":
                contradicts_edges.append((s_id, d_id, det, tid))

        # 1. Shared-Symbol / Shared-Assumption cross-task bridges
        bridge_candidates: list[tuple[int, int, dict[str, Any]]] = []
        for nid, n in nodes.items():
            if n["kind"] not in ("Symbol", "Assumption"):
                continue
            edges_n = inc.get(nid, [])
            task_ids = {tid for _, _, _, _, tid in edges_n if tid is not None}
            # Distinct non-symbol neighbors (Theorems, Algorithms, Experiments)
            linked: list[str] = []
            seen_nb: set[int] = set()
            for nb_id, rel, _dir, _det, tid in edges_n:
                if nb_id in seen_nb:
                    continue
                nb = nodes[nb_id]
                if nb["kind"] in ("Theorem", "Algorithm", "Experiment"):
                    seen_nb.add(nb_id)
                    tag = f"[#{tid}]" if tid is not None else ""
                    linked.append(f"{nb['kind']}:{nb['name']}({rel}{tag})")
            if len(task_ids) >= 2 and len(linked) >= 2:
                bridge_candidates.append(
                    (
                        len(task_ids),
                        len(linked),
                        {
                            "hub": f"{n['kind']}:{n['name']}",
                            "summary": n["summary"][:100],
                            "task_count": len(task_ids),
                            "linked": linked[:6],
                        },
                    )
                )
        bridge_candidates.sort(key=lambda x: (-x[0], -x[1]))
        shared_bridges = [item for _, _, item in bridge_candidates[:lim]]

        # 2. Contradiction propagation chains (X --CONTRADICTS--> Y --/<- Z)
        contra_chains: list[dict[str, Any]] = []
        seen_c: set[tuple[int, int, int]] = set()
        for x_id, y_id, det, c_tid in contradicts_edges:
            for z_id, z_rel, z_dir, _z_det, z_tid in inc.get(y_id, []):
                if z_id == x_id or z_rel == "CONTRADICTS":
                    continue
                if z_rel not in ("ASSUMES", "PROVES", "IMPLEMENTS", "BENCHMARKS", "USES_SYMBOL"):
                    continue
                key = (x_id, y_id, z_id)
                if key in seen_c:
                    continue
                seen_c.add(key)
                x_n, y_n, z_n = nodes[x_id], nodes[y_id], nodes[z_id]
                arrow2 = f"--[{z_rel}]-->" if z_dir == "-->" else f"<--[{z_rel}]--"
                contra_chains.append(
                    {
                        "chain": (
                            f"{x_n['kind']}:{x_n['name']} --[CONTRADICTS]--> "
                            f"{y_n['kind']}:{y_n['name']} {arrow2} {z_n['kind']}:{z_n['name']}"
                        ),
                        "detail": det[:100],
                        "task_ids": sorted({t for t in (c_tid, z_tid) if t is not None}),
                    }
                )
                if len(contra_chains) >= lim:
                    break
            if len(contra_chains) >= lim:
                break

        # 3. Theory-to-Experiment coverage (Algorithms/Theorems with PROVES/ASSUMES vs BENCHMARKS)
        both_proved_and_bench: list[str] = []
        theory_only: list[str] = []
        empirical_only: list[str] = []
        for nid, n in nodes.items():
            if n["kind"] not in ("Theorem", "Algorithm"):
                continue
            rels = {rel for _, rel, _, _, _ in inc.get(nid, [])}
            has_theory = bool(rels & {"PROVES", "ASSUMES", "DEFINES"})
            has_bench = "BENCHMARKS" in rels
            label = f"{n['kind']}:{n['name']}"
            if has_theory and has_bench:
                both_proved_and_bench.append(label)
            elif has_theory:
                theory_only.append(label)
            elif has_bench:
                empirical_only.append(label)

        return {
            "max_hops": eff_hops,
            "shared_bridges": shared_bridges,
            "contradiction_chains": contra_chains,
            "theory_vs_empirical": {
                "both_count": len(both_proved_and_bench),
                "theory_only_count": len(theory_only),
                "empirical_only_count": len(empirical_only),
                "both_examples": both_proved_and_bench[:8],
                "theory_only_examples": theory_only[:8],
            },
        }

    @staticmethod
    def _row_to_node(row: sqlite3.Row) -> dict[str, Any]:
        try:
            meta = json.loads(row["metadata_json"] or "{}")
        except (TypeError, ValueError):
            meta = {}
        return {
            "id": int(row["id"]),
            "name": row["name"],
            "kind": row["kind"],
            "summary": row["summary"] or "",
            "metadata": meta,
            "source_task_id": row["source_task_id"],
            "created_at": row["created_at"] or "",
            "updated_at": row["updated_at"] or "",
        }
