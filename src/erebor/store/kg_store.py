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
                new_summary = clean_summary or (existing["summary"] or "")
                new_meta = meta_json if metadata else (existing["metadata_json"] or "{}")
                new_tid = (
                    existing["source_task_id"]
                    if existing["source_task_id"] is not None
                    else (int(source_task_id) if source_task_id is not None else None)
                )
                self._conn.execute(
                    "UPDATE kg_nodes SET name=?, summary=?, metadata_json=?, source_task_id=?, updated_at=? WHERE id=?",
                    (clean_name, new_summary, new_meta, new_tid, now, existing["id"]),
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
        if normalize_entity_name(src_name) == normalize_entity_name(dst_name):
            return None
        src_node = self.upsert_node(src_name, src_kind, source_task_id=source_task_id)
        dst_node = self.upsert_node(dst_name, dst_kind, source_task_id=source_task_id)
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
    ) -> dict[str, Any]:
        """Query verified KG nodes with 1-hop incoming/outgoing typed edges attached."""
        lim = max(1, min(100, int(limit or 25)))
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
