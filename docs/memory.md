# Verified Semantic Memory & Research Knowledge Graph

Erebor maintains two complementary long-term memory stores inside the daemon, both governed by a strict **verified-only discipline**:

1. **ChromaDB Semantic Vector Store (`search_context`)** — paragraph-aligned semantic retrieval over verified task deliverables.
2. **SQLite Research Knowledge Graph (`query_graph`)** — structured, typed graph of canonical symbols, theorems, algorithms, assumptions, experiments, citations, and their 1-hop relations.

Unverified drafts, failed attempts, and rejected submissions **never** enter either store. If a previously verified task is later requeued or failed (via the orchestrator or the dashboard **Requeue Task** button), its ChromaDB chunks and task-sourced KG edges/orphaned nodes are automatically deleted.

---

## 1. Semantic Memory (`src/erebor/store/vectors.py`)

### Configuration (`erebor.toml`)
```toml
[vector_db]
path = "./vector_store"
chunk_chars = 1500
chunk_overlap = 200
max_distance = 0.75

[embeddings]
api_key = ""            # falls back to [llm].api_key when empty
base_url = "https://api.openai.com/v1"
model_name = "text-embedding-3-small"
timeout = 60
```

### How Indexing & Search Work
- **Chunking:** On `verify_task`, the deliverable (`title + description + result`) is split into overlapping chunks (`chunk_chars=1500`, `chunk_overlap=200`) aligned on `\n\n` paragraph or `\n` line boundaries.
- **Metadata:** Each chunk stores `task_id`, `title`, `agent_type`, and `chunk_idx` in the `task_context` ChromaDB collection (`hnsw:space = "cosine"`).
- **Filtering:** Agents and the dashboard (`/memory`) can filter by `agent_type` (e.g. `code`, `planner`, `research`) and tune `max_distance` (lower cosine distance = higher similarity).
- **Failure tolerance:** If embedding fails (e.g., transient API error or no API key), verification still succeeds and a warning is logged.

---

## 2. Research Knowledge Graph (`src/erebor/store/kg.py` & `db.py`)

### Ontology

| Entity `kind` | What It Captures |
| --- | --- |
| `Symbol` | Canonical mathematical variable, operator, or notation + its exact definition/domain |
| `Theorem` | Formal theorem, lemma, proposition, or bound expression |
| `Algorithm` | Proposed or baseline algorithm/mechanism name and summary |
| `Assumption` | Explicit hypothesis, filtration/causality rule, or regularity condition |
| `Experiment` | Benchmark, ablation, or counterexample search setup and metrics |
| `Citation` | Canonical literature reference (`Author (Year) arXiv:XXXX.XXXXX`) |

**Typed Relations (`kg_edges.relation`):**
`DEFINES`, `USES_SYMBOL`, `ASSUMES`, `PROVES`, `IMPLEMENTS`, `BENCHMARKS`, `CITES`, `CONTRADICTS`.

### Extraction & Provenance
- On `verify_task`, the daemon runs a single `temperature=0.0` structured JSON extraction call via `erebor.toml`'s `[llm]` (up to 12 canonical nodes and 15 edges per task).
- If no daemon `[llm].api_key` is configured (or the LLM call fails), `extract_kg_from_task` falls back to deterministic regex extraction of `arXiv:` citations.
- **Canonical normalization & provenance preservation:** Entities are deduplicated by `(norm_name, kind)` using canonical normalization: `Citation` nodes deduplicate by `arxiv:<id>` (stripping `vN`) or `doi:<id>`, `Symbol` nodes unify Greek Unicode / LaTeX / ASCII aliases (`α` / `\alpha` / `alpha`, `ρ_t` / `rho_t`), and concept names unify CamelCase / snake_case / spacing. When a later verified task references an already-defined entity, `upsert_kg_node` refreshes empty summaries while **preserving the original defining `source_task_id`**, preventing a later task's requeue from accidentally deleting an earlier task's canonical symbol.

### Ranked OR-Matching, Relational Triples & Multi-Hop Discovery (`query_graph`, `find_kg_paths`, `kg_cross_task_bridges`)
- `query_kg(query, kind, limit, src_kind, relation, dst_kind, hops=1)` tokenizes `query` on whitespace and performs **ranked OR-matching** across `name`, `summary`, and `metadata_json`, with optional **directional triple filtering** (`(src_kind) --[relation]--> (dst_kind)`) and **2-hop neighborhood attachment** (`hops=2`, prioritizing cross-task bridges).
- `find_kg_paths(source, target, max_hops=4, limit=8)` runs undirected BFS over `kg_edges` to discover multi-hop connecting chains between any two concepts, symbols, theorems, or algorithms.
- `kg_cross_task_bridges(limit=12)` deterministically extracts 2-hop cross-task shared-symbol/shared-assumption bridges, contradiction propagation chains (`X --[CONTRADICTS]--> Y --/<- Z`), and theory-vs-empirical coverage (used by both the Paper Author's Stage 0 KG Structural Brief and the Orchestrator's periodic cross-pollination).
- Worker harnesses format `query_graph` responses compactly (capping edges per node to 6 with `(+N more)` summaries and breaking cleanly on node boundaries within 4,000 chars) so hub nodes never truncate mid-JSON.

---

## 3. Who Queries Memory?

| Consumer | How It Uses Memory |
| --- | --- |
| **Worker Agents** | `query_graph` and `search_context` are universally available to every role (and prompted via `prior_context_check`) to keep notation, assumptions, and baselines consistent across branches. |
| **Orchestrator** | Queries `query_graph` during verification (`_verify_completed_tasks`) to catch cross-branch notation drift or contradicted assumptions, during grounded expansion (`_expand_work`), during early-stop checks (`_maybe_early_stop`), and calls `get_kg_bridges` periodically to spawn cross-branch synthesis/conjecture-testing tasks (`_maybe_cross_pollinate`). Uses `search_context` during task vetting (`_vet_proposed_tasks`). |
| **Paper Author** | Injects a deterministic **KG Structural Brief** (contradictions, top-degree symbols, 2-hop cross-task bridges, contradiction chains, theory-vs-empirical coverage) into Stage 0 and Stage 0.5, and exposes relational/2-hop `query_graph` plus `find_graph_paths` alongside `search_context`. |
| **Dashboard (`/memory`)** | Shows a **Memory Tokens** KPI card (estimated tokens across all verified tasks), live ChromaDB search, and an interactive force-directed Knowledge Graph canvas with a directional triple filter bar (`From entity — Relation → To entity`), hover neighborhood isolation, and the Node Inspector. |
