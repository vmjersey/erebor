# End-to-End Worked Walkthrough

This walkthrough traces a short, synthetic research run from `problem.toml` to a verified `paper.md` so you can see how the daemon, orchestrator, workers, skills, Podman sandbox, and Knowledge Graph fit together.

---

## 1. Define the Research Question (`problem.toml`)

```toml
question = "Design a memory-bounded streaming estimator for top-k heavy hitters under sliding windows, and benchmark its relative error and memory footprint against a standard Count-Min Sketch baseline."
```

Launch the three processes from an isolated run workspace:

```bash
# Terminal 1 (from my_run/queue/)
erebor daemon --config ../configs/erebor.toml --problem ../configs/problem.toml

# Terminal 2 (from my_run/agents/orchestrator/)
erebor orchestrator --config ../../configs/orchestrator.toml

# Terminal 3 (from my_run/agents/workers/)
erebor agent -n 4 --config ../../configs/agent.toml
```

---

## 2. Initial DAG Decomposition (Orchestrator)

On startup, `erebor orchestrator` verifies LLM connectivity (`ping`), validates all `skills/*/SKILL.md` frontmatter, publishes `[[agent_types]]` and `[tools.*]` to the daemon, and decomposes `problem.toml` into a dependency DAG:

```mermaid
flowchart LR
    T1["#1 [research, easy]<br/>Sliding-window heavy-hitter prior art"]
    T2["#2 [planner, medium]<br/>Decaying-bucket estimator spec & bound"]
    T3["#3 [code, easy]<br/>Count-Min Sketch baseline harness"]
    T4["#4 [code, medium]<br/>Head-to-head benchmark & ablation"]
    T5["#5 [reviewer, medium]<br/>Audit bound & benchmark fairness"]
    T6["#6 [synthesis, easy]<br/>Unified findings matrix"]

    T1 --> T2
    T1 --> T3
    T2 --> T4
    T3 --> T4
    T4 --> T5
    T5 --> T6
```

Tasks `#1` and `#3` are immediately claimable (`ready`); `#2`, `#4`, `#5`, and `#6` remain `blocked` until their parents reach `verified`.

---

## 3. Worker Execution, Skills & Podman Sandboxing

### Research Task (`#1`)
A worker claims `#1` using `[llm.easy]`. It sees the synced external MCP server (`[tools.arxiv]`) and the `AVAILABLE ON-DEMAND SKILLS` catalog, then:
1. Calls `load_skill(name="literature-grounding")` (logged as `stage='skill'` in `task_activity` and tracked on `/analytics`).
2. Calls `mcp__arxiv__search_papers` and `mcp__arxiv__get_abstract` to pull primary papers with real arXiv IDs.
3. Submits a structured baseline table naming prior methods, memory bounds, and open sliding-window decay bottlenecks.

### Code Task (`#4`)
Once `#2` and `#3` are `verified`, a worker claims `#4` using `[llm.medium]`:
1. Calls `query_graph` and `search_context` to align symbols (`W`, `epsilon`, `delta`) with `#2`.
2. Inspects parent artefacts mounted read-only at `/work/parents/task-3/cms_baseline.py` via `read`.
3. Calls `load_skill(name="experiment-runner")` and writes `bench.py` via `write`.
4. Runs `execute` inside a stateless `--network=none` Podman container (`localhost/erebor-sandbox:latest`):

```text
seed=42 W=100000 zipf_s=1.2 mem_kb=64
method              | mean_rel_err | p99_rel_err | peak_kb | status
--------------------+--------------+-------------+---------+-------
count_min_sliding   | 0.0842       | 0.1910      | 64.0    | OK
decaying_bucket_v1  | 0.0315       | 0.0724      | 63.8    | OK
ALL_ASSERTIONS_PASS: True
```

5. Submits the final script and verbatim stdout.

---

## 4. Verification, Knowledge Graph & Requeueing

When `#4` moves to `completed`, the orchestrator's verification gate inspects:
- The submitted deliverable,
- The ground-truth container log (`last_execute.log`),
- Canonical entities from `query_graph`.

If a submission fabricates stdout, skips a baseline, or contradicts a parent symbol, the orchestrator emits `REQUEUE` (escalating difficulty `easy → medium → hard` and seeding feedback into `resume_context`). Once `VERIFIED`:
- The daemon chunks and indexes the deliverable into ChromaDB (`search_context`).
- The daemon extracts typed entities (`Symbol`, `Theorem`, `Algorithm`, `Experiment`, `Citation`) and relations into the SQLite Knowledge Graph (`query_graph`).
- The orchestrator expands verified branches with targeted follow-ups until `max_decomposition_tasks` is reached or early-stop triggers.

---

## 5. Final Report & Citation-Audited Paper

Once the run completes (or when you click **Publish report** / run `erebor publish`), the daemon compiles `report.md` from all verified tasks. Clicking **Create research paper** on `/report` (or running `erebor paper`) launches `PaperAgentLoop` ([`src/erebor/paper/`](../src/erebor/paper/)):

1. Outlines the manuscript (`set_outline`).
2. Drafts section by section (`write_section`) grounded in `search_context`, `query_graph`, and task artefacts.
3. Audits every citation against the verified corpus + `arxiv_search` / `web_search` (`audit_manuscript`) and runs a mandatory self-critique pass.
4. Saves the final Markdown to SQLite (`/paper`) and writes `<artefacts_path>/paper.md` automatically:

```markdown
# Memory-Bounded Heavy-Hitter Estimation Under Sliding Windows

## Abstract
We formulate a decaying-bucket streaming estimator for sliding-window top-k
heavy hitters and evaluate it against a memory-matched Count-Min Sketch baseline
(64 KB budget, W = 100,000, Zipf s = 1.2), reducing mean relative error from
0.0842 to 0.0315 while preserving worst-case O(1) update time...
```
