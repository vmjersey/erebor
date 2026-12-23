from __future__ import annotations

import json

from erebor.agents import spec_for
from erebor.config import AgentType
from erebor.llm import Budget
from erebor.mcp_server import EreborServer
from erebor.store.db import TaskStore
from erebor.store.kg import extract_kg_from_task


def test_store_kg_crud_query_and_cleanup(tmp_path):
    store = TaskStore(tmp_path / "kg.db")
    t1 = store.add_task("NexCP Bounds", "Retrieve Theorem 2", "research", 10, "verified", "o")

    counts = store.ingest_kg_payload(
        t1.id,
        {
            "nodes": [
                {
                    "name": "Barber et al. Theorem 2",
                    "kind": "Theorem",
                    "summary": "P{Y_{n+1} in C_n} >= 1 - alpha - w_{n+1} - sum w_i d_TV",
                },
                {
                    "name": "Fixed Weights",
                    "kind": "Assumption",
                    "summary": "Weights w_i in [0,1] are fixed and non-data-dependent.",
                },
                {
                    "name": "w_i",
                    "kind": "Symbol",
                    "summary": "Unnormalized calibration weight in [0, 1].",
                },
            ],
            "edges": [
                {
                    "src": "Barber et al. Theorem 2",
                    "src_kind": "Theorem",
                    "relation": "ASSUMES",
                    "dst": "Fixed Weights",
                    "dst_kind": "Assumption",
                    "detail": "required for exchangeability swap",
                },
                {
                    "src": "Barber et al. Theorem 2",
                    "src_kind": "Theorem",
                    "relation": "USES_SYMBOL",
                    "dst": "w_i",
                    "dst_kind": "Symbol",
                },
            ],
        },
    )
    assert counts == {"nodes": 3, "edges": 2}
    st = store.kg_stats()
    assert st["nodes"] == 3
    assert st["edges"] == 2
    assert st["by_kind"]["Theorem"] == 1

    # Query by keyword returns matching node with 1-hop outgoing edges
    res = store.query_kg(query="Theorem 2", kind="Theorem")
    assert res["count"] == 1
    node = res["nodes"][0]
    assert node["name"] == "Barber et al. Theorem 2"
    rels = {(e["relation"], e["target"]) for e in node["outgoing"]}
    assert ("ASSUMES", "Fixed Weights") in rels
    assert ("USES_SYMBOL", "w_i") in rels

    # Query target node shows incoming edge
    res_in = store.query_kg(query="Fixed Weights", kind="Assumption")
    assert res_in["count"] == 1
    assert res_in["nodes"][0]["incoming"][0]["source"] == "Barber et al. Theorem 2"
    assert res_in["nodes"][0]["incoming"][0]["relation"] == "ASSUMES"

    # Cleanup on task requeue/fail removes task-sourced nodes and edges
    store.delete_kg_for_task(t1.id)
    assert store.kg_stats() == {"nodes": 0, "edges": 0, "by_kind": {}, "by_relation": {}}


def test_extract_kg_from_task_llm_and_heuristic():
    class FakeLLM:
        def chat(self, messages, temperature=0.0):
            return (
                "```json\n"
                + json.dumps(
                    {
                        "nodes": [
                            {"name": "CUSAW", "kind": "Algorithm", "summary": "Adaptive conformal weighting"},
                            {"name": "Causality", "kind": "Assumption", "summary": "w_t measurable wrt F_{t-1}"},
                        ],
                        "edges": [
                            {
                                "src": "CUSAW",
                                "src_kind": "Algorithm",
                                "relation": "ASSUMES",
                                "dst": "Causality",
                                "dst_kind": "Assumption",
                            }
                        ],
                    }
                )
                + "\n```"
            )

    out = extract_kg_from_task("Novel Algo", "Design algo", "CUSAW assumes causality.", llm=FakeLLM())
    assert len(out["nodes"]) == 2
    assert len(out["edges"]) == 1
    assert out["edges"][0]["relation"] == "ASSUMES"

    # Offline fallback extracts arXiv citations deterministically
    heur = extract_kg_from_task("Lit", "Read papers", "See arXiv:2202.13415 and arXiv:2106.00170.", llm=None)
    names = {n["name"] for n in heur["nodes"]}
    assert "arXiv:2202.13415" in names
    assert "arXiv:2106.00170" in names


def test_spec_for_includes_query_graph_universally():
    at = AgentType(id="planner", name="Planner", description="d", system_prompt="p", tools=["read"])
    names = [s["function"]["name"] for s in spec_for(at)]
    assert "search_context" in names
    assert "query_graph" in names
    assert "read" in names


def test_mcp_verify_ingests_kg_and_requeue_cleans_up(tmp_path):
    store = TaskStore(tmp_path / "mcp_kg.db")

    class FakeLLM:
        def chat(self, messages, temperature=0.0):
            return json.dumps(
                {
                    "nodes": [
                        {"name": "alpha_t", "kind": "Symbol", "summary": "Online miscoverage level in ACI"},
                    ],
                    "edges": [],
                }
            )

    srv = EreborServer(store, None, Budget(), llm=FakeLLM())
    t = store.add_task("ACI Spec", "Define alpha_t", "research", 10, "completed", "agent")
    store.set_result(t.id, "alpha_{t+1} = alpha_t + gamma (alpha - err_t)")

    # Invoke verify_task tool directly via MCP tool manager
    verify_fn = srv.server._tool_manager._tools["verify_task"].fn
    query_fn = srv.server._tool_manager._tools["query_graph"].fn
    requeue_fn = srv.server._tool_manager._tools["requeue_task"].fn

    verify_fn(task_id=t.id)
    got = json.loads(query_fn(query="alpha_t", kind="Symbol"))
    assert got["count"] == 1
    assert got["nodes"][0]["name"] == "alpha_t"

    # Verify provenance preservation: a second task referencing alpha_t does NOT overwrite t's ownership
    t2 = store.add_task("Temp", "d", "research", 10, "completed", "agent")
    store.set_result(t2.id, "alpha_t temp")
    verify_fn(task_id=t2.id)
    requeue_fn(task_id=t2.id)
    assert store.kg_stats()["nodes"] == 1  # t's node is preserved!

    # Requeueing the originating task t cleans up its KG node
    requeue_fn(task_id=t.id)
    assert store.kg_stats()["nodes"] == 0


def test_query_kg_or_matching_ranks_relevant_nodes(tmp_path):
    store = TaskStore(tmp_path / "or_kg.db")
    t1 = store.add_task("T1", "d", "planner", 10, "verified", "o")
    store.ingest_kg_payload(
        t1.id,
        {
            "nodes": [
                {"name": "Triangle Estimator", "kind": "Algorithm", "summary": "Sub-quadratic streaming estimator"},
                {"name": "Reservoir Sampling", "kind": "Algorithm", "summary": "Classical baseline"},
            ],
            "edges": [],
        },
    )
    # Full task title contains words not all present in one node — OR matching still finds Triangle Estimator first!
    res = store.query_kg(query="Implement streaming triangle estimator benchmark")
    assert res["count"] >= 1
    assert res["nodes"][0]["name"] == "Triangle Estimator"


def test_kg_canonical_normalization_unifies_symbols_citations_and_concepts(tmp_path):
    from erebor.store.kg import normalize_entity_name

    # Greek / LaTeX / ASCII symbols unify
    assert normalize_entity_name("α", "Symbol") == "alpha"
    assert normalize_entity_name("\\alpha", "Symbol") == "alpha"
    assert normalize_entity_name("$α$", "Symbol") == "alpha"
    assert normalize_entity_name("alpha", "Symbol") == "alpha"
    assert normalize_entity_name("ρ_t", "Symbol") == "rho_t"

    # Citations with same arXiv ID unify regardless of punctuation/version
    assert normalize_entity_name("Barber et al. (2023) arXiv:2202.13415", "Citation") == "arxiv:2202.13415"
    assert normalize_entity_name("Barber et al 2023 arXiv:2202.13415v2", "Citation") == "arxiv:2202.13415"

    # Multi-word concepts unify CamelCase, snake_case, and spaces
    assert normalize_entity_name("CoverageGap", "Theorem") == "coverage gap"
    assert normalize_entity_name("coverage_gap", "Theorem") == "coverage gap"
    assert normalize_entity_name("Coverage gap", "Theorem") == "coverage gap"

    # Store upserts merge these into single canonical nodes
    store = TaskStore(tmp_path / "norm_kg.db")
    t1 = store.add_task("T1", "d", "research", 10, "verified", "o")
    t2 = store.add_task("T2", "d", "research", 10, "verified", "o")
    store.upsert_kg_node("α", "Symbol", "miscoverage level", source_task_id=t1.id)
    store.upsert_kg_node("alpha", "Symbol", "target miscoverage level", source_task_id=t2.id)
    store.upsert_kg_node("Barber et al. (2023) arXiv:2202.13415", "Citation", "NexCP paper", source_task_id=t1.id)
    store.upsert_kg_node("Barber et al 2023 arXiv:2202.13415v2", "Citation", "NexCP paper", source_task_id=t2.id)
    st = store.kg_stats()
    assert st["nodes"] == 2
    assert st["by_kind"] == {"Symbol": 1, "Citation": 1}


def test_format_kg_payload_compact_and_detailed():
    from erebor.store.kg import format_kg_payload

    payload = {
        "stats": {"nodes": 2, "edges": 1},
        "nodes": [
            {
                "name": "Theorem 1",
                "kind": "Theorem",
                "summary": "Main convergence bound",
                "source_task_id": 7,
                "outgoing": [{"relation": "USES_SYMBOL", "target_kind": "Symbol", "target": "alpha", "detail": "step size"}],
                "incoming": [],
            }
        ],
    }
    detailed = format_kg_payload(payload)
    assert "KG (2 nodes, 1 edges; 1 matched):" in detailed
    assert "[Theorem] Theorem 1 [task #7]: Main convergence bound" in detailed
    assert "-> USES_SYMBOL [Symbol] alpha (step size)" in detailed

    compact = format_kg_payload(payload, compact=True, max_edges_per_node=3)
    assert compact == "- [Theorem] Theorem 1: Main convergence bound [USES_SYMBOL->alpha]"
    assert format_kg_payload({"nodes": []}, compact=True) == ""


def test_kg_directional_triple_filtering(tmp_path):
    store = TaskStore(tmp_path / "triple_kg.db")
    t1 = store.add_task("T1", "d", "research", 10, "verified", "o")
    store.ingest_kg_payload(
        t1.id,
        {
            "nodes": [
                {"name": "Main Bound", "kind": "Theorem", "summary": "Convergence theorem"},
                {"name": "alpha", "kind": "Symbol", "summary": "Learning rate"},
                {"name": "FastSGD", "kind": "Algorithm", "summary": "Optimizer"},
                {"name": "Standalone Note", "kind": "Assumption", "summary": "Isolated node"},
            ],
            "edges": [
                {"src": "Main Bound", "src_kind": "Theorem", "relation": "USES_SYMBOL", "dst": "alpha", "dst_kind": "Symbol"},
                {"src": "FastSGD", "src_kind": "Algorithm", "relation": "IMPLEMENTS", "dst": "Main Bound", "dst_kind": "Theorem"},
            ],
        },
    )

    st = store.kg_stats()
    assert st["by_relation"] == {"USES_SYMBOL": 1, "IMPLEMENTS": 1}

    # Forward direction matches participating nodes & matching edges only (excludes Standalone Note & FastSGD)
    res_fwd = store.query_kg(src_kind="Theorem", relation="USES_SYMBOL", dst_kind="Symbol")
    assert {n["name"] for n in res_fwd["nodes"]} == {"Main Bound", "alpha"}
    main_node = next(n for n in res_fwd["nodes"] if n["name"] == "Main Bound")
    assert len(main_node["outgoing"]) == 1 and main_node["outgoing"][0]["relation"] == "USES_SYMBOL"
    assert main_node["incoming"] == []  # IMPLEMENTS edge excluded

    # Reversed direction returns empty (directionality enforced)
    res_rev = store.query_kg(src_kind="Symbol", relation="USES_SYMBOL", dst_kind="Theorem")
    assert res_rev["count"] == 0
    assert res_rev["nodes"] == []

    # Graph endpoint returns only participating nodes and matching edges
    g = store.get_kg_graph(relation="IMPLEMENTS")
    assert {n["name"] for n in g["nodes"]} == {"FastSGD", "Main Bound"}
    assert len(g["edges"]) == 1
    assert g["edges"][0]["relation"] == "IMPLEMENTS"


def test_kg_multihop_paths_2hop_query_and_cross_task_bridges(tmp_path):
    store = TaskStore(tmp_path / "kg_bridges.db")
    t1 = store.add_task("Task 1", "d", "research", 5, "verified", "o")
    t2 = store.add_task("Task 2", "d", "research", 5, "verified", "o")
    t3 = store.add_task("Task 3", "d", "research", 5, "verified", "o")

    store.ingest_kg_payload(
        t1.id,
        {
            "nodes": [
                {"name": "ThmA", "kind": "Theorem", "summary": "Upper bound on waste"},
                {"name": "W(N)", "kind": "Symbol", "summary": "Waste ratio"},
                {"name": "OldClaim", "kind": "Theorem", "summary": "Claimed exponential blowup"},
                {"name": "DownstreamAlgo", "kind": "Algorithm", "summary": "Relies on OldClaim"},
            ],
            "edges": [
                {"src": "ThmA", "src_kind": "Theorem", "relation": "USES_SYMBOL", "dst": "W(N)", "dst_kind": "Symbol"},
                {"src": "ThmA", "src_kind": "Theorem", "relation": "PROVES", "dst": "W(N)", "dst_kind": "Symbol"},
                {"src": "DownstreamAlgo", "src_kind": "Algorithm", "relation": "ASSUMES", "dst": "OldClaim", "dst_kind": "Theorem"},
            ],
        },
    )
    store.ingest_kg_payload(
        t2.id,
        {
            "nodes": [
                {"name": "ThmB", "kind": "Theorem", "summary": "Tightness of W(N)"},
                {"name": "RefutationX", "kind": "Theorem", "summary": "Refutes OldClaim"},
            ],
            "edges": [
                {"src": "ThmB", "src_kind": "Theorem", "relation": "USES_SYMBOL", "dst": "W(N)", "dst_kind": "Symbol"},
                {"src": "RefutationX", "src_kind": "Theorem", "relation": "CONTRADICTS", "dst": "OldClaim", "dst_kind": "Theorem", "detail": "counterexample"},
            ],
        },
    )
    store.ingest_kg_payload(
        t3.id,
        {
            "nodes": [{"name": "Bench1", "kind": "Experiment", "summary": "Benchmarks DownstreamAlgo"}],
            "edges": [
                {"src": "Bench1", "src_kind": "Experiment", "relation": "BENCHMARKS", "dst": "DownstreamAlgo", "dst_kind": "Algorithm"},
            ],
        },
    )

    # 1. Multi-hop path discovery connects ThmA <-> ThmB via W(N)
    paths = store.find_kg_paths("ThmA", "ThmB", max_hops=4)
    assert paths["count"] >= 1
    assert any("W(N)" in p["chain"] and p["hops"] == 2 for p in paths["paths"])

    # 2. 2-hop query attaches cross-task two_hop bridges
    q2 = store.query_kg(query="ThmA", kind="Theorem", hops=2)
    thm_a = next(n for n in q2["nodes"] if n["name"] == "ThmA")
    assert any("ThmB" in item["target"] and item["cross_task"] for item in thm_a["two_hop"])

    # 3. Deterministic cross-task bridges surface shared symbols, contradiction chains, and theory-vs-empirical
    br = store.kg_cross_task_bridges()
    assert any(b["hub"] == "Symbol:W(N)" and b["task_count"] >= 2 for b in br["shared_bridges"])
    assert any("CONTRADICTS" in c["chain"] and "DownstreamAlgo" in c["chain"] for c in br["contradiction_chains"])
    assert br["theory_vs_empirical"]["both_count"] >= 1
    assert "Algorithm:DownstreamAlgo" in br["theory_vs_empirical"]["both_examples"]


def test_kg_citation_punctuation_and_dash_unification():
    from erebor.store.kg import normalize_entity_name

    assert (
        normalize_entity_name("Hart, Nilsson & Raphael (1968)", "Citation")
        == normalize_entity_name("Hart, Nilsson, Raphael (1968)", "Citation")
        == normalize_entity_name("Hart–Nilsson–Raphael (1968)", "Citation")
        == "hart nilsson raphael 1968"
    )
    assert normalize_entity_name("Dechter & Pearl (1985)", "Citation") == normalize_entity_name(
        "Dechter–Pearl (1985)", "Citation"
    )


def test_extract_kg_head_tail_clip_retry_and_canonical_reuse(tmp_path):
    class RetryingLLM:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def chat(self, messages, temperature=0.0, max_tokens=None, reasoning_effort=None):
            self.calls.append(
                {
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "reasoning_effort": reasoning_effort,
                }
            )
            if len(self.calls) == 1:
                # Simulate truncated finish=length output that fails JSON parse
                return '{"nodes": [{"name": "Truncated"'
            return json.dumps(
                {
                    "nodes": [{"name": "ThmA", "kind": "Theorem", "summary": "Retried cleanly"}],
                    "edges": [],
                }
            )

    llm = RetryingLLM()
    long_body = ("Start derivation. " * 600) + "\n\nFINAL_TAIL_MARKER: verified ratio = 1.5\n"
    existing = [{"name": "ThmA", "kind": "Theorem", "degree": 5}]
    out = extract_kg_from_task("Long Proof", "Verify claim", long_body, llm=llm, existing_nodes=existing)

    assert len(llm.calls) == 2
    assert llm.calls[0]["max_tokens"] >= 16384
    assert llm.calls[1]["max_tokens"] >= 32768
    assert llm.calls[1]["reasoning_effort"] == "low"
    user_prompt = llm.calls[0]["messages"][1]["content"]
    assert "FINAL_TAIL_MARKER" in user_prompt
    assert "Existing canonical KG entities" in user_prompt
    assert "[Theorem] ThmA" in user_prompt
    assert out["nodes"][0]["name"] == "ThmA"

    # End-to-end: verify_task passes previously indexed KG nodes to subsequent task extractions
    store = TaskStore(tmp_path / "canon_verify.db")
    seen_prompts: list[str] = []

    class CaptureLLM:
        def chat(self, messages, temperature=0.0):
            seen_prompts.append(messages[1]["content"])
            return json.dumps(
                {
                    "nodes": [{"name": "Funnel(seed)", "kind": "Algorithm", "summary": "Extremal grid"}],
                    "edges": [],
                }
            )

    srv = EreborServer(store, None, Budget(), llm=CaptureLLM())
    verify_fn = srv.server._tool_manager._tools["verify_task"].fn
    t1 = store.add_task("T1", "d", "planner", 10, "completed", "a")
    store.set_result(t1.id, "Funnel(seed) result.")
    verify_fn(task_id=t1.id)

    t2 = store.add_task("T2", "d", "reviewer", 10, "completed", "a")
    store.set_result(t2.id, "Audit of Funnel(seed).")
    verify_fn(task_id=t2.id)
    assert len(seen_prompts) == 2
    assert "[Algorithm] Funnel(seed)" in seen_prompts[1]


def test_kg_upsert_preserves_existing_summary_and_excludes_experiments_from_canonical_list(tmp_path):
    store = TaskStore(tmp_path / "kg_preserve.db")
    t1 = store.add_task("T1", "d", "extraction", 5, "verified", "o")
    t2 = store.add_task("T2", "d", "code", 5, "verified", "o")

    store.upsert_kg_node(
        "FIFO tie-breaking",
        "Algorithm",
        "On f_e=f_e': tau_e < tau_e'; min-heap key (f, tau, iota).",
        source_task_id=t1.id,
    )
    # Later benchmark task references the same algorithm with empirical stats
    updated = store.upsert_kg_node(
        "fifo tie-breaking",
        "Algorithm",
        "Mean 209.25 expansions on N=32 caves.",
        source_task_id=t2.id,
    )
    assert updated["name"] == "FIFO tie-breaking"
    assert "tau_e < tau_e'" in updated["summary"]
    assert "Mean 209.25 expansions" in updated["summary"]

    # Generic Experiment nodes must not be suggested in kg_canonical_nodes()
    store.upsert_kg_node("Verification run", "Experiment", "Task 1 check", source_task_id=t1.id)
    canon = store.kg_canonical_nodes(limit=20)
    assert any(n["name"] == "FIFO tie-breaking" for n in canon)
    assert not any(n["kind"] == "Experiment" for n in canon)




