---
name: prior_context_check
description: "Inspect canonical symbols, theorems, assumptions, and verified findings via query_graph and search_context before starting work so notation and definitions stay consistent."
---

SKILL: Prior Verified Context Check
- Start by calling `query_graph` (e.g. `query_graph(kind='Symbol')` or with key theorem/algorithm names) to inspect canonical symbols, assumptions, theorem bounds, and function contracts already verified by prior tasks.
- Also call `search_context` once with your task's key concepts to retrieve relevant prose excerpts so your notation, sign conventions, and baseline definitions stay strictly consistent.
