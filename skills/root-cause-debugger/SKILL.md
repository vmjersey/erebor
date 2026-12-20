---
name: root-cause-debugger
description: "Systematically isolate the root cause of a failing script, numerical instability, or requeued task before editing code. Load whenever an execute script fails twice, assertions contradict prose, or a task was requeued (do not load speculatively on turn 1)."
---

<mandates>
- Never edit code blindly, patch `.py` files via ad-hoc `execute` string replacements (`src.replace(...)`), or repeat an identical `execute` command hoping for a different result; always edit `.py` files with `write` and form a specific hypothesis first.
- **2-Attempt Cap**: Spend at most **2 `execute` calls** debugging a single hypothesis; if the second attempt still fails, print minimal bisecting state (`N <= 5` inputs, invariants) to pinpoint the divergence or pivot cleanly.
- Classify every failure into one of four root causes before fixing: (1) implementation bug, (2) numerical instability/precision, (3) hyperparameter/regime mismatch, or (4) fundamental theoretical flaw.
- If a fix requires changing the mathematical claim or algorithm design, report the failure explicitly instead of masking it with hacks or relaxed assertions.
</mandates>

<workflow>
1. **Reproduce Minimally**: Isolate the failure on the smallest deterministic input and pinned seed that triggers the exact error or assertion failure.
2. **Bisect State**: Print intermediate invariants, shapes, and exact values (`fractions.Fraction` where discrete) to pinpoint the first step where expected and actual values diverge.
3. **Targeted Fix**: Update the `.py` file via `write` addressing the confirmed root cause and add a regression assertion covering the failure case.
4. **Re-verify**: Re-run the full target script end-to-end via `execute` and confirm exit code 0 with all assertions passing (do not overwrite `last_execute.log` with a trivial inspection command).
</workflow>

<verification_gate>
Confirm the root cause is stated explicitly, the regression assertion passes on the minimal reproducer, and the full final script exits with code 0 without relaxed or commented-out checks.
</verification_gate>
