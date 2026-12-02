---
name: root-cause-debugger
description: "Systematically isolate the root cause of a failing script, numerical instability, or underperforming experiment before editing code. Load when debugging errors, failing assertions, or requeued tasks."
---

<mandates>
- Never edit code blindly or repeat an identical `execute` command hoping for a different result; form and test a specific hypothesis first.
- Classify every failure into one of four root causes before fixing: (1) implementation bug, (2) numerical instability/precision, (3) hyperparameter/regime mismatch, or (4) fundamental theoretical flaw.
- If a fix requires changing the mathematical claim or algorithm design, report the failure explicitly instead of masking it with hacks or relaxed assertions.
</mandates>

<workflow>
1. **Reproduce Minimally**: Isolate the failure on the smallest deterministic input and pinned seed that triggers the exact error or assertion failure.
2. **Bisect State**: Print intermediate invariants, tensor/array shapes, NaN/Inf checks, and gradients/residuals to pinpoint the first step where expected and actual values diverge.
3. **Targeted Fix**: Apply the minimal change addressing the confirmed root cause and add a regression assertion covering the failure case.
4. **Re-verify**: Re-run the full target script end-to-end and confirm exit code 0 with all assertions passing.
</workflow>

<verification_gate>
Confirm the root cause is stated explicitly, the regression assertion passes on the minimal reproducer, and the full final script exits with code 0 without relaxed or commented-out checks.
</verification_gate>
