---
name: adversarial_boundary_audit
description: "Five-point boundary audit (degenerate inputs, base cases/causality, signs/monotonicity, invariants, and term-by-term scaling) to stress-test proofs, bounds, and algorithm specifications before finalizing."
---

SKILL: Adversarial Boundary Audit
Before finalizing any proof, bound, or algorithm specification, test all five boundary checks:
1. Degenerate & extreme inputs: test boundary/constant/zero/max-value inputs (catches clipping, division-by-zero, or slack errors).
2. Base case & causality: check minimal size (e.g. n=0 or n=1) and verify no step peeks at unobserved future information.
3. Sign, direction & monotonicity: verify inequality directions, update signs, and stability under adversarial or worst-case inputs.
4. Invariants & constraints: verify domain/normalization/conservation constraints survive every transformation and test discontinuous or discrete cases.
5. Term-by-term scaling: verify every parameter and asymptotic factor in the final bound matches both the derivation and numerical sanity checks.
