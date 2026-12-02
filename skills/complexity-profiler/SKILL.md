---
name: complexity-profiler
description: "Empirically measure runtime, peak memory, and operation counts across log-spaced input sizes to verify theoretical Big-O scaling claims. Load when benchmarking asymptotic complexity or performance bottlenecks."
---

<mandates>
- Measure across at least 5 log-spaced problem sizes spanning at least 2 orders of magnitude (subject to container timeout).
- Warm up JIT/caches and average over multiple timed repeats using `time.perf_counter()` and `tracemalloc` for peak memory.
- Fit the empirical log-log slope $\log T(N) = \alpha \log N + c$ and explicitly flag any mismatch between the measured exponent $\alpha$ and the claimed Big-O complexity.
</mandates>

<workflow>
1. **Grid Setup**: Choose log-spaced input sizes $N$ (starting small to confirm wall-clock budget) and pin the random seed.
2. **Instrumentation**: Record median wall-clock time, peak memory (`tracemalloc`), and dominant inner-loop operation counts for both the proposed method and baseline(s).
3. **Scaling Fit**: Fit log-log regression slopes and $R^2$ for runtime and memory on the large-$N$ regime to estimate empirical scaling exponents.
4. **Comparison Table**: Output a compact markdown table of $N$, runtime, memory, speedup ratio, and fitted scaling exponent.
</workflow>

<verification_gate>
The profiling script must exit with code 0, cover at least 5 distinct input sizes $N$, report fitted scaling exponents with $R^2$, and explicitly reconcile any gap between theoretical and empirical scaling.
</verification_gate>
