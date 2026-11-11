from __future__ import annotations

from swarm.llm import Budget, DEFAULT_PRICING


def test_on_record_fires_once_per_call_with_deltas():
    b = Budget()
    seen = []
    b.on_record = lambda inp, out, cost, model: seen.append((inp, out, cost, model))

    b.record(10, 5, 0.01, "m")
    b.record(2, 1, None, "m")
    assert seen[0] == (10, 5, 0.01, "m")
    assert len(seen) == 2
    assert seen[1][0] == 2 and seen[1][1] == 1
    assert seen[1][2] > 0.0  # estimated from default pricing


def test_by_model_breakdown():
    b = Budget()
    b.record(100, 50, None, "m-a")
    b.record(10, 5, 0.001, "m-b")
    b.record(20, 10, None, "m-a")
    assert b.by_model["m-a"].tokens_in == 120
    assert b.by_model["m-a"].tokens_out == 60
    assert b.by_model["m-b"].tokens_in == 10
    assert b.by_model["m-b"].cost == 0.001
    # totals still aggregate every model
    assert b.total_tokens == 120 + 60 + 10 + 5
    assert abs(b.cost - (0.001 + b.by_model["m-a"].cost)) < 1e-12


def test_default_pricing_estimates_nonzero_cost():
    b = Budget()
    b.on_record = lambda *_: None
    b.record(1000, 2000, None, "~deepseek/deepseek-flash-latest")
    assert b.cost > 0.0


def test_unknown_model_uses_generic_default():
    b = Budget()
    b.record(1000, 1000, None, "some/unknown-model")
    expected = (1000 * DEFAULT_PRICING["*"][0] + 1000 * DEFAULT_PRICING["*"][1]) / 1_000_000.0
    assert abs(b.cost - expected) < 1e-12


def test_config_pricing_overrides_default():
    b = Budget(pricing={"m": (1.0, 2.0)})
    b.record(1000, 1000, None, "m")
    expected = (1000 * 1.0 + 1000 * 2.0) / 1_000_000.0
    assert abs(b.cost - expected) < 1e-12


def test_explicit_cost_wins_over_pricing():
    b = Budget(pricing={"m": (1.0, 2.0)})
    b.record(1000, 1000, 0.5, "m")
    assert b.cost == 0.5