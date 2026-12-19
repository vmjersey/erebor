from __future__ import annotations

import pytest

from erebor.config import BudgetConfig, LLMConfig
from erebor.llm import Budget, LLMClient, TaggedBudget


def test_record_uses_api_cost():
    b = Budget()
    b.record(100, 50, cost=0.0012, model="m")
    assert b.tokens_in == 100
    assert b.tokens_out == 50
    assert b.total_tokens == 150
    assert b.cost == pytest.approx(0.0012)


def test_record_falls_back_to_pricing():
    b = Budget(pricing={"m": (2.0, 8.0)})  # per 1M tokens
    b.record(1000000, 1000000, cost=None, model="m")
    assert b.cost == pytest.approx(2.0 + 8.0)


def test_token_cap_exhaustion():
    b = Budget(caps=BudgetConfig(max_tokens=1000))
    b.record(600, 400, cost=None, model="m")
    assert b.exhausted() == "budget_exhausted"


def test_money_cap_exhaustion():
    b = Budget(caps=BudgetConfig(max_tokens=0, max_money=0.1))
    b.record(100, 100, cost=0.2, model="m")
    assert b.exhausted() == "budget_exhausted"


def test_no_caps():
    b = Budget()
    b.record(500, 500, cost=0.0, model="m")
    assert b.exhausted() is None


def test_tagged_budget_and_llm_with_budget():
    inner = Budget(pricing={"m": (1.0, 2.0)})
    seen: list[tuple[int, int, float, str]] = []
    tagged = TaggedBudget(inner, lambda i, o, c, m: seen.append((i, o, c, m)))

    resolved = tagged.record(1_000_000, 500_000, cost=None, model="m")
    assert resolved == pytest.approx(2.0)
    assert inner.tokens_in == 1_000_000
    assert inner.tokens_out == 500_000
    assert inner.cost == pytest.approx(2.0)
    assert seen == [(1_000_000, 500_000, pytest.approx(2.0), "m")]

    # LLMClient.with_budget shares _client and config while swapping budget
    llm = LLMClient(LLMConfig(model="m", api_key=""), inner)
    cloned = llm.with_budget(tagged)
    assert cloned is not llm
    assert cloned.budget is tagged
    assert cloned.config is llm.config
    assert cloned._client is llm._client
