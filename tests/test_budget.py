from __future__ import annotations

import pytest

from erebor.config import BudgetConfig
from erebor.llm import Budget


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