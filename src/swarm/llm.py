"""LLM and embedding clients with token/cost capture against OpenAI-compatible endpoints.

A Budget object holds cumulative counters; every call updates them. Monetary cost is taken
from the API when provided, otherwise estimated from the config pricing table (per 1M tokens).
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from openai import OpenAI

from .config import BudgetConfig, EmbeddingsConfig, LLMConfig

# Fallback pricing in USD per 1M tokens, used when neither the API returns a cost nor the
# config [pricing] table lists the model. "*" is the generic fallback so unknown models are
# never silently priced at zero. Explicit [pricing] config (self.pricing) always wins.
DEFAULT_PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "~deepseek/deepseek-flash-latest": (0.06, 0.28),
    "deepseek/deepseek-flash": (0.06, 0.28),
    "*": (0.15, 0.60),
}


@dataclass
class ModelUsage:
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0


@dataclass
class Budget:
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    by_model: dict[str, ModelUsage] = field(default_factory=dict)
    caps: BudgetConfig = field(default_factory=BudgetConfig)
    pricing: dict[str, tuple[float, float]] = field(default_factory=dict)
    on_update: Callable[[str, float], None] | None = None
    # Called exactly once per record() with the deltas (input, output, estimated/actual cost, model).
    on_record: Callable[[int, int, float, str], None] | None = None
    _lock: threading.RLock = field(default_factory=threading.RLock)

    @property
    def total_tokens(self) -> int:
        return self.tokens_in + self.tokens_out

    def record(self, input_tokens: int, output_tokens: int, cost: float | None, model: str) -> None:
        with self._lock:
            self.tokens_in += input_tokens
            self.tokens_out += output_tokens
            if cost is None:
                ip, op = self.pricing.get(model) or DEFAULT_PRICING.get(model) or DEFAULT_PRICING.get("*", (0.0, 0.0))
                cost = (input_tokens * ip + output_tokens * op) / 1_000_000.0
            self.cost += cost
            mu = self.by_model.setdefault(model, ModelUsage())
            mu.tokens_in += input_tokens
            mu.tokens_out += output_tokens
            mu.cost += cost
            if self.on_update:
                self.on_update("tokens_in", float(input_tokens))
                self.on_update("tokens_out", float(output_tokens))
                self.on_update("cost", cost)
        if self.on_record:
            self.on_record(input_tokens, output_tokens, cost, model)

    def exhausted(self) -> str | None:
        if self.caps.max_tokens and self.total_tokens >= self.caps.max_tokens:
            return "budget_exhausted"
        if self.caps.max_money and self.cost >= self.caps.max_money:
            return "budget_exhausted"
        return None


@dataclass
class ChatToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ChatResult:
    content: str
    tool_calls: list[ChatToolCall] = field(default_factory=list)

    @classmethod
    def from_choice(cls, choice: Any) -> "ChatResult":
        msg = choice.message
        content = getattr(msg, "content", None) or ""
        calls: list[ChatToolCall] = []
        for tc in getattr(msg, "tool_calls", None) or []:
            try:
                args = json.loads(getattr(tc.function, "arguments", "{}") or "{}")
            except Exception:  # noqa: BLE001
                args = {}
            calls.append(ChatToolCall(id=tc.id, name=tc.function.name, arguments=args))
        return cls(content=content, tool_calls=calls)


def _extract_usage(resp: Any, model: str) -> tuple[int, int, float | None]:
    """Return (input_tokens, output_tokens, cost_or_None)."""
    try:
        u = resp.usage
        inp = int(u.prompt_tokens)
        out = int(u.completion_tokens)
    except Exception:
        return 0, 0, None
    cost = None
    try:
        if u.prompt_tokens_details and getattr(u.prompt_tokens_details, "cached_tokens", 0):
            pass
    except Exception:
        pass
    try:
        cost = float(resp.usage.total_cost)
    except Exception:
        pass
    return inp, out, cost


class LLMClient:
    def __init__(self, config: LLMConfig, budget: Budget) -> None:
        self.config = config
        self.budget = budget
        self.last_finish_reason: str = ""  # finish_reason of the most recent chat/chat_stream call
        self._client = None
        if config.api_key:
            self._client = OpenAI(
                api_key=config.api_key,
                base_url=config.base_url,
                timeout=config.timeout,
                max_retries=config.max_retries,
            )

    def _request_kwargs(self, messages: list[dict[str, Any]], tools: Iterable[dict[str, Any]] | None) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"model": self.config.model, "messages": messages, "temperature": 0.2}
        if tools:
            kwargs["tools"] = list(tools)
        if self.config.max_output_tokens:
            kwargs["max_tokens"] = self.config.max_output_tokens
        return kwargs

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Iterable[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> str:
        if not self._client:
            raise RuntimeError("LLMClient has no api_key configured; cannot call LLM")
        kwargs = self._request_kwargs(messages, tools)
        kwargs["temperature"] = temperature
        resp = self._client.chat.completions.create(**kwargs)
        inp, out, cost = _extract_usage(resp, self.config.model)
        self.budget.record(inp, out, cost, self.config.model)
        choice = resp.choices[0]
        self.last_finish_reason = str(choice.finish_reason or "")
        return choice.message.content or ""

    def chat_tools(
        self,
        messages: list[dict[str, Any]],
        tools: Iterable[dict[str, Any]],
        temperature: float = 0.2,
    ) -> "ChatResult":
        """Non-streaming tool-calling turn.

        Returns both the assistant's text content and any tool_calls it made
        (already JSON-parsed), so the harness can execute them and continue.
        """
        if not self._client:
            raise RuntimeError("LLMClient has no api_key configured; cannot call LLM")
        kwargs = self._request_kwargs(messages, tools)
        kwargs["temperature"] = temperature
        resp = self._client.chat.completions.create(**kwargs)
        inp, out, cost = _extract_usage(resp, self.config.model)
        self.budget.record(inp, out, cost, self.config.model)
        choice = resp.choices[0]
        self.last_finish_reason = str(choice.finish_reason or "")
        return ChatResult.from_choice(choice)

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        on_delta: Callable[[str], None] | None = None,
        tools: Iterable[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> str:
        """Stream the LLM response; on_delta is called per token. Returns the full text.
        Usage/cost is recorded once the stream finishes."""
        if not self._client:
            raise RuntimeError("LLMClient has no api_key configured; cannot call LLM")
        kwargs = self._request_kwargs(messages, tools)
        kwargs["temperature"] = temperature
        kwargs["stream"] = True
        stream = self._client.chat.completions.create(**kwargs)
        chunks: list[str] = []
        reasoning: list[str] = []
        self.last_finish_reason = ""
        for ev in stream:
            reason = None
            fr = None
            try:
                choice = ev.choices[0]
                delta = choice.delta.content
                try:
                    reason = choice.delta.reasoning_content
                except (IndexError, AttributeError, TypeError):
                    reason = None
                fr = choice.finish_reason
            except (IndexError, AttributeError, TypeError):
                delta = None
            if delta:
                chunks.append(delta)
                if on_delta:
                    on_delta(delta)
            elif reason:
                reasoning.append(reason)
            if fr:
                self.last_finish_reason = str(fr)
        full = "".join(chunks)
        if not full:
            # Some reasoning models only stream chain-of-thought; fall back so the
            # call isn't silently empty / flagged as a 0-char result.
            full = "".join(reasoning)
        # usage may come on the final chunk
        inp, out, cost = 0, 0, None
        try:
            u = stream.usage
            inp = int(u.prompt_tokens)
            out = int(u.completion_tokens)
        except Exception:
            pass
        self.budget.record(inp, out, cost, self.config.model)
        return full


def embeddings_client(config: EmbeddingsConfig):
    """Return an object exposing embed_query(text)->list[float] (OpenAI compat)."""
    client = OpenAI(api_key=config.api_key, base_url=config.base_url, timeout=60.0, max_retries=1)
    model = config.model_name

    class _Embed:
        def embed_query(self, text: str) -> list[float]:
            resp = client.embeddings.create(model=model, input=[text])
            return list(resp.data[0].embedding)

        embed_documents = embed_query

    return _Embed()