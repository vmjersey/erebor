"""LLM and embedding clients with token/cost capture against OpenAI-compatible endpoints.

A Budget object holds cumulative counters; every call updates them. Monetary cost is taken
from the API when provided, otherwise estimated from the config pricing table (per 1M tokens).
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import openai
from openai import OpenAI

from .config import BudgetConfig, EmbeddingsConfig, LLMConfig

_log = logging.getLogger("erebor")

# Fallback pricing in USD per 1M tokens, used when neither the API returns a cost nor the
# config [pricing] table lists the model. "*" is the generic fallback so unknown models are
# never silently priced at zero. Explicit [pricing] config (self.pricing) always wins.
DEFAULT_PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "~deepseek/deepseek-flash-latest": (0.06, 0.28),
    "deepseek/deepseek-flash": (0.06, 0.28),
    "*": (0.15, 0.60),
}


class LLMConnectionError(RuntimeError):
    """Raised when an LLM request fails before/at the transport layer
    (DNS, connection refused, timeout, auth, or a bare socket fault).

    Distinct from ordinary task failures so the agent harness can surface an
    LLM connectivity problem clearly instead of a generic per-task error.
    """

    def __init__(self, base_url: str, detail: str, status_code: int | None = None) -> None:
        self.base_url = base_url
        self.status_code = status_code
        super().__init__(f"cannot reach LLM at {base_url}: {detail}")

    @property
    def is_fatal_auth_or_quota(self) -> bool:
        """True for HTTP 401/402/403 auth, permission, or key/credit limit errors."""
        if self.status_code in (401, 402, 403):
            return True
        if isinstance(self.__cause__, (openai.AuthenticationError, openai.PermissionDeniedError)):
            return True
        msg = str(self).lower()
        return any(
            tok in msg
            for tok in (
                "error code: 401",
                "error code: 402",
                "error code: 403",
                "key limit exceeded",
                "insufficient credits",
                "quota exceeded",
            )
        )


def _raise_transport_error(exc: BaseException, base_url: str) -> None:
    """Re-raise openai transport/auth/API faults as LLMConnectionError.

    Any other exception is passed through untouched so programming bugs and a
    bad prompt aren't mislabelled as connectivity problems.
    """
    if isinstance(
        exc,
        (
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.AuthenticationError,
            openai.PermissionDeniedError,
            openai.RateLimitError,
            openai.APIError,
        ),
    ):
        status_code = getattr(exc, "status_code", None)
        raise LLMConnectionError(base_url, f"{type(exc).__name__}: {exc}", status_code=status_code) from exc
    raise exc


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

    def estimate_cost(self, input_tokens: int, output_tokens: int, model: str) -> float:
        ip, op = self.pricing.get(model) or DEFAULT_PRICING.get(model) or DEFAULT_PRICING.get("*", (0.0, 0.0))
        return (int(input_tokens) * ip + int(output_tokens) * op) / 1_000_000.0

    def record(self, input_tokens: int, output_tokens: int, cost: float | None, model: str) -> float:
        with self._lock:
            self.tokens_in += input_tokens
            self.tokens_out += output_tokens
            if cost is None:
                cost = self.estimate_cost(input_tokens, output_tokens, model)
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
        return cost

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


def _parse_tool_args(raw: str) -> dict[str, Any]:
    """Parse tool-call JSON arguments, salvaging truncated JSON strings if output hit max_tokens."""
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:  # noqa: BLE001
        pass
    # Try closing an unterminated string/object (common when long write_section hits token limit)
    for suffix in ('"}', '"\n}', '"]}'):
        try:
            parsed = json.loads(raw + suffix)
            if isinstance(parsed, dict):
                return parsed
        except Exception:  # noqa: BLE001
            pass
    return {}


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
            raw_args = getattr(tc.function, "arguments", "{}") or "{}"
            args = _parse_tool_args(raw_args)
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
        cost = float(resp.usage.total_cost)
    except Exception:
        pass
    return inp, out, cost


class LLMClient:
    def __init__(self, config: LLMConfig, budget: Budget) -> None:
        self.config = config
        self.budget = budget
        self.last_finish_reason: str = ""
        self.last_from_reasoning: bool = False  # finish_reason of the most recent chat/chat_stream call
        self._client = None
        if config.api_key:
            self._client = OpenAI(
                api_key=config.api_key,
                base_url=config.base_url,
                timeout=config.timeout,
                max_retries=config.max_retries,
            )

    def _request_kwargs(
        self,
        messages: list[dict[str, Any]],
        tools: Iterable[dict[str, Any]] | None,
        *,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"model": self.config.model, "messages": messages, "temperature": self.config.temperature}
        if tools:
            kwargs["tools"] = list(tools)
        eff_max = self.config.max_output_tokens if max_tokens is None else int(max_tokens)
        if eff_max:
            kwargs["max_tokens"] = eff_max
        eff_reason = getattr(self.config, "reasoning_effort", "") if reasoning_effort is None else reasoning_effort
        if eff_reason:
            kwargs["reasoning_effort"] = eff_reason
        return kwargs

    def ping(self, timeout: float = 8.0) -> None:
        """Lightweight connectivity check; raises LLMConnectionError if unreachable.

        Uses a short-lived client with retries disabled and a small timeout so boot
        isn't held up. Non-fatal at startup: it only reports, the harness still comes up.
        """
        if not self.config.api_key:
            return
        client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            timeout=timeout,
            max_retries=0,
        )
        try:
            client.chat.completions.create(
                model=self.config.model,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=1,
            )
        except Exception as exc:  # noqa: BLE001
            _raise_transport_error(exc, self.config.base_url)
            raise

    def _complete(
        self,
        messages: list[dict[str, Any]],
        tools: Iterable[dict[str, Any]] | None = None,
        temperature: float | None = None,
        *,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> Any:
        if not self._client:
            raise RuntimeError("LLMClient has no api_key configured; cannot call LLM")
        kwargs = self._request_kwargs(messages, tools, max_tokens=max_tokens, reasoning_effort=reasoning_effort)
        kwargs["temperature"] = self.config.temperature if temperature is None else temperature
        t0 = time.monotonic()
        try:
            resp = self._client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            _raise_transport_error(exc, self.config.base_url)
            raise
        elapsed = time.monotonic() - t0
        inp, out, cost = _extract_usage(resp, self.config.model)
        resolved_cost = self.budget.record(inp, out, cost, self.config.model)
        choice = resp.choices[0]
        self.last_finish_reason = str(choice.finish_reason or "")
        msg = getattr(choice, "message", None)
        content = getattr(msg, "content", None) or ""
        reasoning = (
            getattr(msg, "reasoning_content", None)
            or getattr(msg, "reasoning", None)
            or ""
        )
        self.last_from_reasoning = bool(not content.strip() and reasoning)
        _log.info(
            "llm model=%s in=%d out=%d cost=$%.5f finish=%s reasoning=%s elapsed=%.1fs",
            self.config.model,
            inp,
            out,
            resolved_cost,
            self.last_finish_reason or "-",
            self.last_from_reasoning,
            elapsed,
        )
        return choice

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Iterable[dict[str, Any]] | None = None,
        temperature: float | None = None,
        *,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> str:
        extra: dict[str, Any] = {}
        if max_tokens is not None:
            extra["max_tokens"] = max_tokens
        if reasoning_effort is not None:
            extra["reasoning_effort"] = reasoning_effort
        choice = self._complete(messages, tools, temperature, **extra)
        content = getattr(choice.message, "content", None) or ""
        self.last_from_reasoning = False
        if not content.strip():
            reasoning = (
                getattr(choice.message, "reasoning_content", None)
                or getattr(choice.message, "reasoning", None)
                or ""
            )
            if reasoning:
                content = reasoning
                self.last_from_reasoning = True
        return content

    def chat_tools(
        self,
        messages: list[dict[str, Any]],
        tools: Iterable[dict[str, Any]],
        temperature: float | None = None,
        *,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> "ChatResult":
        """Non-streaming tool-calling turn.

        Returns both the assistant's text content and any tool_calls it made
        (already JSON-parsed), so the harness can execute them and continue.
        """
        extra: dict[str, Any] = {}
        if max_tokens is not None:
            extra["max_tokens"] = max_tokens
        if reasoning_effort is not None:
            extra["reasoning_effort"] = reasoning_effort
        choice = self._complete(messages, tools, temperature, **extra)
        return ChatResult.from_choice(choice)

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        on_delta: Callable[[str], None] | None = None,
        tools: Iterable[dict[str, Any]] | None = None,
        temperature: float | None = None,
        *,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> str:
        """Stream the LLM response; on_delta is called per token. Returns the full text.
        Usage/cost is recorded once the stream finishes."""
        if not self._client:
            raise RuntimeError("LLMClient has no api_key configured; cannot call LLM")
        kwargs = self._request_kwargs(messages, tools, max_tokens=max_tokens, reasoning_effort=reasoning_effort)
        kwargs["temperature"] = self.config.temperature if temperature is None else temperature
        kwargs["stream"] = True
        kwargs["stream_options"] = {"include_usage": True}
        try:
            stream = self._client.chat.completions.create(**kwargs)
        except (openai.BadRequestError, openai.APIError):
            kwargs.pop("stream_options", None)
            try:
                stream = self._client.chat.completions.create(**kwargs)
            except Exception as exc:  # noqa: BLE001
                _raise_transport_error(exc, self.config.base_url)
                raise
        except Exception as exc:  # noqa: BLE001
            _raise_transport_error(exc, self.config.base_url)
            raise
        chunks: list[str] = []
        reasoning: list[str] = []
        self.last_finish_reason = ""
        self.last_from_reasoning = False
        inp, out, cost = 0, 0, None
        try:
            for ev in stream:
                reason = None
                fr = None
                try:
                    u = getattr(ev, "usage", None)
                    if u is not None:
                        inp = int(getattr(u, "prompt_tokens", 0) or 0)
                        out = int(getattr(u, "completion_tokens", 0) or 0)
                        try:
                            if getattr(u, "total_cost", None) is not None:
                                cost = float(u.total_cost)
                        except Exception:
                            pass
                except Exception:
                    pass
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
        except Exception as exc:  # noqa: BLE001
            _raise_transport_error(exc, self.config.base_url)
            raise
        full = "".join(chunks)
        if not full and reasoning:
            # Some reasoning models only stream chain-of-thought; fall back so the
            # call isn't silently empty, while flagging last_from_reasoning.
            full = "".join(reasoning)
            self.last_from_reasoning = True
        # usage may also be attached to the stream object itself
        if not inp and not out:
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
    client = OpenAI(api_key=config.api_key, base_url=config.base_url, timeout=float(config.timeout or 60.0), max_retries=1)
    model = config.model_name

    class _Embed:
        def embed_query(self, text: str) -> list[float]:
            resp = client.embeddings.create(model=model, input=[text])
            return list(resp.data[0].embedding)

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            if not texts:
                return []
            resp = client.embeddings.create(model=model, input=list(texts))
            ordered = sorted(resp.data, key=lambda d: getattr(d, "index", 0))
            return [list(d.embedding) for d in ordered]

    return _Embed()