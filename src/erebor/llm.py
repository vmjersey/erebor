"""LLM and embedding clients with token/cost capture against OpenAI-compatible endpoints.

A Budget object holds cumulative counters; every call updates them. Monetary cost is taken
from the API when provided, otherwise estimated from the config pricing table (per 1M tokens).
"""
from __future__ import annotations

import json
import logging
import ssl
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import httpx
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

    def merge_pricing(self, raw_pricing: dict[str, Any] | None) -> None:
        """Merge remote pricing entries without overwriting local explicit entries."""
        if not isinstance(raw_pricing, dict):
            return
        with self._lock:
            for model, rates in raw_pricing.items():
                key = str(model)
                if key in self.pricing:
                    continue
                if isinstance(rates, dict):
                    self.pricing[key] = (float(rates.get("input", 0.0)), float(rates.get("output", 0.0)))
                elif isinstance(rates, (list, tuple)) and len(rates) == 2:
                    self.pricing[key] = (float(rates[0]), float(rates[1]))

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            by_model = [
                {
                    "model": m,
                    "tokens_in": u.tokens_in,
                    "tokens_out": u.tokens_out,
                    "cost": u.cost,
                }
                for m, u in self.by_model.items()
            ]
            by_model.sort(key=lambda x: -x["cost"])
            return {
                "tokens_in": self.tokens_in,
                "tokens_out": self.tokens_out,
                "cost": self.cost,
                "max_tokens": int(self.caps.max_tokens or 0),
                "max_money": float(self.caps.max_money or 0.0),
                "exhausted": bool(self.exhausted()),
                "by_model": by_model,
            }

    def exhausted(self) -> str | None:
        if self.caps.max_tokens and self.total_tokens >= self.caps.max_tokens:
            return "budget_exhausted"
        if self.caps.max_money and self.cost >= self.caps.max_money:
            return "budget_exhausted"
        return None


class TaggedBudget:
    """Thin proxy around Budget that also invokes a callback with every recorded delta."""

    def __init__(self, inner: Budget, on_record: Callable[[int, int, float, str], None]) -> None:
        self._inner = inner
        self._on_record = on_record

    def record(self, input_tokens: int, output_tokens: int, cost: float | None, model: str) -> float:
        resolved_cost = self._inner.record(input_tokens, output_tokens, cost, model)
        self._on_record(int(input_tokens), int(output_tokens), float(resolved_cost), str(model or ""))
        return resolved_cost

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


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
    except json.JSONDecodeError:
        pass
    # Try closing an unterminated string/object (common when long write_section hits token limit)
    for suffix in ('"}', '"\n}', '"]}'):
        try:
            parsed = json.loads(raw + suffix)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    _log.warning("failed to parse tool-call JSON arguments (len=%d): %.120r", len(raw), raw)
    return {}


@dataclass
class ChatResult:
    content: str
    tool_calls: list[ChatToolCall] = field(default_factory=list)
    finish_reason: str = ""
    from_reasoning: bool = False

    @classmethod
    def from_choice(
        cls,
        choice: Any,
        *,
        finish_reason: str = "",
        from_reasoning: bool = False,
    ) -> "ChatResult":
        msg = choice.message
        content = getattr(msg, "content", None) or ""
        calls: list[ChatToolCall] = []
        for tc in getattr(msg, "tool_calls", None) or []:
            raw_args = getattr(tc.function, "arguments", "{}") or "{}"
            args = _parse_tool_args(raw_args)
            calls.append(ChatToolCall(id=tc.id, name=tc.function.name, arguments=args))
        return cls(
            content=content,
            tool_calls=calls,
            finish_reason=finish_reason or str(getattr(choice, "finish_reason", "") or ""),
            from_reasoning=from_reasoning,
        )


def _usage_from_obj(usage_obj: Any) -> tuple[int, int, float | None] | None:
    """Extract (prompt_tokens, completion_tokens, total_cost_or_None) from an OpenAI usage object."""
    if usage_obj is None:
        return None
    try:
        inp = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        out = int(getattr(usage_obj, "completion_tokens", 0) or 0)
        if inp == 0 and out == 0:
            inp = int(getattr(usage_obj, "total_tokens", 0) or 0)
    except (TypeError, ValueError):
        return None
    cost: float | None = None
    raw_cost = getattr(usage_obj, "total_cost", None)
    if raw_cost is None:
        raw_cost = getattr(usage_obj, "cost", None)
    if raw_cost is None:
        extra = getattr(usage_obj, "model_extra", None)
        if isinstance(extra, dict):
            raw_cost = extra.get("total_cost") if extra.get("total_cost") is not None else extra.get("cost")
    if raw_cost is not None:
        try:
            cost = float(raw_cost)
        except (TypeError, ValueError):
            cost = None
    return inp, out, cost


def _extract_usage(resp: Any, model: str = "") -> tuple[int, int, float | None]:
    """Return (input_tokens, output_tokens, cost_or_None)."""
    del model  # retained for call-site compatibility
    parsed = _usage_from_obj(getattr(resp, "usage", None))
    return parsed if parsed is not None else (0, 0, None)


def _extract_choice_content(choice: Any) -> tuple[str, bool]:
    """Return (text, from_reasoning) for a completion choice, falling back to reasoning text if empty."""
    msg = getattr(choice, "message", None)
    content = getattr(msg, "content", None) or ""
    if content.strip():
        return content, False
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
    if reasoning:
        return reasoning, True
    return content, False


def _extract_stream_event(ev: Any) -> tuple[str | None, str | None, str | None, tuple[int, int, float | None] | None]:
    """Return (content_delta, reasoning_delta, finish_reason, usage_tuple) for one SSE chunk."""
    usage = _usage_from_obj(getattr(ev, "usage", None))
    try:
        choice = ev.choices[0]
        delta_obj = choice.delta
        content_delta = getattr(delta_obj, "content", None)
        reasoning_delta = getattr(delta_obj, "reasoning_content", None)
        finish_reason = getattr(choice, "finish_reason", None)
    except (IndexError, AttributeError, TypeError):
        return None, None, None, usage
    return content_delta, reasoning_delta, finish_reason, usage


def _build_openai_client(
    *,
    api_key: str,
    base_url: str,
    timeout: float,
    max_retries: int,
    ca_file: str = "",
) -> OpenAI:
    """Create an OpenAI client, wiring an optional custom PEM CA bundle via `httpx.Client`."""
    kwargs: dict[str, Any] = {
        "api_key": api_key,
        "base_url": base_url,
        "timeout": timeout,
        "max_retries": max_retries,
    }
    ca = (ca_file or "").strip()
    if ca:
        ca_path = Path(ca).expanduser()
        if not ca_path.is_file():
            raise FileNotFoundError(f"Configured [llm] ca_file not found: {ca_path}")
        ssl_ctx = ssl.create_default_context(cafile=str(ca_path))
        kwargs["http_client"] = httpx.Client(verify=ssl_ctx)
    return OpenAI(**kwargs)


def _estimate_message_tokens(msg: dict[str, Any]) -> int:
    """Rough token estimate (~4 chars/token) for a single chat message."""
    chars = len(str(msg.get("content") or ""))
    tcs = msg.get("tool_calls")
    if tcs:
        try:
            chars += len(json.dumps(tcs, default=str))
        except Exception:  # noqa: BLE001
            chars += len(str(tcs))
    return max(1, chars // 4) + 4


def _trim_messages_to_input_budget(
    messages: list[dict[str, Any]],
    max_input_tokens: int,
    *,
    context_length: int = 0,
) -> list[dict[str, Any]]:
    """Trim bulky tool/middle messages so estimated prompt tokens stay within `max_input_tokens`."""
    if max_input_tokens <= 0 or not messages:
        return messages
    est = sum(_estimate_message_tokens(m) for m in messages)
    if est <= max_input_tokens:
        return messages

    orig_est = est
    trimmed = [dict(m) for m in messages]

    # 1. Shrink oversized tool outputs first (oldest to newest), preserving head/tail.
    for m in trimmed:
        if est <= max_input_tokens:
            break
        if m.get("role") == "tool":
            content = str(m.get("content") or "")
            if len(content) > 1200:
                m["content"] = content[:500] + "\n...[trimmed to fit max_input_tokens]...\n" + content[-500:]
                est = sum(_estimate_message_tokens(x) for x in trimmed)

    # 2. Drop oldest middle turns if still over budget (keep system + initial user + most recent message).
    head_keep = 2 if len(trimmed) > 3 and trimmed[0].get("role") == "system" else 1
    while est > max_input_tokens and len(trimmed) > head_keep + 1:
        trimmed.pop(head_keep)
        est = sum(_estimate_message_tokens(x) for x in trimmed)

    # 3. If a single message is still larger than the budget, truncate the largest non-system message.
    if est > max_input_tokens:
        budget_chars = max(256, max_input_tokens * 4)
        candidates = [i for i, m in enumerate(trimmed) if m.get("role") != "system"] or list(range(len(trimmed)))
        largest = max(candidates, key=lambda i: len(str(trimmed[i].get("content") or "")))
        content = str(trimmed[largest].get("content") or "")
        other_chars = sum(len(str(m.get("content") or "")) for i, m in enumerate(trimmed) if i != largest)
        allowed = max(256, budget_chars - other_chars)
        if len(content) > allowed:
            half = allowed // 2
            trimmed[largest]["content"] = (
                content[:half] + "\n...[trimmed to fit max_input_tokens]...\n" + content[-(allowed - half) :]
            )
            est = sum(_estimate_message_tokens(x) for x in trimmed)

    _log.warning(
        "llm input trimmed from ~%d to ~%d est tokens (max_input_tokens=%d context_length=%d)",
        orig_est,
        est,
        max_input_tokens,
        context_length,
    )
    return trimmed


class LLMClient:
    def __init__(self, config: LLMConfig, budget: Budget) -> None:
        self.config = config
        self.budget = budget
        self._local = threading.local()
        self._client = None
        if config.api_key:
            self._client = _build_openai_client(
                api_key=config.api_key,
                base_url=config.base_url,
                timeout=config.timeout,
                max_retries=config.max_retries,
                ca_file=getattr(config, "ca_file", ""),
            )

    @property
    def last_finish_reason(self) -> str:
        """Finish reason of the most recent chat/chat_stream call on this thread."""
        return str(getattr(self._local, "finish_reason", ""))

    @last_finish_reason.setter
    def last_finish_reason(self, value: str) -> None:
        self._local.finish_reason = str(value or "")

    @property
    def last_from_reasoning(self) -> bool:
        """True if the most recent chat/chat_stream call on this thread fell back to reasoning text."""
        return bool(getattr(self._local, "from_reasoning", False))

    @last_from_reasoning.setter
    def last_from_reasoning(self, value: bool) -> None:
        self._local.from_reasoning = bool(value)

    def has_live_api_key(self) -> bool:
        return bool((self.config.api_key or "").strip())

    def with_budget(self, budget: Any) -> "LLMClient":
        """Return a lightweight view sharing the underlying OpenAI client with a different Budget."""
        clone = object.__new__(LLMClient)
        clone.config = self.config
        clone.budget = budget
        clone._local = threading.local()
        clone._client = self._client
        return clone

    def _require_client(self) -> OpenAI:
        if not self._client:
            raise RuntimeError("LLMClient has no api_key configured; cannot call LLM")
        return self._client

    def _request_kwargs(
        self,
        messages: list[dict[str, Any]],
        tools: Iterable[dict[str, Any]] | None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        max_input = int(getattr(self.config, "max_input_tokens", 0) or 0)
        ctx_len = int(getattr(self.config, "context_length", 0) or 0)
        eff_messages = (
            _trim_messages_to_input_budget(messages, max_input, context_length=ctx_len)
            if max_input > 0
            else messages
        )
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": eff_messages,
            "temperature": self.config.temperature if temperature is None else temperature,
        }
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
        client = _build_openai_client(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            timeout=timeout,
            max_retries=0,
            ca_file=getattr(self.config, "ca_file", ""),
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
        client = self._require_client()
        kwargs = self._request_kwargs(
            messages,
            tools,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
        t0 = time.monotonic()
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            _raise_transport_error(exc, self.config.base_url)
            raise
        elapsed = time.monotonic() - t0
        inp, out, cost = _extract_usage(resp)
        resolved_cost = self.budget.record(inp, out, cost, self.config.model)
        choice = resp.choices[0]
        finish_reason = str(choice.finish_reason or "")
        _, from_reasoning = _extract_choice_content(choice)
        self.last_finish_reason = finish_reason
        self.last_from_reasoning = from_reasoning
        _log.info(
            "llm model=%s in=%d out=%d cost=$%.5f finish=%s reasoning=%s elapsed=%.1fs",
            self.config.model,
            inp,
            out,
            resolved_cost,
            finish_reason or "-",
            from_reasoning,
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
        choice = self._complete(
            messages,
            tools,
            temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
        content, from_reasoning = _extract_choice_content(choice)
        self.last_from_reasoning = from_reasoning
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
        choice = self._complete(
            messages,
            tools,
            temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
        _, from_reasoning = _extract_choice_content(choice)
        return ChatResult.from_choice(
            choice,
            finish_reason=str(getattr(choice, "finish_reason", "") or ""),
            from_reasoning=from_reasoning,
        )

    def _open_stream(self, kwargs: dict[str, Any]) -> Any:
        client = self._require_client()
        stream_kwargs = {**kwargs, "stream": True, "stream_options": {"include_usage": True}}
        try:
            return client.chat.completions.create(**stream_kwargs)
        except (openai.BadRequestError, openai.APIError):
            stream_kwargs.pop("stream_options", None)
            try:
                return client.chat.completions.create(**stream_kwargs)
            except Exception as exc:  # noqa: BLE001
                _raise_transport_error(exc, self.config.base_url)
                raise
        except Exception as exc:  # noqa: BLE001
            _raise_transport_error(exc, self.config.base_url)
            raise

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
        kwargs = self._request_kwargs(
            messages,
            tools,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
        stream = self._open_stream(kwargs)
        chunks: list[str] = []
        reasoning: list[str] = []
        finish_reason = ""
        from_reasoning = False
        inp, out, cost = 0, 0, None
        try:
            for ev in stream:
                delta, reason, fr, usage = _extract_stream_event(ev)
                if usage is not None:
                    inp, out, cost = usage
                if delta:
                    chunks.append(delta)
                    if on_delta:
                        on_delta(delta)
                elif reason:
                    reasoning.append(reason)
                if fr:
                    finish_reason = str(fr)
        except Exception as exc:  # noqa: BLE001
            _raise_transport_error(exc, self.config.base_url)
            raise
        full = "".join(chunks)
        if not full and reasoning:
            # Some reasoning models only stream chain-of-thought; fall back so the
            # call isn't silently empty, while flagging last_from_reasoning.
            full = "".join(reasoning)
            from_reasoning = True
        self.last_finish_reason = finish_reason
        self.last_from_reasoning = from_reasoning
        if not inp and not out:
            stream_usage = _usage_from_obj(getattr(stream, "usage", None))
            if stream_usage is not None:
                inp, out, cost = stream_usage
        self.budget.record(inp, out, cost, self.config.model)
        return full


def embeddings_client(config: EmbeddingsConfig, budget: Budget | None = None):
    """Return an object exposing embed_query(text)->list[float] (OpenAI compat)."""
    client = _build_openai_client(
        api_key=config.api_key,
        base_url=config.base_url,
        timeout=float(config.timeout or 60.0),
        max_retries=1,
        ca_file=getattr(config, "ca_file", ""),
    )
    model = config.model_name

    def _record_usage(resp: Any) -> None:
        if budget is None:
            return
        inp, out, cost = _extract_usage(resp, model)
        if inp > 0 or out > 0 or (cost is not None and cost > 0):
            budget.record(inp, out, cost, model)

    class _Embed:
        def embed_query(self, text: str) -> list[float]:
            resp = client.embeddings.create(model=model, input=[text])
            _record_usage(resp)
            return list(resp.data[0].embedding)

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            if not texts:
                return []
            resp = client.embeddings.create(model=model, input=list(texts))
            _record_usage(resp)
            ordered = sorted(resp.data, key=lambda d: getattr(d, "index", 0))
            return [list(d.embedding) for d in ordered]

    return _Embed()