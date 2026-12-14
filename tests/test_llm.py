from __future__ import annotations

import openai
import pytest

from erebor.config import LLMConfig
from erebor.llm import Budget, DEFAULT_PRICING, LLMClient, LLMConnectionError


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


def _fake_llm_client(boom):
    """LLMClient whose transport create() raises `boom` (an openai error)."""
    cfg = LLMConfig(api_key="x", base_url="http://llm.test/v1")
    client = LLMClient(cfg, Budget())

    def _boom(*_a, **_k):
        raise boom

    client._client = type(
        "_S",
        (),
        {"chat": type("_C", (), {"completions": type("_P", (), {"create": _boom})()})()},
    )()
    return client


def _fault(kind):
    """Build an httpx-backed openai exception of the given kind."""
    import httpx

    req = httpx.Request("POST", "http://llm.test/v1/chat/completions")
    resp = httpx.Response(500, request=req)
    if kind is openai.APIConnectionError:
        return kind(message="connection refused", request=req)
    if kind is openai.APITimeoutError:
        return kind(request=req)
    if kind is openai.APIError:
        return kind("nope", req, body=None)
    return kind("nope", response=resp, body=None)


@pytest.mark.parametrize("kind", [
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.AuthenticationError,
    openai.RateLimitError,
    openai.APIError,
    openai.PermissionDeniedError,
])
def test_transport_failure_raises_llm_connection_error(kind):
    cfg = LLMConfig(api_key="x", base_url="http://llm.test/v1")
    client = _fake_llm_client(_fault(kind))

    with pytest.raises(LLMConnectionError) as ei:
        client.chat([{"role": "user", "content": "hi"}])
    assert "http://llm.test/v1" in str(ei.value)
    assert ei.value.base_url == "http://llm.test/v1"


def test_chat_stream_records_chunk_usage():
    cfg = LLMConfig(api_key="x", base_url="http://llm.test/v1", model="gpt-4o-mini")
    b = Budget()
    client = LLMClient(cfg, b)

    class _Chunk:
        def __init__(self, content=None, finish_reason=None, usage=None):
            self.choices = (
                [type("_Ch", (), {"delta": type("_D", (), {"content": content, "reasoning_content": None})(), "finish_reason": finish_reason})()]
                if content is not None or finish_reason is not None
                else []
            )
            self.usage = usage

    usage_obj = type("_U", (), {"prompt_tokens": 120, "completion_tokens": 30, "total_cost": None})()
    chunks = [_Chunk(content="Hello "), _Chunk(content="world", finish_reason="stop"), _Chunk(usage=usage_obj)]
    client._client = type(
        "_S",
        (),
        {"chat": type("_C", (), {"completions": type("_P", (), {"create": lambda *_a, **_k: iter(chunks)})()})()},
    )()
    deltas = []
    text = client.chat_stream([{"role": "user", "content": "hi"}], on_delta=deltas.append)
    assert text == "Hello world"
    assert "".join(deltas) == "Hello world"
    assert b.tokens_in == 120
    assert b.tokens_out == 30
    assert b.cost > 0


def test_chat_falls_back_to_reasoning_content_when_content_empty():
    cfg = LLMConfig(api_key="x", base_url="http://llm.test/v1", model="gpt-4o-mini")
    b = Budget()
    client = LLMClient(cfg, b)

    msg = type("_M", (), {"content": "", "reasoning_content": "VERIFIED: from reasoning"})()
    choice = type("_Ch", (), {"message": msg, "finish_reason": "stop"})()
    resp = type("_R", (), {"choices": [choice], "usage": None})()
    client._client = type(
        "_S",
        (),
        {"chat": type("_C", (), {"completions": type("_P", (), {"create": lambda *_a, **_k: resp})()})()},
    )()
    assert client.chat([{"role": "user", "content": "hi"}]) == "VERIFIED: from reasoning"


def test_request_kwargs_per_call_overrides():
    cfg = LLMConfig(api_key="x", model="qwen/qwen3.8-flash", max_output_tokens=8192, reasoning_effort="medium")
    client = LLMClient(cfg, Budget())

    base = client._request_kwargs([{"role": "user", "content": "hi"}], None)
    assert base["max_tokens"] == 8192
    assert base["reasoning_effort"] == "medium"

    overridden = client._request_kwargs(
        [{"role": "user", "content": "hi"}], None, max_tokens=16384, reasoning_effort="low"
    )
    assert overridden["max_tokens"] == 16384
    assert overridden["reasoning_effort"] == "low"
    # Config itself is untouched
    assert cfg.max_output_tokens == 8192
    assert cfg.reasoning_effort == "medium"


def test_chat_stream_includes_stream_options_and_tracks_reasoning():
    cfg = LLMConfig(api_key="x", base_url="http://llm.test/v1", model="gpt-4o-mini")
    b = Budget()
    client = LLMClient(cfg, b)
    seen_kwargs = {}

    class _Chunk:
        def __init__(self, reason=None, finish_reason=None):
            self.choices = [
                type("_Ch", (), {"delta": type("_D", (), {"content": None, "reasoning_content": reason})(), "finish_reason": finish_reason})()
            ]
            self.usage = None

    def _create(_self, **kw):
        seen_kwargs.update(kw)
        return iter([_Chunk(reason="thinking...", finish_reason="length")])

    client._client = type("_S", (), {"chat": type("_C", (), {"completions": type("_P", (), {"create": _create})()})()})()
    out = client.chat_stream([{"role": "user", "content": "hi"}])
    assert seen_kwargs.get("stream_options") == {"include_usage": True}
    assert out == "thinking..."
    assert client.last_from_reasoning is True


def test_budget_merge_pricing_to_dict_and_thread_local_meta():
    import threading

    b = Budget(pricing={"local-model": (1.0, 2.0)})
    b.merge_pricing({"local-model": {"input": 9.0, "output": 9.0}, "remote-dict": {"input": 0.5, "output": 1.5}, "remote-tuple": (0.2, 0.4)})
    assert b.pricing["local-model"] == (1.0, 2.0)  # local override wins
    assert b.pricing["remote-dict"] == (0.5, 1.5)
    assert b.pricing["remote-tuple"] == (0.2, 0.4)

    b.record(100, 50, 0.05, "m-big")
    b.record(10, 5, 0.01, "m-small")
    d = b.to_dict()
    assert d["tokens_in"] == 110 and d["tokens_out"] == 55
    assert [m["model"] for m in d["by_model"]] == ["m-big", "m-small"]

    c_live = LLMClient(LLMConfig(api_key="sk-live"), b)
    c_empty = LLMClient(LLMConfig(api_key=""), b)
    assert c_live.has_live_api_key() is True
    assert c_empty.has_live_api_key() is False

    # Thread-local last_finish_reason / last_from_reasoning isolation
    c_live.last_finish_reason = "stop"
    c_live.last_from_reasoning = False
    other: dict[str, object] = {}

    def _worker():
        other["initial"] = (c_live.last_finish_reason, c_live.last_from_reasoning)
        c_live.last_finish_reason = "length"
        c_live.last_from_reasoning = True

    t = threading.Thread(target=_worker)
    t.start()
    t.join()
    assert other["initial"] == ("", False)
    assert c_live.last_finish_reason == "stop"
    assert c_live.last_from_reasoning is False


def test_ca_file_parsed_inherited_and_wired_to_all_llm_clients(tmp_path, monkeypatch):
    import ssl
    from types import SimpleNamespace
    import httpx
    import erebor.llm as llm_mod
    from erebor.config import (
        EmbeddingsConfig,
        LLMConfig,
        load_agent_config,
        load_erebor_config,
        load_orchestrator_config,
    )

    # Create a dummy file for path existence; stub ssl.create_default_context to record cafile
    ca_path = tmp_path / "corp-ca.pem"
    ca_path.write_text("-----BEGIN CERTIFICATE-----\nDUMMY\n-----END CERTIFICATE-----\n", encoding="utf-8")

    # 1. Config parsing & inheritance across erebor.toml, orchestrator.toml, agent.toml
    erebor_toml = tmp_path / "erebor.toml"
    erebor_toml.write_text('[llm]\napi_key = "k"\nca_file = "corp-ca.pem"\n[embeddings]\nmodel_name = "emb"\n', encoding="utf-8")
    ecfg = load_erebor_config(erebor_toml)
    assert ecfg.llm.ca_file == str(ca_path.resolve())
    assert ecfg.embeddings.ca_file == str(ca_path.resolve())

    orch_toml = tmp_path / "orchestrator.toml"
    orch_toml.write_text('[llm]\napi_key = "k"\nca_file = "corp-ca.pem"\n', encoding="utf-8")
    ocfg = load_orchestrator_config(orch_toml)
    assert ocfg.llm.ca_file == str(ca_path.resolve())

    agent_toml = tmp_path / "agent.toml"
    agent_toml.write_text(
        '[llm]\napi_key = "k"\nca_file = "corp-ca.pem"\n[llm.hard]\nmodel = "gpt-4o"\n',
        encoding="utf-8",
    )
    acfg = load_agent_config(agent_toml)
    assert acfg.llm.ca_file == str(ca_path.resolve())
    assert acfg.llm_for_difficulty("hard").ca_file == str(ca_path.resolve())

    # 2. Missing ca_file fails fast with FileNotFoundError
    with pytest.raises(FileNotFoundError, match="ca_file not found"):
        LLMClient(LLMConfig(api_key="k", ca_file=str(tmp_path / "missing.pem")), Budget())

    # 3. Valid ca_file wires ssl.create_default_context(cafile=...) + httpx.Client into LLMClient, ping(), and embeddings_client
    seen_cafiles: list[str] = []
    seen_http_clients: list[object] = []

    orig_create_ctx = ssl.create_default_context

    def _fake_ssl_ctx(*, cafile=None):
        seen_cafiles.append(str(cafile))
        return orig_create_ctx()

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            seen_http_clients.append(kwargs.get("http_client"))
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda **_kw: SimpleNamespace(choices=[]))
            )

    monkeypatch.setattr(llm_mod.ssl, "create_default_context", _fake_ssl_ctx)
    monkeypatch.setattr(llm_mod, "OpenAI", _FakeOpenAI)

    client = LLMClient(LLMConfig(api_key="k", ca_file=str(ca_path)), Budget())
    client.ping(timeout=2.0)
    llm_mod.embeddings_client(EmbeddingsConfig(api_key="k", ca_file=str(ca_path)))

    assert seen_cafiles == [str(ca_path), str(ca_path), str(ca_path)]
    assert len(seen_http_clients) == 3
    assert all(isinstance(hc, httpx.Client) for hc in seen_http_clients)
    for hc in seen_http_clients:
        hc.close()


def test_request_kwargs_trims_messages_to_max_input_tokens():
    cfg = LLMConfig(api_key="x", model="gpt-4o-mini", max_input_tokens=500, max_output_tokens=200)
    assert cfg.context_length == 700
    client = LLMClient(cfg, Budget())

    big_tool = "OUTPUT_LINE " * 1000  # ~12000 chars (~3000 tokens)
    msgs = [
        {"role": "system", "content": "You are a researcher."},
        {"role": "user", "content": "Analyze the data."},
        {"role": "tool", "tool_call_id": "t1", "content": big_tool},
        {"role": "user", "content": "Summarize now."},
    ]
    kw = client._request_kwargs(msgs, None)
    assert len(kw["messages"]) <= len(msgs)
    assert "trimmed to fit max_input_tokens" in kw["messages"][2]["content"]
    # Original list was not mutated in place
    assert msgs[2]["content"] == big_tool

    # When max_input_tokens=0 (unlimited), messages are untouched
    cfg_unlim = LLMConfig(api_key="x", model="gpt-4o-mini", max_input_tokens=0, max_output_tokens=200)
    assert cfg_unlim.context_length == 200
    kw_unlim = LLMClient(cfg_unlim, Budget())._request_kwargs(msgs, None)
    assert kw_unlim["messages"] is msgs


def test_embeddings_client_records_usage_and_cost_to_budget(monkeypatch):
    from types import SimpleNamespace
    from erebor import llm as llm_mod
    from erebor.config import EmbeddingsConfig

    recorded: list[tuple[int, int, float, str]] = []
    budget = Budget(pricing={"openai/text-embedding-3-small": (0.02, 0.0)})
    budget.on_record = lambda inp, out, cost, model: recorded.append((inp, out, cost, model))

    class FakeEmbEndpoint:
        def create(self, model, input):  # noqa: A002
            if len(input) == 1:
                # OpenRouter-style usage with cost in model_extra
                usage = SimpleNamespace(prompt_tokens=100, total_tokens=100, model_extra={"cost": 0.0005})
                data = [SimpleNamespace(index=0, embedding=[0.1, 0.2])]
            else:
                # OpenAI-style usage with total_tokens only -> priced via Budget.pricing
                usage = SimpleNamespace(prompt_tokens=0, total_tokens=500)
                data = [
                    SimpleNamespace(index=1, embedding=[0.3, 0.4]),
                    SimpleNamespace(index=0, embedding=[0.5, 0.6]),
                ]
            return SimpleNamespace(data=data, usage=usage)

    fake_openai = SimpleNamespace(embeddings=FakeEmbEndpoint())
    monkeypatch.setattr(llm_mod, "_build_openai_client", lambda **kw: fake_openai)

    emb = llm_mod.embeddings_client(
        EmbeddingsConfig(api_key="k", model_name="openai/text-embedding-3-small"),
        budget=budget,
    )
    vec = emb.embed_query("hello")
    assert vec == [0.1, 0.2]
    vecs = emb.embed_documents(["a", "b"])
    assert vecs == [[0.5, 0.6], [0.3, 0.4]]

    assert budget.tokens_in == 600
    assert budget.tokens_out == 0
    assert "openai/text-embedding-3-small" in budget.by_model
    # 0.0005 (direct) + 500/1e6 * 0.02 (pricing fallback) = 0.00051
    assert abs(budget.cost - 0.00051) < 1e-9
    assert len(recorded) == 2




