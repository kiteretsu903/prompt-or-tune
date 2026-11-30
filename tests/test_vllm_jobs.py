"""Exercise job functions with fake Modal/vLLM, never importing a GPU runtime."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


@pytest.fixture
def job(monkeypatch):
    class Image:
        @classmethod
        def from_registry(cls, *args, **kwargs):
            return cls()

        def __getattr__(self, name):
            return lambda *a, **k: self

    class App:
        def __init__(self, name):
            self.configs = []

        def function(self, **kwargs):
            self.configs.append(kwargs)
            return lambda f: f

    commits = []
    modal = NS(
        Image=Image,
        App=App,
        Volume=NS(from_name=lambda name, **k: NS(commit=lambda: commits.append(name))),
    )
    monkeypatch.setitem(sys.modules, "modal", modal)
    calls = []
    templates = []
    loads = []

    class LLM:
        def __init__(self, **kwargs):
            loads.append(kwargs)

        def get_tokenizer(self):
            def template(messages, **kwargs):
                templates.append(kwargs)
                return messages[-1]["content"]

            return NS(apply_chat_template=template)

        def generate(self, prompts, params, **kwargs):
            calls.append((prompts, kwargs))
            return [
                NS(
                    prompt_token_ids=[1, 2],
                    outputs=[NS(text='{"sql":"SELECT 1"}', token_ids=[3], finish_reason="stop")],
                )
                for _ in prompts
            ]

    monkeypatch.setitem(sys.modules, "vllm", NS(LLM=LLM, SamplingParams=lambda **k: k))
    monkeypatch.setitem(sys.modules, "vllm.lora.request", NS(LoRARequest=lambda *a: a))
    spec = importlib.util.spec_from_file_location("test_bird_vllm", Path("modal_jobs/vllm_eval.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.test_commits = commits
    return module, calls, templates, loads


def requests():
    return [
        {"example_id": str(i), "db_id": db, "messages": [{"role": "user", "content": db}]}
        for i, db in enumerate(["z", "a"])
    ]


def test_batch_cache_locality_lora_and_telemetry(job):
    module, calls, templates, loads = job
    out = module.batch_generate_h100(requests(), lora_adapter_path="/adapters/one")
    assert calls[0][0] == ["a", "z"]
    assert [r["example_id"] for r in out] == ["1", "0"]
    assert out[0]["input_tokens"] == 2 and out[0]["output_tokens"] == 1
    assert out[0]["raw_output"] and out[0]["batch_wall_ms"] >= 0
    assert "api_latency_ms" not in out[0]
    assert loads[0]["dtype"] == "bfloat16" and loads[0]["enable_prefix_caching"]
    assert loads[0]["enable_lora"] and loads[0]["max_model_len"] == 8192
    assert templates == [{"tokenize": False, "add_generation_prompt": True}] * 2
    assert calls[0][1]["lora_request"]
    assert [c["gpu"] for c in module.app.configs] == ["H100", "L4", "H100"]


def test_gpu_cost_includes_model_loading(job, monkeypatch):
    module, _, _, _ = job
    ticks = iter([10.0, 20.0, 22.0, 25.0])
    monkeypatch.setattr(module.time, "monotonic", lambda: next(ticks))
    out = module.batch_generate_h100(requests())
    assert out[0]["gpu_wall_s"] == 15
    assert out[0]["estimated_gpu_cost_usd"] == pytest.approx(15 * 0.001097 / 2)
    assert sum(r["estimated_gpu_cost_usd"] for r in out) == pytest.approx(15 * 0.001097)


def test_adapter_rank_and_cache_commits(job):
    module, _, _, loads = job
    module.batch_generate_h100(requests(), lora_adapter_path="/adapters/one")
    assert loads[0]["max_lora_rank"] == 64
    assert module.test_commits == ["huggingface-cache", "vllm-cache"]


def test_cache_commits_on_generation_failure(job, monkeypatch):
    module, _, _, _ = job

    def fail(*args, **kwargs):
        raise RuntimeError("GPU failure")

    monkeypatch.setattr(sys.modules["vllm"].LLM, "generate", fail)
    with pytest.raises(RuntimeError, match="GPU failure"):
        module.batch_generate_h100(requests())
    assert module.test_commits == ["huggingface-cache", "vllm-cache"]


def stream_client(events, clock):
    class Stream:
        async def __aiter__(self):
            for at, event in events:
                clock[0] = at
                if isinstance(event, Exception):
                    raise event
                yield event
            clock[0] = 0.2

        async def close(self):
            pass

    async def create(**kwargs):
        assert kwargs["stream"] is True
        assert kwargs["stream_options"] == {"include_usage": True}
        return Stream()

    return NS(chat=NS(completions=NS(create=create)))


def chunk(content=None, finish=None, usage=None):
    return NS(
        choices=[] if usage else [NS(delta=NS(content=content), finish_reason=finish)], usage=usage
    )


def test_streaming_ttft_ignores_role_chunks_and_keeps_usage(job, monkeypatch):
    import asyncio

    module, _, _, _ = job
    clock = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    usage = NS(prompt_tokens=11, completion_tokens=3, prompt_tokens_details=NS(cached_tokens=5))
    client = stream_client(
        [
            (0.01, chunk()),
            (0.02, chunk("")),
            (0.04, chunk('{"sql":')),
            (0.1, chunk('"SELECT 1"}', "stop")),
            (0.15, chunk(usage=usage)),
        ],
        clock,
    )
    result = asyncio.run(module._stream_completion(client, requests()[0], "model", 42, 100))
    assert result["ttft_ms"] == pytest.approx(40)
    assert result["api_latency_ms"] == pytest.approx(200)
    assert result["raw_output"] == '{"sql":"SELECT 1"}'
    assert result["finish_reason"] == "stop"
    assert (result["input_tokens"], result["output_tokens"], result["cached_tokens"]) == (11, 3, 5)


@pytest.mark.parametrize(
    "events,expected,ttft",
    [
        ([(0.03, chunk("partial")), (0.08, RuntimeError("disconnected"))], "partial", 30),
        ([(0.08, RuntimeError("unavailable"))], "", None),
        ([(0.01, chunk())], "", None),
    ],
)
def test_streaming_failures_preserve_partial_output(job, monkeypatch, events, expected, ttft):
    import asyncio

    module, _, _, _ = job
    clock = [0.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    result = asyncio.run(
        module._stream_completion(stream_client(events, clock), requests()[0], "model", 42, 100)
    )
    assert result["raw_output"] == expected
    assert result["ttft_ms"] == ttft
    assert result["error"]
    assert result["api_latency_ms"] > 0


@pytest.mark.parametrize(
    "name,gpu", [("online_latency_probe_l4", "L4"), ("online_latency_probe_h100", "H100")]
)
@pytest.mark.parametrize("adapter", [None, "/adapters/one"])
def test_online_probe_http_streaming_and_teardown(job, monkeypatch, name, gpu, adapter):
    import httpx
    import openai

    module, calls, _, _ = job
    commands, signals, payloads, health = [], [], [], []
    process = NS(pid=12345, poll=lambda: None, wait=lambda **k: 0)

    def popen(command, **kwargs):
        commands.append((command, kwargs))
        return process

    async def get(self, url, **kwargs):
        health.append(url)
        return httpx.Response(200)

    class Client:
        def __init__(self, **kwargs):
            assert kwargs["base_url"] == "http://127.0.0.1:8000/v1"
            assert kwargs["max_retries"] == 0
            self.chat = NS(completions=NS(create=self.create))

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def create(self, **kwargs):
            payloads.append(kwargs)
            assert kwargs["model"] == ("bird-adapter" if adapter else module.MODEL_ID)
            assert kwargs["stream"] is True

            class Stream:
                async def __aiter__(self):
                    yield chunk('{"sql":"SELECT 1"}', "stop")

                async def close(self):
                    pass

            return Stream()

    monkeypatch.setattr("subprocess.Popen", popen)
    monkeypatch.setattr("os.killpg", lambda pid, sig: signals.append((pid, sig)))
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    monkeypatch.setattr(openai, "AsyncOpenAI", Client)
    result = getattr(module, name)(requests(), warmup_n=2, lora_adapter_path=adapter)
    assert len(payloads) == 4 and not calls
    assert health == ["http://127.0.0.1:8000/health"]
    command, options = commands[0]
    assert command[:3] == ["vllm", "serve", module.MODEL_ID]
    assert "--enable-prefix-caching" in command and command[command.index("--port") + 1] == "8000"
    assert options["start_new_session"] is True and signals
    if adapter:
        assert command[command.index("--max-lora-rank") + 1] == "64"
        assert command[command.index("--lora-modules") + 1] == "bird-adapter=/adapters/one"
    else:
        assert "--enable-lora" not in command
    assert len(result["items"]) == 2
    assert all(r["api_latency_ms"] >= r["ttft_ms"] >= 0 for r in result["items"])
    assert result["p50_ttft_ms"] is not None and result["p95_ttft_ms"] is not None
    assert result["p95_api_latency_ms"] >= result["p50_api_latency_ms"]
    assert (
        result["latency_scope"]
        == "warm local OpenAI-compatible vLLM server (HTTP streaming; excludes external internet RTT)"
    )
    assert result["estimated_gpu_cost_usd"] == pytest.approx(
        result["gpu_wall_s"] * module.GPU_RATES_USD_PER_S[gpu]
    )
    assert module.test_commits == ["huggingface-cache", "vllm-cache"]


def test_probe_tears_down_when_server_exits(job, monkeypatch):
    module, _, _, _ = job
    signals = []
    monkeypatch.setattr(
        "subprocess.Popen", lambda *a, **k: NS(pid=12345, poll=lambda: 1, wait=lambda **k: 1)
    )
    monkeypatch.setattr("os.killpg", lambda *a: signals.append(a))
    with pytest.raises(RuntimeError, match="server"):
        module.online_latency_probe_l4(requests())
    assert signals
    assert module.test_commits == ["huggingface-cache", "vllm-cache"]
