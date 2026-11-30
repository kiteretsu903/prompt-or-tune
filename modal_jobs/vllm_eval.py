"""Modal H100 accuracy batches and warm sequential L4/H100 latency probes.

No remote work runs on import. Training must use the same apply_chat_template
arguments below: tokenize=False, add_generation_prompt=True.
"""

import asyncio
import os
import signal
import subprocess
import time

import modal

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0", "transformers==5.8.1", "huggingface-hub", "httpx", "openai")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)
volumes = {
    "/root/.cache/huggingface": modal.Volume.from_name("huggingface-cache", create_if_missing=True),
    "/root/.cache/vllm": modal.Volume.from_name("vllm-cache", create_if_missing=True),
    "/adapters": modal.Volume.from_name("bird-adapters", create_if_missing=True),
}
app = modal.App("bird-sql-vllm-eval")
# Modal GPU-only list rates: https://modal.com/pricing (verified 2026-11-27).
GPU_RATES_USD_PER_S = {"H100": 0.001097, "L4": 0.000222, "A100-80GB": 0.000694}
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"


def _engine(model_id, seed, max_output_tokens, lora_adapter_path):
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        enable_prefix_caching=True,
        enable_lora=bool(lora_adapter_path),
        max_model_len=8192,
        seed=seed,
        **({"max_lora_rank": 64} if lora_adapter_path else {}),
    )
    params = SamplingParams(temperature=0, max_tokens=max_output_tokens, seed=seed)
    lora = None
    if lora_adapter_path:
        from vllm.lora.request import LoRARequest

        lora = LoRARequest("bird-adapter", 1, lora_adapter_path)
    return llm, params, lora


def _serialize(llm, items):
    tokenizer = llm.get_tokenizer()
    return [
        tokenizer.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=True)
        for item in items
    ]


def _result(item, output):
    completion = output.outputs[0]
    return {
        "example_id": item["example_id"],
        "raw_output": completion.text,
        "finish_reason": completion.finish_reason,
        "input_tokens": len(output.prompt_token_ids),
        "output_tokens": len(completion.token_ids),
    }


def _commit_caches():
    for path in ("/root/.cache/huggingface", "/root/.cache/vllm"):
        volumes[path].commit()


@app.function(image=image, gpu="H100", volumes=volumes, timeout=3600)
def batch_generate_h100(
    requests: list[dict],
    model_id: str = MODEL_ID,
    seed: int = 42,
    max_output_tokens: int = 2048,
    lora_adapter_path: str | None = None,
) -> list[dict]:
    gpu_started = time.monotonic()
    if not requests:
        return []
    try:
        llm, params, lora = _engine(model_id, seed, max_output_tokens, lora_adapter_path)
        items = sorted(requests, key=lambda r: (r["db_id"], r["example_id"]))
        prompts = _serialize(llm, items)
        start = time.monotonic()
        outputs = llm.generate(prompts, params, lora_request=lora, use_tqdm=False)
        wall_ms = (time.monotonic() - start) * 1000
    finally:
        _commit_caches()
    gpu_wall_s = time.monotonic() - gpu_started
    return [
        {
            **_result(item, output),
            "batch_wall_ms": wall_ms,
            "gpu_wall_s": gpu_wall_s,
            "estimated_gpu_cost_usd": gpu_wall_s * GPU_RATES_USD_PER_S["H100"] / len(items),
        }
        for item, output in zip(items, outputs, strict=True)
    ]


def _percentile(values, percentile):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * percentile / 100
    lo = int(position)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


LATENCY_SCOPE = (
    "warm local OpenAI-compatible vLLM server (HTTP streaming; excludes external internet RTT)"
)


async def _stream_completion(client, item, model_id, seed, max_output_tokens):
    """Measure first content token and full HTTP stream; retain partial text on failure."""
    started = time.monotonic()
    result = {
        "example_id": item["example_id"],
        "raw_output": "",
        "ttft_ms": None,
        "finish_reason": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
    }
    try:
        stream = await client.chat.completions.create(
            model=model_id,
            messages=item["messages"],
            temperature=0,
            max_tokens=max_output_tokens,
            seed=seed,
            stream=True,
            stream_options={"include_usage": True},
        )
        try:
            async for chunk in stream:
                for choice in chunk.choices:
                    content = choice.delta.content
                    if content:
                        if result["ttft_ms"] is None:
                            result["ttft_ms"] = (time.monotonic() - started) * 1000
                        result["raw_output"] += content
                    if choice.finish_reason is not None:
                        result["finish_reason"] = choice.finish_reason
                if chunk.usage is not None:
                    usage = chunk.usage
                    result["input_tokens"] = usage.prompt_tokens
                    result["output_tokens"] = usage.completion_tokens
                    details = getattr(usage, "prompt_tokens_details", None)
                    result["cached_tokens"] = getattr(details, "cached_tokens", 0) or 0
        finally:
            await stream.close()
        if result["finish_reason"] is None:
            raise ValueError("Stream ended without finish_reason")
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["api_latency_ms"] = (time.monotonic() - started) * 1000
    return result


async def _wait_for_health(process, timeout_s=600):
    import httpx

    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=5.0) as client:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("vLLM server exited before becoming healthy")
            try:
                response = await client.get("http://127.0.0.1:8000/health")
                if response.is_success:
                    return
            except httpx.RequestError:
                pass  # Connection refusal is expected while the server loads weights.
            await asyncio.sleep(1)
    raise TimeoutError("vLLM server health check timed out")


async def _http_probe(process, requests, model_id, seed, max_output_tokens, warmup_n):
    from openai import AsyncOpenAI

    await _wait_for_health(process)
    async with AsyncOpenAI(
        base_url="http://127.0.0.1:8000/v1", api_key="local-vllm", max_retries=0, timeout=300.0
    ) as client:
        for i in range(warmup_n):
            warmup = await _stream_completion(
                client, requests[i % len(requests)], model_id, seed, max_output_tokens
            )
            if warmup.get("error"):
                raise RuntimeError(f"vLLM warmup failed: {warmup['error']}")
        results = []
        for item in requests:
            results.append(
                await _stream_completion(client, item, model_id, seed, max_output_tokens)
            )
    return results


def _stop_server(process):
    # The server starts a dedicated session so its GPU workers are reaped too.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=10)


def _probe(requests, model_id, seed, max_output_tokens, lora_adapter_path, warmup_n, gpu):
    gpu_started = time.monotonic()
    if warmup_n < 0:
        raise ValueError("warmup_n must be nonnegative")
    results = []
    if requests:
        command = [
            "vllm",
            "serve",
            model_id,
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--enable-prefix-caching",
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "8192",
            "--seed",
            str(seed),
            "--generation-config",
            "vllm",
        ]
        if lora_adapter_path:
            command.extend(
                [
                    "--enable-lora",
                    "--max-lora-rank",
                    "64",
                    "--lora-modules",
                    f"bird-adapter={lora_adapter_path}",
                ]
            )
        process = None
        try:
            process = subprocess.Popen(command, start_new_session=True)
            results = asyncio.run(
                _http_probe(
                    process,
                    requests,
                    "bird-adapter" if lora_adapter_path else model_id,
                    seed,
                    max_output_tokens,
                    warmup_n,
                )
            )
        finally:
            try:
                if process is not None:
                    _stop_server(process)
            finally:
                _commit_caches()
    gpu_wall_s = time.monotonic() - gpu_started
    ttfts = [r["ttft_ms"] for r in results if r["ttft_ms"] is not None]
    latencies = [r["api_latency_ms"] for r in results]
    return {
        "items": results,
        "p50_ttft_ms": _percentile(ttfts, 50),
        "p95_ttft_ms": _percentile(ttfts, 95),
        "p50_api_latency_ms": _percentile(latencies, 50),
        "p95_api_latency_ms": _percentile(latencies, 95),
        "latency_scope": LATENCY_SCOPE,
        "gpu_wall_s": gpu_wall_s,
        "estimated_gpu_cost_usd": gpu_wall_s * GPU_RATES_USD_PER_S[gpu],
    }


@app.function(image=image, gpu="L4", volumes=volumes, timeout=3600)
def online_latency_probe_l4(
    requests: list[dict],
    model_id: str = MODEL_ID,
    seed: int = 42,
    max_output_tokens: int = 2048,
    lora_adapter_path: str | None = None,
    warmup_n: int = 3,
) -> dict:
    return _probe(requests, model_id, seed, max_output_tokens, lora_adapter_path, warmup_n, "L4")


@app.function(image=image, gpu="H100", volumes=volumes, timeout=3600)
def online_latency_probe_h100(
    requests: list[dict],
    model_id: str = MODEL_ID,
    seed: int = 42,
    max_output_tokens: int = 2048,
    lora_adapter_path: str | None = None,
    warmup_n: int = 3,
) -> dict:
    return _probe(requests, model_id, seed, max_output_tokens, lora_adapter_path, warmup_n, "H100")
