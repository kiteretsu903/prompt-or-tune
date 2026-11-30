"""Async Responses API orchestration. Importing this module performs no network I/O."""

import argparse
import asyncio
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
import openai
from dotenv import load_dotenv

from bird_eval.ledger import JsonlLedger, summarize_ledger
from bird_eval.prompts import PROMPT_BUILDERS
from bird_eval.runner_common import content_fingerprint, load_items, resume_ids, score_output
from bird_eval.schema_card import build_schema_cards_for_dir
from bird_eval.sqlite_eval import precompute_gold_results


@dataclass(frozen=True)
class PricingConfig:
    input_per_million: float
    output_per_million: float
    cached_input_per_million: float

    def __post_init__(self):
        if min(self.input_per_million, self.output_per_million, self.cached_input_per_million) < 0:
            raise ValueError("Prices must be nonnegative")

    def estimate(self, input_tokens: int, output_tokens: int, cached_tokens: int) -> float:
        return (
            (input_tokens - cached_tokens) * self.input_per_million
            + cached_tokens * self.cached_input_per_million
            + output_tokens * self.output_per_million
        ) / 1_000_000


def _get(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _details_dict(details):
    if details is None:
        return None
    if hasattr(details, "model_dump"):
        return details.model_dump(mode="json")
    return details if isinstance(details, dict) else vars(details)


def _transient(exc: Exception) -> bool:
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code == 429 or 500 <= exc.status_code < 600
    return isinstance(exc, (openai.APITimeoutError, httpx.TimeoutException, TimeoutError))


async def generate_response(
    client,
    messages: list[dict],
    pricing: PricingConfig,
    model_id: str = "gpt-5.4",
    reasoning_effort: str = "low",
    max_output_tokens: int = 2048,
    retry_delay_s: float = 1.0,
) -> dict:
    started = time.monotonic()
    attempts = []
    totals = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}
    usage_known = False
    metadata = {"raw_output": "", "error": None, "finish_reason": None}
    for attempt in range(3):
        attempt_start = time.monotonic()
        try:
            response = await client.responses.create(
                model=model_id,
                input=messages,
                reasoning={"effort": reasoning_effort},
                max_output_tokens=max_output_tokens,
            )
            raw = _get(response, "output_text", "") or ""
            usage = _get(response, "usage")
            usage_known = usage is not None
            details = _details_dict(_get(response, "incomplete_details"))
            status = _get(response, "status", "completed")
            finish = (details or {}).get("reason") or ("stop" if status == "completed" else status)
            tokens = {
                "input_tokens": _get(usage, "input_tokens", 0) or 0,
                "output_tokens": _get(usage, "output_tokens", 0) or 0,
                "cached_tokens": _get(_get(usage, "input_tokens_details"), "cached_tokens", 0) or 0,
            }
            for key in totals:
                totals[key] += tokens[key]
            provider_error = _get(response, "error")
            error = (
                json.dumps(_details_dict(provider_error))
                if provider_error
                else f"Response status: {status}"
                if status not in {"completed", "incomplete"}
                else None
            )
            attempts.append(
                {
                    "attempt": attempt + 1,
                    "raw_output": raw,
                    "finish_reason": finish,
                    "incomplete_details": details,
                    "error": error,
                    "api_latency_ms": (time.monotonic() - attempt_start) * 1000,
                    **tokens,
                }
            )
            metadata.update(
                raw_output=raw, finish_reason=finish, incomplete_details=details, error=error
            )
            break
        except Exception as exc:
            error = re.sub(r"sk-[A-Za-z0-9_-]+", "[REDACTED]", f"{type(exc).__name__}: {exc}")
            attempts.append(
                {
                    "attempt": attempt + 1,
                    "error": error,
                    "status_code": getattr(exc, "status_code", None),
                    "unknown_cost_attempt": _transient(exc)
                    and getattr(exc, "status_code", None) != 429,
                    "api_latency_ms": (time.monotonic() - attempt_start) * 1000,
                }
            )
            metadata["error"] = error
            if attempt == 2 or not _transient(exc):
                break
            await asyncio.sleep(retry_delay_s * 2**attempt)
    # A successful retry replaces the terminal error; failed attempts remain auditable.
    metadata.update(totals)
    metadata.update(
        attempt_count=len(attempts),
        attempts=attempts,
        api_latency_ms=(time.monotonic() - started) * 1000,
        estimated_cost_usd=pricing.estimate(**totals) if usage_known else None,
    )
    return metadata


async def run_openai_eval(
    eval_jsonl: Path,
    db_root: Path,
    out_ledger: Path,
    *,
    pricing: PricingConfig,
    client=None,
    run_id: str = "openai-arm4-v1",
    model_id: str = "gpt-5.4",
    reasoning_effort: str = "low",
    max_output_tokens: int = 2048,
    concurrency: int = 4,
    limit: int | None = None,
    timeout_s: float = 30.0,
    seed: int = 42,
    retry_delay_s: float = 1.0,
    prompt_arm: str = "arm4_frontier",
) -> dict:
    if concurrency < 1 or max_output_tokens < 1:
        raise ValueError("concurrency and max_output_tokens must be positive")
    if prompt_arm not in PROMPT_BUILDERS:
        raise ValueError(f"Unknown prompt_arm: {prompt_arm}")
    builder = PROMPT_BUILDERS[prompt_arm]
    items = load_items(eval_jsonl, limit)
    ledger = JsonlLedger(out_ledger)
    cards = build_schema_cards_for_dir(db_root, sorted({i["db_id"] for i in items}))
    bundles = {
        i["example_id"]: builder(cards[i["db_id"]], i["question"], i.get("evidence"))
        for i in items
    }
    prompt_version = next(iter(bundles.values())).prompt_version if bundles else prompt_arm
    run_config = {
        "reasoning_effort": reasoning_effort,
        "max_output_tokens": max_output_tokens,
        "pricing": asdict(pricing),
        "timeout_s": timeout_s,
        "prompt_version": prompt_version,
    }
    run_config["content_fingerprint"] = content_fingerprint(items, bundles, db_root)
    completed = resume_ids(ledger, run_id, "arm4_frontier", model_id, seed, run_config, bundles)
    pending = [i for i in items if i["example_id"] not in completed]
    gold_results = await asyncio.to_thread(precompute_gold_results, pending, db_root, timeout_s)
    owned = client is None and bool(pending)
    if owned:
        load_dotenv()
        # Disable SDK retries: the explicit loop is the entire retry budget.
        client = openai.AsyncOpenAI(max_retries=0, timeout=60.0)
    semaphore = asyncio.Semaphore(concurrency)

    async def evaluate(item):
        async with semaphore:
            card = cards[item["db_id"]]
            bundle = bundles[item["example_id"]]
            metadata = await generate_response(
                client,
                bundle.messages,
                pricing,
                model_id,
                reasoning_effort,
                max_output_tokens,
                retry_delay_s,
            )
            metadata["run_config"] = run_config
            record = await asyncio.to_thread(
                score_output,
                item,
                bundle,
                card,
                metadata,
                db_root,
                timeout_s,
                run_id=run_id,
                arm="arm4_frontier",
                model_id=model_id,
                seed=seed,
                cached_gold=gold_results[item["example_id"]],
            )
            ledger.append(record)

    try:
        await asyncio.gather(*(evaluate(item) for item in pending))
    finally:
        if owned:
            await client.close()
    return summarize_ledger(ledger.load_records())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--db-root", type=Path, required=True)
    parser.add_argument("--out-ledger", type=Path, required=True)
    parser.add_argument("--model-id", default="gpt-5.4")
    parser.add_argument("--run-id", default="openai-arm4-v1")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timeout-s", type=float, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt-arm", default="arm4_frontier")
    parser.add_argument("--input-per-million", type=float, required=True)
    parser.add_argument("--output-per-million", type=float, required=True)
    parser.add_argument("--cached-input-per-million", type=float, required=True)
    args = vars(parser.parse_args())
    pricing = PricingConfig(
        *(
            args.pop(k)
            for k in ("input_per_million", "output_per_million", "cached_input_per_million")
        )
    )
    print(json.dumps(asyncio.run(run_openai_eval(**args, pricing=pricing)), indent=2))


if __name__ == "__main__":
    main()
