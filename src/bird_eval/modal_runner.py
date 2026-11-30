"""Local prompt construction and SQLite scoring around injectable Modal generation."""

import argparse
import importlib
import json
import time
from pathlib import Path

from bird_eval.ledger import JsonlLedger, summarize_ledger
from bird_eval.prompts import PROMPT_BUILDERS
from bird_eval.runner_common import content_fingerprint, load_items, resume_ids, score_output
from bird_eval.schema_card import build_schema_cards_for_dir
from bird_eval.sqlite_eval import precompute_gold_results

MODAL_ARMS = tuple(name for name in PROMPT_BUILDERS if name != "arm4_frontier")


def _remote_generate(requests, **kwargs):
    # The job module is loaded only on an explicitly requested remote run.
    module = importlib.import_module("modal_jobs.vllm_eval")
    with module.app.run():
        return module.batch_generate_h100.remote(requests, **kwargs)


def run_modal_eval(
    eval_jsonl: Path,
    db_root: Path,
    out_ledger: Path,
    *,
    arm: str = "arm2_prompt_opt",
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    run_id: str = "modal-v1",
    seed: int = 42,
    limit: int | None = None,
    timeout_s: float = 30.0,
    max_output_tokens: int = 2048,
    lora_adapter_path: str | None = None,
    adapter_digest: str | None = None,
    generate=None,
    batch_cost_usd: float | None = None,
) -> dict:
    if arm not in MODAL_ARMS:
        raise ValueError(f"Unknown Modal arm: {arm}")
    sft_arm = arm in {"arm3a_sft_matched", "arm3b_sft_compact"}
    if sft_arm and (not lora_adapter_path or not lora_adapter_path.strip()):
        raise ValueError("lora_adapter_path is required for SFT arms")
    if not sft_arm and lora_adapter_path is not None:
        raise ValueError("lora_adapter_path is forbidden for prompt arms")
    if batch_cost_usd is not None and batch_cost_usd < 0:
        raise ValueError("batch_cost_usd must be nonnegative")
    ledger = JsonlLedger(out_ledger)
    run_config = {
        "max_output_tokens": max_output_tokens,
        "lora_adapter_path": lora_adapter_path,
        "adapter_digest": adapter_digest,
        "timeout_s": timeout_s,
    }
    items = load_items(eval_jsonl, limit)
    cards = build_schema_cards_for_dir(db_root, sorted({i["db_id"] for i in items}))
    bundles = {
        i["example_id"]: PROMPT_BUILDERS[arm](cards[i["db_id"]], i["question"], i.get("evidence"))
        for i in items
    }
    run_config["content_fingerprint"] = content_fingerprint(items, bundles, db_root)
    completed = resume_ids(ledger, run_id, arm, model_id, seed, run_config, bundles)
    pending = [i for i in items if i["example_id"] not in completed]
    requests = [
        {
            "example_id": i["example_id"],
            "db_id": i["db_id"],
            "messages": bundles[i["example_id"]].messages,
        }
        for i in pending
    ]
    if not requests:
        return summarize_ledger(ledger.load_records())
    gold_results = precompute_gold_results(pending, db_root, timeout_s)
    started = time.monotonic()
    batch_error = None
    results = []
    try:
        results = (generate or _remote_generate)(
            requests,
            model_id=model_id,
            seed=seed,
            max_output_tokens=max_output_tokens,
            lora_adapter_path=lora_adapter_path,
        )
        if isinstance(results, dict):
            probe = results
            results = [dict(r) for r in probe["items"]]
            for result in results:
                for key in ("latency_scope", "gpu_wall_s"):
                    if key in probe:
                        result.setdefault(key, probe[key])
                if probe.get("estimated_gpu_cost_usd") is not None:
                    result.setdefault(
                        "estimated_gpu_cost_usd", probe["estimated_gpu_cost_usd"] / len(pending)
                    )
        output = {r["example_id"]: r for r in results}
        if len(output) != len(results) or output.keys() - bundles.keys():
            raise ValueError("Modal returned duplicate or unexpected example IDs")
    except Exception as exc:
        output = {}
        batch_error = f"{type(exc).__name__}: {exc}"
    wall_ms = (time.monotonic() - started) * 1000
    for item in pending:
        metadata = dict(
            output.get(item["example_id"], {"error": batch_error or "Missing Modal result"})
        )
        metadata["run_config"] = run_config
        metadata.setdefault("batch_wall_ms", wall_ms)
        metadata["estimated_cost_usd"] = (
            batch_cost_usd / len(pending)
            if batch_cost_usd is not None
            else metadata.get("estimated_gpu_cost_usd")
        )
        metadata.setdefault(
            "attempts",
            [{**metadata, "attempt": 1, **({"returned_results": results} if batch_error else {})}],
        )
        ledger.append(
            score_output(
                item,
                bundles[item["example_id"]],
                cards[item["db_id"]],
                metadata,
                db_root,
                timeout_s,
                run_id=run_id,
                arm=arm,
                model_id=model_id,
                seed=seed,
                cached_gold=gold_results[item["example_id"]],
            )
        )
    return summarize_ledger(ledger.load_records())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--db-root", type=Path, required=True)
    parser.add_argument("--out-ledger", type=Path, required=True)
    parser.add_argument("--arm", choices=MODAL_ARMS, default="arm2_prompt_opt")
    parser.add_argument("--model-id", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--run-id", default="modal-v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timeout-s", type=float, default=30)
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    parser.add_argument("--lora-adapter-path")
    parser.add_argument("--adapter-digest")
    parser.add_argument("--batch-cost-usd", type=float)
    print(json.dumps(run_modal_eval(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
