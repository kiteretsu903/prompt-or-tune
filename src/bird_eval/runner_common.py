"""Shared offline prompt-to-ledger scoring, without provider dependencies."""

import json
from pathlib import Path

from bird_eval import sqlite_eval
from bird_eval.contract import check_readonly_sql, parse_model_output
from bird_eval.ledger import TRUNCATED, JsonlLedger, LedgerRecord
from bird_eval.prompts import PromptBundle
from bird_eval.schema_card import SchemaCard, compute_file_hash, compute_text_hash, resolve_db_path
from bird_eval.sqlite_eval import PairEvalResult, SqlExecResult, evaluate_sql_pair


def load_items(path: Path, limit: int | None = None) -> list[dict]:
    if limit is not None and limit < 0:
        raise ValueError("limit must be nonnegative")
    items = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if limit is not None and len(items) >= limit:
                break
            if line.strip():
                items.append(json.loads(line))
    ids = [item["example_id"] for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate input example_id")
    return items


def content_fingerprint(
    items: list[dict], bundles: dict[str, PromptBundle], db_root: Path
) -> str:
    """Bind resume to labels, rendered prompts/schemas and DB bytes, never model inputs."""
    payload = {
        "items": sorted(items, key=lambda i: i["example_id"]),
        "bundles": {key: [b.prompt_hash, b.schema_hash] for key, b in bundles.items()},
        "db_hashes": {
            db_id: compute_file_hash(resolve_db_path(db_root, db_id))
            for db_id in sorted({item["db_id"] for item in items})
        },
    }
    return compute_text_hash(json.dumps(payload, sort_keys=True, ensure_ascii=True))


def resume_ids(
    ledger: JsonlLedger,
    run_id: str,
    arm: str,
    model_id: str,
    seed: int,
    run_config: dict | None = None,
    bundles: dict[str, PromptBundle] | None = None,
) -> set[str]:
    records = ledger.load_records()
    if any((r.run_id, r.arm, r.model_id, r.seed) != (run_id, arm, model_id, seed) for r in records):
        raise ValueError("Resume ledger contains a different run, arm, model or seed")
    if run_config is not None and any(r.run_config != run_config for r in records):
        raise ValueError("Resume configuration differs from recorded generation conditions")
    if bundles is not None:
        for record in records:
            bundle = bundles.get(record.example_id)
            if bundle is None or (record.prompt_hash, record.schema_hash) != (
                bundle.prompt_hash,
                bundle.schema_hash,
            ):
                raise ValueError(f"Resume prompt/schema hash mismatch for {record.example_id}")
    return {r.example_id for r in records}


def score_output(
    item: dict,
    bundle: PromptBundle,
    card: SchemaCard,
    metadata: dict,
    db_root: Path,
    timeout_s: float,
    *,
    run_id: str,
    arm: str,
    model_id: str,
    seed: int,
    cached_gold: SqlExecResult | None = None,
) -> LedgerRecord:
    raw = metadata.get("raw_output", "")
    parsed = parse_model_output(raw, bundle.require_analysis)
    safety = check_readonly_sql(parsed.sql or "")
    status = "not_executed"
    error = metadata.get("error")
    if error is not None:
        status = "api_error"
    elif (
        metadata.get("finish_reason") in TRUNCATED or metadata.get("incomplete_details") is not None
    ):
        status, error = "truncated", "Model output truncated"
    elif not parsed.valid:
        status, error = "contract_invalid", parsed.error
    elif not safety.safe:
        status, error = "safety_rejected", safety.error
    db_path = resolve_db_path(db_root, item["db_id"])
    if status == "not_executed":
        pair = evaluate_sql_pair(db_path, parsed.sql, item["sql"], timeout_s, cached_gold)
        status, error = pair.exec_status, pair.error
    else:
        gold = (
            cached_gold
            if cached_gold is not None
            else sqlite_eval.execute_readonly_sql(db_path, item["sql"], timeout_s)
        )
        pair = PairEvalResult(
            0,
            status,
            not gold.rows if gold.status == "ok" else None,
            None,
            0.0,
            gold.exec_ms,
            error,
        )
    fields = {
        key: metadata[key]
        for key in (
            "attempt_count",
            "finish_reason",
            "input_tokens",
            "output_tokens",
            "cached_tokens",
            "api_latency_ms",
            "ttft_ms",
            "latency_scope",
            "gpu_wall_s",
            "estimated_cost_usd",
            "attempts",
            "incomplete_details",
            "batch_wall_ms",
            "run_config",
        )
        if key in metadata
    }
    return LedgerRecord(
        run_id=run_id,
        arm=arm,
        model_id=model_id,
        seed=seed,
        prompt_version=bundle.prompt_version,
        prompt_hash=bundle.prompt_hash,
        schema_hash=bundle.schema_hash,
        example_id=item["example_id"],
        question_id=item.get("question_id"),
        db_id=item["db_id"],
        difficulty=item.get("difficulty", "unknown"),
        raw_output=raw,
        fence_stripped=parsed.fence_stripped,
        parsed_sql=parsed.sql,
        contract_valid=parsed.valid,
        readonly_safe=parsed.valid and safety.safe,
        exec_status=status,
        ex_score=pair.ex_score if status == "ok" and not error else 0,
        gold_empty=pair.gold_empty,
        pred_empty=pair.pred_empty,
        sql_exec_ms=pair.sql_exec_ms,
        gate_wall_ms=pair.gate_wall_ms,
        gold_exec_ms=pair.gold_exec_ms,
        error=error,
        **fields,
    )
