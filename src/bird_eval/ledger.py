"""Append-only request accounting. Failures remain in every metric denominator."""

import re
import threading
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


def sanitize_unicode(value):
    """Keep malformed provider text serializable, including nested retry metadata."""
    if isinstance(value, str):
        encoded = value.encode("utf-8", errors="surrogatepass")
        return re.sub(r"[\ud800-\udfff]", "\ufffd", value) if b"\xed" in encoded else value
    if isinstance(value, dict):
        return {sanitize_unicode(k): sanitize_unicode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_unicode(v) for v in value]
    return value


class LedgerRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str
    arm: str
    model_id: str
    seed: int = 42
    prompt_version: str = ""
    prompt_hash: str = ""
    schema_hash: str = ""
    example_id: str
    question_id: int | str | None = None
    db_id: str
    difficulty: str = "unknown"
    attempt_count: int = Field(default=1, ge=1)
    finish_reason: str | None = None
    raw_output: str = ""
    raw_output_sanitized: bool = False
    fence_stripped: bool = False
    parsed_sql: str | None = None
    contract_valid: bool = False
    readonly_safe: bool = False
    exec_status: str = "not_executed"
    ex_score: Literal[0, 1] = 0
    gold_empty: bool | None = None
    pred_empty: bool | None = None
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    api_latency_ms: float | None = None
    ttft_ms: float | None = None
    latency_scope: str | None = None
    gpu_wall_s: float | None = None
    sql_exec_ms: float = 0.0
    gate_wall_ms: float = 0.0
    gold_exec_ms: float = 0.0
    estimated_cost_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    error: str | None = None
    # Additional audit fields preserve provider metadata and every retry attempt.
    attempts: list[dict] = Field(default_factory=list)
    incomplete_details: dict | None = None
    batch_wall_ms: float | None = None
    run_config: dict = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def sanitize_provider_text(cls, values):
        if isinstance(values, dict):
            clean = sanitize_unicode(values)
            if clean != values:
                clean["raw_output_sanitized"] = True
            return clean
        return values


TRUNCATED = {"length", "max_output_tokens", "incomplete"}


def valid_completion(record: LedgerRecord) -> bool:
    return (
        record.contract_valid
        and record.readonly_safe
        and record.exec_status == "ok"
        and record.finish_reason not in TRUNCATED
        and record.incomplete_details is None
        and record.error is None
    )


def effective_score(record: LedgerRecord) -> int:
    return record.ex_score if valid_completion(record) else 0


class JsonlLedger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def load_records(self) -> list[LedgerRecord]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as stream:
            return [LedgerRecord.model_validate_json(line) for line in stream if line.strip()]

    def completed_example_ids(self) -> set[str]:
        return {r.example_id for r in self.load_records()}

    def append(self, record: LedgerRecord) -> bool:
        with self._lock:
            key = (record.run_id, record.arm, record.seed, record.example_id)
            if any((r.run_id, r.arm, r.seed, r.example_id) == key for r in self.load_records()):
                return False
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(record.model_dump_json() + "\n")
                stream.flush()
            return True


def summarize_ledger(records: list[LedgerRecord]) -> dict:
    n = len(records)
    denom = n or 1
    valid = sum(valid_completion(r) for r in records)
    latencies = [r.api_latency_ms for r in records if r.api_latency_ms is not None]
    ttfts = [r.ttft_ms for r in records if r.ttft_ms is not None]
    scopes = {r.latency_scope for r in records if r.latency_scope is not None}
    known_costs = [r.estimated_cost_usd for r in records if r.estimated_cost_usd is not None]
    cost = sum(known_costs) if len(known_costs) == n else None
    timeout = sum(r.exec_status == "timeout" for r in records) / denom
    return {
        "n": n,
        "ex": sum(map(effective_score, records)) / denom,
        "contract_valid_rate": sum(r.contract_valid for r in records) / denom,
        "readonly_safe_rate": sum(r.readonly_safe for r in records) / denom,
        "sql_executable_rate": sum(r.exec_status == "ok" for r in records) / denom,
        "timeout_rate": timeout,
        "sql_timeout_rate": timeout,
        "retry_rate": sum(r.attempt_count > 1 for r in records) / denom,
        "unknown_retry_cost_count": sum(
            bool(attempt.get("unknown_cost_attempt")) for r in records for attempt in r.attempts
        ),
        "unrecovered_api_error_rate": sum(r.exec_status == "api_error" for r in records) / denom,
        "truncation_rate": sum(r.finish_reason in TRUNCATED for r in records) / denom,
        "p50_api_latency_ms": float(np.percentile(latencies, 50)) if latencies else None,
        "p95_api_latency_ms": float(np.percentile(latencies, 95)) if latencies else None,
        "p50_ttft_ms": float(np.percentile(ttfts, 50)) if ttfts else None,
        "p95_ttft_ms": float(np.percentile(ttfts, 95)) if ttfts else None,
        "latency_scope": next(iter(scopes)) if len(scopes) == 1 else None,
        "total_cost_usd": cost,
        "cost_known_rate": len(known_costs) / denom,
        "cost_per_1k_valid_usd": cost * 1000 / valid if valid and cost is not None else None,
        "both_empty_matches": sum(
            bool(effective_score(r) and r.gold_empty and r.pred_empty) for r in records
        ),
        "gold_empty_count": sum(r.gold_empty is True for r in records),
        "pred_empty_count": sum(r.pred_empty is True for r in records),
    }
