"""Read-only, process-isolated SQLite execution and BIRD set equivalence."""

import multiprocessing as mp
import pickle
import sqlite3
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from bird_eval.contract import check_readonly_sql
from bird_eval.schema_card import readonly_connection, resolve_db_path


@dataclass
class SqlExecResult:
    status: Literal["ok", "syntax_error", "runtime_error", "timeout", "safety_rejected"]
    rows: list[tuple] = field(default_factory=list)
    exec_ms: float = 0.0
    error: str | None = None
    gate_wall_ms: float = 0.0


@dataclass
class PairEvalResult:
    ex_score: int
    exec_status: str
    gold_empty: bool | None
    pred_empty: bool | None
    sql_exec_ms: float
    gold_exec_ms: float
    error: str | None
    gate_wall_ms: float = 0.0


def _worker(db_path: Path, sql: str, timeout_s: float, output: Path) -> None:
    start = time.monotonic()
    conn = None
    try:
        conn = readonly_connection(db_path)
        deadline = start + timeout_s
        conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        rows = [
            tuple(0.0 if isinstance(v, float) and v == 0 else v for v in row)
            for row in conn.execute(sql).fetchall()
        ]
        result = SqlExecResult("ok", rows)
    except sqlite3.Error as exc:
        message = str(exc)
        status = (
            "timeout"
            if "interrupted" in message
            else "syntax_error"
            if "syntax error" in message or "incomplete input" in message
            else "runtime_error"
        )
        result = SqlExecResult(status, error=message)
    except Exception as exc:
        result = SqlExecResult("runtime_error", error=f"{type(exc).__name__}: {exc}")
    finally:
        if conn is not None:
            conn.close()
    result.exec_ms = (time.monotonic() - start) * 1000
    # A file avoids pipe-buffer deadlock when the parent waits for a large result.
    with output.open("wb") as stream:
        pickle.dump(result, stream)


def execute_readonly_sql(db_path: Path, sql: str, timeout_s: float = 30.0) -> SqlExecResult:
    safety = check_readonly_sql(sql)
    if not safety.safe:
        return SqlExecResult("safety_rejected", error=safety.error)
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    with tempfile.TemporaryDirectory(prefix="bird-sql-") as directory:
        output = Path(directory) / "result.pkl"
        proc = mp.get_context("spawn").Process(
            target=_worker, args=(db_path, sql, timeout_s, output)
        )
        start = time.monotonic()
        proc.start()
        try:
            proc.join(timeout_s)
            if proc.is_alive():
                proc.terminate()
                proc.join(0.2)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
                return SqlExecResult(
                    "timeout",
                    gate_wall_ms=(time.monotonic() - start) * 1000,
                    error=f"Execution exceeded {timeout_s}s",
                )
            if proc.exitcode != 0 or not output.exists():
                return SqlExecResult(
                    "runtime_error",
                    gate_wall_ms=(time.monotonic() - start) * 1000,
                    error=f"Worker exited with code {proc.exitcode}",
                )
            with output.open("rb") as stream:
                result = pickle.load(stream)
            result.gate_wall_ms = (time.monotonic() - start) * 1000
            return result
        finally:
            if proc.is_alive():
                proc.kill()
            proc.join()
            proc.close()


def rows_equivalent(pred_rows: list[tuple], gold_rows: list[tuple]) -> bool:
    # Python numeric equality preserves int/float equivalence without rounding large ints.
    return {tuple(row) for row in pred_rows} == {tuple(row) for row in gold_rows}


def evaluate_sql_pair(
    db_path: Path,
    pred_sql: str,
    gold_sql: str,
    timeout_s: float = 30.0,
    cached_gold: SqlExecResult | None = None,
) -> PairEvalResult:
    gold = (
        cached_gold
        if cached_gold is not None
        else execute_readonly_sql(db_path, gold_sql, timeout_s)
    )
    pred = execute_readonly_sql(db_path, pred_sql, timeout_s)
    valid = pred.status == gold.status == "ok"
    error = "; ".join(
        part for part in [pred.error, f"Gold: {gold.error}" if gold.error else None] if part
    )
    return PairEvalResult(
        int(valid and rows_equivalent(pred.rows, gold.rows)),
        pred.status,
        not gold.rows if gold.status == "ok" else None,
        not pred.rows if pred.status == "ok" else None,
        pred.exec_ms,
        gold.exec_ms,
        error or None,
        gate_wall_ms=pred.gate_wall_ms,
    )


def precompute_gold_results(
    items: list[dict],
    db_root: Path,
    timeout_s: float = 30.0,
    max_workers: int = 4,
) -> dict[str, SqlExecResult]:
    def evaluate(item):
        return item["example_id"], execute_readonly_sql(
            resolve_db_path(db_root, item["db_id"]), item["sql"], timeout_s
        )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return dict(pool.map(evaluate, items))


def evaluate_sql_batch(
    items: list[dict],
    predictions: dict[str, str],
    db_root: Path,
    timeout_s: float = 30.0,
    max_workers: int = 4,
    cached_gold: dict[str, SqlExecResult] | None = None,
) -> dict[str, PairEvalResult]:
    def evaluate(item):
        key = item["example_id"]
        return key, evaluate_sql_pair(
            resolve_db_path(db_root, item["db_id"]),
            predictions.get(key, ""),
            item["sql"],
            timeout_s,
            (cached_gold or {}).get(key),
        )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return dict(pool.map(evaluate, items))
