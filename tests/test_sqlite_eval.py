import sqlite3
import time

from bird_eval.sqlite_eval import (
    evaluate_sql_pair,
    execute_readonly_sql,
    precompute_gold_results,
    rows_equivalent,
)


def test_readonly_errors_and_equivalence(tmp_path):
    path = tmp_path / "db.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE t (a INTEGER)")
        conn.executemany("INSERT INTO t VALUES (?)", [(1,), (2,)])
    before = path.read_bytes()
    assert execute_readonly_sql(path, "DROP TABLE t").status == "safety_rejected"
    assert execute_readonly_sql(path, "SELECT * FROM t").rows == [(1,), (2,)]
    assert execute_readonly_sql(path, "SELECT FROM").status == "syntax_error"
    assert execute_readonly_sql(path, "SELECT * FROM absent").status == "runtime_error"
    assert before == path.read_bytes()
    pair = evaluate_sql_pair(path, "SELECT a FROM t ORDER BY a DESC", "SELECT a FROM t")
    assert pair.ex_score == 1 and pair.exec_status == "ok"
    assert evaluate_sql_pair(path, "SELECT 9", "SELECT a FROM t").ex_score == 0
    assert evaluate_sql_pair(path, "SELECT 1 WHERE 0", "SELECT 2 WHERE 0").gold_empty
    assert evaluate_sql_pair(path, "SELECT 1", "SELECT FROM").ex_score == 0
    cached = precompute_gold_results(
        [{"example_id": "x", "db_id": "db", "sql": "SELECT 1"}], tmp_path
    )
    assert cached["x"].status == "ok"
    assert (
        evaluate_sql_pair(path, "SELECT 1", "invalid unused", cached_gold=cached["x"]).ex_score == 1
    )


def test_rows_normalization():
    assert rows_equivalent(
        [(1, -0.0, None, b"x"), (2, 3, "a")], [(2.0, 3.0, "a"), (1.0, 0, None, b"x")]
    )
    assert rows_equivalent([(1,), (1,)], [(1.0,)])
    assert not rows_equivalent([(None,)], [("None",)])
    assert not rows_equivalent([(2**60 + 1,)], [(2**60,)])
    assert not rows_equivalent([(b"a",)], [("a",)])


def test_hard_timeout(tmp_path):
    path = tmp_path / "db.sqlite"
    sqlite3.connect(path).close()
    start = time.monotonic()
    result = execute_readonly_sql(
        path,
        "WITH RECURSIVE t(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM t) SELECT SUM(x) FROM t",
        timeout_s=0.5,
    )
    assert result.status == "timeout"
    assert result.error
    assert time.monotonic() - start < 3


def test_connection_is_readonly_even_without_static_guard(tmp_path):
    import pytest

    from bird_eval.schema_card import readonly_connection

    path = tmp_path / "readonly.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE t(a INTEGER)")
    conn = readonly_connection(path)
    try:
        assert conn.execute("PRAGMA query_only").fetchone() == (1,)
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO t VALUES (1)")
        conn.execute("PRAGMA query_only=OFF")
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO t VALUES (1)")  # URI mode remains read-only.
    finally:
        conn.close()
    missing = tmp_path / "absent.sqlite"
    assert execute_readonly_sql(missing, "SELECT 1").status == "runtime_error"
    assert not missing.exists()


def test_sql_gate_wall_time_is_separate_from_worker_time(tmp_path):
    path = tmp_path / "gate.sqlite"
    sqlite3.connect(path).close()
    result = execute_readonly_sql(path, "SELECT 1")
    assert result.gate_wall_ms > result.exec_ms > 0
    pair = evaluate_sql_pair(path, "SELECT 1", "SELECT 1")
    assert pair.gate_wall_ms > pair.sql_exec_ms > 0
    rejected = execute_readonly_sql(path, "DROP TABLE t")
    assert rejected.exec_ms == rejected.gate_wall_ms == 0


def test_failed_worker_does_not_report_sandbox_wall_as_sql_time(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS

    from bird_eval import sqlite_eval

    proc = NS(
        start=lambda: None,
        join=lambda *args: None,
        is_alive=lambda: False,
        exitcode=1,
        close=lambda: None,
    )
    monkeypatch.setattr(sqlite_eval.mp, "get_context", lambda *args: NS(Process=lambda **k: proc))
    result = execute_readonly_sql(tmp_path / "unused.sqlite", "SELECT 1")
    assert result.status == "runtime_error"
    assert result.exec_ms == 0
    assert result.gate_wall_ms > 0
