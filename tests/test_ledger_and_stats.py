import pytest

from bird_eval.ledger import JsonlLedger, LedgerRecord, summarize_ledger


def record(i="a", **kwargs):
    values = dict(
        run_id="r",
        arm="a",
        model_id="m",
        example_id=i,
        db_id="db",
        contract_valid=True,
        readonly_safe=True,
        exec_status="ok",
        ex_score=1,
        api_latency_ms=10,
        estimated_cost_usd=0.01,
    )
    values.update(kwargs)
    return LedgerRecord(**values)


def test_ledger_accounting_and_resume(tmp_path):
    ledger = JsonlLedger(tmp_path / "out.jsonl")
    records = [
        record(),
        record("b", contract_valid=False, ex_score=0, exec_status="contract_invalid"),
        record("c", ex_score=0, exec_status="timeout", attempt_count=3, finish_reason="length"),
        record("d", ex_score=0, exec_status="api_error", error="network"),
        record("e", gold_empty=True, pred_empty=True),
    ]
    for row in records:
        assert ledger.append(row)
    assert not ledger.append(records[0])
    assert ledger.completed_example_ids() == {"a", "b", "c", "d", "e"}
    assert JsonlLedger(ledger.path).load_records() == records
    summary = summarize_ledger(records)
    assert summary["ex"] == 0.4
    assert summary["timeout_rate"] == 0.2
    assert summary["retry_rate"] == 0.2
    assert summary["unrecovered_api_error_rate"] == 0.2
    assert summary["truncation_rate"] == 0.2
    assert summary["total_cost_usd"] == pytest.approx(0.05)
    assert summary["cost_per_1k_valid_usd"] == pytest.approx(25)
    assert summary["both_empty_matches"] == 1
    assert summarize_ledger([])["ex"] == 0


def test_failure_cannot_inflate_ex():
    assert summarize_ledger([record(finish_reason="length")])["ex"] == 0
    assert summarize_ledger([record(exec_status="api_error")])["ex"] == 0


def test_bootstrap_and_stratification():
    from bird_eval.stats import db_cluster_bootstrap_ci, item_bootstrap_ci, stratified_breakdown

    rows = [record(str(i), db_id="good" if i < 3 else "bad", ex_score=int(i < 3)) for i in range(4)]
    ci = db_cluster_bootstrap_ci(rows, n_boot=100, seed=1)
    assert ci.estimate == 0.75 and ci.lower == 0 and ci.upper == 1
    assert ci == db_cluster_bootstrap_ci(rows, n_boot=100, seed=1)
    item = item_bootstrap_ci(rows, n_boot=100, seed=1)
    assert item.lower <= item.estimate <= item.upper
    assert stratified_breakdown(rows)["by_db_id"]["good"]["ex"] == 1
    with pytest.raises(ValueError):
        db_cluster_bootstrap_ci([])


def test_paired_mcnemar_alignment():
    from bird_eval.stats import paired_mcnemar_test

    a = [record(str(i), ex_score=0) for i in range(4)]
    b = [record(str(i)) for i in range(4)]
    result = paired_mcnemar_test(a, list(reversed(b)))
    assert result.p_value == 0.125 and result.delta_ex == 1
    assert result.a_wrong_b_right == 4 and result.a_right_b_wrong == 0
    assert paired_mcnemar_test(a, a).p_value == 1
    with pytest.raises(ValueError):
        paired_mcnemar_test(a, b[:-1])
    with pytest.raises(ValueError):
        paired_mcnemar_test(a + [a[0]], b)


def test_cascade():
    from bird_eval.stats import simulate_execution_cascade

    fast = [
        record("a", ex_score=0),
        record("b", exec_status="syntax_error", ex_score=0),
        record("c", pred_empty=True, gold_empty=True),
    ]
    fallback = [record(i, api_latency_ms=100, estimated_cost_usd=0.1) for i in ["a", "b", "c"]]
    result = simulate_execution_cascade(fast, fallback)
    assert result.escalation_rate == pytest.approx(1 / 3)
    assert result.final_ex == pytest.approx(2 / 3)
    assert result.recovered_error_count == 1
    assert result.residual_silent_semantic_errors == 1
    assert result.total_cost_usd == pytest.approx(0.13)
    assert result.total_api_latency_ms == 130
    assert simulate_execution_cascade(fast, fallback, True).escalation_rate == pytest.approx(2 / 3)


def test_malformed_unicode_is_serializable_including_retry_metadata(tmp_path):
    row = record(
        raw_output="bad\ud800output",
        error="bad\udffferror",
        attempts=[{"raw_output": "partial\ud800", "error": "failure\udfff"}],
    )
    ledger = JsonlLedger(tmp_path / "unicode.jsonl")
    ledger.append(row)
    loaded = ledger.load_records()[0]
    assert loaded.raw_output == "bad\ufffdoutput"
    assert loaded.error == "bad\ufffderror"
    assert loaded.raw_output_sanitized is True
    assert loaded.attempts[0] == {"raw_output": "partial\ufffd", "error": "failure\ufffd"}
    assert not record(raw_output="normal 😀").raw_output_sanitized


def test_unknown_cost_remains_unknown():
    from pydantic import ValidationError

    unknown = LedgerRecord(run_id="r", arm="a", model_id="m", example_id="u", db_id="db")
    assert unknown.estimated_cost_usd is None
    summary = summarize_ledger([record(), unknown])
    assert summary["total_cost_usd"] is None
    assert summary["cost_per_1k_valid_usd"] is None
    assert summary["cost_known_rate"] == 0.5
    assert summarize_ledger([record(estimated_cost_usd=0)])["total_cost_usd"] == 0
    with pytest.raises(ValidationError):
        record(estimated_cost_usd=-0.01)


def test_cascade_includes_sql_gate_timeout():
    from bird_eval.stats import simulate_execution_cascade

    fast = [record(exec_status="timeout", ex_score=0, api_latency_ms=110, sql_exec_ms=30000)]
    fallback = [record(api_latency_ms=200, sql_exec_ms=5)]
    result = simulate_execution_cascade(fast, fallback)
    assert result.total_api_latency_ms == 310
    assert result.total_e2e_latency_ms == 30315
    assert result.p50_e2e_latency_ms == result.p95_e2e_latency_ms == 30315


@pytest.mark.parametrize("missing", ["fast", "fallback"])
def test_cascade_preserves_missing_required_latency(missing):
    from bird_eval.stats import simulate_execution_cascade

    fast = [record(exec_status="timeout", api_latency_ms=None if missing == "fast" else 110)]
    fallback = [record(api_latency_ms=None if missing == "fallback" else 200)]
    result = simulate_execution_cascade(fast, fallback)
    assert result.total_api_latency_ms is None
    assert result.p50_api_latency_ms is None and result.p95_api_latency_ms is None
    assert result.total_e2e_latency_ms is None
    assert result.p50_e2e_latency_ms is None and result.p95_e2e_latency_ms is None


def test_cascade_ignores_unused_fallback_latency_and_preserves_unknown_cost():
    from bird_eval.stats import simulate_execution_cascade

    result = simulate_execution_cascade(
        [record(api_latency_ms=110, sql_exec_ms=5, estimated_cost_usd=None)],
        [record(api_latency_ms=None)],
    )
    assert result.total_api_latency_ms == 110
    assert result.total_e2e_latency_ms == 115
    assert result.total_cost_usd is None


def test_cascade_separates_production_and_sandbox_gate_latency():
    from bird_eval.stats import simulate_execution_cascade

    fast = [
        record(
            "a",
            exec_status="timeout",
            ex_score=0,
            api_latency_ms=110,
            sql_exec_ms=30,
            gate_wall_ms=300,
        ),
        record("b", api_latency_ms=10, sql_exec_ms=2, gate_wall_ms=20),
    ]
    fallback = [
        record("a", api_latency_ms=200, sql_exec_ms=5, gate_wall_ms=50),
        record("b", api_latency_ms=None, gate_wall_ms=9999),
    ]
    result = simulate_execution_cascade(fast, fallback)
    assert result.total_e2e_latency_ms == 357
    assert result.p50_e2e_latency_ms == 178.5
    assert result.p95_e2e_latency_ms == pytest.approx(328.35)
    assert result.p50_sandbox_e2e_latency_ms == 345
    assert result.p95_sandbox_e2e_latency_ms == pytest.approx(628.5)
