import json
import sqlite3

import pytest

from bird_eval.ledger import JsonlLedger


def fixture_data(tmp_path):
    path = tmp_path / "demo.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE t(a INTEGER)")
        conn.execute("INSERT INTO t VALUES (7)")
    item = dict(
        example_id="eval_1",
        question_id=1,
        db_id="demo",
        question="give a",
        evidence="",
        sql="SELECT a FROM t",
        difficulty="simple",
    )
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps(dict(item, example_id="train_1")) + "\n")
    evaluation = tmp_path / "eval.jsonl"
    evaluation.write_text(json.dumps(item) + "\n")
    return item, train, evaluation


def test_retrieval_baseline(tmp_path):
    from bird_eval.baselines import run_tfidf_retrieval_baseline

    _, train, evaluation = fixture_data(tmp_path)
    out = tmp_path / "baseline.jsonl"
    result = run_tfidf_retrieval_baseline(train, evaluation, tmp_path, out)
    assert result["ex"] == 1
    rows = JsonlLedger(out).load_records()
    assert rows[0].parsed_sql == "SELECT a FROM t" and rows[0].schema_hash
    assert rows[0].gate_wall_ms > rows[0].sql_exec_ms > 0
    assert run_tfidf_retrieval_baseline(train, evaluation, tmp_path, out)["n"] == 1


def test_openai_retry_resume_and_errors(tmp_path):
    import asyncio
    from types import SimpleNamespace as NS

    import httpx
    import openai

    from bird_eval.openai_runner import PricingConfig, run_openai_eval

    item, _, evaluation = fixture_data(tmp_path)
    evaluation.write_text(
        "\n".join(json.dumps(dict(item, example_id=f"e{i}")) for i in range(3)) + "\n"
    )
    rate = openai.RateLimitError(
        "rate limited",
        response=httpx.Response(429, request=httpx.Request("POST", "https://mock.invalid")),
        body=None,
    )
    events = [
        rate,
        NS(
            output_text='{"analysis":"map", "sql":"SELECT a FROM t"}',
            usage=NS(input_tokens=20, output_tokens=5, input_tokens_details=NS(cached_tokens=10)),
            status="completed",
            incomplete_details=None,
        ),
        NS(output_text="broken prose", usage=None, status="completed", incomplete_details=None),
        RuntimeError("permanent failure"),
    ]
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        value = events.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    client = NS(responses=NS(create=create))
    out = tmp_path / "api.jsonl"
    kwargs = dict(
        eval_jsonl=evaluation,
        db_root=tmp_path,
        out_ledger=out,
        client=client,
        pricing=PricingConfig(1, 2, 0.5),
        concurrency=1,
        retry_delay_s=0,
    )
    summary = asyncio.run(run_openai_eval(**kwargs))
    assert summary["n"] == 3 and summary["ex"] == 1 / 3
    rows = JsonlLedger(out).load_records()
    assert rows[0].attempt_count == 2 and len(rows[0].attempts) == 2
    assert rows[0].attempts[0]["error"]
    assert rows[0].cached_tokens == 10
    assert rows[0].estimated_cost_usd == 0.000025
    assert rows[1].raw_output == "broken prose" and rows[1].exec_status == "contract_invalid"
    assert rows[2].exec_status == "api_error" and rows[2].ex_score == 0
    assert len(calls) == 4
    assert calls[0]["reasoning"] == {"effort": "low"}
    assert calls[0]["model"] == "gpt-5.4"
    assert "gold" not in str(calls)
    assert asyncio.run(run_openai_eval(**kwargs))["n"] == 3
    assert len(calls) == 4


def test_openai_exhaustion_truncation_and_bad_request(tmp_path):
    import asyncio
    from types import SimpleNamespace as NS

    import httpx
    import openai

    from bird_eval.openai_runner import PricingConfig, run_openai_eval

    item, _, evaluation = fixture_data(tmp_path)
    evaluation.write_text(
        "\n".join(json.dumps(dict(item, example_id=f"e{i}")) for i in range(3)) + "\n"
    )

    def status_error(code):
        return openai.APIStatusError(
            "failure",
            response=httpx.Response(code, request=httpx.Request("POST", "https://mock.invalid")),
            body=None,
        )

    events = [
        status_error(503),
        status_error(503),
        status_error(503),
        status_error(400),
        NS(
            output_text='{"analysis":"map", "sql":"SELECT a FROM t"}',
            usage=NS(input_tokens=1, output_tokens=1, input_tokens_details=None),
            status="incomplete",
            incomplete_details=NS(reason="max_output_tokens"),
        ),
    ]

    async def create(**kwargs):
        value = events.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    out = tmp_path / "failure.jsonl"
    result = asyncio.run(
        run_openai_eval(
            evaluation,
            tmp_path,
            out,
            pricing=PricingConfig(1, 2, 0),
            client=NS(responses=NS(create=create)),
            concurrency=1,
            retry_delay_s=0,
        )
    )
    rows = JsonlLedger(out).load_records()
    assert [r.attempt_count for r in rows] == [3, 1, 1]
    assert result["ex"] == 0
    assert rows[2].finish_reason == "max_output_tokens"
    assert rows[2].raw_output and rows[2].incomplete_details
    assert not events


def test_modal_runner_pipeline_and_resume(tmp_path):
    from bird_eval.modal_runner import run_modal_eval

    _, _, evaluation = fixture_data(tmp_path)
    out = tmp_path / "modal.jsonl"
    calls = []

    def generate(requests, **kwargs):
        calls.append((requests, kwargs))
        return [
            {
                "example_id": requests[0]["example_id"],
                "raw_output": '{"sql":"SELECT a FROM t"}',
                "finish_reason": "stop",
                "input_tokens": 11,
                "output_tokens": 8,
                "batch_wall_ms": 15,
            }
        ]

    result = run_modal_eval(
        evaluation, tmp_path, out, arm="arm1_schema_card", generate=generate, batch_cost_usd=0.04
    )
    assert result["ex"] == 1 and result["total_cost_usd"] == 0.04
    record = JsonlLedger(out).load_records()[0]
    assert record.batch_wall_ms == 15
    assert record.api_latency_ms is None  # batch throughput is not online latency
    request = calls[0][0][0]
    assert set(request) == {"example_id", "db_id", "messages"}
    assert "sql" not in request
    assert record.prompt_hash and record.schema_hash
    run_modal_eval(evaluation, tmp_path, out, arm="arm1_schema_card", generate=generate)
    assert len(calls) == 1


def test_modal_missing_results_still_logged(tmp_path):
    from bird_eval.modal_runner import run_modal_eval

    _, _, evaluation = fixture_data(tmp_path)
    out = tmp_path / "missing.jsonl"
    result = run_modal_eval(
        evaluation, tmp_path, out, arm="arm0_naive_ddl", generate=lambda *a, **k: []
    )
    assert result["n"] == 1 and result["ex"] == 0
    assert JsonlLedger(out).load_records()[0].exec_status == "api_error"


def test_incomplete_response_never_scores_correct(tmp_path):
    import asyncio
    from types import SimpleNamespace as NS

    from bird_eval.openai_runner import PricingConfig, run_openai_eval

    _, _, evaluation = fixture_data(tmp_path)

    async def create(**kwargs):
        return NS(
            output_text='{"analysis":"map", "sql":"SELECT a FROM t"}',
            usage=None,
            status="incomplete",
            incomplete_details=NS(reason="content_filter"),
        )

    out = tmp_path / "incomplete.jsonl"
    summary = asyncio.run(
        run_openai_eval(
            evaluation,
            tmp_path,
            out,
            pricing=PricingConfig(0, 0, 0),
            client=NS(responses=NS(create=create)),
        )
    )
    assert summary["ex"] == 0
    row = JsonlLedger(out).load_records()[0]
    assert row.ex_score == 0 and row.finish_reason == "content_filter"


def test_modal_default_orchestration_loads_job_module(tmp_path, monkeypatch):
    import contextlib
    import sys
    from types import SimpleNamespace as NS

    from bird_eval.modal_runner import run_modal_eval

    _, _, evaluation = fixture_data(tmp_path)

    def remote(requests, **kwargs):
        return [
            {
                "example_id": r["example_id"],
                "raw_output": '{"sql":"SELECT a FROM t"}',
                "finish_reason": "stop",
                "input_tokens": 4,
                "output_tokens": 5,
            }
            for r in requests
        ]

    monkeypatch.setitem(sys.modules, "modal", NS())  # Fail safely if the real SDK is imported.
    monkeypatch.setitem(
        sys.modules,
        "modal_jobs.vllm_eval",
        NS(app=NS(run=contextlib.nullcontext), batch_generate_h100=NS(remote=remote)),
    )
    result = run_modal_eval(
        evaluation, tmp_path, tmp_path / "default.jsonl", arm="arm1_schema_card"
    )
    assert result["ex"] == 1


def test_invalid_modal_batch_retains_returned_raw_outputs(tmp_path):
    from bird_eval.modal_runner import run_modal_eval

    _, _, evaluation = fixture_data(tmp_path)
    out = tmp_path / "invalid-batch.jsonl"
    returned = [
        {"example_id": "wrong-id", "raw_output": "provider output to retain", "input_tokens": 10}
    ]
    result = run_modal_eval(evaluation, tmp_path, out, generate=lambda *a, **k: returned)
    row = JsonlLedger(out).load_records()[0]
    assert result["ex"] == 0 and row.error
    assert "provider output to retain" in json.dumps(row.attempts)


def test_authentication_error_redacts_key_without_retry(tmp_path):
    import asyncio
    from types import SimpleNamespace as NS

    import httpx
    import openai

    from bird_eval.openai_runner import PricingConfig, run_openai_eval

    _, _, evaluation = fixture_data(tmp_path)
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        raise openai.AuthenticationError(
            "Incorrect API key provided: sk-test-not-a-real-secret",
            response=httpx.Response(401, request=httpx.Request("POST", "https://mock.invalid")),
            body=None,
        )

    out = tmp_path / "auth.jsonl"
    asyncio.run(
        run_openai_eval(
            evaluation,
            tmp_path,
            out,
            pricing=PricingConfig(0, 0, 0),
            client=NS(responses=NS(create=create)),
        )
    )
    assert "sk-test-not-a-real-secret" not in out.read_text()
    assert "AuthenticationError" in out.read_text() and len(calls) == 1


def test_resume_rejects_changed_generation_conditions(tmp_path):
    import asyncio
    from types import SimpleNamespace as NS

    import pytest

    from bird_eval.modal_runner import run_modal_eval
    from bird_eval.openai_runner import PricingConfig, run_openai_eval

    _, _, evaluation = fixture_data(tmp_path)

    async def create(**kwargs):
        return NS(
            output_text='{"analysis":"map", "sql":"SELECT a FROM t"}',
            usage=None,
            status="completed",
            incomplete_details=None,
        )

    out = tmp_path / "resume-api.jsonl"
    kwargs = dict(pricing=PricingConfig(0, 0, 0), client=NS(responses=NS(create=create)))
    asyncio.run(run_openai_eval(evaluation, tmp_path, out, **kwargs))
    with pytest.raises(ValueError, match="configuration"):
        asyncio.run(run_openai_eval(evaluation, tmp_path, out, max_output_tokens=999, **kwargs))
    out = tmp_path / "resume-modal.jsonl"

    def generate(requests, **kwargs):
        return [
            {"example_id": r["example_id"], "raw_output": '{"sql":"SELECT a FROM t"}'}
            for r in requests
        ]

    run_modal_eval(evaluation, tmp_path, out, generate=generate)
    with pytest.raises(ValueError, match="configuration"):
        run_modal_eval(evaluation, tmp_path, out, generate=generate, max_output_tokens=999)


def test_modal_unknown_and_returned_costs(tmp_path):
    from bird_eval.modal_runner import run_modal_eval

    _, _, evaluation = fixture_data(tmp_path)

    def generate(requests, **kwargs):
        return [
            {"example_id": r["example_id"], "raw_output": '{"sql":"SELECT a FROM t"}', **_returned}
            for r in requests
        ]

    for name, _returned, explicit, expected in [
        ("unknown", {}, None, None),
        ("measured", {"estimated_gpu_cost_usd": 0.03}, None, 0.03),
        ("override", {"estimated_gpu_cost_usd": 0.03}, 0.02, 0.02),
        ("zero", {"estimated_gpu_cost_usd": 0.03}, 0, 0),
    ]:
        summary = run_modal_eval(
            evaluation,
            tmp_path,
            tmp_path / f"{name}.jsonl",
            generate=generate,
            batch_cost_usd=explicit,
        )
        assert summary["total_cost_usd"] == expected


def test_schema_hash_tracks_schema_actually_sent(tmp_path):
    from bird_eval.prompts import PROMPT_BUILDERS
    from bird_eval.runner_common import score_output
    from bird_eval.schema_card import (
        compute_text_hash,
        extract_schema_card,
        render_raw_ddl,
        render_schema_card,
    )

    item, _, _ = fixture_data(tmp_path)
    card = extract_schema_card(tmp_path / "demo.sqlite", "demo")
    for arm, builder in PROMPT_BUILDERS.items():
        bundle = builder(card, item["question"])
        expected = compute_text_hash(
            render_raw_ddl(card) if arm == "arm0_naive_ddl" else render_schema_card(card)
        )
        assert bundle.schema_hash == expected
        record = score_output(
            item,
            bundle,
            card,
            {"raw_output": "invalid"},
            tmp_path,
            1,
            run_id="r",
            arm=arm,
            model_id="m",
            seed=42,
        )
        assert record.schema_hash == expected


def test_failed_outputs_skip_prediction_and_reuse_gold(tmp_path, monkeypatch):
    from bird_eval import sqlite_eval
    from bird_eval.prompts import arm1_schema_card
    from bird_eval.runner_common import score_output
    from bird_eval.schema_card import extract_schema_card
    from bird_eval.sqlite_eval import SqlExecResult

    item, _, _ = fixture_data(tmp_path)
    card = extract_schema_card(tmp_path / "demo.sqlite", "demo")
    bundle = arm1_schema_card(card, item["question"])
    calls = []

    def execute(path, sql, timeout):
        calls.append(sql)
        return SqlExecResult("ok", [(7,)], 5)

    monkeypatch.setattr(sqlite_eval, "execute_readonly_sql", execute)
    for metadata, status in [
        ({"error": "provider failure"}, "api_error"),
        ({"finish_reason": "length"}, "truncated"),
        ({"incomplete_details": {"reason": "filter"}}, "truncated"),
        ({"raw_output": "invalid"}, "contract_invalid"),
        ({"raw_output": '{"sql":"DELETE FROM t"}'}, "safety_rejected"),
        ({"raw_output": '{"sql":"SELECT 1\\ud800"}'}, "contract_invalid"),
    ]:
        row = score_output(
            item,
            bundle,
            card,
            {"raw_output": '{"sql":"SELECT 7"}', **metadata},
            tmp_path,
            1,
            run_id="r",
            arm="a",
            model_id="m",
            seed=42,
            cached_gold=SqlExecResult("ok", [(7,)], 12),
        )
        assert row.exec_status == status
        assert row.sql_exec_ms == 0 and row.pred_empty is None and row.ex_score == 0
        assert row.gold_empty is False and row.gold_exec_ms == 12
    assert calls == []
    row = score_output(
        item,
        bundle,
        card,
        {"raw_output": '{"sql":"SELECT 7"}'},
        tmp_path,
        1,
        run_id="r",
        arm="a",
        model_id="m",
        seed=42,
        cached_gold=SqlExecResult("ok", [(7,)], 12),
    )
    assert row.ex_score == 1 and calls == ["SELECT 7"]


def test_all_runners_precompute_gold_once(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace as NS

    from bird_eval import sqlite_eval
    from bird_eval.baselines import run_tfidf_retrieval_baseline
    from bird_eval.modal_runner import run_modal_eval
    from bird_eval.openai_runner import PricingConfig, run_openai_eval
    from bird_eval.sqlite_eval import SqlExecResult

    item, train, evaluation = fixture_data(tmp_path)
    train.write_text(json.dumps({**item, "sql": "SELECT 7"}) + "\n")
    calls = []

    def execute(path, sql, timeout):
        calls.append(sql)
        return SqlExecResult("ok", [(7,)], 12)

    monkeypatch.setattr(sqlite_eval, "execute_readonly_sql", execute)

    async def create(**kwargs):
        # Gold must already be cached before generation starts.
        assert calls == [item["sql"]]
        return NS(output_text='{"analysis":"map", "sql":"SELECT 7"}', status="completed")

    def generate(requests, **kwargs):
        assert calls == [item["sql"]]
        return [
            {"example_id": r["example_id"], "raw_output": '{"sql":"SELECT 7"}'} for r in requests
        ]

    runners = [
        lambda out: run_modal_eval(
            evaluation, tmp_path, out, arm="arm1_schema_card", generate=generate
        ),
        lambda out: asyncio.run(
            run_openai_eval(
                evaluation,
                tmp_path,
                out,
                pricing=PricingConfig(0, 0, 0),
                client=NS(responses=NS(create=create)),
            )
        ),
        lambda out: run_tfidf_retrieval_baseline(train, evaluation, tmp_path, out),
    ]
    for i, run in enumerate(runners):
        calls.clear()
        assert run(tmp_path / f"cached-{i}.jsonl")["ex"] == 1
        assert calls == [item["sql"], "SELECT 7"]


def _offline_runner(kind, evaluation, train, db_root, out):
    import asyncio
    from types import SimpleNamespace as NS

    from bird_eval.baselines import run_tfidf_retrieval_baseline
    from bird_eval.modal_runner import run_modal_eval
    from bird_eval.openai_runner import PricingConfig, run_openai_eval

    async def create(**kwargs):
        return NS(output_text='{"analysis":"map", "sql":"SELECT a FROM t"}', status="completed")

    if kind == "modal":
        return run_modal_eval(
            evaluation,
            db_root,
            out,
            arm="arm1_schema_card",
            generate=lambda req, **k: [
                {"example_id": r["example_id"], "raw_output": '{"sql":"SELECT a FROM t"}'}
                for r in req
            ],
        )
    if kind == "openai":
        return asyncio.run(
            run_openai_eval(
                evaluation,
                db_root,
                out,
                pricing=PricingConfig(0, 0, 0),
                client=NS(responses=NS(create=create)),
            )
        )
    return run_tfidf_retrieval_baseline(train, evaluation, db_root, out)


@pytest.mark.parametrize("kind", ["modal", "openai", "baseline"])
@pytest.mark.parametrize(
    "change", ["question", "evidence", "sql", "schema", "db_content", "prompt_hash", "schema_hash"]
)
def test_resume_rejects_changed_content_or_record_hash(tmp_path, kind, change):
    item, train, evaluation = fixture_data(tmp_path)
    out = tmp_path / "resume.jsonl"
    if change == "db_content":
        with sqlite3.connect(tmp_path / "demo.sqlite") as conn:
            conn.executemany("INSERT INTO t VALUES (?)", [(7,)] * 600)

    def run():
        return _offline_runner(kind, evaluation, train, tmp_path, out)

    run()
    if change in {"question", "evidence", "sql"}:
        item[change] += " changed"
        evaluation.write_text(json.dumps(item) + "\n")
    elif change == "schema":
        with sqlite3.connect(tmp_path / "demo.sqlite") as conn:
            conn.execute("ALTER TABLE t ADD COLUMN b TEXT")
    elif change == "db_content":
        from bird_eval.schema_card import extract_schema_card

        before = extract_schema_card(tmp_path / "demo.sqlite", "demo")
        with sqlite3.connect(tmp_path / "demo.sqlite") as conn:
            conn.execute("UPDATE t SET a=99 WHERE rowid=600")
        assert extract_schema_card(tmp_path / "demo.sqlite", "demo") == before
    else:
        row = json.loads(out.read_text())
        row[change] = "stale-hash"
        out.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="configuration|fingerprint|hash"):
        run()


def test_baseline_resume_rejects_changed_retrieval_bank(tmp_path):
    item, train, evaluation = fixture_data(tmp_path)
    out = tmp_path / "bank.jsonl"
    _offline_runner("baseline", evaluation, train, tmp_path, out)
    train.write_text(json.dumps({**item, "sql": "SELECT 0"}) + "\n")
    with pytest.raises(ValueError, match="configuration|fingerprint|hash"):
        _offline_runner("baseline", evaluation, train, tmp_path, out)


@pytest.mark.parametrize("arm", ["arm3a_sft_matched", "arm3b_sft_compact"])
@pytest.mark.parametrize("adapter", [None, "", "   "])
def test_sft_arms_require_adapter_before_work(tmp_path, arm, adapter):
    from bird_eval.modal_runner import run_modal_eval

    with pytest.raises(ValueError, match="lora_adapter_path"):
        run_modal_eval(
            tmp_path / "missing", tmp_path, tmp_path / "out", arm=arm, lora_adapter_path=adapter
        )


@pytest.mark.parametrize("arm", ["arm0_naive_ddl", "arm1_schema_card", "arm2_prompt_opt"])
@pytest.mark.parametrize("adapter", ["/adapters/one", ""])
def test_prompt_arms_reject_any_adapter_before_work(tmp_path, arm, adapter):
    from bird_eval.modal_runner import run_modal_eval

    with pytest.raises(ValueError, match="lora_adapter_path"):
        run_modal_eval(
            tmp_path / "missing", tmp_path, tmp_path / "out", arm=arm, lora_adapter_path=adapter
        )


@pytest.mark.parametrize("arm", ["arm3a_sft_matched", "arm3b_sft_compact"])
def test_sft_adapter_reaches_generator(tmp_path, arm):
    from bird_eval.modal_runner import run_modal_eval

    _, _, evaluation = fixture_data(tmp_path)
    calls = []

    def generate(requests, **kwargs):
        calls.append(kwargs)
        return [
            {
                "example_id": r["example_id"],
                "raw_output": '{"analysis":"map", "sql":"SELECT a FROM t"}',
            }
            for r in requests
        ]

    assert (
        run_modal_eval(
            evaluation,
            tmp_path,
            tmp_path / "out",
            arm=arm,
            lora_adapter_path="/adapters/one",
            generate=generate,
        )["ex"]
        == 1
    )
    assert calls[0]["lora_adapter_path"] == "/adapters/one"


def test_modal_runner_retains_streaming_probe_results(tmp_path):
    from bird_eval.modal_runner import run_modal_eval

    _, _, evaluation = fixture_data(tmp_path)
    scope = (
        "warm local OpenAI-compatible vLLM server (HTTP streaming; excludes external internet RTT)"
    )

    def generate(requests, **kwargs):
        return {
            "items": [
                {
                    "example_id": requests[0]["example_id"],
                    "raw_output": '{"sql":"SELECT a FROM t"}',
                    "finish_reason": "stop",
                    "ttft_ms": 30,
                    "api_latency_ms": 110,
                }
            ],
            "gpu_wall_s": 10,
            "estimated_gpu_cost_usd": 0.00222,
            "latency_scope": scope,
        }

    out = tmp_path / "probe.jsonl"
    summary = run_modal_eval(evaluation, tmp_path, out, arm="arm1_schema_card", generate=generate)
    row = JsonlLedger(out).load_records()[0]
    assert row.ex_score == 1 and row.ttft_ms == 30 and row.api_latency_ms == 110
    assert row.latency_scope == scope and row.gpu_wall_s == 10
    assert summary["total_cost_usd"] == 0.00222
    assert summary["p50_ttft_ms"] == summary["p95_ttft_ms"] == 30
    assert summary["latency_scope"] == scope


def test_even_empty_provider_error_skips_prediction(tmp_path, monkeypatch):
    from bird_eval import sqlite_eval
    from bird_eval.prompts import arm1_schema_card
    from bird_eval.runner_common import score_output
    from bird_eval.schema_card import extract_schema_card
    from bird_eval.sqlite_eval import SqlExecResult

    item, _, _ = fixture_data(tmp_path)
    card = extract_schema_card(tmp_path / "demo.sqlite", "demo")
    calls = []

    def execute(*args):
        calls.append(args)
        return SqlExecResult("ok", [(7,)], 1)

    monkeypatch.setattr(sqlite_eval, "execute_readonly_sql", execute)
    row = score_output(
        item,
        arm1_schema_card(card, item["question"]),
        card,
        {"raw_output": '{"sql":"SELECT a FROM t"}', "error": ""},
        tmp_path,
        1,
        run_id="r",
        arm="a",
        model_id="m",
        seed=42,
        cached_gold=SqlExecResult("ok", [(7,)], 12),
    )
    assert row.exec_status == "api_error" and row.sql_exec_ms == 0
    assert row.ex_score == 0 and not calls


def test_modal_resume_rejects_changed_adapter_digest(tmp_path):
    from bird_eval.modal_runner import run_modal_eval

    _, _, evaluation = fixture_data(tmp_path)
    out = tmp_path / "adapter.jsonl"

    def run(digest):
        return run_modal_eval(
            evaluation,
            tmp_path,
            out,
            arm="arm3a_sft_matched",
            lora_adapter_path="/adapters/one",
            adapter_digest=digest,
            generate=lambda req, **k: [
                {
                    "example_id": r["example_id"],
                    "raw_output": '{"analysis":"map","sql":"SELECT a FROM t"}',
                }
                for r in req
            ],
        )

    run("digest-one")
    assert JsonlLedger(out).load_records()[0].run_config["adapter_digest"] == "digest-one"
    assert run("digest-one")["n"] == 1
    with pytest.raises(ValueError, match="configuration"):
        run("digest-two")


@pytest.mark.parametrize("status", ["completed", "incomplete"])
def test_openai_missing_usage_preserves_unknown_cost(status):
    import asyncio
    from types import SimpleNamespace as NS

    from bird_eval.openai_runner import PricingConfig, generate_response

    async def create(**kwargs):
        return NS(output_text='{"sql":"SELECT 1"}', status=status, usage=None)

    metadata = asyncio.run(
        generate_response(NS(responses=NS(create=create)), [], PricingConfig(1, 2, 0))
    )
    assert metadata["estimated_cost_usd"] is None
    assert metadata["raw_output"] == '{"sql":"SELECT 1"}'


@pytest.mark.parametrize("failure", ["timeout", "503", "429"])
def test_openai_retry_preserves_known_cost_and_flags_unknown_attempt(failure):
    import asyncio
    from types import SimpleNamespace as NS

    import httpx
    import openai

    from bird_eval.ledger import LedgerRecord, summarize_ledger
    from bird_eval.openai_runner import PricingConfig, generate_response

    error = (
        TimeoutError("timed out")
        if failure == "timeout"
        else openai.APIStatusError(
            "failure",
            response=httpx.Response(
                int(failure), request=httpx.Request("POST", "https://mock.invalid")
            ),
            body=None,
        )
    )
    events = [
        error,
        NS(
            output_text='{"sql":"SELECT 1"}',
            status="completed",
            usage=NS(input_tokens=20, output_tokens=5),
        ),
    ]

    async def create(**kwargs):
        event = events.pop(0)
        if isinstance(event, Exception):
            raise event
        return event

    metadata = asyncio.run(
        generate_response(
            NS(responses=NS(create=create)), [], PricingConfig(1, 2, 0), retry_delay_s=0
        )
    )
    assert metadata["error"] is None
    assert metadata["estimated_cost_usd"] == pytest.approx(0.00003)
    assert metadata["attempts"][0].get("unknown_cost_attempt", False) is (failure != "429")
    row = LedgerRecord(run_id="r", arm="a", model_id="m", example_id="e", db_id="db", **metadata)
    summary = summarize_ledger([row])
    assert summary["unknown_retry_cost_count"] == int(failure != "429")
    assert summary["total_cost_usd"] == pytest.approx(0.00003)
