import pytest

from bird_eval.contract import check_readonly_sql, parse_model_output


@pytest.mark.parametrize(
    "raw",
    ['{"sql":" SELECT 1 "}', '```json\n{"sql":"SELECT 1"}\n```', '```\n{"sql":"SELECT 1"}\n```'],
)
def test_valid_contract(raw):
    result = parse_model_output(raw)
    assert result.valid and result.sql == "SELECT 1"
    assert result.fence_stripped == raw.startswith("```")


@pytest.mark.parametrize(
    "raw",
    [
        'Here: {"sql":"SELECT 1"}',
        "{}",
        "[]",
        '{"sql":""}',
        '{"sql":1}',
        '{"sql":"SELECT 1", "x":0}',
        '```json\n```json\n{"sql":"SELECT 1"}\n```\n```',
        '{"sql":"a", "sql":"b"}',
        '{"sql":"a", "analysis":NaN}',
    ],
)
def test_invalid_contract(raw):
    assert not parse_model_output(raw).valid


def test_require_analysis():
    assert not parse_model_output('{"sql":"SELECT 1"}', True).valid
    assert not parse_model_output('{"sql":"SELECT 1", "analysis":" "}', True).valid
    assert parse_model_output('{"sql":"SELECT 1", "analysis":"map"}', True).valid


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1;",
        "WITH t AS (SELECT 1) SELECT * FROM t",
        'SELECT REPLACE(price, ",", "") FROM t',
        "SELECT 'DROP; DELETE', `UPDATE`, \"INSERT\" FROM t -- ; DELETE",
        "/* DROP */ SELECT 1; -- UPDATE",
        "SELECT [DROP] FROM t",
    ],
)
def test_safe(sql):
    assert check_readonly_sql(sql).safe


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "-- comment",
        "INSERT INTO t VALUES (1)",
        "UPDATE t SET a=1",
        "DELETE FROM t",
        "DROP TABLE t",
        "PRAGMA table_info(t)",
        'ATTACH DATABASE "x" AS y',
        "REPLACE INTO t VALUES (1)",
        "SELECT 1; SELECT 2",
        "SELECT 1; /* ok */ DROP TABLE t",
        "WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x",
        "SELECT replace FROM t",
        "SELECT 'unterminated",
        "SELECT 1 /* unfinished",
        "SELECT 1;;",
    ],
)
def test_unsafe(sql):
    assert not check_readonly_sql(sql).safe


@pytest.mark.parametrize("field", ["sql", "analysis"])
@pytest.mark.parametrize("surrogate", ["\\ud800", "\\udfff"])
def test_invalid_unicode_surrogates(field, surrogate):
    raw = '{"sql":"SELECT 1", "analysis":"map"}'
    raw = raw.replace("SELECT 1" if field == "sql" else "map", surrogate)
    parsed = parse_model_output(raw)
    assert not parsed.valid
    assert parsed.error == "Invalid Unicode surrogate in JSON string"


def test_valid_unicode_surrogate_pair():
    assert parse_model_output('{"sql":"SELECT \'\\ud83d\\ude00\'"}').valid


@pytest.mark.parametrize("fenced", [False, True])
def test_deep_json_nesting_returns_contract_error(fenced):
    raw = '{"sql":' + "[" * 10_000
    if fenced:
        raw = "```json\n" + raw + "\n```"
    parsed = parse_model_output(raw)
    assert not parsed.valid
    assert parsed.fence_stripped is fenced
    assert parsed.error


@pytest.mark.parametrize("fenced", [False, True])
def test_json_recursion_error_returns_contract_error(monkeypatch, fenced):
    def raise_recursion_error(*args, **kwargs):
        raise RecursionError

    monkeypatch.setattr("bird_eval.contract.json.loads", raise_recursion_error)
    raw = '{"sql":"SELECT 1"}'
    if fenced:
        raw = "```json\n" + raw + "\n```"
    parsed = parse_model_output(raw)
    assert not parsed.valid
    assert parsed.fence_stripped is fenced
    assert parsed.error == "JSON nesting depth exceeded"
