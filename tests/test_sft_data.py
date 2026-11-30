import json
import sys
from pathlib import Path

import pytest

from bird_eval import prompts
from bird_eval.contract import parse_model_output
from bird_eval.schema_card import SchemaCard, TableSchema


def card(db_id="train"):
    return SchemaCard(db_id=db_id, tables=[
        TableSchema(name=name, ddl=f'CREATE TABLE "{name}"(id INTEGER)', columns=[], foreign_keys=[])
        for name in ["Orders", "order items", "users"]
    ])


def row(example_id="one", db_id="train", sql="SELECT id FROM Orders"):
    return dict(example_id=example_id, db_id=db_id, question="Which IDs?", evidence=None, sql=sql)


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"splits": {
        name: {"db_ids": ids, "path": str(tmp_path / f"{name}.jsonl")} for name, ids in [
            ("sft_train", ["train", "other"]), ("local_dev", ["dev"]),
            ("sealed_test", ["test"]), ("sealed_minidev", ["mini"]),
        ]
    }}))
    return path


def test_split_isolation(manifest):
    from bird_eval.sft_data import validate_train_split_isolation

    validate_train_split_isolation([row()], manifest)
    for db in ["dev", "test", "mini", "unknown"]:
        with pytest.raises(ValueError, match=db):
            validate_train_split_isolation([row(db_id=db)], manifest)


@pytest.mark.skipif(
    not Path("data/processed/sft_train.jsonl").is_file(),
    reason="Local gitignored BIRD training bank not present",
)
def test_real_training_bank_split_isolation():
    from bird_eval.sft_data import validate_train_split_isolation

    rows = [json.loads(line) for line in Path("data/processed/sft_train.jsonl").read_text().splitlines()]
    validate_train_split_isolation(rows)


@pytest.mark.parametrize("arm", ["arm3a_sft_matched", "arm3b_sft_compact"])
def test_examples_share_decontaminated_pool_and_prompt_builders(arm, manifest):
    from bird_eval.sft_data import build_sft_examples

    rows = [row(str(i)) for i in range(10)]
    rows += [row(example_id=e) for e, _ in prompts.ARM2_FEW_SHOT_SOURCES]
    rows += [row("other", "other")]
    examples, stats = build_sft_examples(rows, {"train": card()}, arm,
        manifest_path=manifest, max_examples=3, exclude_db_ids={"other"})
    again, _ = build_sft_examples(list(reversed(rows)), {"train": card()}, arm,
        manifest_path=manifest, max_examples=3, exclude_db_ids={"other"})
    assert examples == again and len(examples) == 3
    assert stats == dict(total_input_rows=15, excluded_few_shot_count=4,
        excluded_few_shot_ids=sorted(e for e, _ in prompts.ARM2_FEW_SHOT_SOURCES),
        excluded_db_count=1, retained_count=3, unique_db_count=1)
    bundle = prompts.PROMPT_BUILDERS[arm](card(), "Which IDs?", None)
    for example in examples:
        assert example["messages"][:-1] == bundle.messages
        assert example["prompt_hash"] == bundle.prompt_hash
        assert example["prompt_version"] == bundle.prompt_version
        assert example["schema_hash"] == bundle.schema_hash
        target = example["messages"][-1]["content"]
        assert parse_model_output(target, require_analysis=arm == "arm3a_sft_matched").valid
        if arm == "arm3b_sft_compact":
            assert json.loads(target) == {"sql": rows[0]["sql"]}
    with pytest.raises(ValueError):
        build_sft_examples(rows, {}, "other", manifest_path=None)
    with pytest.raises((ValueError, KeyError), match="train"):
        build_sft_examples([row()], {}, arm, manifest_path=None)
    with pytest.raises(ValueError, match="dev"):
        build_sft_examples([row(db_id="dev")], {}, arm, manifest_path=manifest, exclude_db_ids={"dev"})


def test_deterministic_analysis_scans_sql_not_strings_or_comments():
    from bird_eval.sft_data import build_deterministic_analysis

    sql = '''SELECT COUNT(DISTINCT o.id), CAST(REPLACE(SUBSTR(o.id, 1), ',', '') AS REAL),
        CAST(o.id AS INTEGER), strftime('%Y', o.id), CASE WHEN o.id=1 THEN 1 END
        FROM `Orders` AS o JOIN "order items" AS i ON o.id=i.id JOIN [users] u ON u.id=o.id
        WHERE o.id IN (SELECT id FROM Orders) GROUP BY o.id HAVING COUNT(*)>1
        UNION ALL SELECT id, 1, 1, 1, 1 FROM users ORDER BY id LIMIT 1'''
    target = build_deterministic_analysis(card(), "Do not copy gold into analysis", sql)
    assert target == build_deterministic_analysis(card(), None, sql)
    result = json.loads(target)
    assert result["sql"] == sql
    assert "gold" not in result["analysis"].lower()
    assert parse_model_output(target, require_analysis=True).valid
    for part in ["Orders", "order items", "users", "2 joins", "CAST", "REAL", "INTEGER", "strftime",
                 "REPLACE", "SUBSTR", "COUNT(DISTINCT", "GROUP BY", "HAVING", "ORDER BY", "LIMIT",
                 "CASE WHEN", "UNION ALL", "subquery"]:
        assert part in result["analysis"]
    assert result["analysis"].count("Orders") == 1
    plain = json.loads(build_deterministic_analysis(card(), None,
        "SELECT 'JOIN users CAST(x AS REAL)' FROM Orders -- JOIN users\n"))["analysis"]
    assert "users" not in plain and "CAST" not in plain and "0 joins" in plain
    comma = json.loads(build_deterministic_analysis(card(), None,
        'SELECT * FROM main."Orders" o, [users] u'))["analysis"]
    assert "Orders" in comma and "users" in comma


class FakeTokenizer:
    eos_token = "<eos>"
    eos_token_id = 9
    pad_token_id = None

    def __init__(self, mismatch=False, eos=True):
        self.calls = []
        self.mismatch, self.eos = mismatch, eos

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        self.calls.append((messages, dict(tokenize=tokenize, add_generation_prompt=add_generation_prompt)))
        text = "".join(m["role"] + ":" + m["content"] + "\n" for m in messages)
        if add_generation_prompt:
            return text + "assistant:"
        return ("mismatch" if self.mismatch else text) + (self.eos_token if self.eos else "")

    def __call__(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": list(text.encode())}


def test_exact_template_completion_boundary_and_masking():
    from bird_eval.sft_data import encode_sft_example

    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "answer"}]
    tokenizer = FakeTokenizer()
    encoded = encode_sft_example(messages, tokenizer)
    assert tokenizer.calls == [
        (messages[:-1], dict(tokenize=False, add_generation_prompt=True)),
        (messages, dict(tokenize=False, add_generation_prompt=False)),
    ]
    n = encoded["prompt_tokens"]
    assert encoded["labels"][:n] == [-100] * n
    assert encoded["labels"][n:] == list(b"answer\n<eos>")
    assert encoded["input_ids"][n:] == encoded["labels"][n:]
    assert encoded["completion_tokens"] == 12 and encoded["total_tokens"] == n + 12
    assert encoded["attention_mask"] == [1] * (n + 12)
    assert encode_sft_example(messages, tokenizer, max_seq_length=n + 11) is None
    assert encode_sft_example(messages, tokenizer, max_seq_length=n + 12) == encoded
    for broken in [FakeTokenizer(mismatch=True), FakeTokenizer(eos=False)]:
        with pytest.raises(ValueError):
            encode_sft_example(messages, broken)
    for invalid in [[], messages[:1], messages[:-1] + [{"role": "assistant", "content": ""}]]:
        with pytest.raises(ValueError):
            encode_sft_example(invalid, tokenizer)


def test_dataset_length_accounting():
    from bird_eval.sft_data import encode_sft_dataset

    def ex(db, content):
        return dict(db_id=db, messages=[{"role": "user", "content": content},
            {"role": "assistant", "content": "a"}])
    examples = [ex("a", "q"), ex("b", "x" * 100), ex("b", "x" * 100), ex("c", "x" * 100)]
    encoded, stats = encode_sft_dataset(examples, FakeTokenizer(), max_seq_length=50)
    assert len(encoded) == 1
    assert stats == dict(total_examples=4, kept_examples=1, dropped_over_max_len=3,
        dropped_by_db={"b": 2, "c": 1}, token_p50=24, token_p95=24, token_max=24,
        prompt_tokens_mean=17, completion_tokens_mean=7)
    with pytest.raises(ValueError):
        encode_sft_dataset(examples, FakeTokenizer(), max_seq_length=1)


@pytest.mark.parametrize("filename", ["sealed_test.jsonl", "sealed_minidev.jsonl", "local_dev.jsonl"])
def test_data_cli_rejects_held_out_before_open(monkeypatch, tmp_path, manifest, filename):
    from bird_eval import sft_data

    forbidden = tmp_path / filename
    opened = []
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        if path.resolve() == forbidden.resolve():
            opened.append(path)
            pytest.fail("Held-out input must never be opened")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(sys, "argv", ["sft_data", "--train-jsonl", str(forbidden),
                                    "--manifest-path", str(manifest)])
    with pytest.raises(ValueError, match="[Hh]eld-out"):
        sft_data.main()
    assert opened == []


@pytest.mark.parametrize("split", ["local_dev", "sealed_test", "sealed_minidev"])
@pytest.mark.parametrize("symlink", [False, True])
def test_train_path_guard_resolves_manifest_paths_without_reading_input(
    monkeypatch, tmp_path, manifest, split, symlink,
):
    from bird_eval import sft_data

    held_out = tmp_path / "renamed.jsonl"
    data = json.loads(manifest.read_text())
    data["splits"][split]["path"] = str(held_out)
    manifest.write_text(json.dumps(data))
    candidate = tmp_path / "alias.jsonl"
    if symlink:
        candidate.symlink_to(held_out)
    else:
        candidate = tmp_path / "subdir" / ".." / held_out.name
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path.resolve() == manifest.resolve(), "Only the manifest may be opened"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    with pytest.raises(ValueError, match="[Hh]eld-out"):
        sft_data.validate_train_jsonl_path(candidate, manifest)
    sft_data.validate_train_jsonl_path(tmp_path / "sft_train.jsonl", manifest)
