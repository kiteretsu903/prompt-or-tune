import json
from pathlib import Path

import pytest

from bird_eval.prompts import ARM2_FEW_SHOT_SOURCES


def test_frozen_splits_and_few_shot_provenance():
    manifest = json.loads(Path("configs/splits_manifest.json").read_text())["splits"]
    train, dev, test = [
        set(manifest[s]["db_ids"]) for s in ["sft_train", "local_dev", "sealed_test"]
    ]
    assert not train & dev and not train & test and not dev & test
    assert len(ARM2_FEW_SHOT_SOURCES) == 4
    for _, db_id in ARM2_FEW_SHOT_SOURCES:
        assert db_id in train and db_id not in dev | test


@pytest.mark.skipif(
    not Path("data/processed/sft_train.jsonl").is_file(),
    reason="Local gitignored BIRD training bank not present",
)
def test_local_training_bank_few_shot_provenance():
    manifest = json.loads(Path("configs/splits_manifest.json").read_text())["splits"]
    selected = {}
    # Open only the training bank, never either sealed file.
    for line in Path(manifest["sft_train"]["path"]).open():
        item = json.loads(line)
        if item["example_id"] in dict(ARM2_FEW_SHOT_SOURCES):
            selected[item["example_id"]] = item
    for example_id, db_id in ARM2_FEW_SHOT_SOURCES:
        assert selected[example_id]["db_id"] == db_id


def test_prompt_controls():
    from bird_eval import prompts
    from bird_eval.schema_card import SchemaCard, TableSchema

    card = SchemaCard(
        db_id="x",
        tables=[
            TableSchema(name="t", ddl="CREATE TABLE t(a INTEGER)", columns=[], foreign_keys=[])
        ],
    )
    a = prompts.arm0_naive_ddl(card, "question", None)
    b = prompts.arm1_schema_card(card, "question", None)
    assert a.messages[0] == b.messages[0]
    assert len(a.messages[0]["content"].splitlines()) == 5
    assert "Foreign keys" not in a.messages[1]["content"]
    assert "Foreign keys" in b.messages[1]["content"]
    assert a.prompt_hash != b.prompt_hash
    c = prompts.arm2_prompt_opt(card, "question", "runtime")
    assert c == prompts.arm3a_sft_matched(card, "question", "runtime")
    assert c.require_analysis and "runtime" in c.messages[-1]["content"]
    assert len([m for m in c.messages if m["role"] == "assistant"]) == 4
    assert len(prompts.arm3b_sft_compact(card, "q").messages[0]["content"].splitlines()) == 2
    assert prompts.arm4_frontier(card, "q").require_analysis
    for m in c.messages:
        assert "gold" not in m["content"].lower()
