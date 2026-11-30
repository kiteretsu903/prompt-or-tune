import json
import subprocess
import sys

import pytest

from bird_eval.archive_manifest import (
    build_ledger_manifest,
    sha256_file,
    write_ledger_manifest,
)
from bird_eval.ledger import JsonlLedger, LedgerRecord, summarize_ledger


def test_sha256_file_known_bytes(tmp_path):
    path = tmp_path / "bytes"
    path.write_bytes(b"abc")
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_manifest_accounts_for_nested_ledgers_and_failed_attempts(tmp_path):
    runs = tmp_path / "runs"
    ledger = JsonlLedger(runs / "sealed_test" / "nested" / "z.jsonl")
    records = [
        LedgerRecord(
            run_id=run, arm=arm, model_id=model, prompt_version=prompt,
            example_id=str(i), db_id="db", input_tokens=10 + i, cached_tokens=i,
            output_tokens=2 + i, error="failed" if i == 1 else None,
            exec_status="api_error" if i == 1 else "not_executed",
            attempt_count=2 if i == 1 else 1,
            attempts=[{"unknown_cost_attempt": True}] if i == 1 else [],
            run_config={"lora_adapter_path": adapter, "adapter_digest": digest},
        )
        for i, (run, arm, model, prompt, adapter, digest) in enumerate([
            ("z", "b", "m2", "v2", "/adapters/z/epoch2", "def"),
            ("a", "a", "m1", "v1", "/adapters/a/epoch1", "abc"),
            ("z", "b", "m2", "v2", "/adapters/z/epoch2", "def"),
            ("a", "a", "m1", "v1", None, None),
        ])
    ]
    for row in records:
        ledger.append(row)
    empty = runs / "local_dev" / "a.jsonl"
    empty.parent.mkdir(parents=True)
    empty.write_bytes(b"")
    (runs / "ignored.json").write_text("{}")
    manifest = build_ledger_manifest(runs)
    assert set(manifest) == {"schema_version", "total_ledgers", "splits", "ledgers"}
    assert manifest["schema_version"] == "bird-ledger-manifest-v1"
    assert manifest["total_ledgers"] == 2
    assert manifest["splits"] == {"local_dev": 1, "sealed_test": 1}
    assert [entry["relative_path"] for entry in manifest["ledgers"]] == [
        "local_dev/a.jsonl", "sealed_test/nested/z.jsonl",
    ]
    entry = manifest["ledgers"][1]
    assert entry == {
        "relative_path": "sealed_test/nested/z.jsonl", "split": "sealed_test",
        "bytes": ledger.path.stat().st_size, "sha256": sha256_file(ledger.path),
        "run_ids": ["a", "z"], "arms": ["a", "b"], "model_ids": ["m1", "m2"],
        "prompt_versions": ["v1", "v2"],
        "adapter_paths": ["/adapters/a/epoch1", "/adapters/z/epoch2"],
        "adapter_digests": ["abc", "def"], "total_input_tokens": 46,
        "total_cached_tokens": 6, "total_output_tokens": 14,
        "summary": summarize_ledger(records),
    }
    assert entry["summary"]["unrecovered_api_error_rate"] == 0.25
    assert entry["summary"]["unknown_retry_cost_count"] == 1
    assert manifest["ledgers"][0]["run_ids"] == []
    assert manifest["ledgers"][0]["summary"] == summarize_ledger([])
    assert str(tmp_path) not in json.dumps(manifest)
    assert "/Users/" not in json.dumps(manifest)
    assert build_ledger_manifest(runs) == manifest


def test_empty_runs_manifest(tmp_path):
    assert build_ledger_manifest(tmp_path) == {
        "schema_version": "bird-ledger-manifest-v1", "total_ledgers": 0,
        "splits": {}, "ledgers": [],
    }


def test_manifest_rejects_missing_runs_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_ledger_manifest(tmp_path / "missing")


def test_manifest_rejects_file_as_runs_directory(tmp_path):
    runs = tmp_path / "runs"
    runs.write_bytes(b"not a directory")
    with pytest.raises(NotADirectoryError):
        build_ledger_manifest(runs)


def test_cli_missing_runs_directory_preserves_existing_output(tmp_path):
    output = tmp_path / "manifest.json"
    original = b'{"total_ledgers": 44}\r\n'
    output.write_bytes(original)
    result = subprocess.run(
        [sys.executable, "-m", "bird_eval.archive_manifest", "--runs-dir",
         str(tmp_path / "missing"), "--out", str(output)],
        capture_output=True, text=True, check=False,
    )
    assert output.read_bytes() == original
    assert result.returncode != 0


def test_writer_and_module_cli_emit_deterministic_formatted_json(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "empty.jsonl").write_bytes(b"")
    manifest = build_ledger_manifest(runs)
    output = tmp_path / "results" / "manifest.json"
    write_ledger_manifest(manifest, output)
    expected = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    assert output.read_text() == expected
    result = subprocess.run(
        [sys.executable, "-m", "bird_eval.archive_manifest", "--runs-dir", str(runs),
         "--out", str(output)], capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert output.read_text() == expected


def test_manifest_excludes_personal_paths_in_exported_metadata(tmp_path):
    ledger = JsonlLedger(tmp_path / "local_dev" / "run.jsonl")
    ledger.append(LedgerRecord(
        run_id="r", arm="a", model_id="m", example_id="e", db_id="db",
        run_config={"lora_adapter_path": "/Users/researcher/adapters/run"},
    ))
    manifest = build_ledger_manifest(tmp_path)
    assert manifest["ledgers"][0]["adapter_paths"] == ["<home>/adapters/run"]
    assert "/Users/" not in json.dumps(manifest)
