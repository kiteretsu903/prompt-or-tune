import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from bird_eval import prompts
from bird_eval.verify_release import verify_release

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def release_root(tmp_path):
    for directory in ("configs", "results"):
        shutil.copytree(ROOT / directory, tmp_path / directory)
    return tmp_path


def edit_json(root, name, change):
    path = root / name
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


@pytest.mark.parametrize("change", ["held_out", "missing", "duplicate", "reordered", "source"])
def test_actual_few_shot_payload_must_match_training_sources(release_root, monkeypatch, change):
    shots = [dict(shot) for shot in prompts._FEW_SHOTS]
    sources = list(prompts.ARM2_FEW_SHOT_SOURCES)
    if change == "held_out":
        splits = json.loads((release_root / "configs/splits_manifest.json").read_text())
        shots[0]["db_id"] = splits["splits"]["sealed_test"]["db_ids"][0]
    elif change == "missing":
        shots.pop()
    elif change == "duplicate":
        shots[1] = dict(shots[0])
    elif change == "reordered":
        shots.reverse()
    else:
        shots[0]["example_id"] = "unlisted-example"
    monkeypatch.setattr(prompts, "_FEW_SHOTS", shots)
    assert prompts.ARM2_FEW_SHOT_SOURCES == sources
    report = verify_release(release_root)
    assert not report.ok
    assert "few-shot" in " ".join(report.errors)


@pytest.mark.parametrize("minimal", [False, True])
def test_release_verifies_without_raw_data_or_ledgers(release_root, minimal):
    root = release_root if minimal else ROOT
    if minimal:
        assert {p.name for p in root.iterdir()} == {"configs", "results"}
    report = verify_release(root)
    assert report.ok, report.errors
    assert not report.errors
    assert len(report.checks) == 4


@pytest.mark.parametrize(("name", "change", "message"), [
    ("configs/splits_manifest.json",
     lambda d: d["splits"]["local_dev"]["db_ids"].append("movie_platform"), "overlap"),
    ("configs/splits_manifest.json",
     lambda d: d["splits"]["sealed_test"]["db_ids"].append("book_publishing_company"),
     "overlap"),
    ("configs/splits_manifest.json",
     lambda d: d["splits"]["sft_train"]["db_ids"].remove("trains"), "few-shot"),
    ("results/ledger_manifest.json",
     lambda d: d.update(schema_version="wrong"), "schema_version"),
    ("results/ledger_manifest.json",
     lambda d: d.update(total_ledgers=43), "44"),
    ("results/ledger_manifest.json", lambda d: d["ledgers"].pop(), "44"),
    ("results/ledger_manifest.json",
     lambda d: d["ledgers"][0].update(sha256="z" * 64), "sha256"),
    ("results/ledger_manifest.json",
     lambda d: d["ledgers"][0].update(split="sealed_test"), "split counts"),
    ("results/ledger_manifest.json",
     lambda d: d["splits"].update(local_dev=17), "split counts"),
    ("results/ledger_manifest.json",
     lambda d: d["ledgers"][0].update(adapter_paths=["/Users/example/adapter"]),
     "personal home"),
    ("configs/sealed_test_freeze.json",
     lambda d: d["arms"]["arm3a_sft_matched"].update(adapter_digest="0" * 64),
     "adapter_digest"),
    ("results/sft_runs/arm3a_matched_v2_seed42.json",
     lambda d: d["epochs"][1].update(adapter_digest="0" * 64), "adapter_digest"),
    ("results/latency_probes_summary.json",
     lambda d: d["h100_arm2_v3_55.jsonl"].update(p50_api_latency_ms=999),
     "p50_api_latency_ms"),
    ("results/latency_probes_summary.json",
     lambda d: d["l4_arm3a_e2_55.jsonl"].update(p95_api_latency_ms=-1),
     "p95_api_latency_ms"),
    ("results/latency_probes_summary.json",
     lambda d: d["l4_arm3a_e2_55.jsonl"].update(p50_ttft_ms=-1), "p50_ttft_ms"),
    ("results/latency_probes_summary.json",
     lambda d: d["l4_arm3a_e2_55.jsonl"].update(unrecovered_api_error_rate=0.0),
     "unrecovered_api_error_rate"),
    ("results/latency_probes_summary.json",
     lambda d: d.pop("h100_arm2_v3_55.jsonl"), "probe filenames"),
])
def test_corruption_reports_clear_error_and_cli_failure(release_root, name, change, message):
    edit_json(release_root, name, change)
    report = verify_release(release_root)
    assert not report.ok
    assert message in " ".join(report.errors)
    result = subprocess.run(
        [sys.executable, "-m", "bird_eval.verify_release", "--root", str(release_root)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1
    assert message in result.stdout
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(("arm", "split"), [
    ("arm3a_sft_matched", "sealed_test"),
    ("arm3b_sft_compact_seed42", "sealed_test"),
    ("arm3b_sft_compact_seed123", "sealed_test"),
    ("arm3a_sft_matched", "sealed_minidev"),
    ("arm3b_sft_compact_seed42", "sealed_minidev"),
])
def test_all_frozen_adapter_ledger_digests_are_checked(release_root, arm, split):
    freeze = json.loads((release_root / "configs/sealed_test_freeze.json").read_text())
    config = freeze["arms"][arm]
    relative = config[f"out_{split}"].removeprefix("runs/")

    def corrupt(data):
        entry = next(e for e in data["ledgers"] if e["relative_path"] == relative)
        entry["adapter_digests"] = ["0" * 64]

    edit_json(release_root, "results/ledger_manifest.json", corrupt)
    report = verify_release(release_root)
    assert not report.ok
    assert "adapter_digest" in " ".join(report.errors)
    assert arm in " ".join(report.errors)


def test_optional_seed123_minidev_ledger_is_checked_if_present(release_root):
    def replace(data):
        entry = next(e for e in data["ledgers"] if e["relative_path"] ==
                     "sealed_minidev/arm1_schema_card_qwen3_4b.jsonl")
        entry.update(relative_path="sealed_minidev/arm3b_compact_v2_seed123_e2.jsonl",
                     arms=["arm3b_sft_compact"], adapter_digests=["0" * 64])

    edit_json(release_root, "results/ledger_manifest.json", replace)
    report = verify_release(release_root)
    assert not report.ok
    assert "arm3b_sft_compact_seed123" in " ".join(report.errors)
    assert "adapter_digest" in " ".join(report.errors)


@pytest.mark.parametrize("metric", [
    "n", "ex", "contract_valid_rate", "readonly_safe_rate", "sql_executable_rate",
    "timeout_rate", "sql_timeout_rate", "retry_rate", "unknown_retry_cost_count",
    "unrecovered_api_error_rate", "truncation_rate", "p50_api_latency_ms",
    "p95_api_latency_ms", "p50_ttft_ms", "p95_ttft_ms", "latency_scope", "total_cost_usd",
    "cost_known_rate", "cost_per_1k_valid_usd", "both_empty_matches", "gold_empty_count",
    "pred_empty_count",
])
def test_each_probe_metric_is_cross_checked(release_root, metric):
    def corrupt(data):
        summary = data["l4_arm3a_e2_55.jsonl"]
        summary[metric] = 0 if summary[metric] != 0 else 1

    edit_json(release_root, "results/latency_probes_summary.json", corrupt)
    report = verify_release(release_root)
    assert not report.ok
    assert metric in " ".join(report.errors)


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_probe_summary_key_sets_must_match(release_root, change):
    def corrupt(data):
        summary = data["l4_arm3a_e2_55.jsonl"]
        if change == "missing":
            summary.pop("latency_scope")
        else:
            summary["extra"] = 0

    edit_json(release_root, "results/latency_probes_summary.json", corrupt)
    report = verify_release(release_root)
    assert not report.ok
    assert "keys" in " ".join(report.errors)


@pytest.mark.parametrize(("metric", "value"), [
    ("p95_api_latency_ms", -1), ("p50_ttft_ms", -1), ("p95_ttft_ms", float("inf")),
    ("total_cost_usd", -1), ("total_cost_usd", float("nan")),
    ("unknown_retry_cost_count", -1), ("both_empty_matches", -1), ("n", -1),
    ("n", 1.5), ("n", True), ("both_empty_matches", 1.0),
    ("gold_empty_count", 1.0), ("pred_empty_count", 1.0),
    ("unknown_retry_cost_count", 1.0), ("ex", True), ("p50_api_latency_ms", False),
    ("ex", -0.1), ("ex", 1.1), ("timeout_rate", 2.0), ("retry_rate", -0.1),
    ("unrecovered_api_error_rate", float("inf")), ("pred_empty_count", True),
])
def test_matching_invalid_probe_numbers_are_rejected(release_root, metric, value):
    name = "l4_arm3a_e2_55.jsonl"
    edit_json(release_root, "results/latency_probes_summary.json",
              lambda d: d[name].update({metric: value}))

    def corrupt(data):
        entry = next(e for e in data["ledgers"]
                     if e["relative_path"] == f"latency_probes/{name}")
        entry["summary"][metric] = value

    edit_json(release_root, "results/ledger_manifest.json", corrupt)
    report = verify_release(release_root)
    assert not report.ok
    assert metric in " ".join(report.errors)


@pytest.mark.parametrize(("metric", "change"), [
    ("ex", lambda summary: summary.update(ex=None)),
    ("ex", lambda summary: summary.update(ex="NaN")),
    ("p95_api_latency_ms", lambda summary: summary.pop("p95_api_latency_ms")),
    ("n", lambda summary: summary.update(n=0)),
    ("extra", lambda summary: summary.update(extra=0)),
    ("both_empty_matches", lambda summary: summary.update(both_empty_matches=summary["n"] + 1)),
    ("gold_empty_count", lambda summary: summary.update(gold_empty_count=summary["n"] + 1)),
    ("pred_empty_count", lambda summary: summary.update(pred_empty_count=summary["n"] + 1)),
    ("latency_scope", lambda summary: summary.update(latency_scope="")),
    ("latency_scope", lambda summary: summary.update(latency_scope=None)),
    ("latency_scope", lambda summary: summary.update(latency_scope=1)),
])
def test_matching_probe_schema_corruption_is_rejected(release_root, metric, change):
    name = "l4_arm3a_e2_55.jsonl"
    edit_json(release_root, "results/latency_probes_summary.json",
              lambda data: change(data[name]))

    def corrupt(data):
        entry = next(e for e in data["ledgers"]
                     if e["relative_path"] == f"latency_probes/{name}")
        change(entry["summary"])

    edit_json(release_root, "results/ledger_manifest.json", corrupt)
    report = verify_release(release_root)
    assert not report.ok
    assert metric in " ".join(report.errors)


def test_probe_comparison_uses_absolute_tolerance(release_root):
    edit_json(release_root, "results/latency_probes_summary.json",
              lambda d: d["l4_arm3a_e2_55.jsonl"].update(
                  total_cost_usd=d["l4_arm3a_e2_55.jsonl"]["total_cost_usd"] + 5e-10))
    assert verify_release(release_root).ok


def test_missing_file_is_a_reported_failure(release_root):
    (release_root / "configs/sealed_test_freeze.json").unlink()
    report = verify_release(release_root)
    assert not report.ok
    assert "configs/sealed_test_freeze.json" in " ".join(report.errors)


@pytest.mark.parametrize("explicit_root", [False, True])
def test_cli_prints_checklist_and_manifest_headlines(release_root, explicit_root):
    command = [sys.executable, "-m", "bird_eval.verify_release"]
    if explicit_root:
        command.extend(["--root", str(release_root)])
    result = subprocess.run(command, cwd=release_root, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("[PASS]") == 4
    assert "sealed_test" in result.stdout and "sealed_minidev" in result.stdout
    assert "66.49%" in result.stdout and "81.60%" in result.stdout
    assert "1534" in result.stdout and "500" in result.stdout
    assert "\u2013" not in result.stdout and "\u2014" not in result.stdout


def test_cli_headlines_are_computed_from_manifest(release_root):
    def change(data):
        entry = next(e for e in data["ledgers"]
                     if e["relative_path"] == "sealed_test/arm0_naive_ddl_qwen3_4b.jsonl")
        entry["summary"]["ex"] = 0.5123

    edit_json(release_root, "results/ledger_manifest.json", change)
    result = subprocess.run(
        [sys.executable, "-m", "bird_eval.verify_release", "--root", str(release_root)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0
    assert "51.23%" in result.stdout
