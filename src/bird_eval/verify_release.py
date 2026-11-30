"""Verify portable release snapshots without loading raw datasets or ledgers."""

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

from bird_eval import prompts


@dataclass
class VerificationReport:
    checks: dict[str, bool] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    headlines: dict[str, list[dict]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def _read(root: Path, name: str):
    try:
        return json.loads((root / name).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{name}: {exc}") from exc


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_splits(root: Path) -> None:
    splits = _read(root, "configs/splits_manifest.json")["splits"]
    dbs = {name: set(splits[name]["db_ids"])
           for name in ("sft_train", "local_dev", "sealed_test")}
    for left, right in combinations(dbs, 2):
        overlap = dbs[left] & dbs[right]
        _require(not overlap, f"DB overlap: {left} / {right}: {sorted(overlap)}")
    _require(len(prompts.ARM2_FEW_SHOT_SOURCES) == 4, "Expected 4 few-shot sources")
    _require(len(prompts._FEW_SHOTS) == 4, "Expected 4 few-shot payloads")
    pairs = [(shot["example_id"], shot["db_id"]) for shot in prompts._FEW_SHOTS]
    _require(len(set(pairs)) == len(pairs), "Duplicate few-shot payload pair")
    _require(pairs == prompts.ARM2_FEW_SHOT_SOURCES,
             "Actual few-shot payload sequence disagrees with declared sources")
    for _, db_id in pairs:
        _require(db_id in dbs["sft_train"] and
                 db_id not in dbs["local_dev"] | dbs["sealed_test"],
                 f"few-shot DB {db_id} must belong only to sft_train")


def _check_manifest(root: Path) -> None:
    manifest = _read(root, "results/ledger_manifest.json")
    _require("/Users/" not in json.dumps(manifest), "Manifest contains personal home paths")
    _require(manifest["schema_version"] == "bird-ledger-manifest-v1",
             "Manifest schema_version must be bird-ledger-manifest-v1")
    ledgers = manifest["ledgers"]
    _require(manifest["total_ledgers"] == len(ledgers) == 44, "Expected exactly 44 ledgers")
    counts = Counter(entry["split"] for entry in ledgers)
    _require(manifest["splits"] == dict(counts), "Manifest split counts disagree with ledgers")
    for split, expected in {"sealed_test": 8, "sealed_minidev": 5, "local_dev": 16,
                            "counterfactual_dev": 5, "latency_probes": 7}.items():
        _require(counts[split] == expected, f"Manifest split counts: {split} expected {expected}")
    paths = [entry["relative_path"] for entry in ledgers]
    _require(len(set(paths)) == len(paths), "Duplicate ledger relative_path")
    for entry in ledgers:
        path = entry["relative_path"]
        _require(bool(re.fullmatch(r"[0-9a-fA-F]{64}", entry["sha256"])),
                 f"Invalid sha256: {path}")
        _require(path.split("/")[0] == entry["split"], f"Ledger split mismatch: {path}")


def _check_adapters(root: Path) -> None:
    arms = _read(root, "configs/sealed_test_freeze.json")["arms"]
    required = {"arm3a_sft_matched", "arm3b_sft_compact_seed42", "arm3b_sft_compact_seed123"}
    _require(required <= arms.keys(), "Missing frozen LoRA arms")
    runs = [_read(root, p.relative_to(root).as_posix())
            for p in sorted((root / "results/sft_runs").glob("*.json"))]
    ledgers = {e["relative_path"]: e
               for e in _read(root, "results/ledger_manifest.json")["ledgers"]}
    for name, arm in arms.items():
        if name not in required and "adapter_digest" not in arm:
            continue
        digest = arm["adapter_digest"]
        _require(bool(re.fullmatch(r"[0-9a-fA-F]{64}", digest)),
                 f"{name}: invalid frozen adapter_digest")
        epochs = [epoch for run in runs for epoch in run["epochs"]
                  if epoch["adapter_path"] == arm["lora_adapter_path"]
                  and epoch["epoch"] == arm["selected_epoch"]
                  and run["seed"] == arm["seed"]]
        _require(len(epochs) == 1 and epochs[0]["adapter_digest"] == digest,
                 f"{name}: SFT epoch adapter_digest disagrees with freeze")
        test_path = arm["out_sealed_test"].removeprefix("runs/")
        mini_path = arm.get("out_sealed_minidev", test_path.replace(
            "sealed_test/", "sealed_minidev/", 1)).removeprefix("runs/")
        paths = [test_path]
        if "out_sealed_minidev" in arm or mini_path in ledgers:
            paths.append(mini_path)
        for path in paths:
            entry = ledgers.get(path)
            _require(entry is not None, f"{name}: missing frozen ledger {path}")
            _require(entry["adapter_digests"] == [digest],
                     f"{name}: {path} adapter_digest disagrees with freeze")


def _validate_probe_summary(summary: dict, label: str) -> None:
    counts = ("both_empty_matches", "gold_empty_count", "pred_empty_count",
              "unknown_retry_cost_count")
    rates = ("ex", "contract_valid_rate", "readonly_safe_rate", "sql_executable_rate",
             "timeout_rate", "sql_timeout_rate", "retry_rate", "unrecovered_api_error_rate",
             "truncation_rate", "cost_known_rate")
    nonnegative = ("p50_api_latency_ms", "p95_api_latency_ms", "p50_ttft_ms", "p95_ttft_ms",
                   "total_cost_usd", "cost_per_1k_valid_usd")
    expected_keys = {"n", "latency_scope", *counts, *rates, *nonnegative}
    _require(summary.keys() == expected_keys,
             f"{label}: invalid summary keys (missing {sorted(expected_keys - summary.keys())}, "
             f"unexpected {sorted(summary.keys() - expected_keys)})")
    n = summary["n"]
    _require(type(n) is int and n > 0, f"{label}: n must be a positive int")
    for key in counts:
        value = summary[key]
        _require(type(value) is int and value >= 0, f"{label}: {key} must be a nonnegative int")
        if key != "unknown_retry_cost_count":
            _require(value <= n, f"{label}: {key} must be <= n")
    for key in (*rates, *nonnegative):
        value = summary[key]
        _require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                 f"{label}: {key} must be a finite nonnegative number")
        if key in rates:
            _require(value <= 1, f"{label}: {key} must be <= 1")
    _require(isinstance(summary["latency_scope"], str) and bool(summary["latency_scope"]),
             f"{label}: latency_scope must be a non-empty str")


def _check_probes(root: Path) -> None:
    probes = _read(root, "results/latency_probes_summary.json")
    ledgers = {e["relative_path"].removeprefix("latency_probes/"): e["summary"]
               for e in _read(root, "results/ledger_manifest.json")["ledgers"]
               if e["split"] == "latency_probes"}
    _require(len(probes) == 7 and probes.keys() == ledgers.keys(),
             "Latency probe filenames must match all 7 manifest entries")
    for name, summary in probes.items():
        _validate_probe_summary(summary, f"Latency probe {name}")
        _validate_probe_summary(ledgers[name], f"Latency probe {name} manifest")
        for key in summary:
            actual, expected = summary[key], ledgers[name][key]
            message = f"Latency probe {name}: {key} mismatch ({actual} vs {expected})"
            if type(actual) in (int, float):
                _require(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-9), message)
            else:
                _require(type(actual) is type(expected) and actual == expected, message)


def verify_release(root: Path) -> VerificationReport:
    """Cross-check archived metadata; this does not rehash absent raw ledgers."""
    root = Path(root)
    report = VerificationReport()
    for label, check in (
        ("DB disjointness and four training-only few-shot sources", _check_splits),
        ("44 ledger fingerprints, split counts and portable paths", _check_manifest),
        ("Frozen LoRA digests match SFT epochs and sealed ledgers", _check_adapters),
        ("Seven latency probe summaries match the ledger manifest", _check_probes),
    ):
        try:
            check(root)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            report.checks[label] = False
            report.errors.append(f"{label}: {exc}")
        else:
            report.checks[label] = True
    if report.ok:
        manifest = _read(root, "results/ledger_manifest.json")
        for split in ("sealed_test", "sealed_minidev"):
            report.headlines[split] = [
                {"ledger": Path(e["relative_path"]).stem, **e["summary"]}
                for e in manifest["ledgers"] if e["split"] == split
            ]
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    report = verify_release(args.root)
    print("Release snapshot verification (metadata only; no raw data or runs required)")
    for label, passed in report.checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {label}")
    for error in report.errors:
        print(f"  ERROR: {error}")
    for split, rows in report.headlines.items():
        print(f"\n{split}")
        print(f"{'Ledger':<42} {'n':>5} {'EX':>8} {'USD/1k':>9}")
        for row in rows:
            cost = row["total_cost_usd"]
            cost_text = f"{cost * 1000 / row['n']:.3f}" if cost is not None else "unknown"
            print(f"{row['ledger']:<42} {row['n']:>5} {row['ex']:>7.2%} {cost_text:>9}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
