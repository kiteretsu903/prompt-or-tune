"""Deterministic, compact accounting for frozen JSONL ledgers."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from bird_eval.ledger import JsonlLedger, summarize_ledger


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_ledger_manifest(runs_dir: Path) -> dict:
    runs_dir = Path(runs_dir)
    if not runs_dir.exists():
        raise FileNotFoundError(f"Runs directory does not exist: {runs_dir}")
    if not runs_dir.is_dir():
        raise NotADirectoryError(f"Runs path is not a directory: {runs_dir}")
    ledgers = []
    for path in sorted(runs_dir.rglob("*.jsonl"), key=lambda p: p.relative_to(runs_dir).as_posix()):
        relative = path.relative_to(runs_dir)
        records = JsonlLedger(path).load_records()
        entry = {
            "relative_path": relative.as_posix(),
            "split": relative.parts[0] if len(relative.parts) > 1 else "",
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "run_ids": sorted({r.run_id for r in records}),
            "arms": sorted({r.arm for r in records}),
            "model_ids": sorted({r.model_id for r in records}),
            "prompt_versions": sorted({r.prompt_version for r in records}),
            "adapter_paths": sorted({
                r.run_config["lora_adapter_path"] for r in records
                if r.run_config.get("lora_adapter_path") is not None
            }),
            "adapter_digests": sorted({
                r.run_config["adapter_digest"] for r in records
                if r.run_config.get("adapter_digest") is not None
            }),
            "total_input_tokens": sum(r.input_tokens for r in records),
            "total_cached_tokens": sum(r.cached_tokens for r in records),
            "total_output_tokens": sum(r.output_tokens for r in records),
            "summary": summarize_ledger(records),
        }
        # Keep portable provider paths such as /adapters, but redact personal homes.
        for key, value in entry.items():
            if isinstance(value, list):
                entry[key] = sorted({re.sub(r"/(?:Users|home)/[^/\s]+/", "<home>/", v) for v in value})
            elif isinstance(value, str):
                entry[key] = re.sub(r"/(?:Users|home)/[^/\s]+/", "<home>/", value)
        ledgers.append(entry)
    return {
        "schema_version": "bird-ledger-manifest-v1",
        "total_ledgers": len(ledgers),
        "splits": dict(sorted(Counter(entry["split"] for entry in ledgers).items())),
        "ledgers": ledgers,
    }


def write_ledger_manifest(manifest: dict, out_path: Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    write_ledger_manifest(build_ledger_manifest(args.runs_dir), args.out)


if __name__ == "__main__":
    main()
