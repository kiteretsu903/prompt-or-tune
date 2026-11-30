"""Non-LLM TF-IDF top-one SQL retrieval sanity floor."""

import json
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from bird_eval.ledger import JsonlLedger, summarize_ledger
from bird_eval.prompts import PromptBundle
from bird_eval.runner_common import content_fingerprint, load_items, resume_ids, score_output
from bird_eval.schema_card import build_schema_cards_for_dir, compute_text_hash, render_schema_card
from bird_eval.sqlite_eval import precompute_gold_results


def run_tfidf_retrieval_baseline(
    train_jsonl: Path,
    eval_jsonl: Path,
    db_root: Path,
    out_ledger: Path,
    limit: int | None = None,
    timeout_s: float = 30.0,
) -> dict:
    train = load_items(train_jsonl)
    items = load_items(eval_jsonl, limit)
    if not train:
        raise ValueError("Training retrieval bank is empty")
    vectorizer = TfidfVectorizer()

    def text(item):
        return item["question"] + " " + (item.get("evidence") or "")

    matrix = vectorizer.fit_transform([text(item) for item in train])
    ledger = JsonlLedger(out_ledger)
    cards = build_schema_cards_for_dir(db_root, sorted({i["db_id"] for i in items}))
    bank_hash = compute_text_hash(train_jsonl.read_text(encoding="utf-8"))
    bundles = {
        item["example_id"]: PromptBundle(
            [{"role": "user", "content": text(item)}],
            "tfidf-v1",
            compute_text_hash(bank_hash + text(item)),
            False,
            compute_text_hash(render_schema_card(cards[item["db_id"]])),
        )
        for item in items
    }
    run_config = {
        "content_fingerprint": content_fingerprint(items, bundles, db_root),
        "bank_hash": bank_hash,
        "timeout_s": timeout_s,
    }
    completed = resume_ids(ledger, "tfidf-v1", "baseline0", "tfidf", 42, run_config, bundles)
    pending = [item for item in items if item["example_id"] not in completed]
    gold_results = precompute_gold_results(pending, db_root, timeout_s)
    for item in pending:
        start = time.monotonic()
        similarities = (matrix @ vectorizer.transform([text(item)]).T).toarray().ravel()
        retrieved = train[int(similarities.argmax())]
        raw = json.dumps({"sql": retrieved["sql"]})
        elapsed = (time.monotonic() - start) * 1000
        bundle = bundles[item["example_id"]]
        ledger.append(
            score_output(
                item,
                bundle,
                cards[item["db_id"]],
                {
                    "raw_output": raw,
                    "finish_reason": "stop",
                    "api_latency_ms": elapsed,
                    "estimated_cost_usd": 0.0,
                    "run_config": run_config,
                },
                db_root,
                timeout_s,
                run_id="tfidf-v1",
                arm="baseline0",
                model_id="tfidf",
                seed=42,
                cached_gold=gold_results[item["example_id"]],
            )
        )
    return summarize_ledger(ledger.load_records())
