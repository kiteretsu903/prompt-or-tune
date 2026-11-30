"""Isolated training examples and exact assistant-only SFT tokenization, without ML imports."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from bird_eval.contract import parse_model_output
from bird_eval.prompts import ARM2_FEW_SHOT_SOURCES, PROMPT_BUILDERS
from bird_eval.schema_card import SchemaCard, load_schema_cards

SFT_ARMS = ("arm3a_sft_matched", "arm3b_sft_compact")
DEFAULT_MANIFEST = Path("configs/splits_manifest.json")


def validate_train_jsonl_path(train_jsonl: Path, manifest_path: Path = DEFAULT_MANIFEST) -> None:
    """Reject held-out input paths without opening the candidate dataset."""
    candidate = Path(train_jsonl).resolve()
    if any(path.match("sealed_*.jsonl") or path.name == "local_dev.jsonl"
           for path in (Path(train_jsonl), candidate)):
        raise ValueError(f"Held-out dataset cannot be used for training: {train_jsonl}")
    splits = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["splits"]
    held_out = {Path(splits[split]["path"]).resolve()
                for split in ("local_dev", "sealed_test", "sealed_minidev")}
    if candidate in held_out:
        raise ValueError(f"Held-out dataset cannot be used for training: {train_jsonl}")


def validate_train_split_isolation(rows, manifest_path=DEFAULT_MANIFEST):
    splits = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["splits"]
    train = set(splits["sft_train"]["db_ids"])
    held_out = set().union(*(set(splits[s]["db_ids"]) for s in (
        "local_dev", "sealed_test", "sealed_minidev"
    )))
    for row in rows:
        db_id = row["db_id"]
        if db_id not in train or db_id in held_out:
            raise ValueError(f"Training split isolation violation: {db_id}")


# Literals and comments are discarded; quoted identifiers retain their identity but
# never become SQL keywords. No SQL is executed and no external parser is required.
_SQL_TOKEN = re.compile(
    r"--[^\n]*|/\*[\s\S]*?\*/|'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|"
    r"`(?:``|[^`])*`|\[[^\]]*\]|[\w$]+|[^\s]"
)


def _sql_tokens(sql):
    tokens = []
    for match in _SQL_TOKEN.finditer(sql):
        text = match.group()
        if text.startswith(("--", "/*")):
            continue
        if text.startswith("'"):
            tokens.append(("literal", "?"))
        elif text[0] in '\"`[':
            close = ']' if text[0] == '[' else text[0]
            tokens.append(("identifier", text[1:-1].replace(close * 2, close)))
        else:
            tokens.append(("word", text))
    return tokens


def build_deterministic_analysis(card: SchemaCard, evidence: str | None, gold_sql: str) -> str:
    """Describe only observed SQL structure; evidence is never copied into a target."""
    tokens = _sql_tokens(gold_sql)
    words = [text.upper() if kind == "word" else "?" for kind, text in tokens]
    known = {t.name.casefold(): t.name for t in card.tables}
    tables = []
    depth = 0
    from_scopes = set()
    for i, word in enumerate(words):
        if word == "(":
            depth += 1
        elif word == ")":
            from_scopes.discard(depth)
            depth -= 1
        elif word in {"WHERE", "GROUP", "HAVING", "ORDER", "LIMIT", "UNION", "EXCEPT", "INTERSECT"}:
            from_scopes.discard(depth)
        if word == "FROM":
            from_scopes.add(depth)
        if word in {"FROM", "JOIN"} or (word == "," and depth in from_scopes):
            j = i + 1
            if j + 2 < len(tokens) and words[j + 1] == ".":
                j += 2
            if j < len(tokens) and tokens[j][0] != "literal":
                name = known.get(tokens[j][1].casefold())
                if name is not None and name not in tables:
                    tables.append(name)
    constructs = []
    for i, word in enumerate(words):
        if word == "CAST" and words[i + 1:i + 2] == ["("]:
            nesting = 0
            for j in range(i + 1, len(words)):
                if words[j] == "(":
                    nesting += 1
                elif words[j] == ")":
                    nesting -= 1
                    if nesting == 0:
                        break
                if words[j] == "AS" and nesting == 1 and words[j + 1:j + 2] in (["REAL"], ["INTEGER"]):
                    constructs.append(f"CAST(... AS {words[j + 1]})")
    text = " ".join(words)
    for word, label in (("STRFTIME", "strftime"), ("REPLACE", "REPLACE"), ("SUBSTR", "SUBSTR")):
        if f"{word} (" in text:
            constructs.append(label)
    for pattern, label in (
        (r"\bCOUNT \( DISTINCT\b", "COUNT(DISTINCT ...)"),
        (r"\bGROUP BY\b", "GROUP BY"), (r"\bHAVING\b", "HAVING"),
        (r"\bORDER BY\b", "ORDER BY"), (r"\bLIMIT\b", "LIMIT"),
        (r"\bCASE WHEN\b", "CASE WHEN"), (r"\bUNION ALL\b", "UNION ALL"),
        (r"\bUNION\b(?! ALL)", "UNION"), (r"\( SELECT\b|\( WITH\b", "subquery"),
    ):
        if re.search(pattern, text):
            constructs.append(label)
    # A table identifier containing this reserved substring must not leak it into
    # analysis; the original SQL remains untouched in its own field.
    safe_tables = [t if "gold" not in t.lower() else "[table]" for t in tables]
    analysis = f"Uses tables {', '.join(safe_tables) or '(no named schema tables)'} with {words.count('JOIN')} joins."
    if constructs:
        analysis += " SQLite constructs: " + ", ".join(dict.fromkeys(constructs)) + "."
    target = json.dumps({"analysis": analysis, "sql": gold_sql}, ensure_ascii=False)
    if not parse_model_output(target, require_analysis=True).valid:
        raise ValueError("Invalid deterministic analysis target")
    return target


def build_sft_examples(
    rows: list[dict], cards: dict[str, SchemaCard], arm: str, *,
    manifest_path: Path | None = DEFAULT_MANIFEST, max_examples: int | None = None,
    seed: int = 42, exclude_db_ids: set[str] | None = None,
) -> tuple[list[dict], dict]:
    if arm not in SFT_ARMS:
        raise ValueError(f"Unsupported SFT arm: {arm}")
    if manifest_path is not None:
        validate_train_split_isolation(rows, manifest_path)
    if max_examples is not None and max_examples < 1:
        raise ValueError("max_examples must be positive")
    few_shot_ids = {e for e, _ in ARM2_FEW_SHOT_SOURCES}
    excluded_ids = sorted({r["example_id"] for r in rows if r["example_id"] in few_shot_ids})
    pool = [r for r in rows if r["example_id"] not in few_shot_ids]
    excluded_db_count = sum(r["db_id"] in (exclude_db_ids or set()) for r in pool)
    pool = sorted((r for r in pool if r["db_id"] not in (exclude_db_ids or set())),
                  key=lambda r: r["example_id"])
    for row in pool:
        if row["db_id"] not in cards:
            raise ValueError(f"Missing schema card for retained database: {row['db_id']}")
        if cards[row["db_id"]].db_id != row["db_id"]:
            raise ValueError(f"Schema card db_id mismatch: {row['db_id']}")
    if max_examples is not None and max_examples < len(pool):
        pool = random.Random(seed).sample(pool, max_examples)
    examples = []
    for row in pool:
        card = cards[row["db_id"]]
        bundle = PROMPT_BUILDERS[arm](card, row["question"], row.get("evidence"))
        target = (build_deterministic_analysis(card, row.get("evidence"), row["sql"])
                  if arm == SFT_ARMS[0] else json.dumps({"sql": row["sql"]}, ensure_ascii=False))
        if not parse_model_output(target, require_analysis=bundle.require_analysis).valid:
            raise ValueError(f"Invalid SFT target: {row['example_id']}")
        examples.append(dict(
            example_id=row["example_id"], db_id=row["db_id"], arm=arm,
            prompt_version=bundle.prompt_version, prompt_hash=bundle.prompt_hash,
            schema_hash=bundle.schema_hash,
            messages=bundle.messages + [{"role": "assistant", "content": target}],
        ))
    return examples, dict(
        total_input_rows=len(rows),
        excluded_few_shot_count=sum(r["example_id"] in few_shot_ids for r in rows),
        excluded_few_shot_ids=excluded_ids, excluded_db_count=excluded_db_count,
        retained_count=len(examples), unique_db_count=len({e["db_id"] for e in examples}),
    )


def encode_sft_example(messages: list[dict[str, str]], tokenizer, max_seq_length: int = 8192) -> dict | None:
    if len(messages) < 2 or messages[-1].get("role") != "assistant" or not messages[-1].get("content", "").strip():
        raise ValueError("SFT messages must end with a non-empty assistant response")
    prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    if not full_text.startswith(prompt_text):
        raise ValueError("Chat-template mismatch: full text must start with the inference prompt")
    completion_text = full_text[len(prompt_text):]
    eos = getattr(tokenizer, "eos_token", None)
    if not completion_text or (isinstance(eos, str) and eos and eos not in completion_text):
        raise ValueError("Completion must be non-empty and include the tokenizer EOS token")
    prompt_ids = list(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    completion_ids = list(tokenizer(completion_text, add_special_tokens=False)["input_ids"])
    if not prompt_ids or not completion_ids:
        raise ValueError("Prompt and completion must each contain at least one token")
    input_ids = prompt_ids + completion_ids
    if len(input_ids) > max_seq_length:
        return None
    return dict(input_ids=input_ids, labels=[-100] * len(prompt_ids) + completion_ids,
                attention_mask=[1] * len(input_ids), prompt_tokens=len(prompt_ids),
                completion_tokens=len(completion_ids), total_tokens=len(input_ids))


def _percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lo = int(position)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def encode_sft_dataset(examples: list[dict], tokenizer, max_seq_length: int = 8192) -> tuple[list[dict], dict]:
    encoded, dropped = [], Counter()
    for example in examples:
        result = encode_sft_example(example["messages"], tokenizer, max_seq_length)
        if result is None:
            dropped[example["db_id"]] += 1
        else:
            encoded.append(result)
    if not encoded:
        raise ValueError(f"No SFT examples remain after length filtering; dropped_by_db={dict(dropped)}")
    lengths = [e["total_tokens"] for e in encoded]
    return encoded, dict(
        total_examples=len(examples), kept_examples=len(encoded), dropped_over_max_len=sum(dropped.values()),
        dropped_by_db=dict(sorted(dropped.items())), token_p50=_percentile(lengths, .5),
        token_p95=_percentile(lengths, .95), token_max=max(lengths),
        prompt_tokens_mean=mean(e["prompt_tokens"] for e in encoded),
        completion_tokens_mean=mean(e["completion_tokens"] for e in encoded),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/processed/sft_train.jsonl"))
    parser.add_argument("--schema-cards", type=Path, default=Path("data/processed/sft_train_schema_cards.json"))
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--arm", choices=SFT_ARMS, default=SFT_ARMS[0])
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    validate_train_jsonl_path(args.train_jsonl, args.manifest_path)
    with args.train_jsonl.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    _, stats = build_sft_examples(rows, load_schema_cards(args.schema_cards), args.arm,
                                 manifest_path=args.manifest_path, max_examples=args.max_examples,
                                 seed=args.seed)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
