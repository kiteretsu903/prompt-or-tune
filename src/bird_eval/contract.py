"""Strict response contract and conservative SQLite lexical safety checks."""

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class ParsedContract:
    valid: bool
    sql: str | None = None
    analysis: str | None = None
    fence_stripped: bool = False
    error: str | None = None


@dataclass(frozen=True)
class SafetyCheckResult:
    safe: bool
    error: str | None = None


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate key: {key}")
        obj[key] = value
    return obj


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def parse_model_output(raw_output: str, require_analysis: bool = False) -> ParsedContract:
    text = raw_output.strip()
    lines = text.splitlines()
    fenced = len(lines) >= 3 and lines[0] in {"```", "```json"} and lines[-1] == "```"
    if fenced:
        text = "\n".join(lines[1:-1]).strip()
    try:
        obj = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
        if not isinstance(obj, dict) or set(obj) - {"sql", "analysis"}:
            raise ValueError("Expected an object with only sql and optional analysis")
        if not isinstance(obj.get("sql"), str) or not obj["sql"].strip():
            raise ValueError("sql must be a non-empty string")
        if "analysis" in obj and not isinstance(obj["analysis"], str):
            raise ValueError("analysis must be a string")
        if any(0xD800 <= ord(c) <= 0xDFFF for value in obj.values() for c in value):
            raise ValueError("Invalid Unicode surrogate in JSON string")
        if require_analysis and not obj.get("analysis", "").strip():
            raise ValueError("analysis must be a non-empty string")
        return ParsedContract(True, obj["sql"].strip(), obj.get("analysis"), fenced)
    except RecursionError:
        return ParsedContract(False, fence_stripped=fenced, error="JSON nesting depth exceeded")
    except (ValueError, TypeError) as exc:
        return ParsedContract(False, fence_stripped=fenced, error=str(exc))


def _scan(sql: str) -> list[str]:
    tokens = []
    i = 0
    while i < len(sql):
        c = sql[i]
        if c.isspace():
            i += 1
        elif sql.startswith("--", i):
            end = sql.find("\n", i + 2)
            i = len(sql) if end < 0 else end + 1
        elif sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            if end < 0:
                raise ValueError("Unterminated comment")
            i = end + 2
        elif c in "'\"`[":
            close = "]" if c == "[" else c
            i += 1
            while i < len(sql):
                if sql[i] == close:
                    if close != "]" and i + 1 < len(sql) and sql[i + 1] == close:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            else:
                raise ValueError("Unterminated quoted text")
            tokens.append("<quoted>")
        elif c.isalpha() or c == "_":
            end = i + 1
            while end < len(sql) and (sql[end].isalnum() or sql[end] in "_$"):
                end += 1
            tokens.append(sql[i:end].upper())
            i = end
        else:
            tokens.append(c)
            i += 1
    return tokens


FORBIDDEN = set(
    "INSERT UPDATE DELETE DROP ALTER CREATE ATTACH DETACH PRAGMA VACUUM REINDEX TRIGGER COMMIT ROLLBACK SAVEPOINT".split()
)


def check_readonly_sql(sql: str) -> SafetyCheckResult:
    try:
        tokens = _scan(sql)
        if not tokens or tokens[0] not in {"SELECT", "WITH"}:
            raise ValueError("Query must start with SELECT or WITH")
        for i, token in enumerate(tokens):
            if token == ";" and i != len(tokens) - 1:
                raise ValueError("Multiple statements are forbidden")
            if token in FORBIDDEN or (token == "REPLACE" and tokens[i + 1 : i + 2] != ["("]):
                raise ValueError(f"Forbidden keyword: {token}")
        return SafetyCheckResult(True)
    except ValueError as exc:
        return SafetyCheckResult(False, str(exc))
