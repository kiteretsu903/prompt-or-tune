"""Canonical schema extraction, shared by prompt construction and future training."""

import hashlib
import json
import sqlite3
from pathlib import Path

from pydantic import BaseModel, Field


class ColumnSchema(BaseModel):
    name: str
    type: str
    notnull: bool
    default: str | None
    pk: int


class ForeignKey(BaseModel):
    id: int
    seq: int
    table: str
    from_column: str
    to_column: str | None
    on_update: str
    on_delete: str
    match: str


class TableSchema(BaseModel):
    name: str
    ddl: str
    columns: list[ColumnSchema]
    foreign_keys: list[ForeignKey]
    samples: dict[str, list[str]] = Field(default_factory=dict)


class SchemaCard(BaseModel):
    db_id: str
    tables: list[TableSchema]


def quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def readonly_connection(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON")
    return conn


def extract_schema_card(
    sqlite_path: Path,
    db_id: str,
    max_sample_values: int = 3,
    max_value_len: int = 40,
) -> SchemaCard:
    if max_sample_values < 0 or max_value_len < 0:
        raise ValueError("Sample limits must be nonnegative")
    conn = readonly_connection(sqlite_path)
    try:
        tables = []
        for name, ddl in conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' "
            "AND substr(name, 1, 7) != 'sqlite_' ORDER BY name"
        ).fetchall():
            quoted = quote_identifier(name)
            columns = [
                ColumnSchema(name=r[1], type=r[2], notnull=bool(r[3]), default=r[4], pk=r[5])
                for r in conn.execute(f"PRAGMA table_info({quoted})")
            ]
            fks = [
                ForeignKey(
                    id=r[0],
                    seq=r[1],
                    table=r[2],
                    from_column=r[3],
                    to_column=r[4],
                    on_update=r[5],
                    on_delete=r[6],
                    match=r[7],
                )
                for r in conn.execute(f"PRAGMA foreign_key_list({quoted})")
            ]
            samples = {}
            for column in columns:
                col = quote_identifier(column.name)
                query = f"SELECT {col} FROM {quoted} WHERE {col} IS NOT NULL"
                try:
                    values = conn.execute(query + " ORDER BY rowid LIMIT 500").fetchall()
                except sqlite3.OperationalError as exc:
                    if "no such column: rowid" not in str(exc):
                        raise
                    pk_columns = sorted([c for c in columns if c.pk > 0], key=lambda c: c.pk)
                    order = ", ".join(quote_identifier(c.name) for c in pk_columns)
                    values = conn.execute(query + f" ORDER BY {order} LIMIT 500").fetchall()
                samples[column.name] = [
                    v[:max_value_len]
                    for v in sorted({str(r[0]) for r in values})[:max_sample_values]
                ]
            tables.append(
                TableSchema(name=name, ddl=ddl, columns=columns, foreign_keys=fks, samples=samples)
            )
        return SchemaCard(db_id=db_id, tables=tables)
    finally:
        conn.close()


def render_raw_ddl(card: SchemaCard) -> str:
    return "\n\n".join(t.ddl for t in card.tables)


def render_schema_card(card: SchemaCard) -> str:
    fks = [
        f"{t.name}.{f.from_column} -> {f.table}.{f.to_column}"
        for t in card.tables
        for f in t.foreign_keys
    ]
    samples = [
        f"{t.name}.{c.name}: {json.dumps(t.samples[c.name], ensure_ascii=False)}"
        for t in card.tables
        for c in t.columns
    ]
    return (
        render_raw_ddl(card)
        + "\n\nForeign keys:\n"
        + "\n".join(fks or ["None"])
        + "\n\nSample values:\n"
        + "\n".join(samples)
    )


def compute_text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_db_path(db_root: Path, db_id: str) -> Path:
    if Path(db_id).name != db_id or db_id in {".", ".."}:
        raise ValueError("db_id must be a single path component")
    nested = db_root / db_id / f"{db_id}.sqlite"
    return nested if nested.exists() else db_root / f"{db_id}.sqlite"


def build_schema_cards_for_dir(
    db_root: Path, db_ids: list[str] | None = None
) -> dict[str, SchemaCard]:
    if db_ids is None:
        db_ids = sorted(
            {p.stem for p in db_root.glob("*.sqlite")}
            | {p.stem for p in db_root.glob("*/*.sqlite")}
        )
    return {db: extract_schema_card(resolve_db_path(db_root, db), db) for db in db_ids}


def save_schema_cards(cards: dict[str, SchemaCard], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {k: v.model_dump() for k, v in sorted(cards.items())}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )


def load_schema_cards(path: Path) -> dict[str, SchemaCard]:
    return {k: SchemaCard.model_validate(v) for k, v in json.loads(path.read_text()).items()}
