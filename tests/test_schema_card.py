import sqlite3

from bird_eval.schema_card import (
    build_schema_cards_for_dir,
    compute_text_hash,
    extract_schema_card,
    load_schema_cards,
    render_raw_ddl,
    render_schema_card,
    save_schema_cards,
)


def test_extract_and_roundtrip(tmp_path):
    path = tmp_path / "demo.sqlite"
    ddl = 'CREATE TABLE "child table" (id INTEGER PRIMARY KEY, "spaced col" TEXT, parent INTEGER REFERENCES parent(id))'
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE parent (id INTEGER PRIMARY KEY)")
        conn.execute(ddl)
        conn.executemany(
            'INSERT INTO "child table" VALUES (?, ?, NULL)',
            [(i, None if i == 0 else ("z" * 80 if i < 500 else "beyond")) for i in range(600)],
        )
    before = path.read_bytes()
    card = extract_schema_card(path, "demo", max_value_len=4)
    assert [t.name for t in card.tables] == ["child table", "parent"]
    child = card.tables[0]
    assert child.ddl == ddl
    assert child.columns[0].pk == 1
    assert child.foreign_keys[0].table == "parent"
    assert child.samples["spaced col"] == ["beyo", "zzzz"]  # first 500 NON-NULL rows
    assert render_raw_ddl(card) == ddl + "\n\nCREATE TABLE parent (id INTEGER PRIMARY KEY)"
    assert render_schema_card(card).startswith(render_raw_ddl(card))
    assert "Foreign keys" in render_schema_card(card)
    assert "Sample values" in render_schema_card(card)
    assert card == extract_schema_card(path, "demo", max_value_len=4)
    assert before == path.read_bytes()
    assert (
        compute_text_hash("abc")
        == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
    dest = tmp_path / "cards.json"
    save_schema_cards({"demo": card}, dest)
    assert load_schema_cards(dest) == {"demo": card}
    assert build_schema_cards_for_dir(tmp_path)["demo"].db_id == "demo"


def test_escaped_identifiers_and_limit(tmp_path):
    path = tmp_path / "q.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute('CREATE TABLE "a""b" ("x""y" INTEGER)')
        conn.executemany('INSERT INTO "a""b" VALUES (?)', [(i,) for i in range(600)])
    assert extract_schema_card(path, "q").tables[0].samples['x"y'] == ["0", "1", "10"]


def test_samples_are_stable_after_covering_index(tmp_path):
    path = tmp_path / "stable.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE t(value INTEGER)")
        conn.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(600, 0, -1)])
        conn.execute("CREATE TABLE keyed(k INTEGER PRIMARY KEY, value TEXT) WITHOUT ROWID")
        conn.execute("INSERT INTO keyed VALUES (1, 'sample')")
    before = extract_schema_card(path, "stable")
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE INDEX covering ON t(value)")
    after = extract_schema_card(path, "stable")
    assert before.tables[1].samples == after.tables[1].samples
    assert after.tables[0].samples["value"] == ["sample"]


def test_file_hash_spans_multiple_chunks(tmp_path):
    import hashlib

    from bird_eval.schema_card import compute_file_hash

    path = tmp_path / "large.sqlite"
    content = b"abc" * 800_000
    path.write_bytes(content)
    assert compute_file_hash(path) == hashlib.sha256(content).hexdigest()
    path.write_bytes(b"abc")
    assert compute_file_hash(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_without_rowid_samples_follow_composite_pk_with_covering_index(tmp_path):
    path = tmp_path / "keyed.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute(
            'CREATE TABLE t("second key" INTEGER, "first key" INTEGER, value INTEGER, '
            'PRIMARY KEY("first key", "second key")) WITHOUT ROWID'
        )
        conn.executemany("INSERT INTO t VALUES (?, ?, ?)", [(0, i, 600 - i) for i in range(600)])
    before = extract_schema_card(path, "keyed")
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE INDEX covering ON t(value)")
    after = extract_schema_card(path, "keyed")
    assert before.tables[0].samples["value"] == ["101", "102", "103"]
    assert after.tables[0].samples == before.tables[0].samples
