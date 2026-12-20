from __future__ import annotations

from pathlib import Path

import pytest

from swingvision_import.db import get_connection

_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "data" / "schema.sql"


def test_get_connection_creates_and_initializes_a_new_database(tmp_path: Path):
    db_path = tmp_path / "rallyai.db"
    connection = get_connection(db_path, _SCHEMA_PATH)

    assert db_path.exists()
    tables = {
        row[0]
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert {"match", "set", "point"} <= tables
    connection.close()


def test_get_connection_is_idempotent_on_an_existing_database(tmp_path: Path):
    """Calling get_connection twice must not re-run schema.sql against an
    existing file - CREATE TABLE would fail the second time around."""
    db_path = tmp_path / "rallyai.db"
    first = get_connection(db_path, _SCHEMA_PATH)
    first.execute("INSERT INTO match (date, opponent, result) VALUES ('2026-08-06', 'Alex', 'W')")
    first.commit()
    first.close()

    second = get_connection(db_path, _SCHEMA_PATH)
    count = second.execute("SELECT COUNT(*) FROM match").fetchone()[0]
    second.close()

    assert count == 1


def test_get_connection_enables_foreign_key_enforcement(tmp_path: Path):
    connection = get_connection(tmp_path / "rallyai.db", _SCHEMA_PATH)
    fk_status = connection.execute("PRAGMA foreign_keys").fetchone()[0]
    connection.close()

    assert fk_status == 1


def test_an_older_database_gains_the_scoring_format_and_keeps_its_matches(tmp_path: Path):
    import sqlite3

    db_path = tmp_path / "rallyai.db"
    old = sqlite3.connect(db_path)
    old.execute(
        "CREATE TABLE match (match_id INTEGER PRIMARY KEY, date TEXT, opponent TEXT, result TEXT)"
    )
    old.execute("INSERT INTO match (date, opponent, result) VALUES ('2026-08-06', 'Alex', 'W')")
    old.commit()
    old.close()

    connection = get_connection(db_path, _SCHEMA_PATH)
    rows = connection.execute("SELECT opponent, ad_scoring FROM match").fetchall()
    connection.close()

    # Stored before the column existed: advantage scoring, as it was scored then.
    assert rows == [("Alex", 1)]


def _practice_note_columns(connection):
    return [tuple(row[1:]) for row in connection.execute("PRAGMA table_info(practice_note)")]


def test_an_older_database_gains_the_practice_note_table_on_connect(tmp_path: Path):
    """The schema owner creates practice_note in place - not the route that uses it."""
    import sqlite3

    schema = _SCHEMA_PATH.read_text(encoding="utf-8")
    old_schema = schema[: schema.index("-- PRACTICE NOTE TABLE")]
    db_path = tmp_path / "rallyai.db"
    old = sqlite3.connect(db_path)
    old.executescript(old_schema)
    old.execute("INSERT INTO match (date, opponent, result) VALUES ('2026-08-06', 'Alex', 'W')")
    old.commit()
    old.close()

    upgraded = get_connection(db_path, _SCHEMA_PATH)
    fresh = get_connection(tmp_path / "fresh.db", _SCHEMA_PATH)
    try:
        assert upgraded.execute("SELECT COUNT(*) FROM match").fetchone() == (1,)
        assert _practice_note_columns(upgraded) == _practice_note_columns(fresh)
        assert _practice_note_columns(upgraded)
        with pytest.raises(sqlite3.IntegrityError):
            upgraded.execute(
                "INSERT INTO practice_note (date, notes, duration_minutes) "
                "VALUES ('2026-09-01', 'x', 0)"
            )
    finally:
        upgraded.close()
        fresh.close()


def test_reconnecting_keeps_existing_practice_notes(tmp_path: Path):
    db_path = tmp_path / "rallyai.db"
    first = get_connection(db_path, _SCHEMA_PATH)
    first.execute("INSERT INTO practice_note (date, notes) VALUES ('2026-09-01', 'serves')")
    first.commit()
    first.close()
    second = get_connection(db_path, _SCHEMA_PATH)
    try:
        assert second.execute("SELECT notes FROM practice_note").fetchall() == [("serves",)]
    finally:
        second.close()


def test_a_schema_missing_an_added_table_is_refused_not_ignored(tmp_path: Path):
    db_path = tmp_path / "rallyai.db"
    get_connection(db_path, _SCHEMA_PATH).close()
    import sqlite3

    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP TABLE practice_note")
    schema = _SCHEMA_PATH.read_text(encoding="utf-8")
    broken = tmp_path / "schema.sql"
    broken.write_text(schema[: schema.index("-- PRACTICE NOTE TABLE")], encoding="utf-8")
    with pytest.raises(ValueError, match="practice_note"):
        get_connection(db_path, broken)
