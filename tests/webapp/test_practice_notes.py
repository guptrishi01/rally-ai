"""Practice notes: CRUD, validation, the in-place table, and staying out of stats."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from swingvision_import.db import get_connection
from webapp import practice_notes

_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "data" / "schema.sql"
_PHONE = {"REMOTE_ADDR": "192.168.1.50"}


def _add(client, **fields):
    body = {"date": "2026-09-03", "notes": "Hit crosscourt backhands for an hour."}
    body.update(fields)
    return client.post("/api/practice-notes", json=body)


def test_add_list_edit_and_delete_a_note(client):
    created = _add(client, duration_minutes=60)
    assert created.status_code == 201
    note = created.get_json()
    assert note["date"] == "2026-09-03"
    assert note["duration_minutes"] == 60
    assert note["created_at"] and note["updated_at"]

    listed = client.get("/api/practice-notes").get_json()
    assert [n["practice_note_id"] for n in listed] == [note["practice_note_id"]]

    note_id = note["practice_note_id"]
    edited = client.put(
        f"/api/practice-notes/{note_id}",
        json={"date": "2026-09-04", "notes": "  Serves only.  ", "duration_minutes": None},
    )
    assert edited.status_code == 200
    assert edited.get_json()["notes"] == "Serves only."
    assert edited.get_json()["duration_minutes"] is None

    assert client.delete(f"/api/practice-notes/{note_id}").status_code == 204
    assert client.get("/api/practice-notes").get_json() == []


def test_notes_are_listed_newest_session_first(client):
    _add(client, date="2026-09-01")
    _add(client, date="2026-09-10")
    _add(client, date="2026-09-05")
    dates = [n["date"] for n in client.get("/api/practice-notes").get_json()]
    assert dates == ["2026-09-10", "2026-09-05", "2026-09-01"]


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"date": "09/03/2026"}, "Date must be"),
        ({"date": "2026-02-30"}, "not a real date"),
        ({"date": None}, "Date must be"),
        ({"notes": "   "}, "Write something"),
        ({"notes": 12}, "Write something"),
        ({"notes": "x" * (practice_notes.MAX_NOTES_CHARS + 1)}, "limited to"),
        ({"duration_minutes": 0}, "between 1 and"),
        ({"duration_minutes": -30}, "between 1 and"),
        ({"duration_minutes": 2000}, "between 1 and"),
        ({"duration_minutes": 12.5}, "whole number"),
        ({"duration_minutes": True}, "whole number"),
        ({"duration_minutes": "an hour"}, "whole number"),
    ],
)
def test_invalid_fields_are_refused_before_anything_is_written(client, fields, message):
    response = _add(client, **fields)
    assert response.status_code == 400
    assert message in response.get_json()["error"]
    assert client.get("/api/practice-notes").get_json() == []


@pytest.mark.parametrize("duration, stored", [("45", 45), (90.0, 90), ("", None)])
def test_duration_accepts_whole_minutes_from_a_form(client, duration, stored):
    assert _add(client, duration_minutes=duration).get_json()["duration_minutes"] == stored


def test_a_body_that_is_not_an_object_is_refused(client):
    assert client.post("/api/practice-notes", data="nope").status_code == 400
    assert client.put("/api/practice-notes/1", json=[1, 2]).status_code == 400


def test_an_invalid_edit_leaves_the_note_unchanged(client):
    note_id = _add(client).get_json()["practice_note_id"]
    response = client.put(
        f"/api/practice-notes/{note_id}", json={"date": "2026-09-03", "notes": ""}
    )
    assert response.status_code == 400
    [note] = client.get("/api/practice-notes").get_json()
    assert note["notes"] == "Hit crosscourt backhands for an hour."


def test_an_unknown_note_is_404(client):
    body = {"date": "2026-09-03", "notes": "x"}
    assert client.put("/api/practice-notes/999", json=body).status_code == 404
    assert client.delete("/api/practice-notes/999").status_code == 404


def test_another_machine_without_a_paired_token_is_refused(client):
    for method, path, extra in (
        ("GET", "/api/practice-notes", {}),
        ("POST", "/api/practice-notes", {"json": {"date": "2026-09-03", "notes": "x"}}),
        ("PUT", "/api/practice-notes/1", {"json": {"date": "2026-09-03", "notes": "x"}}),
        ("DELETE", "/api/practice-notes/1", {}),
    ):
        response = client.open(path, method=method, environ_base=_PHONE, **extra)
        assert response.status_code == 401
    assert client.get("/api/practice-notes").get_json() == []


def test_notes_never_reach_match_counts_or_career_stats(client, finalized_match_id):
    before = (client.get("/api/overview").get_json(), client.get("/api/matches").get_json())
    _add(client)
    _add(client, date="2026-09-20")
    after = (client.get("/api/overview").get_json(), client.get("/api/matches").get_json())
    assert after == before
    assert after[0]["total_matches"] == 1
    exported = client.get(f"/api/matches/{finalized_match_id}/export?format=json")
    assert exported.status_code == 200
    assert b"Hit crosscourt" not in exported.data
    assert b"practice_note" not in exported.data


def test_an_older_database_gets_the_table_in_place(client, import_config):
    # A database made before the table existed: every row stays, the table
    # appears on first use.
    import_config.db_path.parent.mkdir(parents=True, exist_ok=True)
    schema = _SCHEMA_PATH.read_text(encoding="utf-8")
    old = schema[: schema.index("-- PRACTICE NOTE TABLE")]
    with sqlite3.connect(import_config.db_path) as conn:
        conn.executescript(old)
        conn.execute("INSERT INTO match (date, opponent, result) VALUES ('2026-08-01', 'A', 'W')")
    assert _add(client).status_code == 201
    with sqlite3.connect(import_config.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM match").fetchone() == (1,)
        assert conn.execute("SELECT COUNT(*) FROM practice_note").fetchone() == (1,)


def test_the_in_place_table_matches_the_schema(tmp_path):
    def columns(conn):
        return [tuple(row[1:]) for row in conn.execute("PRAGMA table_info(practice_note)")]

    fresh = sqlite3.connect(tmp_path / "fresh.db")
    fresh.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
    schema = _SCHEMA_PATH.read_text(encoding="utf-8")
    with sqlite3.connect(tmp_path / "upgraded.db") as old:
        old.executescript(schema[: schema.index("-- PRACTICE NOTE TABLE")])
    upgraded = get_connection(tmp_path / "upgraded.db", _SCHEMA_PATH)
    assert columns(fresh) == columns(upgraded)
    with pytest.raises(sqlite3.IntegrityError):
        fresh.execute("INSERT INTO practice_note (date, notes, duration_minutes) "
                      "VALUES ('2026-09-01', 'x', 0)")
    fresh.close()
    upgraded.close()
