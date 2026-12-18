"""Practice notes: free-text notes for hitting sessions that were not recorded.

A practice note is a date, the notes and an optional duration. It has no
match row, no set or point rows and no stats - it is a journal entry, not
data - so it never reaches match counts, career stats, the point landscape
or any export of matches, all of which read the `match`/`set`/`point` tables
only.

The table is in `data/schema.sql` for a new database; an existing database
gets it in place on first use (`ensure_table`), the same additive,
keep-every-row approach `swingvision_import.db` takes for `match.ad_scoring`.

Routes (registered on the `/api` Blueprint by `register_practice_note_routes`,
behind the same app-wide LAN gate as every other route):

* `GET /api/practice-notes` - every note, newest date first.
* `POST /api/practice-notes` - add one: `{"date", "notes", "duration_minutes"}`.
* `PUT /api/practice-notes/<id>` - replace one's fields.
* `DELETE /api/practice-notes/<id>` - remove one.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date as dates

from flask import Blueprint, jsonify, request

# Kept identical to the table in data/schema.sql (a test compares the two).
TABLE_DDL = """
CREATE TABLE IF NOT EXISTS practice_note (
    practice_note_id INTEGER PRIMARY KEY AUTOINCREMENT,
    date             DATE NOT NULL,
    notes            TEXT NOT NULL,
    duration_minutes INTEGER CHECK (duration_minutes IS NULL OR duration_minutes > 0),
    created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
"""

MAX_NOTES_CHARS = 10_000
MAX_DURATION_MINUTES = 24 * 60
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_COLUMNS = "practice_note_id, date, notes, duration_minutes, created_at, updated_at"


class PracticeNoteError(ValueError):
    """A practice note's fields are not valid; the message says which and why."""


@dataclass(frozen=True)
class PracticeNote:
    """One practice note.

    Attributes:
        practice_note_id: The row's id.
        date: The session's date, ISO (YYYY-MM-DD).
        notes: What the player wrote.
        duration_minutes: How long the session ran, if given.
        created_at: When the note was first saved (UTC, SQLite's format).
        updated_at: When it was last changed.
    """

    practice_note_id: int
    date: str
    notes: str
    duration_minutes: int | None
    created_at: str | None
    updated_at: str | None


def ensure_table(conn: sqlite3.Connection) -> None:
    """Creates the practice_note table if this database predates it.

    Additive only: nothing else in the database is read or changed.

    Args:
        conn: An open SQLite connection.
    """
    conn.execute(TABLE_DDL)
    conn.commit()


def validate(body: dict) -> tuple[str, str, int | None]:
    """Checks a note's fields before anything is written.

    Args:
        body: The request's JSON object.

    Returns:
        (date, notes, duration_minutes), cleaned.

    Raises:
        PracticeNoteError: If the date is not a real ISO date, the notes
            are empty or too long, or the duration is not a positive whole
            number of minutes (at most a day).
    """
    date = body.get("date")
    if not isinstance(date, str) or not _ISO_DATE.match(date.strip()):
        raise PracticeNoteError("Date must be a date like 2026-09-01.")
    date = date.strip()
    try:
        dates.fromisoformat(date)
    except ValueError as exc:
        raise PracticeNoteError(f"{date} is not a real date.") from exc

    notes = body.get("notes")
    if not isinstance(notes, str) or not notes.strip():
        raise PracticeNoteError("Write something in the notes.")
    notes = notes.strip()
    if len(notes) > MAX_NOTES_CHARS:
        raise PracticeNoteError(f"Notes are limited to {MAX_NOTES_CHARS} characters.")

    duration = body.get("duration_minutes")
    if duration in (None, ""):
        return date, notes, None
    if isinstance(duration, str) and duration.strip().isascii() and duration.strip().isdigit():
        duration = int(duration.strip())
    if isinstance(duration, float) and duration.is_integer():
        duration = int(duration)
    if not isinstance(duration, int) or isinstance(duration, bool):
        raise PracticeNoteError("Duration must be a whole number of minutes.")
    if not 0 < duration <= MAX_DURATION_MINUTES:
        raise PracticeNoteError(
            f"Duration must be between 1 and {MAX_DURATION_MINUTES} minutes."
        )
    return date, notes, duration


def _row(row: tuple) -> PracticeNote:
    return PracticeNote(*row)


def list_notes(conn: sqlite3.Connection) -> list[PracticeNote]:
    """Every practice note, newest session first.

    Args:
        conn: An open SQLite connection.

    Returns:
        The notes, ordered by date then id, both descending.
    """
    ensure_table(conn)
    rows = conn.execute(
        f"SELECT {_COLUMNS} FROM practice_note ORDER BY date DESC, practice_note_id DESC"
    ).fetchall()
    return [_row(row) for row in rows]


def get_note(conn: sqlite3.Connection, note_id: int) -> PracticeNote | None:
    """One practice note by id.

    Args:
        conn: An open SQLite connection.
        note_id: The note's id.

    Returns:
        The note, or None if there is none with that id.
    """
    ensure_table(conn)
    row = conn.execute(
        f"SELECT {_COLUMNS} FROM practice_note WHERE practice_note_id = ?", (note_id,)
    ).fetchone()
    return None if row is None else _row(row)


def create_note(conn: sqlite3.Connection, body: dict) -> PracticeNote:
    """Validates and saves a new practice note.

    Args:
        conn: An open SQLite connection.
        body: The request's JSON object.

    Returns:
        The saved note.

    Raises:
        PracticeNoteError: If a field is invalid (nothing is written).
    """
    date, notes, duration = validate(body)
    ensure_table(conn)
    cursor = conn.execute(
        "INSERT INTO practice_note (date, notes, duration_minutes) VALUES (?, ?, ?)",
        (date, notes, duration),
    )
    conn.commit()
    return get_note(conn, cursor.lastrowid)


def update_note(conn: sqlite3.Connection, note_id: int, body: dict) -> PracticeNote | None:
    """Validates and replaces a practice note's fields.

    Args:
        conn: An open SQLite connection.
        note_id: The note's id.
        body: The request's JSON object.

    Returns:
        The updated note, or None if there is none with that id.

    Raises:
        PracticeNoteError: If a field is invalid (nothing is written).
    """
    date, notes, duration = validate(body)
    ensure_table(conn)
    cursor = conn.execute(
        "UPDATE practice_note SET date = ?, notes = ?, duration_minutes = ?, "
        "updated_at = CURRENT_TIMESTAMP WHERE practice_note_id = ?",
        (date, notes, duration, note_id),
    )
    conn.commit()
    return None if cursor.rowcount == 0 else get_note(conn, note_id)


def delete_note(conn: sqlite3.Connection, note_id: int) -> bool:
    """Removes a practice note.

    Args:
        conn: An open SQLite connection.
        note_id: The note's id.

    Returns:
        Whether a note was removed.
    """
    ensure_table(conn)
    cursor = conn.execute("DELETE FROM practice_note WHERE practice_note_id = ?", (note_id,))
    conn.commit()
    return cursor.rowcount > 0


def register_practice_note_routes(
    api: Blueprint, connection: Callable[[], sqlite3.Connection]
) -> None:
    """Adds the practice-note routes to the `/api` Blueprint.

    Args:
        api: The API Blueprint.
        connection: Opens a connection to the app's database.
    """

    def _with_connection(work):
        conn = connection()
        try:
            return work(conn)
        finally:
            conn.close()

    @api.get("/practice-notes")
    def practice_notes_list():
        notes = _with_connection(list_notes)
        return jsonify([asdict(note) for note in notes])

    @api.post("/practice-notes")
    def practice_notes_create():
        body = request.get_json(force=True, silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "Send the note as a JSON object."}), 400
        try:
            note = _with_connection(lambda conn: create_note(conn, body))
        except PracticeNoteError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(asdict(note)), 201

    @api.put("/practice-notes/<int:note_id>")
    def practice_notes_update(note_id: int):
        body = request.get_json(force=True, silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "Send the note as a JSON object."}), 400
        try:
            note = _with_connection(lambda conn: update_note(conn, note_id, body))
        except PracticeNoteError as exc:
            return jsonify({"error": str(exc)}), 400
        if note is None:
            return jsonify({"error": "Practice note not found."}), 404
        return jsonify(asdict(note))

    @api.delete("/practice-notes/<int:note_id>")
    def practice_notes_delete(note_id: int):
        if not _with_connection(lambda conn: delete_note(conn, note_id)):
            return jsonify({"error": "Practice note not found."}), 404
        return "", 204
