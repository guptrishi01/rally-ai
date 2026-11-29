"""SQLite connection helper — applies data/schema.sql on first use."""

from __future__ import annotations

import sqlite3
from pathlib import Path


def get_connection(db_path: Path, schema_path: Path) -> sqlite3.Connection:
    """Opens a SQLite connection, applying the schema on first use.

    Args:
        db_path: Path to the SQLite database file. Its parent directory is
            created if needed.
        schema_path: Path to the SQL script that defines match/set/point.
            Only executed if db_path didn't already exist, so it's safe to
            call this repeatedly against the same database.

    Returns:
        An open connection with foreign key enforcement turned on.
    """
    is_new = not db_path.exists()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA foreign_keys = ON")
    if is_new:
        connection.executescript(schema_path.read_text(encoding="utf-8"))
        connection.commit()
    else:
        _add_missing_columns(connection)
    return connection


def _add_missing_columns(connection: sqlite3.Connection) -> None:
    """Brings a database made by an older schema up to date, in place.

    Only additive changes with a safe default live here, so an existing
    database keeps every row and reads exactly as before.

    Args:
        connection: An open connection to an existing database.
    """
    columns = {row[1] for row in connection.execute("PRAGMA table_info(match)")}
    if columns and "ad_scoring" not in columns:
        # Every match stored before the column existed was treated as
        # advantage scoring; the default keeps it that way.
        connection.execute(
            "ALTER TABLE match ADD COLUMN ad_scoring BOOLEAN NOT NULL DEFAULT TRUE"
        )
        connection.commit()
