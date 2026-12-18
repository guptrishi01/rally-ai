"""SQLite connection helper — applies data/schema.sql on first use."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

# Tables added to data/schema.sql after databases already existed. An older
# database gains each one in place on connect, built from the table's own
# statement in schema.sql, so the two can never drift apart.
ADDED_TABLES = ("practice_note",)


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
        _add_missing_tables(connection, schema_path)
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


def _table_statement(schema: str, table: str) -> str:
    """Returns one table's CREATE TABLE statement from the schema script.

    Args:
        schema: The text of data/schema.sql.
        table: The table's name.

    Returns:
        The statement, made idempotent with IF NOT EXISTS.

    Raises:
        ValueError: If the schema does not define the table.
    """
    match = re.search(rf"CREATE TABLE {re.escape(table)} \(.*?\n\);", schema, re.DOTALL)
    if match is None:
        raise ValueError(f"data/schema.sql does not define table {table}.")
    return match.group(0).replace("CREATE TABLE", "CREATE TABLE IF NOT EXISTS", 1)


def _add_missing_tables(connection: sqlite3.Connection, schema_path: Path) -> None:
    """Creates any table in ADDED_TABLES an older database lacks, in place.

    Additive only: no existing table or row is read or changed.

    Args:
        connection: An open connection to an existing database.
        schema_path: Path to data/schema.sql, the tables' one definition.
    """
    existing = {
        row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    missing = [table for table in ADDED_TABLES if table not in existing]
    if not missing:
        return
    schema = schema_path.read_text(encoding="utf-8")
    for table in missing:
        connection.execute(_table_statement(schema, table))
    connection.commit()
