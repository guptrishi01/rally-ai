"""Reads a SwingVision .xlsx export into raw dataclasses.

Column positions are resolved by header name (via ImportConfig's alias map)
rather than hard-coded indices, so a real export with slightly different
headers only requires a config change, not a rewrite here.
"""

from __future__ import annotations

import zipfile
from pathlib import Path, PurePath
from typing import IO, Any

from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

from .config import ImportConfig
from .raw import RawGameRow, RawMatchExport, RawPointRow, RawSetRow, RawSettings, RawShotRow

# Fields that may legitimately be absent from a real export (SwingVision may
# not always report a second-serve column on an ace/first-serve-in point,
# for instance). Anything else missing from the header is treated as a
# configuration error, not silently coerced into a garbage value.
_OPTIONAL_FIELDS: dict[str, frozenset[str]] = {
    "points": frozenset({"first_serve_in", "second_serve_in"}),
    # Only footage verification needs these; an older or trimmed export
    # without them still imports exactly as before.
    "shots": frozenset(
        {
            "video_time",
            "hit_side",
            "hit_zone",
            "spin",
            "speed_mph",
            "bounce_x",
            "bounce_y",
            "hit_x",
            "hit_y",
            "direction",
        }
    ),
}


class UnreadableExportError(ValueError):
    """A file that cannot be read as a SwingVision export at all.

    Raised instead of whatever the spreadsheet library happened to raise
    (a zip error, a missing worksheet's KeyError, a bare StopIteration from
    an empty sheet), so every front door can show one plain sentence that
    names the file - picking the wrong file is an easy mistake at the court.

    Attributes:
        source: The file's name as the parser saw it.
        reason: What is wrong with it, in plain words, without the file name.
    """

    def __init__(self, source: str, reason: str) -> None:
        """Builds the plain-English message.

        Args:
            source: The file's name.
            reason: What is wrong with it, starting in lower case.
        """
        self.source = source
        self.reason = reason
        super().__init__(f"{source} isn't a SwingVision .xlsx export: {reason}.")


class _UnreadableSheet(Exception):
    """Internal: a sheet that is missing, headerless or lacks a column.

    Turned into UnreadableExportError by SwingVisionParser.parse, which is
    the one place that knows the file's name.
    """


def _source_name(xlsx_path: Path | IO[bytes]) -> str:
    """The name to show for a parsed file or stream.

    Args:
        xlsx_path: A path, or an open binary stream (which may carry a
            .name, e.g. a member opened from a zip archive).

    Returns:
        The file's base name, or "This file" when a stream has no name.
    """
    if isinstance(xlsx_path, PurePath):
        return xlsx_path.name
    name = getattr(xlsx_path, "name", None)
    if isinstance(name, str) and name:
        return PurePath(name.replace("\\", "/")).name
    return "This file"


def _resolve_columns(header_row: tuple, field_aliases: dict[str, list[str]]) -> dict[str, int]:
    """Maps each canonical field name to its column index in a header row.

    Matching is case- and whitespace-insensitive, since SwingVision's real
    header casing/spacing is unverified.

    Args:
        header_row: The sheet's header row, as returned by
            Worksheet.iter_rows(values_only=True).
        field_aliases: Maps each canonical field name to the list of header
            strings that may represent it.

    Returns:
        A dict mapping each field name found in the header to its column
        index. Field names with no matching header column are omitted.
    """
    resolved: dict[str, int] = {}
    for field_name, aliases in field_aliases.items():
        normalized_aliases = {alias.strip().lower() for alias in aliases}
        for idx, cell in enumerate(header_row):
            if cell is not None and str(cell).strip().lower() in normalized_aliases:
                resolved[field_name] = idx
                break
    return resolved


def _check_required_columns(
    sheet_key: str, sheet_name: str, columns: dict[str, int], field_aliases: dict[str, list[str]]
) -> None:
    """Raises if a non-optional field has no matching column.

    Without this check, a mismatched header would silently produce garbage
    values (e.g. a missing "Winner" column stringifying None into the
    literal text "None") instead of failing loudly. The refusal names the
    sheet and each missing column by the header a SwingVision export uses
    (the first alias), never by an internal field name, since it is shown
    to whoever picked the file - a renamed header is the likeliest way a
    real export stops parsing, and retrying the same file cannot fix it.

    Args:
        sheet_key: The sheet's logical key (e.g. "points"), used to look up
            which of its fields are allowed to be absent.
        sheet_name: The sheet's display name, for the error message.
        columns: The result of _resolve_columns for this sheet.
        field_aliases: The full set of field names expected for this sheet.

    Raises:
        _UnreadableSheet: If one or more required fields have no matching
            column (turned into UnreadableExportError by the parser).
    """
    optional = _OPTIONAL_FIELDS.get(sheet_key, frozenset())
    missing = [name for name in field_aliases if name not in columns and name not in optional]
    if missing:
        headers = [f"'{field_aliases[name][0]}'" for name in missing]
        listed = headers[0] if len(headers) == 1 else ", ".join(headers[:-1]) + " or " + headers[-1]
        noun = "column" if len(headers) == 1 else "columns"
        raise _UnreadableSheet(
            f"its '{sheet_name}' sheet has no {listed} {noun}, which a SwingVision "
            "export has (the column may have been renamed)"
        )


def _cell(row: tuple, columns: dict[str, int], field_name: str) -> Any:
    """Reads one field's value out of a row, or None if it wasn't found.

    Args:
        row: A single data row from the sheet.
        columns: Field name -> column index, as returned by
            _resolve_columns.
        field_name: The canonical field name to read.

    Returns:
        The cell value at that field's column, or None if the field has no
        matching column in this sheet.
    """
    idx = columns.get(field_name)
    return row[idx] if idx is not None else None


def _as_float(value: Any) -> float | None:
    """Reads a numeric cell, tolerating blanks and stray text.

    Args:
        value: The raw cell value.

    Returns:
        The value as a float, or None if it's blank or not a number.
    """
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_side(value: Any) -> str | None:
    """Normalizes a court-side cell to "near"/"far".

    Args:
        value: The raw cell value.

    Returns:
        "near" or "far", or None for anything else (blank, "out", ...).
    """
    side = str(value).strip().lower() if value is not None else ""
    return side if side in {"near", "far"} else None


def _as_bool(value: Any) -> bool | None:
    """Normalizes a cell value into a bool, tolerating text and blanks.

    Real exports may store yes/no as text ("Yes"/"No", "In"/"Out") rather
    than native Excel boolean cells.

    Args:
        value: The raw cell value.

    Returns:
        True or False if the value can be interpreted as one, or None if
        the cell was blank.
    """
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "in"}


class SwingVisionParser:
    """Parses a SwingVision .xlsx export into raw dataclasses.

    Column positions are resolved by header name via the alias map on the
    given ImportConfig, so a real export with slightly different headers
    only requires a config change, not a change to this class.
    """

    def __init__(self, config: ImportConfig) -> None:
        """Initializes the parser.

        Args:
            config: Sheet names and column aliases to parse against.
        """
        self._config = config

    def parse(self, xlsx_path: Path | IO[bytes]) -> RawMatchExport:
        """Parses a SwingVision export file into raw dataclasses.

        Accepts an open binary stream as well as a path, so an export that
        has been packed into a zip (see pipeline.archive_sources) can be
        re-parsed straight from the archive rather than extracted to a
        temporary file first.

        Args:
            xlsx_path: Path to the exported .xlsx file, or an open
                binary stream of its bytes.

        Returns:
            The parsed settings, sets, games, points, and shots.

        Raises:
            UnreadableExportError: (a ValueError) If the file is not a
                spreadsheet at all, lacks one of the expected sheets or a
                sheet's header row, or a required column can't be found in
                one of the Settings, Sets, Games, Points, or Shots sheets.
        """
        source = _source_name(xlsx_path)
        try:
            workbook = load_workbook(xlsx_path, read_only=True, data_only=True)
        except (zipfile.BadZipFile, InvalidFileException, KeyError) as exc:
            raise UnreadableExportError(
                source, "it could not be opened as a spreadsheet"
            ) from exc
        try:
            return RawMatchExport(
                settings=self._parse_settings(workbook),
                sets=self._parse_sets(workbook),
                games=self._parse_games(workbook),
                points=self._parse_points(workbook),
                shots=self._parse_shots(workbook),
            )
        except _UnreadableSheet as exc:
            raise UnreadableExportError(source, str(exc)) from exc
        finally:
            workbook.close()

    def _sheet_rows(self, workbook: Any, sheet_key: str) -> tuple[dict[str, int], Any]:
        """Resolves a sheet's header columns and returns its data rows.

        Args:
            workbook: The open openpyxl Workbook.
            sheet_key: The sheet's logical key (e.g. "points").

        Returns:
            A tuple of (field name -> column index, an iterator over the
            sheet's remaining data rows).

        Raises:
            _UnreadableSheet: If the sheet is missing, has no header row,
                or a required field has no matching column.
        """
        sheet_name = self._config.sheet_names[sheet_key]
        if sheet_name not in workbook.sheetnames:
            raise _UnreadableSheet(f"it has no '{sheet_name}' sheet")
        sheet = workbook[sheet_name]
        rows = sheet.iter_rows(values_only=True)
        header = next(rows, None)
        if header is None:
            raise _UnreadableSheet(f"its '{sheet_name}' sheet is empty - not even a header row")
        field_aliases = self._config.column_aliases[sheet_key]
        columns = _resolve_columns(header, field_aliases)
        try:
            _check_required_columns(sheet_key, sheet_name, columns, field_aliases)
        except _UnreadableSheet:
            # The half-read sheet holds its own handle on the file; left
            # open, Windows refuses to delete the refused upload's copy.
            rows.close()
            raise
        return columns, rows

    def _parse_sets(self, workbook: Any) -> list[RawSetRow]:
        """Parses the "Sets" sheet.

        Args:
            workbook: The open openpyxl Workbook.

        Returns:
            One RawSetRow per non-blank row in the sheet.
        """
        columns, rows = self._sheet_rows(workbook, "sets")
        return [
            RawSetRow(
                set_number=int(_cell(row, columns, "set_number")),
                winner=str(_cell(row, columns, "winner")),
                games_won=int(_cell(row, columns, "games_won")),
                games_lost=int(_cell(row, columns, "games_lost")),
            )
            for row in rows
            if _cell(row, columns, "set_number") is not None
        ]

    def _parse_games(self, workbook: Any) -> list[RawGameRow]:
        """Parses the "Games" sheet.

        Args:
            workbook: The open openpyxl Workbook.

        Returns:
            One RawGameRow per non-blank row in the sheet.
        """
        columns, rows = self._sheet_rows(workbook, "games")
        return [
            RawGameRow(
                set_number=int(_cell(row, columns, "set_number")),
                game_number=int(_cell(row, columns, "game_number")),
                server=str(_cell(row, columns, "server")),
                winner=str(_cell(row, columns, "winner")),
            )
            for row in rows
            if _cell(row, columns, "game_number") is not None
        ]

    def _parse_settings(self, workbook: Any) -> RawSettings | None:
        """Parses the "Settings" sheet's single data row.

        Unlike the other sheets, Settings has exactly one real data row
        (match metadata), followed by blank rows and then coordinate-system
        footnote text — so this reads only the first row after the header,
        rather than looping until some column goes blank.

        Args:
            workbook: The open openpyxl Workbook.

        Returns:
            The match's host/guest names, or None if the sheet had no data
            row at all.
        """
        columns, rows = self._sheet_rows(workbook, "settings")
        row = next(rows, None)
        if row is None:
            return None
        return RawSettings(
            host_name=str(_cell(row, columns, "host_name")),
            guest_name=str(_cell(row, columns, "guest_name")),
        )

    def _parse_shots(self, workbook: Any) -> list[RawShotRow]:
        """Parses the "Shots" sheet.

        Args:
            workbook: The open openpyxl Workbook.

        Returns:
            One RawShotRow per non-blank row in the sheet.
        """
        columns, rows = self._sheet_rows(workbook, "shots")
        shots = []
        for row in rows:
            if _cell(row, columns, "point_number") is None:
                continue
            spin_cell = _cell(row, columns, "spin")
            speed_cell = _cell(row, columns, "speed_mph")
            zone_cell = _cell(row, columns, "hit_zone")
            direction_cell = _cell(row, columns, "direction")
            shots.append(
                RawShotRow(
                    point_number=int(_cell(row, columns, "point_number")),
                    shot_number=int(_cell(row, columns, "shot_number")),
                    player=str(_cell(row, columns, "player")),
                    shot_type=str(_cell(row, columns, "shot_type")),
                    stroke=str(_cell(row, columns, "stroke")),
                    result=str(_cell(row, columns, "result")),
                    video_time=_as_float(_cell(row, columns, "video_time")),
                    hit_side=_as_side(_cell(row, columns, "hit_side")),
                    hit_zone=str(zone_cell).strip().lower() if zone_cell is not None else None,
                    spin=str(spin_cell) if spin_cell is not None else None,
                    speed_mph=_as_float(speed_cell),
                    bounce_x=_as_float(_cell(row, columns, "bounce_x")),
                    bounce_y=_as_float(_cell(row, columns, "bounce_y")),
                    hit_x=_as_float(_cell(row, columns, "hit_x")),
                    hit_y=_as_float(_cell(row, columns, "hit_y")),
                    direction=(
                        str(direction_cell).strip().lower()
                        if direction_cell is not None and str(direction_cell).strip() != ""
                        else None
                    ),
                )
            )
        return shots

    def _parse_points(self, workbook: Any) -> list[RawPointRow]:
        """Parses the "Points" sheet.

        Args:
            workbook: The open openpyxl Workbook.

        Returns:
            One RawPointRow per non-blank row in the sheet. Trailing blank
            rows (common at the end of a real export) are skipped.
        """
        columns, rows = self._sheet_rows(workbook, "points")
        points = []
        for row in rows:
            if _cell(row, columns, "point_number") is None:
                continue
            points.append(
                RawPointRow(
                    set_number=int(_cell(row, columns, "set_number")),
                    game_number=int(_cell(row, columns, "game_number")),
                    point_number=int(_cell(row, columns, "point_number")),
                    server=str(_cell(row, columns, "server")),
                    winner=str(_cell(row, columns, "winner")),
                    end_type=str(_cell(row, columns, "end_type") or "").strip().lower(),
                    first_serve_in=_as_bool(_cell(row, columns, "first_serve_in")),
                    second_serve_in=_as_bool(_cell(row, columns, "second_serve_in")),
                )
            )
        return points
