from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from openpyxl import Workbook, load_workbook

from swingvision_import.config import ImportConfig
from swingvision_import.parse import SwingVisionParser, UnreadableExportError
from tests.swingvision_import.conftest import add_settings_and_shots_sheets


def test_parse_reads_sets_games_and_points(synthetic_xlsx):
    raw = SwingVisionParser(ImportConfig()).parse(synthetic_xlsx)

    assert len(raw.sets) == 1
    assert raw.sets[0].games_won == 6
    assert raw.sets[0].games_lost == 4

    assert len(raw.games) == 2
    assert raw.games[0].server == "host"
    assert raw.games[1].winner == "guest"

    assert len(raw.points) == 3
    assert raw.points[0].end_type == "ace"
    assert raw.points[0].first_serve_in is True
    assert raw.points[1].second_serve_in is True


def test_parse_reads_settings_host_and_guest_names(synthetic_xlsx):
    raw = SwingVisionParser(ImportConfig()).parse(synthetic_xlsx)

    assert raw.settings is not None
    assert raw.settings.host_name == "Test Player"
    assert raw.settings.guest_name == "Test Opponent"


def test_parse_reads_shots_and_skips_trailing_blank_rows(tmp_path: Path):
    workbook = Workbook()
    sets_sheet = workbook.active
    sets_sheet.title = "Sets"
    sets_sheet.append(["Set", "Host Score", "Guest Score", "Set Winner"])
    sets_sheet.append([1, 6, 4, "host"])
    workbook.create_sheet("Games").append(["Game", "Set", "Server", "Game Winner"])
    workbook.create_sheet("Points").append(
        ["Point", "Game", "Set", "Match Server", "Point Winner", "Detail"]
    )

    shot_rows = [
        [1, 1, "Tamsin Vale", "first_serve", "Serve", "In"],
        [None, None, None, None, None, None],
    ]
    add_settings_and_shots_sheets(workbook, shot_rows=shot_rows)

    path = tmp_path / "shots_with_blank_row.xlsx"
    workbook.save(path)

    raw = SwingVisionParser(ImportConfig()).parse(path)

    assert len(raw.shots) == 1
    assert raw.shots[0].player == "Tamsin Vale"
    assert raw.shots[0].shot_type == "first_serve"


def test_parse_accepts_text_booleans_and_skips_trailing_blank_rows(tmp_path: Path):
    """Real exports may store yes/no as text rather than Excel bool cells, and
    often have a trailing blank row after the last real point."""
    workbook = Workbook()

    sets_sheet = workbook.active
    sets_sheet.title = "Sets"
    sets_sheet.append(["Set #", "Winner", "Games Won", "Games Lost"])
    sets_sheet.append([1, "host", 6, 4])

    games_sheet = workbook.create_sheet("Games")
    games_sheet.append(["Set #", "Game #", "Server", "Winner"])
    games_sheet.append([1, 1, "host", "host"])

    points_sheet = workbook.create_sheet("Points")
    points_sheet.append(
        ["Set #", "Game #", "Point #", "Server", "Winner",
         "1st Serve In", "2nd Serve In", "Shot Type"]
    )
    points_sheet.append([1, 1, 1, "host", "host", "Yes", "No", "ace"])
    points_sheet.append([None, None, None, None, None, None, None, None])

    add_settings_and_shots_sheets(workbook)

    path = tmp_path / "text_booleans.xlsx"
    workbook.save(path)

    raw = SwingVisionParser(ImportConfig()).parse(path)

    assert len(raw.points) == 1
    assert raw.points[0].first_serve_in is True
    assert raw.points[0].second_serve_in is False


def test_parse_matches_headers_case_and_whitespace_insensitively(tmp_path: Path):
    """We don't know SwingVision's real header casing/spacing, so alias
    matching should not depend on getting it exactly right."""
    workbook = Workbook()

    sets_sheet = workbook.active
    sets_sheet.title = "Sets"
    # Deliberately different case/whitespace from the documented aliases.
    sets_sheet.append([" set #  ", "WINNER", "games won", "Games Lost"])
    sets_sheet.append([1, "host", 6, 4])

    games_sheet = workbook.create_sheet("Games")
    games_sheet.append(["Set #", "Game #", "Server", "Winner"])
    games_sheet.append([1, 1, "host", "host"])

    points_sheet = workbook.create_sheet("Points")
    points_sheet.append(
        ["Set #", "Game #", "Point #", "Server", "Winner",
         "1st Serve In", "2nd Serve In", "Shot Type"]
    )
    points_sheet.append([1, 1, 1, "host", "host", True, None, "ace"])

    add_settings_and_shots_sheets(workbook)

    path = tmp_path / "case_insensitive.xlsx"
    workbook.save(path)

    raw = SwingVisionParser(ImportConfig()).parse(path)

    assert raw.sets[0].games_won == 6
    assert raw.sets[0].games_lost == 4


def test_parse_raises_a_clear_error_when_a_required_column_is_missing(tmp_path: Path):
    """A silently-mismatched header must not fall through to garbage data
    (e.g. a missing 'Winner' column stringifying None into the literal text
    'None' as the point winner) - it should fail loudly and name the sheet."""
    workbook = Workbook()

    sets_sheet = workbook.active
    sets_sheet.title = "Sets"
    sets_sheet.append(["Set #", "Winner", "Games Won", "Games Lost"])
    sets_sheet.append([1, "host", 6, 4])

    games_sheet = workbook.create_sheet("Games")
    games_sheet.append(["Set #", "Game #", "Server", "Winner"])
    games_sheet.append([1, 1, "host", "host"])

    points_sheet = workbook.create_sheet("Points")
    # "Winner" column renamed to something not in the alias list.
    points_sheet.append(
        ["Set #", "Game #", "Point #", "Server", "Point Result", "Shot Type"]
    )
    points_sheet.append([1, 1, 1, "host", "host", "ace"])

    add_settings_and_shots_sheets(workbook)

    path = tmp_path / "missing_column.xlsx"
    workbook.save(path)

    with pytest.raises(UnreadableExportError) as exc:
        SwingVisionParser(ImportConfig()).parse(path)

    _assert_plain_refusal(exc, "missing_column.xlsx")
    assert exc.value.reason == (
        "its 'Points' sheet has no 'Point Winner' column, which a SwingVision export has "
        "(the column may have been renamed)"
    )


def _shots_header_renamed(synthetic_xlsx: Path, tmp_path: Path, renames: dict) -> Path:
    """Copies the synthetic export with some Shots headers renamed."""
    workbook = load_workbook(synthetic_xlsx)
    for cell in workbook["Shots"][1]:
        if cell.value in renames:
            cell.value = renames[cell.value]
    path = tmp_path / "renamed.xlsx"
    workbook.save(path)
    return path


def test_a_renamed_stroke_header_is_refused_in_plain_words(synthetic_xlsx: Path, tmp_path: Path):
    # A SwingVision header rename is the likeliest real-world failure. Retrying
    # the same file cannot fix it, so it must be an UnreadableExportError (the
    # front doors then say so instead of offering "Try again"), and it must
    # not send the person to edit the app's configuration.
    path = _shots_header_renamed(synthetic_xlsx, tmp_path, {"Stroke": "Stroke Type"})

    with pytest.raises(UnreadableExportError) as exc:
        SwingVisionParser(ImportConfig()).parse(path)

    _assert_plain_refusal(exc, "renamed.xlsx")
    message = str(exc.value)
    assert "'Shots' sheet" in message and "'Stroke' column" in message
    for word in ("ImportConfig", "column_aliases", "['", "stroke'"):
        assert word not in message


def test_several_missing_columns_are_all_named(synthetic_xlsx: Path, tmp_path: Path):
    path = _shots_header_renamed(
        synthetic_xlsx, tmp_path, {"Stroke": "S1", "Result": "S2", "Player": "S3"}
    )

    with pytest.raises(UnreadableExportError) as exc:
        SwingVisionParser(ImportConfig()).parse(path)

    assert exc.value.reason == (
        "its 'Shots' sheet has no 'Player', 'Stroke' or 'Result' columns, which a "
        "SwingVision export has (the column may have been renamed)"
    )


def _minimal_workbook_with_shots(shots_header: list, shots_rows: list):
    """A valid non-Pro export: real Sets, empty Points/Games, custom Shots."""
    workbook = Workbook()
    sets_sheet = workbook.active
    sets_sheet.title = "Sets"
    sets_sheet.append(["Set #", "Winner", "Games Won", "Games Lost"])
    sets_sheet.append([1, "host", 6, 4])
    workbook.create_sheet("Games").append(["Set #", "Game #", "Server", "Winner"])
    workbook.create_sheet("Points").append(
        ["Set #", "Game #", "Point #", "Server", "Winner", "1st Serve In", "2nd Serve In",
         "Shot Type"]
    )
    settings = workbook.create_sheet("Settings")
    settings.append(["Host Team", "Guest Team"])
    settings.append(["Test Player", "Test Opponent"])
    shots = workbook.create_sheet("Shots")
    shots.append(shots_header)
    for row in shots_rows:
        shots.append(row)
    return workbook


def test_parse_reads_court_plane_coordinates_and_direction(tmp_path: Path):
    # The real Shots sheet carries Bounce/Hit coordinates and Direction; they
    # were dropped by older imports. They parse now (court-real placement).
    header = ["Point", "Shot", "Player", "Type", "Stroke", "Result",
              "Bounce (x)", "Bounce (y)", "Hit (x)", "Hit (y)", "Direction"]
    rows = [[1, 1, "Test Player", "first_serve", "Serve", "In",
             -1.43827, 22.620897, 0.365234, 0.802878, "Cross"]]
    workbook = _minimal_workbook_with_shots(header, rows)
    path = tmp_path / "coords.xlsx"
    workbook.save(path)

    raw = SwingVisionParser(ImportConfig()).parse(path)

    shot = raw.shots[0]
    assert shot.bounce_x == pytest.approx(-1.43827)
    assert shot.bounce_y == pytest.approx(22.620897)
    assert shot.hit_x == pytest.approx(0.365234)
    assert shot.hit_y == pytest.approx(0.802878)
    assert shot.direction == "cross"  # normalized to lowercase


def test_coordinate_columns_default_to_none_when_absent(tmp_path: Path):
    # An older/leaner export without the coordinate columns still parses;
    # the new fields are simply None, so nothing downstream breaks.
    header = ["Point", "Shot", "Player", "Type", "Stroke", "Result"]
    rows = [[1, 1, "Test Player", "first_serve", "Serve", "In"]]
    workbook = _minimal_workbook_with_shots(header, rows)
    path = tmp_path / "no_coords.xlsx"
    workbook.save(path)

    shot = SwingVisionParser(ImportConfig()).parse(path).shots[0]

    assert shot.bounce_x is None
    assert shot.bounce_y is None
    assert shot.hit_x is None
    assert shot.hit_y is None
    assert shot.direction is None


def test_blank_direction_cell_is_none_not_empty_string(tmp_path: Path):
    header = ["Point", "Shot", "Player", "Type", "Stroke", "Result", "Direction"]
    rows = [[1, 1, "Test Player", "first_serve", "Serve", "In", ""]]
    workbook = _minimal_workbook_with_shots(header, rows)
    path = tmp_path / "blank_dir.xlsx"
    workbook.save(path)

    assert SwingVisionParser(ImportConfig()).parse(path).shots[0].direction is None


# --- An export the laptop can't read is refused in plain words -------------

_NOT_PYTHON_WORDS = ("zip", "KeyError", "StopIteration", "Worksheet", "'[Content_Types]")


def _assert_plain_refusal(exc: pytest.ExceptionInfo, file_name: str) -> None:
    """Checks a refusal is a ValueError naming the file, in plain words."""
    assert isinstance(exc.value, ValueError)
    message = str(exc.value)
    assert message.startswith(f"{file_name} isn't a SwingVision .xlsx export: ")
    for word in _NOT_PYTHON_WORDS:
        assert word not in message


def test_a_file_that_is_not_a_spreadsheet_is_refused_in_plain_words(tmp_path: Path):
    path = tmp_path / "junk.xlsx"
    path.write_bytes(b"not a workbook")

    with pytest.raises(UnreadableExportError) as exc:
        SwingVisionParser(ImportConfig()).parse(path)

    _assert_plain_refusal(exc, "junk.xlsx")
    assert exc.value.source == "junk.xlsx"
    assert exc.value.reason == "it could not be opened as a spreadsheet"


def test_a_zip_that_is_not_a_workbook_is_refused_in_plain_words(tmp_path: Path):
    # A real zip with nothing a spreadsheet needs: openpyxl's own error is a
    # KeyError naming an archive member.
    path = tmp_path / "photos.xlsx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("readme.txt", "hello")

    with pytest.raises(UnreadableExportError) as exc:
        SwingVisionParser(ImportConfig()).parse(path)

    _assert_plain_refusal(exc, "photos.xlsx")


def test_a_file_with_the_wrong_extension_is_refused_in_plain_words(tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("hello", encoding="utf-8")

    with pytest.raises(UnreadableExportError) as exc:
        SwingVisionParser(ImportConfig()).parse(path)

    _assert_plain_refusal(exc, "notes.txt")


def test_a_stream_is_named_by_its_own_name_or_as_this_file(tmp_path: Path):
    named = io.BytesIO(b"not a workbook")
    named.name = "archive/2026-01-01_x_junk.xlsx"  # type: ignore[attr-defined]
    with pytest.raises(UnreadableExportError) as exc:
        SwingVisionParser(ImportConfig()).parse(named)
    _assert_plain_refusal(exc, "2026-01-01_x_junk.xlsx")

    with pytest.raises(UnreadableExportError) as exc:
        SwingVisionParser(ImportConfig()).parse(io.BytesIO(b"not a workbook"))
    _assert_plain_refusal(exc, "This file")


@pytest.mark.parametrize("sheet", ["Settings", "Shots", "Sets"])
def test_a_workbook_missing_a_sheet_is_refused_naming_the_sheet(
    synthetic_xlsx: Path, tmp_path: Path, sheet: str
):
    workbook = load_workbook(synthetic_xlsx)
    del workbook[sheet]
    path = tmp_path / "wrong_workbook.xlsx"
    workbook.save(path)

    with pytest.raises(UnreadableExportError) as exc:
        SwingVisionParser(ImportConfig()).parse(path)

    _assert_plain_refusal(exc, "wrong_workbook.xlsx")
    assert exc.value.reason == f"it has no '{sheet}' sheet"


def test_a_sheet_with_no_header_row_is_refused_naming_the_sheet(
    synthetic_xlsx: Path, tmp_path: Path
):
    workbook = load_workbook(synthetic_xlsx)
    del workbook["Shots"]
    workbook.create_sheet("Shots")  # present, but not even a header row
    path = tmp_path / "no_headers.xlsx"
    workbook.save(path)

    with pytest.raises(UnreadableExportError) as exc:
        SwingVisionParser(ImportConfig()).parse(path)

    _assert_plain_refusal(exc, "no_headers.xlsx")
    assert exc.value.reason == "its 'Shots' sheet is empty - not even a header row"


def test_any_other_workbook_without_the_expected_sheets_is_refused(tmp_path: Path):
    # The likeliest real mistake: some other spreadsheet picked from Files.
    workbook = Workbook()
    workbook.active.title = "Budget"
    workbook.active.append(["Item", "Cost"])
    path = tmp_path / "budget.xlsx"
    workbook.save(path)

    with pytest.raises(ValueError) as exc:
        SwingVisionParser(ImportConfig()).parse(path)

    _assert_plain_refusal(exc, "budget.xlsx")


def test_a_settings_sheet_with_only_a_header_parses_to_no_settings(
    synthetic_xlsx: Path, tmp_path: Path
):
    workbook = load_workbook(synthetic_xlsx)
    del workbook["Settings"]
    workbook.create_sheet("Settings").append(["Host Team", "Guest Team"])
    path = tmp_path / "header_only_settings.xlsx"
    workbook.save(path)

    raw = SwingVisionParser(ImportConfig()).parse(path)

    assert raw.settings is None


def test_a_non_numeric_number_cell_reads_as_none():
    from swingvision_import.parse import _as_float

    assert _as_float("fast") is None
    assert _as_float("") is None
    assert _as_float("12.5") == 12.5
