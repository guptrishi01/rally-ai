"""Tests for scripts/import_match.py: staging from the command line, and the
plain one-sentence refusals for a bad file, a bad score and a reviewed match.

Every test points the pipeline at a temporary pending folder, runs without
--suggest, and so never builds an Anthropic client.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from openpyxl import Workbook

from scripts import import_match
from swingvision_import.config import ImportConfig
from swingvision_import.pipeline import SwingVisionImportPipeline
from swingvision_import.review import load_pending, save_pending
from tests.swingvision_import.conftest import add_settings_and_shots_sheets


@pytest.fixture
def pending_dir(monkeypatch, tmp_path) -> Path:
    """Makes the CLI stage into a temporary folder and leaves logging alone."""
    folder = tmp_path / "pending"
    config = ImportConfig(pending_dir=folder, db_path=tmp_path / "rallyai.db")
    monkeypatch.setattr(
        import_match, "SwingVisionImportPipeline", lambda: SwingVisionImportPipeline(config)
    )
    monkeypatch.setattr(import_match, "configure_logging", lambda: None)
    return folder


def _export(tmp_path: Path, name: str = "match.xlsx", host_name: str = "Test Player") -> Path:
    """A small non-Pro export: Points empty, two real points in Shots.

    Args:
        tmp_path: Folder to save it in.
        name: The file's name.
        host_name: The Settings sheet's host (and the shots' server).

    Returns:
        The saved export's path.
    """
    workbook = Workbook()
    sets_sheet = workbook.active
    sets_sheet.title = "Sets"
    sets_sheet.append(["Set", "Host Score", "Guest Score", "Set Winner"])
    sets_sheet.append([1, 6, 4, "host"])
    workbook.create_sheet("Games").append(["Game", "Set", "Server", "Game Winner"])
    workbook.create_sheet("Points").append(
        ["Point", "Game", "Set", "Match Server", "Point Winner", "Detail"]
    )
    add_settings_and_shots_sheets(
        workbook,
        host_name=host_name,
        shot_rows=[
            [1, 1, host_name, "first_serve", "Serve", "In"],
            [3, 1, host_name, "first_serve", "Serve", "In"],
            [3, 2, "Test Opponent", "first_return", "Backhand", "Net"],
        ],
    )
    path = tmp_path / name
    workbook.save(path)
    return path


def _run(monkeypatch, *args: str) -> int:
    """Runs main() the way the shell does, with sys.argv patched."""
    monkeypatch.setattr(
        sys,
        "argv",
        ["import_match.py", *args, "--date", "2026-08-18", "--opponent", "Opp", "--result", "W"],
    )
    return import_match.main()


def test_a_file_that_is_not_a_workbook_exits_2_with_one_sentence(
    monkeypatch, tmp_path, pending_dir, capsys
):
    junk = tmp_path / "junk.xlsx"
    junk.write_bytes(b"not a workbook")

    status = _run(monkeypatch, str(junk))

    captured = capsys.readouterr()
    assert status == import_match.EXIT_INPUT_ERROR == 2
    assert "isn't a SwingVision .xlsx export" in captured.err
    assert "Traceback" not in captured.err + captured.out
    assert "Staged:" not in captured.out
    assert not pending_dir.exists() or not any(pending_dir.iterdir())


def test_a_valid_export_is_staged(monkeypatch, tmp_path, pending_dir, capsys):
    status = _run(monkeypatch, str(_export(tmp_path)))

    out = capsys.readouterr().out
    assert status == 0
    assert "Staged:" in out
    assert "still need review" in out
    assert len(list(pending_dir.glob("*.json"))) == 1


def test_restaging_a_reviewed_match_is_refused(monkeypatch, tmp_path, pending_dir, capsys):
    export = _export(tmp_path)
    assert _run(monkeypatch, str(export)) == 0
    (json_path,) = pending_dir.glob("*.json")
    record = load_pending(json_path)
    point = record.sets[0].points[0]
    point.confirmed_by = "human"
    point.needs_review = False
    save_pending(record, pending_dir)
    capsys.readouterr()

    status = _run(monkeypatch, str(export))

    captured = capsys.readouterr()
    assert status == 2
    assert "already staged with 1 point(s) reviewed" in captured.err
    assert "Traceback" not in captured.err + captured.out
    assert "Staged:" not in captured.out
    assert load_pending(json_path).sets[0].points[0].confirmed_by == "human"


def test_a_bad_score_exits_2_before_reading_the_export(
    monkeypatch, tmp_path, pending_dir, capsys
):
    status = _run(monkeypatch, str(_export(tmp_path)), "--score", "six love")

    captured = capsys.readouterr()
    assert status == 2
    assert captured.err.startswith("Final score: cannot read the score 'six love'")
    assert len(captured.err.strip().splitlines()) == 1
    assert "Traceback" not in captured.err
    assert not pending_dir.exists()


def test_a_readable_score_is_passed_to_the_staged_match(
    monkeypatch, tmp_path, pending_dir, capsys
):
    status = _run(monkeypatch, str(_export(tmp_path)), "--score", "6-4")

    assert status == 0
    assert "Staged:" in capsys.readouterr().out


def _assert_one_line_refusal(status: int, captured, pending_dir: Path) -> str:
    """Checks a refusal: exit 2, one stderr line, no traceback, nothing staged.

    Returns:
        The stderr line.
    """
    assert status == import_match.EXIT_INPUT_ERROR == 2
    lines = captured.err.strip().splitlines()
    assert len(lines) == 1
    assert "Traceback" not in captured.err + captured.out
    assert "Staged:" not in captured.out
    assert not pending_dir.exists() or not any(pending_dir.iterdir())
    return lines[0]


def test_a_missing_file_exits_2_with_one_line_naming_it(
    monkeypatch, tmp_path, pending_dir, capsys
):
    missing = tmp_path / "nosuchfile.xlsx"

    status = _run(monkeypatch, str(missing))

    line = _assert_one_line_refusal(status, capsys.readouterr(), pending_dir)
    assert "nosuchfile.xlsx" in line
    assert "no such file" in line


def test_a_missing_part_of_a_multi_part_match_is_refused_before_reading_any(
    monkeypatch, tmp_path, pending_dir, capsys
):
    first = _export(tmp_path, "part1.xlsx")
    missing = tmp_path / "part2.xlsx"

    status = _run(monkeypatch, str(first), str(missing))

    line = _assert_one_line_refusal(status, capsys.readouterr(), pending_dir)
    assert "part2.xlsx" in line
    assert "part1.xlsx" not in line


def test_a_folder_is_not_taken_for_an_export(monkeypatch, tmp_path, pending_dir, capsys):
    folder = tmp_path / "exports"
    folder.mkdir()

    status = _run(monkeypatch, str(folder))

    line = _assert_one_line_refusal(status, capsys.readouterr(), pending_dir)
    assert "no such file" in line


def test_two_parts_with_the_same_host_stage_as_one_match(
    monkeypatch, tmp_path, pending_dir, capsys
):
    first = _export(tmp_path, "part1.xlsx")
    second = _export(tmp_path, "part2.xlsx")

    status = _run(monkeypatch, str(first), str(second))

    out = capsys.readouterr().out
    assert status == 0
    assert "Staged:" in out
    (json_path,) = pending_dir.glob("*.json")
    record = load_pending(json_path)
    assert record.source_files is not None
    assert len(record.source_files) == 2
    assert [Path(name).name for name in record.source_files] == ["part1.xlsx", "part2.xlsx"]


def test_a_junk_part_exits_2_with_the_unreadable_export_line(
    monkeypatch, tmp_path, pending_dir, capsys
):
    first = _export(tmp_path, "part1.xlsx")
    junk = tmp_path / "part2.xlsx"
    junk.write_bytes(b"not a workbook")

    status = _run(monkeypatch, str(first), str(junk))

    line = _assert_one_line_refusal(status, capsys.readouterr(), pending_dir)
    assert "isn't a SwingVision .xlsx export" in line
    assert "part2.xlsx" in line


def test_parts_with_different_hosts_exit_2_with_one_line(
    monkeypatch, tmp_path, pending_dir, capsys
):
    first = _export(tmp_path, "part1.xlsx", host_name="Test Player")
    second = _export(tmp_path, "part2.xlsx", host_name="Someone Else")

    status = _run(monkeypatch, str(first), str(second))

    line = _assert_one_line_refusal(status, capsys.readouterr(), pending_dir)
    assert line.startswith("These files can't be staged as one match:")
    assert "host name" in line


def test_restaging_a_reviewed_multi_part_match_keeps_its_own_message(
    monkeypatch, tmp_path, pending_dir, capsys
):
    first = _export(tmp_path, "part1.xlsx")
    second = _export(tmp_path, "part2.xlsx")
    assert _run(monkeypatch, str(first), str(second)) == 0
    (json_path,) = pending_dir.glob("*.json")
    record = load_pending(json_path)
    point = record.sets[0].points[0]
    point.confirmed_by = "human"
    point.needs_review = False
    save_pending(record, pending_dir)
    capsys.readouterr()

    status = _run(monkeypatch, str(first), str(second))

    captured = capsys.readouterr()
    assert status == 2
    assert "already staged with 1 point(s) reviewed" in captured.err
    assert "can't be staged as one match" not in captured.err
    assert "Traceback" not in captured.err + captured.out
