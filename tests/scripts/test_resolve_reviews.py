"""Tests for scripts/resolve_reviews.py: a bad path is refused in one line
before any API client is built, and --apply reports what still needs review.

Every test replaces get_anthropic_client with one that fails the test if it
is called, so no test can load credentials or reach the paid API.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import resolve_reviews
from swingvision_import.config import ImportConfig
from swingvision_import.pipeline import SwingVisionImportPipeline
from swingvision_import.records import MatchRecord, PointRecord, SetRecord
from swingvision_import.review import save_pending


def _no_client():
    """Stands in for get_anthropic_client; any call fails the test."""
    raise AssertionError("an API client was built")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """No client, no logging setup, and a pipeline aimed at a temp folder."""
    monkeypatch.setattr(resolve_reviews, "get_anthropic_client", _no_client)
    monkeypatch.setattr(resolve_reviews, "configure_logging", lambda: None)
    config = ImportConfig(pending_dir=tmp_path / "pending", db_path=tmp_path / "rallyai.db")
    monkeypatch.setattr(
        resolve_reviews, "SwingVisionImportPipeline", lambda: SwingVisionImportPipeline(config)
    )


def _pending(tmp_path: Path) -> Path:
    """Stages a synthetic match: one point flagged, one settled.

    Args:
        tmp_path: Folder to stage into.

    Returns:
        The pending JSON's path.
    """
    flagged = PointRecord(1, 1, True, True, "winner", needs_review=True)
    settled = PointRecord(1, 2, True, True, "ace", needs_review=False)
    record = MatchRecord(
        date="2026-08-06",
        opponent="Alex",
        result="W",
        sets=[SetRecord(set_number=1, games_won=6, games_lost=4, points=[flagged, settled])],
    )
    return save_pending(record, tmp_path / "pending")


def _one_line_error(capsys) -> str:
    """Returns stderr after checking it is one line with no traceback."""
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert len(err.strip().splitlines()) == 1
    return err


@pytest.mark.parametrize("flag", ["--resolve", "--apply"])
def test_a_missing_path_exits_2_before_any_client_is_built(tmp_path, capsys, flag):
    missing = tmp_path / "nope.json"
    assert resolve_reviews.main([str(missing), flag]) == resolve_reviews.EXIT_INPUT_ERROR
    assert "nope.json" in _one_line_error(capsys)


def test_a_folder_exits_2_naming_it(tmp_path, capsys):
    folder = tmp_path / "a_folder"
    folder.mkdir()
    assert resolve_reviews.main([str(folder), "--resolve", "--apply"]) == 2
    err = _one_line_error(capsys)
    assert "a_folder" in err and "folder" in err


def test_a_file_that_is_not_a_staged_match_exits_2(tmp_path, capsys):
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert resolve_reviews.main([str(broken), "--apply"]) == 2
    assert "broken.json" in _one_line_error(capsys)


def test_no_api_key_is_one_line_not_a_traceback(tmp_path, capsys, monkeypatch):
    def missing_key():
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")

    monkeypatch.setattr(resolve_reviews, "get_anthropic_client", missing_key)
    assert resolve_reviews.main([str(_pending(tmp_path)), "--resolve"]) == 2
    assert "ANTHROPIC_API_KEY is not set." in _one_line_error(capsys)


def test_apply_reports_the_points_still_needing_review(tmp_path, capsys):
    path = _pending(tmp_path)
    assert resolve_reviews.main([str(path), "--apply"]) == 0
    out = capsys.readouterr().out
    assert "Resolutions applied." in out
    assert "1 point(s) still need review" in out
    assert "point 1" in out


def test_neither_flag_is_a_usage_error(tmp_path):
    with pytest.raises(SystemExit) as raised:
        resolve_reviews.main([str(_pending(tmp_path))])
    assert raised.value.code == 2
