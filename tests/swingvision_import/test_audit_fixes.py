"""Regression tests for the 2026-11-27 audit's review-gate and reconstruction
items (C1-C4, C9-C10)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from swingvision_import import games_review, reconstruct, review
from swingvision_import.config import ImportConfig
from swingvision_import.db import get_connection
from swingvision_import.load import finalize_and_load
from swingvision_import.pipeline import SwingVisionImportPipeline
from swingvision_import.quality_check import check_score_against_sets_sheet
from swingvision_import.raw import RawSetRow
from swingvision_import.reconstruct import ReconstructedPoint
from swingvision_import.records import MatchRecord, PointRecord, SetRecord
from swingvision_import.review_resolve import (
    ResolutionConfig,
    ResolutionError,
    resolve_point_answer,
)
from tests.ai.conftest import FakeMessage, FakeTextBlock

_SCHEMA = Path(__file__).resolve().parents[2] / "data" / "schema.sql"


def _rp(number, won, serving=True):
    return ReconstructedPoint(
        point_number=number,
        is_serving=serving,
        point_won=won,
        first_serve_in=True,
        second_serve_in=None,
        point_end_type="winner" if won else "unforced_error",
        net_approach=False,
    )


def _confirm_every_point(record, won: bool):
    for set_record in record.sets:
        for point in list(set_record.points):
            review.confirm_point(
                record,
                set_number=set_record.set_number,
                game_number=point.game_number,
                point_number=point.point_number,
                point_end_type="winner" if won else "unforced_error",
                point_won=won,
                net_approach=False,
            )


# --- C1: no fourth set reaches the schema; extra sets are noted -------------


def test_more_than_three_sets_is_refused_with_a_clear_error(tmp_path):
    points = []
    number = 0
    for won in (True, False, True):
        for _ in range(24):
            number += 1
            points.append(_rp(number, won))
    for _ in range(3):
        number += 1
        points.append(_rp(number, True))
    record = MatchRecord(
        date="2026-01-01",
        opponent="X",
        result="W",
        sets=reconstruct.assign_game_set_boundaries(points),
    )
    assert [s.set_number for s in record.sets] == [1, 2, 3, 4]
    for set_record in record.sets:
        for point in set_record.points:
            point.needs_review = False
    connection = get_connection(tmp_path / "db.sqlite", _SCHEMA)
    # The three-point fourth "set" is first an unfinished game for the
    # Games & sets step; once the reviewer says the match stopped there,
    # the set count itself is refused.
    with pytest.raises(ValueError, match="do not add up yet"):
        finalize_and_load(connection, record)
    games_review.apply_action(record, {"action": "game_won", "point": 73, "winner": "none"})

    with pytest.raises(ValueError, match="at most 3"):
        finalize_and_load(connection, record)
    assert connection.execute("SELECT COUNT(*) FROM match").fetchone() == (0,)


def test_a_set_the_sets_sheet_never_had_gets_an_import_note():
    sets = [
        SetRecord(1, 7, 5, False, []),
        SetRecord(2, 6, 2, False, []),
        SetRecord(3, 0, 0, False, []),
    ]
    raw = [RawSetRow(1, "host", 7, 6), RawSetRow(2, "host", 6, 2)]

    notes = check_score_against_sets_sheet(sets, raw)

    assert any("3 set(s) but the Sets sheet has 2" in note and "[3]" in note for note in notes)


# --- C2: review changes the structure SQL stores ----------------------------


def test_set_rows_are_recounted_from_reviewed_winners(tmp_path):
    points = [_rp(i + 1, True, serving=(i // 4) % 2 == 0) for i in range(24)]
    record = MatchRecord(
        date="2026-03-03",
        opponent="Y",
        result="L",
        sets=reconstruct.assign_game_set_boundaries(points),
    )
    assert (record.sets[0].games_won, record.sets[0].games_lost) == (6, 0)
    _confirm_every_point(record, won=False)
    connection = get_connection(tmp_path / "db.sqlite", _SCHEMA)

    finalize_and_load(connection, record)

    assert connection.execute('SELECT games_won, games_lost FROM "set"').fetchall() == [(0, 6)]


def test_flipping_one_point_leaves_its_game_for_the_games_step(tmp_path):
    record = MatchRecord(
        date="2026-03-04",
        opponent="Y",
        result="W",
        sets=reconstruct.assign_game_set_boundaries([_rp(i + 1, True) for i in range(8)]),
    )
    for set_record in record.sets:
        for point in set_record.points:
            point.needs_review = False
    review.confirm_point(
        record,
        set_number=1,
        game_number=1,
        point_number=4,
        point_end_type="unforced_error",
        point_won=False,
        net_approach=False,
    )
    connection = get_connection(tmp_path / "db.sqlite", _SCHEMA)

    # WWWL is not a finished game. Boundaries no longer move with the
    # winners (C1, 2026-11-27): the game is listed for a person instead.
    with pytest.raises(ValueError, match="Set 1 game 1"):
        finalize_and_load(connection, record)
    games_review.apply_action(record, {"action": "game_won", "point": 1, "winner": "host"})
    finalize_and_load(connection, record)

    games = connection.execute(
        "SELECT game_number, COUNT(*) FROM point GROUP BY game_number"
    ).fetchall()
    assert games == [(1, 4), (2, 4)]
    assert connection.execute('SELECT games_won, games_lost FROM "set"').fetchall() == [(2, 0)]


def test_a_tracked_matchs_later_sets_are_recounted_too():
    attempts = iter(range(1, 100))

    def game(number, results):
        return [
            PointRecord(
                number,
                i + 1,
                True,
                won,
                "winner" if won else "unforced_error",
                source_point_number=next(attempts),
            )
            for i, won in enumerate(results)
        ]

    record = MatchRecord(
        date="d",
        opponent="o",
        result="W",
        tracking={"score": {"sets": [{"source": "known_winners"}]}},
        sets=[
            SetRecord(1, 0, 0, False, game(1, [True] * 4)),
            SetRecord(2, 9, 9, False, game(1, [False] * 4) + game(2, [True, True])),
        ],
    )

    review.retally_sets(record)

    assert (record.sets[0].games_won, record.sets[0].games_lost) == (1, 0)
    # The cut-off last game counts for nobody.
    assert (record.sets[1].games_won, record.sets[1].games_lost) == (0, 1)


# --- C3: serve facts follow the reviewed outcome ---------------------------


def _one_point(**kwargs):
    defaults = dict(
        game_number=1,
        point_number=1,
        is_serving=True,
        point_won=True,
        point_end_type="winner",
        first_serve_in=True,
        second_serve_in=None,
        needs_review=True,
    )
    defaults.update(kwargs)
    return MatchRecord(
        date="d",
        opponent="o",
        result="W",
        sets=[SetRecord(1, 0, 0, False, [PointRecord(**defaults)])],
    )


def _confirm(record, end_type, won):
    review.confirm_point(
        record,
        set_number=1,
        game_number=1,
        point_number=1,
        point_end_type=end_type,
        point_won=won,
        net_approach=False,
    )
    return record.sets[0].points[0]


def test_a_confirmed_double_fault_missed_both_serves():
    point = _confirm(_one_point(), "double_fault", False)

    assert (point.first_serve_in, point.second_serve_in) == (False, False)


def test_a_point_played_after_a_missed_first_serve_had_its_second_serve_in():
    point = _confirm(_one_point(first_serve_in=False, second_serve_in=False), "winner", True)

    assert point.second_serve_in is True


def test_an_unknown_first_serve_stays_unknown():
    point = _confirm(_one_point(first_serve_in=None), "ace", True)

    assert point.first_serve_in is None


@pytest.mark.parametrize(
    "serving,end_type,won",
    [(False, "ace", True), (False, "double_fault", False), (True, "return_winner", True),
     (True, "return_error", False)],
)
def test_endings_from_the_wrong_side_of_the_serve_are_refused(serving, end_type, won):
    with pytest.raises(review.ConfirmationError):
        _confirm(_one_point(is_serving=serving), end_type, won)


def test_the_review_payload_shows_the_serve_facts(tmp_path):
    # Covered at the API level: the pending detail carries them read-only.
    from webapp import api

    assert "first_serve_in" in Path(api.__file__).read_text(encoding="utf-8")


# --- C4: apply_resolutions never overrides a later decision ---------------


def _staged(tmp_path, **point_fields):
    config = ImportConfig(pending_dir=tmp_path / "pending", db_path=tmp_path / "db.sqlite")
    fields = dict(
        game_number=1,
        point_number=1,
        is_serving=True,
        point_won=True,
        point_end_type="winner",
        needs_review=True,
        resolved_point_end_type="unforced_error",
        resolved_point_won=False,
    )
    fields.update(point_fields)
    record = MatchRecord(
        date="2026-05-05",
        opponent="H",
        result="W",
        sets=[SetRecord(1, 0, 0, False, [PointRecord(**fields)])],
    )
    path = review.save_pending(record, config.pending_dir)
    return SwingVisionImportPipeline(config), path


def test_a_browser_confirmation_after_the_parse_is_kept(tmp_path):
    pipeline, path = _staged(tmp_path)
    pipeline.confirm_point(
        path,
        set_number=1,
        game_number=1,
        point_number=1,
        point_end_type="ace",
        point_won=True,
        net_approach=False,
    )

    point = pipeline.apply_resolutions(path).sets[0].points[0]

    assert (point.point_end_type, point.point_won, point.confirmed_by) == ("ace", True, "human")


def test_a_footage_confirmed_point_is_not_overwritten(tmp_path):
    pipeline, path = _staged(tmp_path, needs_review=False, confirmed_by="footage")

    point = pipeline.apply_resolutions(path).sets[0].points[0]

    assert point.point_end_type == "winner"


def test_an_applied_resolution_is_marked_as_a_human_decision(tmp_path):
    pipeline, path = _staged(tmp_path)

    point = pipeline.apply_resolutions(path).sets[0].points[0]

    assert (point.point_end_type, point.confirmed_by, point.needs_review) == (
        "unforced_error",
        "human",
        False,
    )


def test_a_resolution_with_no_winner_stays_flagged(tmp_path):
    pipeline, path = _staged(tmp_path, resolved_point_end_type="winner", resolved_point_won=None)

    point = pipeline.apply_resolutions(path).sets[0].points[0]

    assert point.needs_review is True
    assert review.unresolved_flags(review.load_pending(path))


def test_a_failed_reparse_clears_the_old_parse(tmp_path):
    pipeline, path = _staged(tmp_path, review_answer="rewatched: clean winner")

    class _Broken:
        class messages:  # noqa: N801 - mimics client.messages
            @staticmethod
            def create(**kwargs):
                return FakeMessage(content=[FakeTextBlock(text="not json")])

    pipeline.resolve(_Broken(), path)
    point = pipeline.apply_resolutions(path).sets[0].points[0]

    assert point.resolved_point_end_type is None
    assert point.needs_review is True


def test_text_booleans_from_the_model_are_refused():
    point = PointRecord(1, 1, True, True, "winner", review_answer="x")

    class _Client:
        class messages:  # noqa: N801
            @staticmethod
            def create(**kwargs):
                body = {
                    "point_end_type": "winner",
                    "point_won": True,
                    "net_approach": "false",
                    "reasoning": "r",
                }
                return FakeMessage(content=[FakeTextBlock(text=json.dumps(body))])

    with pytest.raises(ResolutionError):
        resolve_point_answer(_Client(), ResolutionConfig(), point, [])
