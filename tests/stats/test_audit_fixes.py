"""Regression tests for the 2026-11-27 audit's stats items (C3, C5-C7, W11)."""

from __future__ import annotations

from pathlib import Path

from stats.models import PointRow
from stats.queries import (
    career_stats_from_matches,
    match_stats,
    point_outcome_stats_from_points,
    receiving_stats_from_points,
    serving_stats_from_points,
)
from stats.scoring import reconstruct
from swingvision_import.db import get_connection
from swingvision_import.load import finalize_and_load
from swingvision_import.records import MatchRecord, PointRecord, SetRecord

_SCHEMA = Path(__file__).resolve().parents[2] / "data" / "schema.sql"


def _row(game, number, serving, won, end=None, *, fs=True, ss=None, tiebreak=False):
    return PointRow(
        set_number=1,
        game_number=game,
        point_number=number,
        is_serving=serving,
        first_serve_in=fs,
        second_serve_in=ss,
        point_won=won,
        point_end_type=end or ("winner" if won else "unforced_error"),
        net_approach=False,
        is_tiebreak_game=tiebreak,
    )


def _game(game, serving, results):
    return [_row(game, i + 1, serving, won) for i, won in enumerate(results)]


# --- C3: unknown first serves and the other side's aces -------------------


def test_an_unknown_first_serve_is_not_counted_as_a_miss():
    points = [_row(1, 1, True, True, fs=True)] + [
        _row(1, n, True, True, fs=None) for n in (2, 3, 4)
    ]

    stats = serving_stats_from_points(points)

    assert (stats.first_serves_in, stats.first_serves_total) == (1, 1)
    assert stats.first_serve_pct == 100.0
    assert stats.second_serves_total == 0


def test_aces_and_double_faults_count_only_on_the_players_own_serve():
    points = [
        _row(1, 1, False, True, "ace"),
        _row(1, 2, False, False, "double_fault"),
        _row(2, 1, True, True, "ace"),
    ]

    stats = serving_stats_from_points(points)

    assert (stats.aces, stats.double_faults) == (1, 0)


# --- C5: only finished games are holds or breaks ---------------------------


def test_an_unfinished_game_is_neither_held_nor_lost():
    stats = serving_stats_from_points(_game(1, True, [True, True]))

    assert (stats.service_games_won, stats.service_games_total) == (0, 0)
    assert stats.service_games_incomplete == 1
    assert stats.service_hold_pct is None


def test_a_game_the_reviewer_decided_counts_as_finished():
    """Owner's decision 2026-12-10: a game its points do not finish counts
    for hold/break when the reviewer decided it (the decision line on its
    last point's notes, written at finalize)."""
    from dataclasses import replace

    from stats.scoring import DECIDED_LOST_NOTE, DECIDED_WON_NOTE

    held = _game(1, True, [True, False])
    held[-1] = replace(held[-1], notes=DECIDED_WON_NOTE)
    broken = _game(2, False, [False, True])
    broken[-1] = replace(broken[-1], notes=DECIDED_LOST_NOTE)

    serving = serving_stats_from_points(held + broken)
    receiving = receiving_stats_from_points(held + broken)

    assert (serving.service_games_won, serving.service_games_total) == (1, 1)
    assert serving.service_games_incomplete == 0
    assert (receiving.return_games_won, receiving.return_games_total) == (0, 1)


def test_a_game_ending_on_a_lost_point_after_three_wins_is_not_a_break():
    points = _game(1, False, [True, True, True, False])

    stats = receiving_stats_from_points(points)

    assert stats.return_games_total == 0
    assert stats.return_games_incomplete == 1


def test_finished_games_still_count():
    points = _game(1, True, [True, True, True, True]) + _game(
        2, False, [False, True, False, False, False]
    )

    serving = serving_stats_from_points(points)
    receiving = receiving_stats_from_points(points)

    assert (serving.service_games_won, serving.service_games_total) == (1, 1)
    assert (receiving.return_games_won, receiving.return_games_total) == (0, 1)


def test_a_no_ad_game_finishes_at_four_points_to_three():
    points = _game(1, True, [True, True, True, False, False, False, True])

    assert serving_stats_from_points(points).service_games_total == 0
    assert serving_stats_from_points(points, ad_scoring=False).service_games_won == 1


# --- C6: W/UE is undefined with no unforced errors -------------------------


def test_winners_with_no_unforced_errors_is_not_a_ratio_of_zero():
    points = [_row(1, n, True, True, "winner") for n in range(1, 9)]

    assert point_outcome_stats_from_points(points).winner_to_ue_ratio is None


# --- C7: the no-ad deciding point is a break point -------------------------


def test_the_no_ad_deciding_point_is_a_break_point_when_receiving():
    points = _game(1, False, [True, True, True, False, False, False, True])

    assert reconstruct(points)[-1].is_break_point is False
    assert reconstruct(points, ad_scoring=False)[-1].is_break_point is True


def test_the_format_is_stored_with_the_match_and_used_by_the_stats(tmp_path):
    points = [
        PointRecord(1, n + 1, False, won, "winner" if won else "unforced_error")
        for n, won in enumerate([True, True, True, False, False, False, True])
    ]
    record = MatchRecord(
        date="2026-01-01",
        opponent="X",
        result="W",
        ad_scoring=False,
        sets=[SetRecord(1, 1, 0, False, points)],
    )
    connection = get_connection(tmp_path / "db.sqlite", _SCHEMA)
    match_id = finalize_and_load(connection, record)

    stats = match_stats(connection, match_id)

    # 40-0, 40-15, 40-30 and - in no-ad only - the deciding point at 3-3.
    assert stats.receiving.break_points_total == 4
    assert stats.receiving.break_points_converted == 1
    assert stats.receiving.return_games_won == 1


def test_an_older_database_gains_the_format_column_on_open(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite"
    old = sqlite3.connect(path)
    old.executescript(_SCHEMA.read_text(encoding="utf-8").replace(
        "    ad_scoring      BOOLEAN NOT NULL DEFAULT TRUE,\n", ""
    ))
    old.execute("INSERT INTO match (date, opponent, result) VALUES ('2026-01-01', 'X', 'W')")
    old.commit()
    old.close()

    connection = get_connection(path, _SCHEMA)

    assert connection.execute("SELECT ad_scoring FROM match").fetchone() == (1,)


def test_an_older_database_read_without_migration_is_scored_with_advantage(tmp_path):
    # all_match_stats opens its own plain sqlite3 connections, so a database
    # made before the format column existed reaches match_stats unmigrated.
    import sqlite3

    from stats.queries import all_match_stats

    path = tmp_path / "old.sqlite"
    old = sqlite3.connect(path)
    old.executescript(_SCHEMA.read_text(encoding="utf-8").replace(
        "    ad_scoring      BOOLEAN NOT NULL DEFAULT TRUE,\n", ""
    ))
    old.execute("INSERT INTO match (date, opponent, result) VALUES ('2026-01-01', 'X', 'W')")
    match_id = old.execute("SELECT match_id FROM match").fetchone()[0]
    old.execute(
        "INSERT INTO \"set\" (match_id, set_number, games_won, games_lost)"
        " VALUES (?, 1, 1, 0)",
        (match_id,),
    )
    set_id = old.execute("SELECT set_id FROM \"set\"").fetchone()[0]
    for number, won in enumerate([True, True, True, False, False, False, True], start=1):
        old.execute(
            "INSERT INTO point (set_id, game_number, point_number, is_serving, point_won,"
            " point_end_type) VALUES (?, 1, ?, 0, ?, ?)",
            (set_id, number, won, "winner" if won else "unforced_error"),
        )
    old.commit()
    old.close()

    [stats] = all_match_stats(path, [match_id])

    # Advantage: 40-0, 40-15, 40-30 are break points; the 3-3 point is deuce,
    # not a fourth break point as it would be in no-ad.
    assert stats.receiving.break_points_total == 3
    assert stats.receiving.return_games_total == 0


# --- W11: no data is None; career figures pooled from counts ---------------


def test_no_data_is_none_not_zero():
    stats = serving_stats_from_points([_row(1, 1, False, True)])

    assert stats.first_serve_pct is None
    assert stats.first_serves_total == 0


def test_career_first_serve_pct_is_pooled_from_counts():
    class _M:
        def __init__(self, match_id, fsi, fst):
            rows = [_row(1, n + 1, True, True, fs=n < fsi) for n in range(fst)]
            self.match_id, self.date, self.opponent, self.result = match_id, "d", "o", "W"
            self.serving = serving_stats_from_points(rows)
            self.point_outcomes = point_outcome_stats_from_points(rows)

    career = career_stats_from_matches([_M(1, 1, 2), _M(2, 90, 100)])

    assert career.avg_first_serve_pct == round(91 / 102 * 100, 1)
