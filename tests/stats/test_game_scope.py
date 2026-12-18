"""Game-level scope for match_stats: one game of one set, same rules as the match."""

from __future__ import annotations

import sqlite3
from dataclasses import fields
from pathlib import Path

import pytest

from stats.models import MatchStats
from stats.queries import ScopeError, match_scopes, match_stats, resolve_scope
from stats.scoring import DECIDED_LOST_NOTE

_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "data" / "schema.sql"

_WIN = {"ace", "winner", "return_winner"}


def _insert_set(conn, match_id, set_number, games):
    """Inserts a set and its games: each game is (is_serving, tiebreak, [point specs]).

    A point spec is (point_end_type, first_serve_in, net_approach[, notes]).
    """
    cursor = conn.execute(
        'INSERT INTO "set" (match_id, set_number, games_won, games_lost) VALUES (?, ?, 0, 0)',
        (match_id, set_number),
    )
    set_id = cursor.lastrowid
    for game_number, (serving, tiebreak, points) in enumerate(games, start=1):
        for point_number, spec in enumerate(points, start=1):
            end_type, first_in, net = spec[:3]
            notes = spec[3] if len(spec) > 3 else None
            is_serving = serving if not tiebreak else point_number % 2 == 1
            conn.execute(
                "INSERT INTO point (set_id, game_number, point_number, is_serving, "
                "first_serve_in, second_serve_in, point_won, point_end_type, net_approach, "
                "is_tiebreak_game, notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    set_id, game_number, point_number, is_serving,
                    first_in, None if first_in in (True, None) else end_type != "double_fault",
                    end_type in _WIN, end_type, net, tiebreak, notes,
                ),
            )
    return set_id


W, L = ("winner", True, False), ("unforced_error", True, False)


@pytest.fixture
def seeded(tmp_path: Path):
    conn = sqlite3.connect(tmp_path / "scope.db")
    conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
    match_id = conn.execute(
        "INSERT INTO match (date, opponent, result) VALUES ('2026-09-01', 'Alex', 'W')"
    ).lastrowid
    other_id = conn.execute(
        "INSERT INTO match (date, opponent, result) VALUES ('2026-09-02', 'Sam', 'L')"
    ).lastrowid
    set_1 = _insert_set(
        conn,
        match_id,
        1,
        [
            # 1: held to love, with an ace, a fault and a net point.
            (True, False, [("ace", True, False), ("winner", False, True), W, W]),
            # 2: a deuce game on return, broken at the second break point.
            (False, False, [L, W, W, L, W, L, W, ("return_winner", True, False)]),
            # 3: a service game cut off after two points.
            (True, False, [W, ("double_fault", False, False)]),
            # 4: a tiebreak, won 7-0.
            (True, True, [W] * 7),
            # 5: a return game the reviewer decided as lost.
            (False, False, [L, ("forced_error", True, False, DECIDED_LOST_NOTE)]),
        ],
    )
    set_2 = _insert_set(conn, match_id, 2, [(True, False, [W, L, W, W, W])])
    other_set = _insert_set(conn, other_id, 1, [(True, False, [W, W, W, W])])
    conn.commit()
    yield conn, match_id, set_1, set_2, other_set
    conn.close()


def _counts(stats: MatchStats) -> dict[str, int]:
    """Every raw count in a stats bundle (no percentages, no identity fields)."""
    counts = {}
    for group in ("serving", "receiving", "point_outcomes", "net", "clutch"):
        section = getattr(stats, group)
        for field in fields(section):
            value = getattr(section, field.name)
            if isinstance(value, int) and not isinstance(value, bool):
                counts[f"{group}.{field.name}"] = value
    return counts


def _summed(bundles: list[MatchStats]) -> dict[str, int]:
    total: dict[str, int] = {}
    for bundle in bundles:
        for key, value in _counts(bundle).items():
            total[key] = total.get(key, 0) + value
    return total


def test_games_add_up_to_their_set_and_sets_to_the_match(seeded):
    conn, match_id, set_1, set_2, _ = seeded
    per_set = []
    for set_id, games in ((set_1, 5), (set_2, 1)):
        set_stats = match_stats(conn, match_id, set_id)
        game_stats = [match_stats(conn, match_id, set_id, g) for g in range(1, games + 1)]
        assert _summed(game_stats) == _counts(set_stats)
        per_set.append(set_stats)
    assert _summed(per_set) == _counts(match_stats(conn, match_id))


def test_match_scope_is_unchanged_by_the_new_parameter(seeded):
    conn, match_id, *_ = seeded
    assert match_stats(conn, match_id) == match_stats(conn, match_id, None, None)
    whole = match_stats(conn, match_id)
    assert whole.point_outcomes.total_points_played == 4 + 8 + 2 + 7 + 2 + 5
    assert whole.serving.service_games_total == 2  # games 1 and set 2's game
    assert whole.serving.service_games_incomplete == 1


def test_a_finished_service_game_is_one_hold(seeded):
    conn, match_id, set_1, *_ = seeded
    game = match_stats(conn, match_id, set_1, 1)
    assert (game.serving.service_games_won, game.serving.service_games_total) == (1, 1)
    assert game.serving.service_hold_pct == 100.0
    assert (game.serving.first_serves_in, game.serving.first_serves_total) == (3, 4)
    assert game.serving.aces == 1
    assert (game.net.net_approaches, game.net.net_points_won) == (1, 1)
    # Nothing on return in a service game: no data, never 0%.
    assert game.receiving.return_games_total == 0
    assert game.receiving.return_win_pct is None
    assert game.receiving.break_point_conversion_pct is None


def test_a_deuce_return_game_counts_its_break_and_deuce_points(seeded):
    conn, match_id, set_1, *_ = seeded
    game = match_stats(conn, match_id, set_1, 2)
    assert (game.receiving.return_games_won, game.receiving.return_games_total) == (1, 1)
    assert game.receiving.break_points_total == 2
    assert game.receiving.break_points_converted == 1
    assert (game.clutch.deuce_points_played, game.clutch.deuces_converted) == (1, 1)
    assert game.serving.service_games_total == 0


def test_an_unfinished_game_is_incomplete_not_lost(seeded):
    conn, match_id, set_1, *_ = seeded
    game = match_stats(conn, match_id, set_1, 3)
    assert game.serving.service_games_total == 0
    assert game.serving.service_games_incomplete == 1
    assert game.serving.service_hold_pct is None
    assert game.serving.double_faults == 1


def test_a_tiebreak_game_is_never_a_hold_break_or_deuce(seeded):
    conn, match_id, set_1, *_ = seeded
    game = match_stats(conn, match_id, set_1, 4)
    assert game.point_outcomes.total_points_played == 7
    assert game.serving.service_games_total == 0
    assert game.serving.service_games_incomplete == 0
    assert game.receiving.return_games_total == 0
    assert game.receiving.return_games_incomplete == 0
    assert game.receiving.break_points_total == 0
    assert game.clutch.deuce_points_played == 0


def test_a_reviewer_decided_game_counts_as_decided(seeded):
    conn, match_id, set_1, *_ = seeded
    game = match_stats(conn, match_id, set_1, 5)
    assert (game.receiving.return_games_won, game.receiving.return_games_total) == (0, 1)
    assert game.receiving.return_win_pct == 0.0


def test_a_game_needs_its_set(seeded):
    conn, match_id, *_ = seeded
    with pytest.raises(ScopeError, match="give the set"):
        match_stats(conn, match_id, None, 1)


def test_another_matchs_set_is_refused(seeded):
    conn, match_id, _, _, other_set = seeded
    with pytest.raises(ScopeError, match="not one of match"):
        match_stats(conn, match_id, other_set)


def test_a_game_not_in_the_set_is_refused(seeded):
    conn, match_id, _, set_2, _ = seeded
    with pytest.raises(ScopeError, match="Game 2 is not in that set"):
        match_stats(conn, match_id, set_2, 2)


def test_a_scope_error_is_still_a_value_error(seeded):
    conn, match_id, *_ = seeded
    with pytest.raises(ValueError):
        match_stats(conn, match_id, None, 1)


def test_resolve_scope_maps_set_numbers_and_checks_games(seeded):
    conn, match_id, set_1, set_2, _ = seeded
    assert resolve_scope(conn, match_id, None, None) is None
    assert resolve_scope(conn, match_id, 1, None) == set_1
    assert resolve_scope(conn, match_id, 2, 1) == set_2
    with pytest.raises(ScopeError, match="has no set 3"):
        resolve_scope(conn, match_id, 3, None)
    with pytest.raises(ScopeError, match="Game 9"):
        resolve_scope(conn, match_id, 1, 9)
    with pytest.raises(ScopeError, match="give the set"):
        resolve_scope(conn, match_id, None, 2)


def test_match_scopes_lists_sets_and_games(seeded):
    conn, match_id, set_1, set_2, _ = seeded
    scopes = match_scopes(conn, match_id)
    assert [s.set_id for s in scopes] == [set_1, set_2]
    assert [g.game_number for g in scopes[0].games] == [1, 2, 3, 4, 5]
    assert [g.is_tiebreak for g in scopes[0].games] == [False, False, False, True, False]
    assert [g.is_serving for g in scopes[0].games] == [True, False, True, True, False]
    assert [g.points for g in scopes[0].games] == [4, 8, 2, 7, 2]
    assert match_scopes(conn, 999) == []
