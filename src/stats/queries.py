"""Derived-stat aggregation from data/schema.sql, per docs/stat-definitions.md.

Each stat category has a pure `*_from_points` function (easy to unit test
with hand-built PointRow lists) and the module-level `match_stats` function
that fetches from SQLite and assembles the full MatchStats bundle.
"""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .models import (
    CareerHighlight,
    CareerStats,
    ClutchStats,
    GameScope,
    MatchStats,
    NetStats,
    PointOutcomeStats,
    PointRow,
    ReceivingStats,
    SelfAssessment,
    ServingStats,
    SetScope,
)
from .scoring import game_winner, reconstruct

_FETCH_POINTS_SQL = """
    SELECT
        s.set_number,
        p.game_number,
        p.point_number,
        p.is_serving,
        p.first_serve_in,
        p.second_serve_in,
        p.point_won,
        p.point_end_type,
        p.net_approach,
        p.is_tiebreak_game,
        p.notes
    FROM point p
    JOIN "set" s ON p.set_id = s.set_id
    WHERE s.match_id = ?{set_filter}{game_filter}
    ORDER BY s.set_number, p.game_number, p.point_number
"""


class ScopeError(ValueError):
    """A stats scope that does not exist in the match (or is incomplete).

    Raised for a set that is not one of the match's, a game that is not in
    that set, or a game given without its set. A subclass of ValueError so
    existing callers that catch ValueError still do, while the API can tell
    a bad scope (400) from a missing match (404).
    """


def _pct(numerator: int, denominator: int) -> float | None:
    """Computes a percentage, or None when there is nothing to divide by.

    Args:
        numerator: The count meeting the condition.
        denominator: The total count.

    Returns:
        `numerator / denominator * 100`, rounded to 1 decimal place, or
        None if denominator is 0 - "no data", never shown as 0%.
    """
    if denominator == 0:
        return None
    return round(numerator / denominator * 100, 1)


def _game_finished(game: list[PointRow], ad_scoring: bool) -> bool | None:
    """Says who won a standard game: by the rules, else by a reviewer's decision.

    The one game-winner rule (`scoring.game_winner`): the points give the
    winner when they finish the game by the rules; a game they do not
    finish counts only when the reviewer decided it in the "Games & sets"
    step (a decision line on its last point's notes). Anything else - a
    fragment, the end of a recording - is incomplete.

    Args:
        game: The game's points in order.
        ad_scoring: Two clear points after deuce (True) or the deciding
            point at 3-3 (no-ad).

    Returns:
        True if the tracked player won it, False if they lost it, None if
        it is not known to have finished.
    """
    won, _ = game_winner(
        [row.point_won for row in game], game[-1].notes, ad_scoring=ad_scoring
    )
    return won


def _fetch_points(
    conn: sqlite3.Connection,
    match_id: int,
    set_id: int | None = None,
    game_number: int | None = None,
) -> list[PointRow]:
    """Fetches a match's (or one set's, or one game's) points, ordered for aggregation.

    Args:
        conn: An open SQLite connection.
        match_id: The match to fetch points for.
        set_id: If given, restricts to this one set (set-level scope);
            otherwise all sets in the match (match-level scope).
        game_number: If given (with set_id), restricts further to this one
            game of that set (game-level scope).

    Returns:
        Ordered PointRow list, ready for the *_from_points functions or
        scoring.reconstruct.
    """
    set_filter = " AND s.set_id = ?" if set_id is not None else ""
    game_filter = " AND p.game_number = ?" if game_number is not None else ""
    params: tuple[int, ...] = (match_id,)
    if set_id is not None:
        params += (set_id,)
    if game_number is not None:
        params += (game_number,)
    cursor = conn.execute(
        _FETCH_POINTS_SQL.format(set_filter=set_filter, game_filter=game_filter), params
    )
    return [
        PointRow(
            set_number=row[0],
            game_number=row[1],
            point_number=row[2],
            is_serving=bool(row[3]),
            first_serve_in=None if row[4] is None else bool(row[4]),
            second_serve_in=None if row[5] is None else bool(row[5]),
            point_won=bool(row[6]),
            point_end_type=row[7],
            net_approach=bool(row[8]),
            is_tiebreak_game=bool(row[9]),
            notes=row[10],
        )
        for row in cursor.fetchall()
    ]


def _non_tiebreak_games(points: list[PointRow]) -> list[list[PointRow]]:
    """Groups points into per-game lists, excluding tiebreak games.

    Args:
        points: Ordered point rows (see _fetch_points).

    Returns:
        One list of points per non-tiebreak game, in play order.
    """
    games: dict[tuple[int, int], list[PointRow]] = {}
    order: list[tuple[int, int]] = []
    for row in points:
        if row.is_tiebreak_game:
            continue
        key = (row.set_number, row.game_number)
        if key not in games:
            games[key] = []
            order.append(key)
        games[key].append(row)
    return [games[key] for key in order]


def serving_stats_from_points(
    points: list[PointRow], *, ad_scoring: bool = True
) -> ServingStats:
    """Computes serving stats from already-fetched point rows.

    Args:
        points: Ordered point rows for a match or a single set.
        ad_scoring: The match's game format, for deciding which games
            finished (see _game_finished).

    Returns:
        The serving stats for that scope.
    """
    serve_points = [p for p in points if p.is_serving]
    # A first serve whose result is not known is neither in nor out: it is
    # left out of FST rather than counted as a miss.
    known_first = [p for p in serve_points if p.first_serve_in is not None]
    first_serves_total = len(known_first)
    first_serves_in = sum(1 for p in known_first if p.first_serve_in)
    second_serve_points = [
        p for p in serve_points if p.first_serve_in is False and p.second_serve_in is not None
    ]
    second_serves_total = len(second_serve_points)
    second_serves_in = sum(1 for p in second_serve_points if p.second_serve_in)
    # Only the tracked player's own serves: on a return point the same
    # labels would be the opponent's.
    aces = sum(1 for p in serve_points if p.point_end_type == "ace")
    double_faults = sum(1 for p in serve_points if p.point_end_type == "double_fault")

    service_games_won = 0
    service_games_total = 0
    service_games_incomplete = 0
    for game in _non_tiebreak_games(points):
        if not game[0].is_serving:
            continue
        won = _game_finished(game, ad_scoring)
        if won is None:
            service_games_incomplete += 1
            continue
        service_games_total += 1
        if won:
            service_games_won += 1

    return ServingStats(
        first_serves_total=first_serves_total,
        first_serves_in=first_serves_in,
        first_serve_pct=_pct(first_serves_in, first_serves_total),
        second_serves_total=second_serves_total,
        second_serves_in=second_serves_in,
        second_serve_pct=_pct(second_serves_in, second_serves_total),
        aces=aces,
        double_faults=double_faults,
        service_games_won=service_games_won,
        service_games_total=service_games_total,
        service_hold_pct=_pct(service_games_won, service_games_total),
        service_games_incomplete=service_games_incomplete,
    )


def receiving_stats_from_points(
    points: list[PointRow], *, ad_scoring: bool = True
) -> ReceivingStats:
    """Computes receiving stats from already-fetched point rows.

    Args:
        points: Ordered point rows for a match or a single set.
        ad_scoring: The match's game format: in no-ad the 3-3 point is a
            break point when receiving.

    Returns:
        The receiving stats for that scope.
    """
    contexts = reconstruct(points, ad_scoring=ad_scoring)
    break_points_total = sum(1 for c in contexts if c.is_break_point)
    break_points_converted = sum(1 for c in contexts if c.is_break_point and c.point.point_won)

    return_games_won = 0
    return_games_total = 0
    return_games_incomplete = 0
    for game in _non_tiebreak_games(points):
        if game[0].is_serving:
            continue
        won = _game_finished(game, ad_scoring)
        if won is None:
            return_games_incomplete += 1
            continue
        return_games_total += 1
        if won:
            return_games_won += 1

    return ReceivingStats(
        break_points_total=break_points_total,
        break_points_converted=break_points_converted,
        break_point_conversion_pct=_pct(break_points_converted, break_points_total),
        return_games_won=return_games_won,
        return_games_total=return_games_total,
        return_win_pct=_pct(return_games_won, return_games_total),
        return_games_incomplete=return_games_incomplete,
    )


def point_outcome_stats_from_points(points: list[PointRow]) -> PointOutcomeStats:
    """Computes point outcome stats from already-fetched point rows.

    Args:
        points: Ordered point rows for a match or a single set.

    Returns:
        The point outcome stats for that scope.
    """
    total_points_played = len(points)
    total_points_won = sum(1 for p in points if p.point_won)
    winners = sum(1 for p in points if p.point_end_type == "winner")
    unforced_errors = sum(1 for p in points if p.point_end_type == "unforced_error")
    forced_errors = sum(1 for p in points if p.point_end_type == "forced_error")
    return_winners = sum(1 for p in points if p.point_end_type == "return_winner")
    return_errors = sum(1 for p in points if p.point_end_type == "return_error")

    return PointOutcomeStats(
        total_points_played=total_points_played,
        total_points_won=total_points_won,
        points_won_pct=_pct(total_points_won, total_points_played),
        winners=winners,
        unforced_errors=unforced_errors,
        forced_errors=forced_errors,
        return_winners=return_winners,
        return_errors=return_errors,
        # Undefined (not 0) with no unforced errors: 8 winners and 0 UE is
        # the best case, and 0.0 would read as the worst.
        winner_to_ue_ratio=round(winners / unforced_errors, 2) if unforced_errors else None,
    )


def net_stats_from_points(points: list[PointRow]) -> NetStats:
    """Computes net stats from already-fetched point rows.

    Args:
        points: Ordered point rows for a match or a single set.

    Returns:
        The net stats for that scope.
    """
    net_approaches = sum(1 for p in points if p.net_approach)
    net_points_won = sum(1 for p in points if p.net_approach and p.point_won)
    return NetStats(
        net_approaches=net_approaches,
        net_points_won=net_points_won,
        net_success_pct=_pct(net_points_won, net_approaches),
    )


def clutch_stats_from_points(
    points: list[PointRow], *, ad_scoring: bool = True
) -> ClutchStats:
    """Computes clutch stats from already-fetched point rows.

    Args:
        points: Ordered point rows for a match or a single set.
        ad_scoring: The match's game format.

    Returns:
        The clutch stats for that scope.
    """
    contexts = reconstruct(points, ad_scoring=ad_scoring)
    deuce_points_played = sum(1 for c in contexts if c.is_deuce_point)
    deuces_converted = sum(1 for c in contexts if c.is_deuce_point and c.point.point_won)
    return ClutchStats(
        deuce_points_played=deuce_points_played,
        deuces_converted=deuces_converted,
        deuce_conversion_pct=_pct(deuces_converted, deuce_points_played),
    )


def match_stats(
    conn: sqlite3.Connection,
    match_id: int,
    set_id: int | None = None,
    game_number: int | None = None,
) -> MatchStats:
    """Assembles the full derived-stats bundle for a match, one set, or one game.

    Every scope runs the same `*_from_points` aggregation over a narrower
    set of points, so a game's figures follow exactly the rules the match's
    do: a game counts as held or broken only when it finished by the rules
    or a reviewer decided it, a tiebreak is never a hold, break or deuce,
    and a ratio with nothing to divide by is None.

    Args:
        conn: An open SQLite connection.
        match_id: The match to aggregate.
        set_id: If given, scopes every stat to this one set; otherwise
            aggregates across the whole match.
        game_number: If given, scopes every stat to this one game of the
            set named by set_id (which is then required).

    Returns:
        The full MatchStats bundle.

    Raises:
        ValueError: If no match with this match_id exists.
        ScopeError: If set_id is not one of this match's sets, game_number
            is not a game of that set, or game_number is given without
            set_id.
    """
    row = conn.execute(
        "SELECT date, opponent, result, energy_rating, mental_rating, pros, cons, notes "
        "FROM match WHERE match_id = ?",
        (match_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"No match with match_id={match_id}")
    date, opponent, result, energy_rating, mental_rating, pros, cons, notes = row

    _check_scope(conn, match_id, set_id, game_number)
    points = _fetch_points(conn, match_id, set_id, game_number)
    ad_scoring = _ad_scoring(conn, match_id)

    return MatchStats(
        match_id=match_id,
        date=date,
        opponent=opponent,
        result=result,
        serving=serving_stats_from_points(points, ad_scoring=ad_scoring),
        receiving=receiving_stats_from_points(points, ad_scoring=ad_scoring),
        point_outcomes=point_outcome_stats_from_points(points),
        net=net_stats_from_points(points),
        clutch=clutch_stats_from_points(points, ad_scoring=ad_scoring),
        self_assessment=SelfAssessment(
            energy_rating=energy_rating,
            mental_rating=mental_rating,
            pros=pros,
            cons=cons,
            notes=notes,
        ),
    )


def _check_scope(
    conn: sqlite3.Connection, match_id: int, set_id: int | None, game_number: int | None
) -> None:
    """Refuses a scope that does not exist in the match.

    Args:
        conn: An open SQLite connection.
        match_id: The match (already known to exist).
        set_id: The set asked for, if any.
        game_number: The game asked for, if any.

    Raises:
        ScopeError: If a game is given without its set, the set is not one
            of the match's, or the set has no points in that game.
    """
    if game_number is not None and set_id is None:
        raise ScopeError("A game is numbered within its set: give the set too.")
    if set_id is None:
        return
    found = conn.execute(
        'SELECT 1 FROM "set" WHERE set_id = ? AND match_id = ?', (set_id, match_id)
    ).fetchone()
    if found is None:
        raise ScopeError(f"Set {set_id} is not one of match {match_id}'s sets.")
    if game_number is None:
        return
    found = conn.execute(
        "SELECT 1 FROM point WHERE set_id = ? AND game_number = ? LIMIT 1",
        (set_id, game_number),
    ).fetchone()
    if found is None:
        raise ScopeError(f"Game {game_number} is not in that set.")


def resolve_scope(
    conn: sqlite3.Connection,
    match_id: int,
    set_number: int | None,
    game_number: int | None,
) -> int | None:
    """Turns a set number (as people say it) into the set's id, checking the scope.

    Args:
        conn: An open SQLite connection.
        match_id: The match.
        set_number: 1-based set number within the match, or None for the
            whole match.
        game_number: 1-based game number within that set, or None for the
            whole set.

    Returns:
        The set's id, or None for match scope.

    Raises:
        ScopeError: As `match_stats`, and when the match has no set with
            this number.
    """
    if set_number is None:
        _check_scope(conn, match_id, None, game_number)
        return None
    row = conn.execute(
        'SELECT set_id FROM "set" WHERE match_id = ? AND set_number = ?',
        (match_id, set_number),
    ).fetchone()
    if row is None:
        raise ScopeError(f"Match {match_id} has no set {set_number}.")
    _check_scope(conn, match_id, row[0], game_number)
    return row[0]


def match_scopes(conn: sqlite3.Connection, match_id: int) -> list[SetScope]:
    """Lists the sets and games a match's stats can be narrowed to.

    Args:
        conn: An open SQLite connection.
        match_id: The match.

    Returns:
        Each set in order with its games in order (empty for an unknown
        match). A game's serving side is its first point's.
    """
    sets = conn.execute(
        'SELECT set_id, set_number, games_won, games_lost FROM "set" '
        "WHERE match_id = ? ORDER BY set_number",
        (match_id,),
    ).fetchall()
    scopes = []
    for set_id, set_number, games_won, games_lost in sets:
        rows = conn.execute(
            "SELECT game_number, MAX(is_tiebreak_game), COUNT(*), "
            "(SELECT q.is_serving FROM point q WHERE q.set_id = p.set_id "
            " AND q.game_number = p.game_number ORDER BY q.point_number LIMIT 1) "
            "FROM point p WHERE set_id = ? GROUP BY game_number ORDER BY game_number",
            (set_id,),
        ).fetchall()
        games = [
            GameScope(
                game_number=game, is_tiebreak=bool(tiebreak), is_serving=bool(serving),
                points=count,
            )
            for game, tiebreak, count, serving in rows
        ]
        scopes.append(SetScope(set_id, set_number, games_won, games_lost, games))
    return scopes


def _ad_scoring(conn: sqlite3.Connection, match_id: int) -> bool:
    """Reads a match's game format (advantage or no-ad).

    Args:
        conn: An open SQLite connection.
        match_id: The match.

    Returns:
        False only when the match row says no-ad; True otherwise, including
        for a database made before the column existed.
    """
    columns = {row[1] for row in conn.execute("PRAGMA table_info(match)")}
    if "ad_scoring" not in columns:
        return True
    row = conn.execute("SELECT ad_scoring FROM match WHERE match_id = ?", (match_id,)).fetchone()
    return row is None or row[0] is None or bool(row[0])


def all_match_ids(conn: sqlite3.Connection) -> list[int]:
    """Lists every finalized match's id, oldest first.

    Args:
        conn: An open SQLite connection.

    Returns:
        match_id for every row in `match`, ordered by date, then id. Empty if no
        match has been finalized yet.
    """
    rows = conn.execute("SELECT match_id FROM match ORDER BY date, match_id").fetchall()
    return [row[0] for row in rows]


def all_match_stats(db_path: Path, match_ids: list[int]) -> list[MatchStats]:
    """Fetches MatchStats for every given match_id concurrently.

    Each match's stats come from an independent, stateless SQLite read, so
    this mirrors ai/generate.py's ThreadPoolExecutor pattern (the other
    sanctioned use of it in this codebase — see CLAUDE.md's Code
    Conventions) instead of fetching one at a time, keeping the Overview/
    Statistics tabs' load time closer to linear as match count grows. A
    single sqlite3.Connection isn't safe to share across threads, so each
    worker opens (and closes) its own short-lived, read-only connection to
    the same database file rather than reusing a passed-in connection.

    Args:
        db_path: Path to the SQLite database file.
        match_ids: The matches to fetch, in the order results should come
            back in (all_match_ids' date-ascending order, typically).

    Returns:
        MatchStats in the same order as match_ids. Empty if match_ids is
        empty (no thread pool spun up for nothing).
    """
    if not match_ids:
        return []

    def _fetch(match_id: int) -> MatchStats:
        connection = sqlite3.connect(db_path)
        try:
            return match_stats(connection, match_id)
        finally:
            connection.close()

    with ThreadPoolExecutor(max_workers=min(8, len(match_ids))) as executor:
        return list(executor.map(_fetch, match_ids))


def career_stats_from_matches(stats: list[MatchStats]) -> CareerStats:
    """Aggregates career-level stats from an already-fetched list of matches.

    Pure - no I/O, easy to test without a database or threading, matching
    this module's existing *_from_points convention (see
    serving_stats_from_points etc.): the I/O (all_match_stats, above) and
    the aggregation logic are two separate, independently testable steps.

    Args:
        stats: Every finalized match's MatchStats, in any order.

    Returns:
        The career-wide rollup. Percentages are pooled from the matches'
        counts, not averaged across matches (a 2-serve match must not weigh
        as much as a 100-serve one), and are None with nothing to divide
        by; both highlights are None if stats is empty.
    """
    if not stats:
        return CareerStats(
            total_matches=0,
            wins=0,
            losses=0,
            win_pct=None,
            current_streak_result=None,
            current_streak_count=0,
            avg_first_serve_pct=None,
            avg_points_won_pct=None,
            best_match_by_points_won_pct=None,
            most_aces_in_a_match=None,
        )

    total = len(stats)
    wins = sum(1 for m in stats if m.result == "W")

    # Same-day matches: the one loaded later (higher id) is the later one.
    by_date = sorted(stats, key=lambda m: (m.date, m.match_id))
    current_streak_result = by_date[-1].result
    current_streak_count = 0
    for m in reversed(by_date):
        if m.result != current_streak_result:
            break
        current_streak_count += 1

    rated = [m for m in stats if m.point_outcomes.points_won_pct is not None]
    best = max(rated, key=lambda m: m.point_outcomes.points_won_pct) if rated else None
    # Latest first, so a tie names the most recent match; no ace at all
    # is no highlight (a "most aces: 0" would single out a match for nothing).
    most_aces = max(reversed(by_date), key=lambda m: m.serving.aces)
    if most_aces.serving.aces == 0:
        most_aces = None

    return CareerStats(
        total_matches=total,
        wins=wins,
        losses=total - wins,
        win_pct=_pct(wins, total),
        current_streak_result=current_streak_result,
        current_streak_count=current_streak_count,
        avg_first_serve_pct=_pct(
            sum(m.serving.first_serves_in for m in stats),
            sum(m.serving.first_serves_total for m in stats),
        ),
        avg_points_won_pct=_pct(
            sum(m.point_outcomes.total_points_won for m in stats),
            sum(m.point_outcomes.total_points_played for m in stats),
        ),
        best_match_by_points_won_pct=CareerHighlight(
            match_id=best.match_id,
            date=best.date,
            opponent=best.opponent,
            value=best.point_outcomes.points_won_pct,
            label="Best points-won%",
        )
        if best is not None
        else None,
        most_aces_in_a_match=CareerHighlight(
            match_id=most_aces.match_id,
            date=most_aces.date,
            opponent=most_aces.opponent,
            value=most_aces.serving.aces,
            label="Most aces",
        )
        if most_aces is not None
        else None,
    )


def update_journal_fields(
    conn: sqlite3.Connection,
    match_id: int,
    *,
    pros: str | None,
    cons: str | None,
    notes: str | None,
) -> None:
    """Updates a finalized match's pros/cons/notes — the Journal tab's sticky note.

    One sticky note per match, reusing these existing `match` columns
    rather than a separate journal_entry table — see CLAUDE.md's Journal
    design decision.

    Args:
        conn: An open SQLite connection.
        match_id: The match to update.
        pros: New "what went well" text, replacing the existing value.
        cons: New "what needs work" text, replacing the existing value.
        notes: New free-text notes, replacing the existing value.

    Raises:
        ValueError: If no match with this match_id exists.
    """
    cursor = conn.execute(
        "UPDATE match SET pros = ?, cons = ?, notes = ? WHERE match_id = ?",
        (pros, cons, notes, match_id),
    )
    if cursor.rowcount == 0:
        raise ValueError(f"No match with match_id={match_id}")
    conn.commit()
