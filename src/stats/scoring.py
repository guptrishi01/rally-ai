"""Game-score reconstruction: derives break-point and deuce-point status.

Neither is a stored column — both are properties of a point's position within
its game's score, which only exists implicitly in the ordering of rows. This
replays each game's points in order, keeping a running point tally, rather
than modeling 0/15/30/40 labels directly; the tally is equivalent and simpler
to reason about.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import PointRow


@dataclass(frozen=True)
class PointContext:
    """A point annotated with the game-score context it was played at.

    Attributes:
        point: The underlying point row.
        is_break_point: True if, at this point, the tracked player was
            receiving and one point from winning the game. Always False for
            tiebreak games (see module docstring).
        is_deuce_point: True if, at this point, the game score was tied at
            40-40 (three points each) or later. Always False for tiebreak
            games.
    """

    point: PointRow
    is_break_point: bool
    is_deuce_point: bool


def reconstruct(points: list[PointRow], *, ad_scoring: bool = True) -> list[PointContext]:
    """Annotates each point with its break-point/deuce-point status.

    Tiebreak games are excluded from both: a tiebreak's server rotates
    within the game itself (not a single server for the whole game, unlike a
    standard game), and "break point" doesn't map onto that scoring the same
    way — so both flags are False for any point with is_tiebreak_game=True.

    Args:
        points: Point rows for one match or set, already ordered by
            (set_number, game_number, point_number) — as returned by
            queries._fetch_points.
        ad_scoring: The match's game format. In no-ad the point at 3-3
            decides the game, so it is a break point when receiving.

    Returns:
        One PointContext per input point, in the same order.
    """
    contexts = []
    player_points = 0
    opponent_points = 0
    current_game_is_serving = False
    current_key: tuple[int, int] | None = None

    for row in points:
        key = (row.set_number, row.game_number)
        if key != current_key:
            player_points = 0
            opponent_points = 0
            current_game_is_serving = row.is_serving
            current_key = key

        if row.is_tiebreak_game:
            is_break_point = False
            is_deuce_point = False
        else:
            is_deuce_point = player_points >= 3 and player_points == opponent_points
            is_break_point = (
                not current_game_is_serving
                and player_points >= 3
                and (
                    player_points - opponent_points >= 1
                    or (not ad_scoring and player_points == opponent_points)
                )
            )

        contexts.append(
            PointContext(point=row, is_break_point=is_break_point, is_deuce_point=is_deuce_point)
        )

        if row.point_won:
            player_points += 1
        else:
            opponent_points += 1

    return contexts


# --------------------------------------------------------------------------
# Who won a game: one rule for the review step, finalize, exports and stats
# --------------------------------------------------------------------------

GAME_POINTS = 4
TIEBREAK_POINTS = 7
MATCH_TIEBREAK_POINTS = 10

# How a reviewer's decision on a game reaches SQL without a schema change: a
# line on the game's last point's `notes`. Written by
# `swingvision_import.games_review.rebuild` only for a game whose points do
# not finish it by the rules, read back by stats and the raw export.
DECIDED_WON_NOTE = "[game decided in review: won]"
DECIDED_LOST_NOTE = "[game decided in review: lost]"


def game_winner_by_rules(
    wins: list[bool | None],
    *,
    tiebreak: bool = False,
    ad_scoring: bool = True,
    first_to: int | None = None,
) -> bool | None:
    """Who won a game, when its points finish it by the rules at its last point.

    The one rule every surface uses (owner's decision, 2026-12-10): a game's
    winner is what its points give when they finish it by the rules;
    otherwise only a reviewer's explicit decision names one (see
    `decided_in_notes`), never a majority or the last point.

    Args:
        wins: Each point's winner in order - True for the tracked player,
            False for the opponent, None when not known.
        tiebreak: Whether the game is a tiebreak (two clear, always).
        ad_scoring: Two clear after deuce (True) or the deciding point at
            3-3 (no-ad). A tiebreak always needs two clear.
        first_to: Points a tiebreak is played to; default seven (a match
            tiebreak is played to ten).

    Returns:
        True or False; None when a winner is not known, the points do not
        finish the game, or the game runs on past its end.
    """
    if any(won is None for won in wins):
        return None
    target = (first_to or TIEBREAK_POINTS) if tiebreak else GAME_POINTS
    mine = theirs = 0
    for index, won in enumerate(wins):
        mine += bool(won)
        theirs += not won
        two_clear = abs(mine - theirs) >= 2 or (not ad_scoring and not tiebreak)
        if max(mine, theirs) >= target and two_clear:
            return mine > theirs if index == len(wins) - 1 else None
    return None


def decided_in_notes(notes: str | None) -> bool | None:
    """A reviewer's decision on a game, read from its last point's notes.

    Args:
        notes: The point's `notes` column.

    Returns:
        True (won) or False (lost) when a decision line is present; None.
    """
    lines = (notes or "").splitlines()
    if DECIDED_WON_NOTE in lines:
        return True
    if DECIDED_LOST_NOTE in lines:
        return False
    return None


def with_decision_note(notes: str | None, won: bool | None) -> str | None:
    """A point's notes with its decision line set, replaced or removed.

    Args:
        notes: The notes as they are.
        won: True / False to record a decision; None to remove any.

    Returns:
        The notes, the decision line first when there is one; None when
        nothing is left.
    """
    kept = [
        line
        for line in (notes or "").splitlines()
        if line not in (DECIDED_WON_NOTE, DECIDED_LOST_NOTE)
    ]
    if won is not None:
        kept.insert(0, DECIDED_WON_NOTE if won else DECIDED_LOST_NOTE)
    return "\n".join(kept) or None


def game_winner(
    wins: list[bool | None],
    last_notes: str | None = None,
    *,
    tiebreak: bool = False,
    ad_scoring: bool = True,
    first_to: int | None = None,
) -> tuple[bool | None, str]:
    """A finalized game's winner and how it is known.

    Args:
        wins: Each point's winner in order (see `game_winner_by_rules`).
        last_notes: The game's last point's notes (a decision line, if any).
        tiebreak: Whether the game is a tiebreak.
        ad_scoring: The match's game format.
        first_to: Points a tiebreak is played to, when not seven.

    Returns:
        (winner, basis): basis "points" when the points finish it,
        "decision" when a reviewer decided it, else (None, "unfinished").
    """
    won = game_winner_by_rules(
        wins, tiebreak=tiebreak, ad_scoring=ad_scoring, first_to=first_to
    )
    if won is not None:
        return won, "points"
    decided = decided_in_notes(last_notes)
    if decided is not None:
        return decided, "decision"
    return None, "unfinished"
