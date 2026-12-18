"""Atomically writes a fully-reviewed MatchRecord into match/set/point.

This is where the user's core requirement is enforced in code: a match with
any unresolved review flag is rejected outright, and a match is written as
one all-or-nothing transaction, never partially.
"""

from __future__ import annotations

import sqlite3

from . import games_review
from .records import MatchRecord
from .review import retally_sets, unresolved_flags


class UnresolvedReviewError(ValueError):
    """Raised when a match still has unconfirmed SwingVision review flags.

    Attributes:
        flags: Human-readable descriptions of each unresolved point, as
            returned by review.unresolved_flags.
    """

    def __init__(self, flags: list[str]) -> None:
        """Initializes the error.

        Args:
            flags: Descriptions of each unresolved point.
        """
        super().__init__(
            "Match has unresolved review flags and cannot be loaded:\n" + "\n".join(flags)
        )
        self.flags = flags


class UnresolvedGamesError(UnresolvedReviewError):
    """Raised when a reconstruction's or tracked match's games and sets do not add up yet.

    The "Games & sets" review step (games_review.py) lists each open
    discrepancy - an unfinished game, a game served by both players, a
    set whose games do not add up to its score - and finalize refuses
    until each is resolved, exactly as it refuses an unconfirmed point.
    """

    def __init__(self, flags: list[str]) -> None:
        """Initializes the error.

        Args:
            flags: One sentence per open discrepancy.
        """
        ValueError.__init__(
            self,
            "The match's games and sets do not add up yet (resolve them in the "
            '"Games & sets" review step):\n' + "\n".join(flags),
        )
        self.flags = flags


class EmptyReconstructionError(UnresolvedReviewError):
    """Raised when an export with shots reconstructed into no points at all.

    Loading it would store a match row with no sets and no points as if
    the match had been imported - the empty result is a failed read of
    the export, not a match. Measured on a real export (2026-12-01) whose
    Shots sheet had no rally `Type` on any of its 841 rows.

    Attributes:
        flags: One sentence saying what is wrong and what to do.
    """

    def __init__(self, shot_rows: int) -> None:
        """Initializes the error.

        Args:
            shot_rows: How many Shots rows the export held.
        """
        flags = [
            f"The export has {shot_rows} shot row(s), but no point could be reconstructed "
            "from them, so there is nothing to load (the import notes say why). Re-export "
            "the match from SwingVision, or track the video with Rally AI's own tracker, "
            "and stage it again."
        ]
        ValueError.__init__(
            self, "This match has no points and cannot be loaded:\n" + "\n".join(flags)
        )
        self.flags = flags


class EmptyTrackedMatchError(UnresolvedReviewError):
    """Raised when a match tracked from video staged with no points at all.

    The tracker found no point it could read (no court, no rally, the
    camera turned): an empty result is a failed read of the video, not a
    match, so no match row is written for it. Seen on a rotated clip that
    calibrated, found no rally and staged 0 points.

    Attributes:
        flags: One sentence saying what is wrong and what to do.
    """

    def __init__(self) -> None:
        """Initializes the error."""
        flags = [
            "The tracker read no points from this video, so there is nothing to load "
            "(the import notes say why). Check the camera and the clip, then track it again."
        ]
        ValueError.__init__(
            self, "This match has no points and cannot be loaded:\n" + "\n".join(flags)
        )
        self.flags = flags


def _point_count(record: MatchRecord) -> int:
    """How many points a record holds across all its sets.

    Args:
        record: The match being loaded.

    Returns:
        The total number of staged points.
    """
    return sum(len(set_record.points) for set_record in record.sets)


def _already_loaded(
    cursor: sqlite3.Cursor, record: MatchRecord, claimed_elsewhere: frozenset[int]
) -> bool:
    """Checks whether this staged match is already in the database.

    A record that remembers loading (loaded_match_id) is loaded. Otherwise
    a match row with the same date and opponent counts - unless another
    staged file has already claimed that row as its own: two different
    matches can share a date and an opponent, and the second must not be
    refused for the first one's row.

    Args:
        cursor: An open cursor on the target database.
        record: The match to check for.
        claimed_elsewhere: match_ids other staged files say they became.

    Returns:
        True if this match is already loaded.
    """
    if record.loaded_match_id is not None:
        return True
    cursor.execute(
        "SELECT match_id FROM match WHERE date = ? AND opponent = ?",
        (record.date, record.opponent),
    )
    return any(row[0] not in claimed_elsewhere for row in cursor.fetchall())


def is_loaded(
    connection: sqlite3.Connection, record: MatchRecord, claimed_elsewhere: frozenset[int]
) -> bool:
    """Whether finalize_and_load would refuse this record as already loaded.

    The same rule, for callers that only ask (the staged-match list), so a
    file finalized before loaded_match_id existed is not offered for a
    review whose Finalize would then be refused.

    Args:
        connection: An open connection to the database.
        record: The staged match.
        claimed_elsewhere: match_ids other staged files say they became.

    Returns:
        True if the match is already in the database.
    """
    return _already_loaded(connection.cursor(), record, claimed_elsewhere)


def finalize_and_load(
    connection: sqlite3.Connection,
    record: MatchRecord,
    *,
    claimed_elsewhere: frozenset[int] = frozenset(),
) -> int:
    """Writes a fully-reviewed match into match/set/point as one transaction.

    Refuses to write anything — not even a partial match — if any point
    still has an unresolved review flag, or if this match is already
    loaded.

    Args:
        connection: An open SQLite connection with the schema applied.
        record: The match to load. Every point's needs_review must be
            False.
        claimed_elsewhere: match_ids that other staged files became (see
            review.claimed_match_ids), so a same-day, same-opponent match
            is not mistaken for this one.

    Returns:
        The newly inserted match's match_id.

    Raises:
        EmptyReconstructionError: If a Shots reconstruction has no points
            although its export had shot rows (record.source_shot_count).
        EmptyTrackedMatchError: If a match tracked from video has no
            points at all.
        UnresolvedReviewError: If any point still has needs_review=True.
        UnresolvedGamesError: If a reconstruction's or tracked match's
            games and sets still have an open discrepancy
            (games_review.unresolved).
        ValueError: If this match is already loaded (see _already_loaded).
        sqlite3.IntegrityError: If a value violates the schema's
            constraints (e.g. an invalid point_end_type); the whole
            transaction is rolled back first.
    """
    if record.source_shot_count and not _point_count(record):
        raise EmptyReconstructionError(record.source_shot_count)
    if record.tracking and not _point_count(record):
        raise EmptyTrackedMatchError()
    flags = unresolved_flags(record)
    if flags:
        raise UnresolvedReviewError(flags)
    open_games = games_review.unresolved(record)
    if open_games:
        raise UnresolvedGamesError(open_games)
    # Games, sets and tallies were built from the guesses; rebuild them
    # from the reviewed winners (see review.retally_sets).
    retally_sets(record)
    numbers = [set_record.set_number for set_record in record.sets]
    if len(numbers) > 3 or any(not 1 <= number <= 3 for number in numbers):
        # A clear refusal instead of the schema's raw CHECK failure: a
        # match has at most three sets here, so the replay has drifted.
        raise ValueError(
            f"This match comes out as {len(numbers)} set(s) ({numbers}) once its reviewed "
            "points are counted; at most 3 can be stored. The game and set boundaries "
            "need a person's look before it can be loaded."
        )
    for set_record in record.sets:
        match_tiebreak = bool(set_record.points) and all(
            point.is_tiebreak_game for point in set_record.points
        )
        games = max(
            len({point.game_number for point in set_record.points}),
            set_record.games_won + set_record.games_lost,
        )
        if not match_tiebreak and games > 13:
            # No set has more than 13 games (7-6). More means sets were
            # never split - a tracked match with no final score entered and
            # no tiebreak to mark where one set ended.
            raise ValueError(
                f"Set {set_record.set_number} has {games} games; no set has more than 13. "
                "Where its sets end is not known - enter the final score and stage it "
                "again so they can be found."
            )

    cursor = connection.cursor()
    if _already_loaded(cursor, record, frozenset(claimed_elsewhere)):
        raise ValueError(f"Match on {record.date} vs {record.opponent} is already loaded.")

    try:
        cursor.execute(
            """
            INSERT INTO match (date, opponent, result, match_type, location,
                                energy_rating, mental_rating, pros, cons, notes,
                                ad_scoring)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.date,
                record.opponent,
                record.result,
                record.match_type,
                record.location,
                record.energy_rating,
                record.mental_rating,
                record.pros,
                record.cons,
                record.notes,
                games_review.ad_scoring(record),
            ),
        )
        match_id = cursor.lastrowid

        for set_record in record.sets:
            cursor.execute(
                """
                INSERT INTO "set" (match_id, set_number, games_won, games_lost, is_tiebreak_set)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    match_id,
                    set_record.set_number,
                    set_record.games_won,
                    set_record.games_lost,
                    set_record.is_tiebreak_set,
                ),
            )
            set_id = cursor.lastrowid

            for point in set_record.points:
                cursor.execute(
                    """
                    INSERT INTO point (set_id, game_number, point_number, is_serving,
                                        first_serve_in, second_serve_in, point_won,
                                        point_end_type, net_approach,
                                        is_tiebreak_game, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        set_id,
                        point.game_number,
                        point.point_number,
                        point.is_serving,
                        point.first_serve_in,
                        point.second_serve_in,
                        point.point_won,
                        point.point_end_type,
                        point.net_approach,
                        point.is_tiebreak_game,
                        point.notes,
                    ),
                )
    except Exception:
        connection.rollback()
        raise
    else:
        connection.commit()
        return match_id
