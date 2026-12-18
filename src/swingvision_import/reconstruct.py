"""Reconstructs point-level records from SwingVision's Shots sheet.

Used when the Points/Games sheets are empty — confirmed the case for two
real (non-Pro) exports: SwingVision's point-outcome rollup requires Pro,
but shot-level AI tracking doesn't.

Every point this produces gets `needs_review=True`, always — not just the
ambiguous winner/unforced_error/forced_error subset the direct-parse
transform.py path flags. This is a heuristic *we* invented from raw shot
geometry, not even SwingVision's own (already-distrusted) point classifier,
so it's held to at least the same bar. That's not just caution: the real
Shots data has at least one confirmed case of a `second_serve` shot marked
`Result='Out'` (i.e. a double fault) immediately followed by a
`second_return` shot in the same point, which shouldn't happen if the serve
actually faulted — ace/double-fault detection here uses the serve shot's
own Result as authoritative regardless of what follows, and that ambiguity
is exactly why nothing from this module is ever trusted un-reviewed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

from .raw import RawShotRow
from .records import PointRecord, SetRecord

logger = logging.getLogger(__name__)

_SERVE_TYPES = frozenset({"first_serve", "second_serve"})
_NET_STROKES = frozenset({"Volley", "Forehand Volley", "Backhand Volley", "Overhead"})

# Every real Shots `Type` value that represents an actual rally shot. A point
# whose shots are all outside this set (Type == "none", e.g. a Stroke=="Feed"
# ball sent across between points) isn't part of live play at all - confirmed
# against real data: e.g. one point is exactly "host feeds the ball in,
# opponent nets a backhand," not a served point. Excluding these is different
# from a gap (zero shots): these points have shots, they're just not tennis.
_RALLY_SHOT_TYPES = frozenset(
    {
        "first_serve",
        "second_serve",
        "first_return",
        "second_return",
        "serve_plus_one",
        "return_plus_one",
        "in_play",
    }
)


@dataclass(frozen=True)
class ReconstructedPoint:
    """One point's derived facts, before game/set boundaries are assigned.

    Attributes:
        point_number: The original match-wide point counter from the Shots
            sheet — not the final per-game point_number,
            assign_game_set_boundaries renumbers that.
        is_serving: Whether the tracked (host) player served this point.
        point_won: Whether the tracked player won this point; None when
            the shot that ended it has no recorded result.
        first_serve_in: Whether the first serve landed in, if a
            first_serve shot exists in this point.
        second_serve_in: Whether the second serve landed in, if a
            second_serve shot exists; None if there wasn't one.
        point_end_type: A coarse point-outcome bucket — see
            _coarse_end_type.
        net_approach: Whether the tracked player hit a Volley/Overhead
            shot in this point.
    """

    point_number: int
    is_serving: bool
    point_won: bool | None
    first_serve_in: bool | None
    second_serve_in: bool | None
    point_end_type: str | None
    net_approach: bool


def group_shots_by_point(shots: list[RawShotRow]) -> dict[int, list[RawShotRow]]:
    """Groups shots by point number, sorted by shot number within each point.

    Args:
        shots: All shot rows for a match (or video-segment export).

    Returns:
        point_number -> its shots, ordered by shot_number.
    """
    grouped: dict[int, list[RawShotRow]] = {}
    for shot in shots:
        grouped.setdefault(shot.point_number, []).append(shot)
    for point_shots in grouped.values():
        point_shots.sort(key=lambda s: s.shot_number)
    return grouped


def merge_shots(shots_by_file: list[list[RawShotRow]]) -> list[RawShotRow]:
    """Concatenates multiple exports' Shots rows into one continuous sequence.

    For a match whose recording was interrupted and split into multiple
    SwingVision exports — each file's own `Point` counter restarts from 1,
    so simply concatenating the raw rows would collide. Each file's
    point_number is shifted to continue right after the previous file's
    highest point_number, so the combined sequence can be reconstructed as
    one continuous match (one Set 1 spanning a file boundary, rather than
    two independent, incorrectly-scored partial reconstructions).

    This assumes files are given in play order and that no points were
    lost exactly at a file boundary — there's no shot data to detect a gap
    there, so none is fabricated; if the recording actually skipped a
    point at the cut, this can't tell.

    Args:
        shots_by_file: Each file's raw Shots rows, in play order (file 0
            played before file 1, etc.).

    Returns:
        One flat list with globally-unique, increasing point numbers.
    """
    merged: list[RawShotRow] = []
    offset = 0
    for part, shots in enumerate(shots_by_file):
        # source_part records which file - and so which recording - each
        # shot's video_time is relative to.
        merged.extend(
            replace(shot, point_number=shot.point_number + offset, source_part=part)
            for shot in shots
        )
        file_max = max((shot.point_number for shot in shots), default=0)
        offset += file_max
    return merged


def _coarse_end_type(
    *,
    is_serving: bool,
    point_won: bool,
    shot_count: int,
    live_serve: RawShotRow | None,
    double_fault: bool,
) -> str:
    """Buckets a point into one of the point table's allowed end types.

    Best-guess only — every caller of reconstruct_point keeps
    needs_review=True regardless of which bucket this returns.

    Args:
        is_serving: Whether the tracked player served this point.
        point_won: Whether the tracked player won this point.
        shot_count: Total shots recorded for this point.
        live_serve: The serve the point was actually played from - its
            last serve shot, if any.
        double_fault: Whether the point ended on a missed second serve
            (see reconstruct_point), whoever was serving.

    Returns:
        One of the point table's allowed point_end_type values.
    """
    if is_serving:
        if shot_count == 1 and live_serve is not None and live_serve.result == "In":
            return "ace"
        if double_fault:
            return "double_fault"
        return "winner" if point_won else "unforced_error"
    # Not serving: if the point ended at the return itself (server's serve +
    # our return, nothing else), "return_*" is the accurate term. If the
    # rally continued past the return, a later shot ending it is a regular
    # winner/error, not specifically a "return" outcome.
    if shot_count <= 2:
        return "return_winner" if point_won else "return_error"
    return "winner" if point_won else "unforced_error"


def is_second_serve_attempt(
    previous: list[RawShotRow], current: list[RawShotRow], *, trust_labels: bool = False
) -> bool:
    """Whether `current` is the second serve of the point `previous` began.

    SwingVision's `Point` counter restarts at every serve *attempt*, so a
    first-serve fault and the second serve that follows arrive as two
    separate "points". Measured on a real export: scoring the fault as its
    own point added 42 phantom points to a 132-point match.

    The serve's own `first_serve`/`second_serve` label is not enough to
    tell them apart - in that export 17 fault-then-second-serve pairs were
    both labelled `first_serve`. The serving side is: a server only serves
    twice running from the same side when the first serve was a fault. The
    label is used only when the side is not recorded.

    Args:
        previous: The preceding serve attempt's shots, in order.
        current: This serve attempt's shots, in order.
        trust_labels: Off for a SwingVision export (everything above).
            On for rows whose producer has already decided which
            attempts are second serves and labelled exactly those
            `second_serve` - the independent tracker: the label alone
            then decides, so the two can never disagree about which
            attempts are points.

    Returns:
        True if both attempts are the same server's, from the same export,
        struck from the same serving side, and the first serve either did
        not land in or is followed by a serve SwingVision itself labelled
        `second_serve`. When a side is missing, the label and a first
        serve that did not land in are both required. With
        `trust_labels`: True exactly when the same server's next serve
        is labelled `second_serve`.
    """
    first = next((s for s in previous if s.shot_type in _SERVE_TYPES), None)
    second = next((s for s in current if s.shot_type in _SERVE_TYPES), None)
    if first is None or second is None:
        return False
    if first.player != second.player or first.source_part != second.source_part:
        return False
    if trust_labels:
        return second.shot_type == "second_serve"
    labelled = first.shot_type == "first_serve" and second.shot_type == "second_serve"
    if first.hit_zone and second.hit_zone:
        # SwingVision calling the next serve a second serve outweighs its
        # own "In" on the first: both cannot be right, and the side agrees.
        return first.hit_zone == second.hit_zone and (first.result != "In" or labelled)
    return labelled and first.result != "In"


def reconstruct_point(
    point_number: int,
    shots: list[RawShotRow],
    host_name: str,
    *,
    faulted_serve: RawShotRow | None = None,
    unknown_result_loses: bool = False,
) -> ReconstructedPoint | None:
    """Derives one point's facts from its shot sequence.

    Args:
        point_number: The match-wide point number these shots belong to.
        shots: This point's shots, ordered by shot_number. Empty means a
            gap (SwingVision tracked no shots at all for this point
            number) — the caller should skip and report it, never
            fabricate one.
        host_name: The tracked player's display name, from Settings, used
            to tell which side hit each shot (Shots' own Player column is
            a display name, not a "host"/"guest" token like Sets/Games/
            Points use).
        faulted_serve: The first-serve fault that preceded these shots
            under its own point number (see is_second_serve_attempt), if
            any. When given, the serve in `shots` is this point's second
            serve whatever its own label says.
        unknown_result_loses: Off (SwingVision exports): a last shot with
            no In/Out/Net result leaves the winner unknown. On (the
            independent tracker): such a shot lost the point - the tracker
            writes no result for a loss whose net-or-long it did not see,
            and stages winners only from its own calls.

    Returns:
        The reconstructed point, or None if `shots` is empty (a gap).
    """
    if not shots:
        return None

    serve_shot = next((s for s in shots if s.shot_type in _SERVE_TYPES), None)
    is_serving = serve_shot is not None and serve_shot.player == host_name

    if faulted_serve is not None:
        first_serve_shot: RawShotRow | None = faulted_serve
        second_serve_shot = serve_shot
    else:
        first_serve_shot = next((s for s in shots if s.shot_type == "first_serve"), None)
        second_serve_shot = next((s for s in shots if s.shot_type == "second_serve"), None)
    # What the players did next outranks a serve's own Result cell, both
    # ways. A serve that was followed by a second serve was a fault. And a
    # serve its server went on to hit another shot behind was in: nobody
    # plays on from their own fault. Seen on a real export - a serve marked
    # "Out" with a five-shot rally after it, which read as a double fault
    # the server then won.
    serve_positions = [i for i, s in enumerate(shots) if s.shot_type in _SERVE_TYPES]
    live_serve = shots[serve_positions[-1]] if serve_positions else None
    played_on = live_serve is not None and any(
        s.player == live_serve.player for s in shots[serve_positions[-1] + 1 :]
    )

    def _landed_in(serve: RawShotRow | None) -> bool | None:
        if serve is None:
            return None
        return serve.result == "In" or (serve is live_serve and played_on)

    if faulted_serve is not None or (
        first_serve_shot is not None and second_serve_shot is not None
    ):
        # A first serve followed by a second serve was a fault, whatever its
        # own Result cell says - inside one point group as across two.
        first_serve_in = False
    else:
        first_serve_in = _landed_in(first_serve_shot)
    second_serve_in = _landed_in(second_serve_shot)
    double_fault = second_serve_shot is not None and second_serve_in is False

    last_shot = shots[-1]
    last_shot_by_host = last_shot.player == host_name
    point_won: bool | None
    if double_fault:
        # The point was over at the serve; a return swatted back off a
        # fault is not a shot that decided anything.
        point_won = not is_serving
    elif last_shot.result == "In":
        # A shot that lands 'In' with no reply ends the point for its
        # hitter (a winner).
        point_won = last_shot_by_host
    elif last_shot.result in ("Out", "Net") or unknown_result_loses:
        point_won = not last_shot_by_host
    else:
        # No result recorded for the shot that ended it: who won is not
        # known, and is left for a person rather than charged to the hitter.
        point_won = None

    point_end_type = (
        None
        if point_won is None
        else _coarse_end_type(
            is_serving=is_serving,
            point_won=point_won,
            shot_count=len(shots),
            live_serve=live_serve,
            double_fault=double_fault,
        )
    )

    net_approach = any(s.player == host_name and s.stroke in _NET_STROKES for s in shots)

    return ReconstructedPoint(
        point_number=point_number,
        is_serving=is_serving,
        point_won=point_won,
        first_serve_in=first_serve_in,
        second_serve_in=second_serve_in,
        point_end_type=point_end_type,
        net_approach=net_approach,
    )


def _to_point_record(
    point: ReconstructedPoint, game_number: int, point_number: int, is_tiebreak_game: bool
) -> PointRecord:
    """Converts a ReconstructedPoint into a staging PointRecord.

    Args:
        point: The reconstructed point.
        game_number: Its assigned game number within the set.
        point_number: Its assigned point number within the game (not the
            original match-wide counter).
        is_tiebreak_game: Whether this point was played in a 6-6 tiebreak
            game.

    Returns:
        A PointRecord with needs_review=True, always.
    """
    return PointRecord(
        game_number=game_number,
        point_number=point_number,
        is_serving=point.is_serving,
        point_won=point.point_won,
        point_end_type=point.point_end_type,
        first_serve_in=point.first_serve_in,
        second_serve_in=point.second_serve_in,
        net_approach=point.net_approach,
        is_tiebreak_game=is_tiebreak_game,
        needs_review=True,
        source_point_number=point.point_number,
    )


def assign_game_set_boundaries(
    points: list[ReconstructedPoint], *, ad_scoring: bool = True
) -> list[SetRecord]:
    """Forward-simulates standard scoring to assign game/set boundaries.

    SwingVision's Shots sheet carries no usable Game/Set columns (always
    0), so there's no rollup to read boundaries from — this replays the
    point sequence under standard tennis rules instead. A match that ends
    mid-game or mid-set (e.g. an interrupted recording) simply produces a
    trailing partial game/set with however many points it actually got,
    rather than requiring the sequence to end on a clean boundary.

    Args:
        points: Reconstructed points in original play order (gaps already
            excluded by the caller).
        ad_scoring: True for standard advantage scoring (a game must be
            won by 2 clear points from 3-3); False for no-ad, sudden-point
            scoring (first to 4 wins outright even at 3-3).

    Returns:
        SetRecords with their points' game_number/point_number assigned,
        and games_won/games_lost tallied from this simulation — which may
        differ from SwingVision's own (Pro-only, and in the real match
        this was built against, confirmed wrong) Sets-sheet summary.
    """
    sets: list[SetRecord] = []
    set_number = 1
    game_number = 1
    point_in_game = 0
    host_points, guest_points = 0, 0
    host_games, guest_games = 0, 0
    current_set_points: list[PointRecord] = []

    def _is_tiebreak_game() -> bool:
        return host_games == 6 and guest_games == 6

    def _game_won() -> bool | None:
        """Returns True/False if the current game just ended, else None."""
        if _is_tiebreak_game():
            leader, margin = max(host_points, guest_points), abs(host_points - guest_points)
            if leader >= 7 and margin >= 2:
                return host_points > guest_points
            return None
        if ad_scoring:
            leader, margin = max(host_points, guest_points), abs(host_points - guest_points)
            if leader >= 4 and margin >= 2:
                return host_points > guest_points
            return None
        if max(host_points, guest_points) >= 4:
            return host_points > guest_points
        return None

    for point in points:
        point_in_game += 1
        # host_games/guest_games only change at a game boundary (below), so
        # this is stable and correct for every point within the same game.
        current_game_is_tiebreak = _is_tiebreak_game()
        current_set_points.append(
            _to_point_record(point, game_number, point_in_game, current_game_is_tiebreak)
        )
        if point.point_won is None:
            # Not known: counted for nobody rather than guessed (the
            # structure is replayed again from the reviewed winner at
            # finalize - see review.retally_sets).
            continue
        if point.point_won:
            host_points += 1
        else:
            guest_points += 1

        host_won_game = _game_won()
        if host_won_game is None:
            continue

        # Capture before mutating host_games/guest_games below: whether the
        # game that just ended *was* the 6-6 tiebreak, for the set record.
        was_tiebreak = current_game_is_tiebreak
        if host_won_game:
            host_games += 1
        else:
            guest_games += 1
        game_number += 1
        point_in_game = 0
        host_points, guest_points = 0, 0

        set_margin = abs(host_games - guest_games)
        set_leader = max(host_games, guest_games)
        set_over = (set_leader >= 6 and set_margin >= 2) or set_leader == 7
        if set_over:
            sets.append(
                SetRecord(
                    set_number=set_number,
                    games_won=host_games,
                    games_lost=guest_games,
                    is_tiebreak_set=was_tiebreak,
                    points=current_set_points,
                )
            )
            set_number += 1
            game_number = 1
            host_games, guest_games = 0, 0
            current_set_points = []

    if current_set_points:
        sets.append(
            SetRecord(
                set_number=set_number,
                games_won=host_games,
                games_lost=guest_games,
                is_tiebreak_set=False,
                points=current_set_points,
            )
        )

    return sets


_MIN_GAME_POINTS = 4
_TIEBREAK_TURN_POINTS = 2
_TIEBREAK_TURN_SEEN = 3
_TIEBREAK_MIN_TURNS = 3
_TIEBREAK_MIN_POINTS = 7
_GAMES_BEFORE_TIEBREAK = 12


def _run_end(points: list[ReconstructedPoint], start: int) -> int:
    """Index just past the run of points with one server that begins at `start`."""
    end = start
    while end < len(points) and points[end].is_serving == points[start].is_serving:
        end += 1
    return end


def _host_won_game(points: list[ReconstructedPoint]) -> bool:
    """Who won a game, from its points: whoever won more of them.

    A game's winner has at least two points more than the loser, so a
    count survives a wrongly-read point where replaying the score would
    not. On a tie (only possible when points were misread) the last
    point decides, as it does in a real game.
    """
    host = sum(bool(point.point_won) for point in points)
    guest = len(points) - host
    return host > guest or (host == guest and bool(points[-1].point_won))


def _tiebreak_end(points: list[ReconstructedPoint], start: int) -> int | None:
    """Index just past a tiebreak beginning at `start`; None when none begins there.

    In a tiebreak the serve changes after the first point and every two
    points after that, so it shows as short turns of serve - at least
    three of them, seven points or more - where a game is one turn of
    four points at least. A turn of three is allowed for: one stray
    point is common in tracked data. It is asked for only after twelve
    games of a set (see `assign_boundaries_by_server`), so it rests on
    the count of games, never on who won them.

    It ends where a longer turn begins - the next set's first game.
    That game's server can be the player whose tiebreak turn was still
    open (the tiebreak then has an odd number of points so far); only
    then is the score asked how many of the new turn's first points
    still belonged to the tiebreak. The seven-point minimum is checked
    after that: a 7-0 tiebreak's last turn (points six and seven) is
    served by the player who opens the next set, so only five of its
    points stand apart, and the score is what shows the run's first two
    points finish it.
    """
    end, turns = start, 0
    while end < len(points):
        turn = _run_end(points, end)
        if turn - end > _TIEBREAK_TURN_SEEN:
            break
        end, turns = turn, turns + 1
    if turns < _TIEBREAK_MIN_TURNS:
        return None
    if end < len(points) and (end - start) % 2 == 1:
        for extra in range(_TIEBREAK_TURN_POINTS + 1):
            played = points[start : end + extra]
            host = sum(bool(point.point_won) for point in played)
            guest = len(played) - host
            if max(host, guest) >= 7 and abs(host - guest) >= 2:
                return end + extra
    if end - start < _TIEBREAK_MIN_POINTS:
        return None
    return end


def _game_end(points: list[ReconstructedPoint], start: int, twelfth: bool) -> int:
    """Index just past the game that begins at `start`.

    A game ends where the server changes. One point by the other server
    with this server's points on both sides of it cannot be a game: it
    is a misread server (or a stray ball taken for a point) and stays
    inside the game - unless this is a set's twelfth game and a
    tiebreak, whose first turn is exactly one point, begins there.
    """
    end = _run_end(points, start)
    while end < len(points):
        stray = _run_end(points, end)
        if stray - end > 1 or stray == len(points):
            break
        if twelfth and _tiebreak_end(points, end) is not None:
            break
        end = _run_end(points, stray)
    return end


def _tiebreak_follows(points: list[ReconstructedPoint], start: int) -> bool:
    """Whether the set beginning at `start` runs twelve games into a tiebreak."""
    for played in range(_GAMES_BEFORE_TIEBREAK):
        if start >= len(points):
            return False
        start = _game_end(points, start, played == _GAMES_BEFORE_TIEBREAK - 1)
    return _tiebreak_end(points, start) is not None


def assign_boundaries_by_server(points: list[ReconstructedPoint]) -> list[SetRecord]:
    """Assigns game and set boundaries from who served, not from who won.

    The server changes when a game ends and at no other time (outside a
    tiebreak), so a change of server *is* a game boundary - seen
    directly, where `assign_game_set_boundaries` infers it by replaying
    every point's winner and lets one wrong winner shift every boundary
    after it. Measured on the 2026-08-21 export, whose real score is
    7-6 (7-2), 6-2: server changes give 12 games, a tiebreak and 8
    games; replaying the winners gives 7-5, 6-2 and four points over.

    A set that runs twelve games into a tiebreak (`_tiebreak_follows`)
    is 7-6 to whoever won the tiebreak, whatever its games' winners
    were read as. Any other set ends as the rules say - six games with
    two clear, or 7-5 - with each game going to whoever won more of its
    points (`_host_won_game`). **That part still rests on who won each
    point**: the boundaries are seen, the tally is only as good as the
    winners.

    Args:
        points: Reconstructed points in play order.

    Returns:
        SetRecords as `assign_game_set_boundaries` builds them. A match
        that stops mid-game or mid-set leaves a trailing partial one.
    """
    sets: list[SetRecord] = []
    current: list[PointRecord] = []
    set_number = game_number = 1
    host_games = guest_games = 0
    start = 0
    to_tiebreak = _tiebreak_follows(points, 0)
    while start < len(points):
        tiebreak = to_tiebreak and game_number == _GAMES_BEFORE_TIEBREAK + 1
        if tiebreak:
            end = _tiebreak_end(points, start)
        else:
            twelfth = to_tiebreak and game_number == _GAMES_BEFORE_TIEBREAK
            end = _game_end(points, start, twelfth)
        game = points[start:end]
        current.extend(
            _to_point_record(point, game_number, number, tiebreak)
            for number, point in enumerate(game, start=1)
        )
        start = end
        host_won = _host_won_game(game)
        if tiebreak:
            host_games, guest_games = (7, 6) if host_won else (6, 7)
        elif end == len(points) and not _game_complete(game):
            break
        else:
            host_games += host_won
            guest_games += not host_won
        game_number += 1
        leader, margin = max(host_games, guest_games), abs(host_games - guest_games)
        if tiebreak or (not to_tiebreak and ((leader >= 6 and margin >= 2) or leader == 7)):
            sets.append(SetRecord(set_number, host_games, guest_games, tiebreak, current))
            set_number += 1
            game_number = 1
            host_games = guest_games = 0
            current = []
            to_tiebreak = _tiebreak_follows(points, start)
    if current:
        sets.append(SetRecord(set_number, host_games, guest_games, False, current))
    return sets


def _game_complete(points: list[ReconstructedPoint]) -> bool:
    """Whether the match's last game was played out, by its own score."""
    host = sum(bool(point.point_won) for point in points)
    guest = len(points) - host
    return max(host, guest) >= _MIN_GAME_POINTS and abs(host - guest) >= 2


@dataclass(frozen=True)
class ReconstructionResult:
    """The full output of reconstructing a match from its Shots sheet.

    Attributes:
        sets: The reconstructed sets, with game/set boundaries assigned.
        skipped_points: Match-wide point numbers with zero shots at all —
            a true gap (a recording dropout), never fabricated.
        excluded_points: Match-wide point numbers that had shots, but none
            of them were a rally-type shot (Type != "none") — e.g. a
            Stroke=="Feed" ball sent across between points. Not part of
            live play, so excluded rather than counted as a real point;
            distinct from skipped_points because these aren't a data gap,
            they're correctly-tracked non-match activity.
        points: The reconstructed points themselves, pre-boundary-
            assignment (still carrying their original match-wide
            point_number) — kept here so build_shot_pattern_summary can be
            called against them without re-deriving anything.
        merged_fault_points: Match-wide point numbers that were a
            first-serve fault and were folded into the point that
            followed (its second serve) rather than scored as points of
            their own. Reported, like the two lists above, so the count
            of points never changes silently.
        folded_across_gaps: Empty point numbers (also in skipped_points)
            that a fault was folded across into its second serve, because
            both serves were from the same side and close together (see
            `_folds_across_gap`): taken as numbers SwingVision skipped,
            not as lost points.
        empty_number_context: What the sheet shows around each empty
            point number (`describe_empty_numbers`), never a cause:
            `fault_then_second_serve` (= folded_across_gaps),
            `between_alternating_serves`, `before_server_change`,
            `undetermined`. Every number in skipped_points is in exactly
            one list.
        shot_rows: How many Shots rows the reconstruction was given.
        rally_typed_shots: How many of them carry a rally-type `Type`
            (`_RALLY_SHOT_TYPES`). Every point is built from these, so
            when the export has shots but none of them is typed, nothing
            can be reconstructed - see `no_rally_types`.
    """

    sets: list[SetRecord]
    skipped_points: list[int]
    excluded_points: list[int]
    points: list[ReconstructedPoint]
    merged_fault_points: list[int] = field(default_factory=list)
    folded_across_gaps: list[int] = field(default_factory=list)
    empty_number_context: dict[str, list[int]] = field(default_factory=dict)
    shot_rows: int = 0
    rally_typed_shots: int = 0

    @property
    def no_rally_types(self) -> bool:
        """Whether the export has shots but not one carries a rally `Type`.

        Measured on a real export (2026-12-01): all 841 Shots rows had
        `Type` "none", so every point number was dropped as if it were a
        fed ball and the match came out empty. That is a missing column,
        not non-match activity, and is reported as such.

        Returns:
            True when shot_rows > 0 and rally_typed_shots == 0.
        """
        return self.shot_rows > 0 and self.rally_typed_shots == 0


# The longest a fault and its second serve may be apart, start to start,
# for the fold to reach across an empty point number. On the 2026-08-21
# export a fault and its second serve are 5.6-20.8 s apart; the two folds
# across an empty number (#91 -> #93, #128 -> #130) are 16.6 s each, and
# the footage shows no point was played in between (2066 s and 3104 s).
GAP_FOLD_SECONDS = 25.0


def _folds_across_gap(
    previous: list[RawShotRow], current: list[RawShotRow], max_seconds: float
) -> bool:
    """Whether a fault may fold into the next serve across an empty number.

    An empty point number between them is either a point the recording
    lost or a number SwingVision skipped. A lost point would put the next
    serve on the other side (or, after two lost points, much later), so
    the fold is kept only when both serves were struck from the same
    recorded side and close together in time. Without a side or a time on
    either serve, nothing shows that no point was lost, and the fault
    stays a point of its own.

    Args:
        previous: The fault's attempt.
        current: The attempt after the empty number(s).
        max_seconds: The longest gap, serve to serve, that still folds.

    Returns:
        True when the two serves share a recorded side and are at most
        `max_seconds` apart.
    """
    first = next((s for s in previous if s.shot_type in _SERVE_TYPES), None)
    second = next((s for s in current if s.shot_type in _SERVE_TYPES), None)
    if first is None or second is None:
        return False
    if not (first.hit_zone and second.hit_zone) or first.hit_zone != second.hit_zone:
        return False
    if first.video_time is None or second.video_time is None:
        return False
    return 0 <= second.video_time - first.video_time <= max_seconds


def describe_empty_numbers(
    grouped: dict[int, list[RawShotRow]], skipped: list[int], folded: list[int]
) -> dict[str, list[int]]:
    """Says what the sheet shows around each empty point number - not why it is empty.

    An empty number may be a point the recording lost or a number
    SwingVision skipped; the export does not say which, and a cause was
    once asserted ("likely a recording gap") that the sheet does not
    support. What the sheet can show is the serving order around it.
    Measured on the 2026-08-21 export: 35 of 49 empty numbers were single
    numbers between two serves by one server from alternating sides,
    spaced like consecutive points (consecutive points there were a median
    27.6 s apart) - exactly where the next point's serve falls had nothing
    been lost, so the serving order shows no point missing there.

    Args:
        grouped: Point number -> its shots (group_shots_by_point).
        skipped: The empty numbers, ascending.
        folded: Empty numbers a fault was folded across.

    Returns:
        Each empty number in exactly one list:
        `fault_then_second_serve` - a fault was folded across it into its
        second serve; `between_alternating_serves` - a single empty number
        between two serves by the same server from different recorded
        sides, the first of them in; `before_server_change` - the next serve is the other
        player's, where the serving order cannot show whether a point is
        missing; `undetermined` - anything else (a side not recorded, the
        same side again, a run of empty numbers between one server's
        serves).
    """
    context: dict[str, list[int]] = {
        "fault_then_second_serve": [],
        "between_alternating_serves": [],
        "before_server_change": [],
        "undetermined": [],
    }
    folded_set = set(folded)
    runs: list[list[int]] = []
    for number in skipped:
        if runs and runs[-1][-1] == number - 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    for run in runs:
        rest = [n for n in run if n not in folded_set]
        context["fault_then_second_serve"].extend(n for n in run if n in folded_set)
        if not rest:
            continue
        before = grouped.get(run[0] - 1, [])
        after = grouped.get(run[-1] + 1, [])
        first = next((s for s in before if s.shot_type in _SERVE_TYPES), None)
        second = next((s for s in after if s.shot_type in _SERVE_TYPES), None)
        if first is not None and second is not None and first.player != second.player:
            key = "before_server_change"
        elif (
            len(run) == 1
            and first is not None
            and second is not None
            # After a serve that was not in, the other side next is not
            # the plain pattern of two points.
            and first.result == "In"
            and first.hit_zone
            and second.hit_zone
            and first.hit_zone != second.hit_zone
        ):
            key = "between_alternating_serves"
        else:
            key = "undetermined"
        context[key].extend(rest)
    return context


def _has_rally_shot(shots: list[RawShotRow]) -> bool:
    """Whether at least one shot in a point is an actual rally-type shot.

    Args:
        shots: A single point's shots.

    Returns:
        True if any shot's type is in _RALLY_SHOT_TYPES.
    """
    return any(s.shot_type in _RALLY_SHOT_TYPES for s in shots)


def reconstruct_all(
    shots: list[RawShotRow],
    host_name: str,
    *,
    ad_scoring: bool = True,
    fold_chains: bool = False,
    boundaries: str = "score",
    trust_serve_labels: bool = False,
    unknown_result_loses: bool = False,
    gap_fold_seconds: float = GAP_FOLD_SECONDS,
) -> ReconstructionResult:
    """Full pipeline: Shots rows -> SetRecords, for use when Points is empty.

    Args:
        shots: All rows from the Shots sheet.
        host_name: The tracked player's display name, from Settings.
        ad_scoring: Passed through to assign_game_set_boundaries.
        fold_chains: Whether a point may fold more than one earlier serve
            attempt. Off (today's behaviour for SwingVision exports): a
            fault folds into the attempt after it, and that point is then
            closed. On (what the independent tracker passes): a third
            attempt by the same server from the same side folds as well -
            a let replayed after a fault, or a fault after a let, is
            still one point. Seen on the 2026-08-21 footage twice: three
            serves running from the same side with the receiver standing
            in the same half throughout, which the export scores as two
            points.
        boundaries: "score" (today's behaviour for SwingVision exports)
            replays every point's winner to find where games and sets
            end (`assign_game_set_boundaries`); "serve" takes a change of
            server for a game boundary (`assign_boundaries_by_server`),
            which the independent tracker passes.
        trust_serve_labels: Off (today's behaviour for SwingVision
            exports, whose labels are not reliable). On, an attempt is
            folded into the next exactly when that next serve is
            labelled `second_serve` (`is_second_serve_attempt`'s
            `trust_labels`) - what the independent tracker passes, since
            it labels second serves itself.
        unknown_result_loses: See reconstruct_point; the tracker passes
            True.
        gap_fold_seconds: How far apart a fault and the next serve may
            be for the fold to reach across an empty point number (see
            `_folds_across_gap`).

    Raises:
        ValueError: If `boundaries` is neither.

    Returns:
        A ReconstructionResult with the reconstructed sets plus the
        skipped (gap) and excluded (non-match) point numbers, both
        reported rather than silently dropped or fabricated.
    """
    grouped = group_shots_by_point(shots)
    points: list[ReconstructedPoint] = []
    skipped: list[int] = []
    excluded: list[int] = []
    merged_faults: list[int] = []
    # The previous serve attempt, held back one step: it only becomes a
    # point once the next attempt turns out not to be its second serve.
    pending: tuple[int, list[RawShotRow]] | None = None
    # With fold_chains, the first serve of the point `pending` belongs to,
    # when `pending` is itself a later attempt of that point.
    pending_fault: RawShotRow | None = None
    # Empty point numbers met since `pending` arrived, and those a fault
    # was folded across (see `_folds_across_gap`).
    bridged: list[int] = []
    folded_gaps: list[int] = []
    if grouped:
        # A gap point number has zero shots, so it never becomes a key in
        # `grouped` at all - iterating its keys would silently skip past
        # it. Walking the full min..max range is what actually finds gaps.
        for point_number in range(min(grouped), max(grouped) + 1):
            point_shots = grouped.get(point_number, [])
            if not point_shots:
                skipped.append(point_number)
                # An empty number may be a lost point, or only a number
                # SwingVision skipped. Which one is decided when the next
                # attempt arrives (`_folds_across_gap`), so the pending
                # attempt is held, and the empty number remembered.
                if pending is not None:
                    bridged.append(point_number)
                continue
            elif not _has_rally_shot(point_shots):
                excluded.append(point_number)
            elif (
                pending is not None
                and is_second_serve_attempt(
                    pending[1], point_shots, trust_labels=trust_serve_labels
                )
                and (
                    not bridged
                    or _folds_across_gap(pending[1], point_shots, gap_fold_seconds)
                )
            ):
                fault = pending_fault or next(s for s in pending[1] if s.shot_type in _SERVE_TYPES)
                merged_faults.append(pending[0])
                folded_gaps.extend(bridged)
                bridged = []
                if fold_chains:
                    pending, pending_fault = (point_number, point_shots), fault
                    continue
                points.append(
                    reconstruct_point(
                        point_number,
                        point_shots,
                        host_name,
                        faulted_serve=fault,
                        unknown_result_loses=unknown_result_loses,
                    )
                )
                pending = None
            else:
                if pending is not None:
                    points.append(
                        reconstruct_point(
                            pending[0],
                            pending[1],
                            host_name,
                            faulted_serve=pending_fault,
                            unknown_result_loses=unknown_result_loses,
                        )
                    )
                pending, pending_fault = (point_number, point_shots), None
                bridged = []
        if pending is not None:
            points.append(
                reconstruct_point(
                    pending[0],
                    pending[1],
                    host_name,
                    faulted_serve=pending_fault,
                    unknown_result_loses=unknown_result_loses,
                )
            )

    if skipped:
        logger.warning(
            "Skipped %d point number(s) with no shots (cause not recorded): %s",
            len(skipped),
            skipped,
        )
    if shots and not any(s.shot_type in _RALLY_SHOT_TYPES for s in shots):
        logger.warning(
            "None of the %d shot(s) carries a rally-type Type; no point can be "
            "reconstructed from them.",
            len(shots),
        )
    elif excluded:
        logger.info(
            "Excluded %d point(s) with no rally-type shot (not part of live play, "
            "e.g. a fed ball between points): %s",
            len(excluded),
            excluded,
        )

    if merged_faults:
        logger.info(
            "Folded %d first-serve fault(s) into the second serve that followed: %s",
            len(merged_faults),
            merged_faults,
        )

    if boundaries == "serve":
        sets = assign_boundaries_by_server(points)
    elif boundaries == "score":
        sets = assign_game_set_boundaries(points, ad_scoring=ad_scoring)
    else:
        raise ValueError(f"boundaries must be 'score' or 'serve', got {boundaries!r}.")
    return ReconstructionResult(
        sets=sets,
        skipped_points=skipped,
        excluded_points=excluded,
        points=points,
        merged_fault_points=merged_faults,
        folded_across_gaps=folded_gaps,
        empty_number_context=describe_empty_numbers(grouped, skipped, folded_gaps),
        shot_rows=len(shots),
        rally_typed_shots=sum(s.shot_type in _RALLY_SHOT_TYPES for s in shots),
    )


_SHORT_RALLY_MAX_SHOTS = 4


def build_shot_pattern_summary(
    points: list[ReconstructedPoint], shots_by_point: dict[int, list[RawShotRow]]
) -> dict[str, float] | None:
    """Aggregates rally-length patterns for the AI coach's optional context.

    Rally-length only for now — SwingVision's Speed (MPH) column exists in
    the real Shots sheet but isn't parsed by raw.py/RawShotRow yet, so a
    speed-based metric is out of scope for this pass rather than silently
    assumed.

    Args:
        points: Reconstructed points (already excludes gaps and non-match
            points — see reconstruct_all).
        shots_by_point: point_number -> its shots, from group_shots_by_point.

    Returns:
        None if there are no points to summarize; otherwise avg_rally_length
        (mean shot count per point) and rally_win_rate_short/
        rally_win_rate_long (win rate split at _SHORT_RALLY_MAX_SHOTS shots).
    """
    if not points:
        return None

    rally_lengths = []
    short_won = short_total = 0
    long_won = long_total = 0
    for point in points:
        shot_count = len(shots_by_point.get(point.point_number, []))
        rally_lengths.append(shot_count)
        if point.point_won is None:
            continue
        if shot_count <= _SHORT_RALLY_MAX_SHOTS:
            short_total += 1
            short_won += int(point.point_won)
        else:
            long_total += 1
            long_won += int(point.point_won)

    return {
        "avg_rally_length": round(sum(rally_lengths) / len(rally_lengths), 2),
        "rally_win_rate_short": round(short_won / short_total * 100, 1) if short_total else 0.0,
        "rally_win_rate_long": round(long_won / long_total * 100, 1) if long_total else 0.0,
    }
