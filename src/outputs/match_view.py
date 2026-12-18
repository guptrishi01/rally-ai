"""One reading of a staged match shared by the export, overlays and reels.

A staged `MatchRecord` keeps what each point *is* (its winner, its review
flag, its tracking block) but not the things every output needs to say about
it: which review state its winner is in, what the score was when it started,
whether it was a break point, and when it happened on the video's clock. This
module derives those once, the same way for every consumer, so the export
and the overlay can never disagree about a point.

Two rules run through it:

* **A suggestion or an unknown is never a fact.** A tracker point with no
  winner is `"suggestion"` (the tracker leaned one way, with a reason) or
  `"unknown"`; its winner stays None everywhere, and the suggestion travels
  separately, labelled as one.
* **Unknown propagates.** A score that depends on a point nobody called is
  not shown as if it were known: the tally carries how many earlier points
  (or games) are unknown, and a break point that depends on one is None.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from stats import scoring
from swingvision_import import games_review
from swingvision_import.records import MatchRecord, PointRecord

logger = logging.getLogger(__name__)

# Review states of a point's winner, strongest first.
CONFIRMED_HUMAN = "confirmed_human"
CONFIRMED_FOOTAGE = "confirmed_footage"
FINALIZED = "finalized"
AUTO_ACCEPTED = "auto_accepted"
UNCONFIRMED = "unconfirmed"
SUGGESTION = "suggestion"
UNKNOWN = "unknown"

REVIEW_STATUSES: dict[str, str] = {
    CONFIRMED_HUMAN: "A person confirmed this point's outcome in review.",
    CONFIRMED_FOOTAGE: (
        "The footage check and the reconstruction independently agreed on this point's outcome."
    ),
    FINALIZED: (
        "Read from the finalized database: the point passed the review gate, but how it was "
        "confirmed (person or footage) is not recorded there."
    ),
    AUTO_ACCEPTED: (
        "A SwingVision category the import does not flag for review (e.g. an ace); never "
        "confirmed by a person."
    ),
    UNCONFIRMED: (
        "An automated call (the tracker's or the reconstruction's) still waiting on review. "
        "It has a value, but nobody has confirmed it."
    ),
    SUGGESTION: (
        "No winner is staged. The tracker leaned one way, given separately as a suggestion "
        "with its reason - never the value."
    ),
    UNKNOWN: "No winner is staged and nothing suggests one.",
}

HOST = "tracked_player"
GUEST = "opponent"


def point_id(set_number: int, point: PointRecord) -> str:
    """A point's stable identifier within its match.

    Args:
        set_number: The point's set.
        point: The point.

    Returns:
        e.g. "s1g4p3" - set, game and point number.
    """
    return f"s{set_number}g{point.game_number}p{point.point_number}"


def review_status(point: PointRecord, finalized: bool = False) -> str:
    """Says which review state a point's winner is in.

    Args:
        point: The point.
        finalized: Whether it was read back from the finalized database.

    Returns:
        One of `REVIEW_STATUSES`' keys.
    """
    if point.point_won is None:
        return SUGGESTION if suggestion(point) is not None else UNKNOWN
    if point.confirmed_by == "human":
        return CONFIRMED_HUMAN
    if point.confirmed_by == "footage":
        return CONFIRMED_FOOTAGE
    if finalized:
        return FINALIZED
    if point.needs_review:
        return UNCONFIRMED
    return AUTO_ACCEPTED


def _ending(point: PointRecord) -> Mapping:
    """The point's tracking `ending` block, or an empty mapping."""
    block = point.tracking or {}
    ending = block.get("ending")
    return ending if isinstance(ending, Mapping) else {}


def suggestion(point: PointRecord) -> dict | None:
    """The tracker's suggested winner for a point it did not call.

    Args:
        point: The point.

    Returns:
        {"tracked_player_won": bool, "reason": str, "basis": str} when the
        point has no winner and the tracker made a suggestion; None
        otherwise (including every point that does have a winner).
    """
    if point.point_won is not None:
        return None
    ending = _ending(point)
    if ending.get("call") != "suggestion" or ending.get("host_won") is None:
        return None
    return {
        "tracked_player_won": bool(ending["host_won"]),
        "reason": str(ending.get("reason") or ""),
        "basis": str(ending.get("basis") or ""),
    }


def winner_basis(point: PointRecord) -> str | None:
    """How the tracker came by a point's winner, when it says.

    Args:
        point: The point.

    Returns:
        The ending's basis ("seen", "rules", "weak_reading", ...) or its
        `known` value, or None for a point with no tracking block.
    """
    ending = _ending(point)
    return ending.get("basis") or ending.get("known") or None


@dataclass(frozen=True)
class ScoreState:
    """The score when a point began, with what is not known said plainly.

    Attributes:
        set_number: The set.
        game_number: The game.
        point_number: The point within the game.
        tiebreak: Whether the game is a tiebreak.
        games_host: Games the tracked player had won earlier in the set.
        games_guest: Games the opponent had.
        games_unknown: Earlier games in the set whose winner is unknown.
        points_host: Points the tracked player had won earlier in the game.
        points_guest: Points the opponent had.
        points_unknown: Earlier points in the game with no winner.
        host_serving: Whether the tracked player served the point.
        ad_scoring: The match's game format; in no-ad the point at 3-3
            decides the game, so it is a break point (as `stats.scoring`
            counts it).
    """

    set_number: int
    game_number: int
    point_number: int
    tiebreak: bool
    games_host: int
    games_guest: int
    games_unknown: int
    points_host: int
    points_guest: int
    points_unknown: int
    host_serving: bool
    ad_scoring: bool = True

    @property
    def points_known(self) -> bool:
        """Whether the game's score is fully known."""
        return self.points_unknown == 0

    def game_score_text(self) -> tuple[str, str] | None:
        """The game score as a scoreboard shows it, host first.

        Returns:
            ("30", "15"), ("40", "AD"), ("6", "5") in a tiebreak; None when
            an earlier point of the game is unknown.
        """
        if not self.points_known:
            return None
        host, guest = self.points_host, self.points_guest
        if self.tiebreak:
            return (str(host), str(guest))
        if host >= 3 and guest >= 3:
            if host == guest:
                return ("40", "40")
            return ("AD", "40") if host > guest else ("40", "AD")
        names = ("0", "15", "30", "40")
        return (names[min(host, 3)], names[min(guest, 3)])

    def break_point(self) -> bool | None:
        """Whether the receiver was one point from winning the game.

        Returns:
            True or False; None when an earlier point of the game is
            unknown (it cannot be said either way), and False in a tiebreak
            (no single server).
        """
        if self.tiebreak:
            return False
        if not self.points_known:
            return None
        server, receiver = (
            (self.points_host, self.points_guest)
            if self.host_serving
            else (self.points_guest, self.points_host)
        )
        return receiver >= 3 and (
            receiver - server >= 1 or (not self.ad_scoring and receiver == server)
        )


@dataclass(frozen=True)
class PointView:
    """One staged point, with everything outputs derive about it.

    Attributes:
        point_id: Its identifier ("s1g4p3").
        set_number: Its set.
        point: The staged point itself.
        status: Its winner's review state.
        score: The score when it began.
        start: Its first hit on the video's clock (the folded first-serve
            fault's, when there was one), seconds; None when not known.
        end: Its last hit, seconds; None when not known.
        rally_start: The deciding serve attempt's first hit (excluding a
            folded fault), seconds; None when not known.
        rally_length: Shots in the deciding attempt; None when not known.
        attempts: The tracker attempt numbers that make it up (fault
            first).
    """

    point_id: str
    set_number: int
    point: PointRecord
    status: str
    score: ScoreState
    start: float | None = None
    end: float | None = None
    rally_start: float | None = None
    rally_length: int | None = None
    attempts: tuple[int, ...] = field(default_factory=tuple)

    @property
    def winner(self) -> bool | None:
        """Whether the tracked player won; None when not staged."""
        return self.point.point_won


def game_winners(record: MatchRecord) -> dict[tuple[int, int], tuple[bool | None, str]]:
    """Each game's winner (True = tracked player) and how it is known.

    One rule, the same as finalize and the statistics use (owner's
    decision, 2026-12-10): a game is won by what its points give when they
    finish it by the rules (`stats.scoring.game_winner_by_rules`);
    otherwise only a reviewer's explicit decision names a winner - in a
    staged match the "Games & sets" step's, in a finalized one the
    decision line on the game's last point's notes. A game neither settles
    has no winner (None), never a guess from its last point or a majority.

    Args:
        record: The match, staged or read back from the database.

    Returns:
        (set_number, game_number) -> (winner, basis), basis being
        "points", "decision" or "unfinished".
    """
    ad = games_review.ad_scoring(record)
    staged = _staged_results(record, ad) if games_review.applies(record) else {}
    set_aside = games_review.not_played_points(record)
    winners: dict[tuple[int, int], tuple[bool | None, str]] = {}
    for set_record in record.sets:
        groups: dict[int, list[PointRecord]] = {}
        for point in set_record.points:
            groups.setdefault(point.game_number, []).append(point)
        match_tiebreak = len(groups) == 1 and all(
            point.is_tiebreak_game for point in set_record.points
        )
        for game, points in groups.items():
            key = (set_record.set_number, game)
            if staged.get(key, (None, "unfinished"))[1] != "unfinished":
                winners[key] = staged[key]
                continue
            # Points marked not played are not part of the match.
            points = [p for p in points if p.source_point_number not in set_aside]
            if not points:
                winners[key] = (None, "unfinished")
                continue
            tiebreak = bool(points[0].is_tiebreak_game)
            # The rule again, with a finalized decision line on the last
            # point (a finalized match joined to its staged JSON).
            winners[key] = scoring.game_winner(
                [point.point_won for point in points],
                points[-1].notes,
                tiebreak=tiebreak,
                ad_scoring=ad,
                first_to=scoring.MATCH_TIEBREAK_POINTS if match_tiebreak else None,
            )
    return winners


def _staged_results(
    record: MatchRecord, ad: bool
) -> dict[tuple[int, int], tuple[bool | None, str]]:
    """Game results from the "Games & sets" view, keyed by staged game.

    A staged game the review step sees exactly as staged (the same played
    points; points marked not played left out) takes the view's result,
    with the reviewer's decisions. A staged game a merge or split has
    reshaped is left to the caller, which counts its points by the rules.

    Args:
        record: A staged match the review step applies to.
        ad: Its game format.

    Returns:
        (set_number, game_number) -> (winner, basis).
    """
    staged: dict[tuple[int, int], list[PointRecord]] = {}
    set_of = {}
    for one in record.sets:
        for point in one.points:
            staged.setdefault((one.set_number, point.game_number), []).append(point)
            set_of[id(point)] = one.set_number
    set_aside = games_review.not_played_points(record)
    results = {}
    for game in games_review.view(record).games:
        keys = {(set_of[id(p)], p.game_number) for p in game.points}
        if len(keys) != 1:
            continue
        key = keys.pop()
        kept = [p for p in staged[key] if p.source_point_number not in set_aside]
        if len(kept) == len(game.points) and all(a is b for a, b in zip(kept, game.points)):
            results[key] = games_review.game_result(game, ad)
    return results


def point_attempts(point: PointRecord) -> tuple[int, ...]:
    """The tracker attempt numbers a staged point was made from.

    Args:
        point: The point.

    Returns:
        Its folded fault's number (if any) then its own; empty for a point
        with no tracking block.
    """
    block = point.tracking or {}
    numbers = []
    folded = block.get("folded_fault")
    if isinstance(folded, Mapping) and "number" in folded:
        numbers.append(int(folded["number"]))
    if "number" in block:
        numbers.append(int(block["number"]))
    return tuple(numbers)


def build_views(record: MatchRecord, finalized: bool = False) -> list[PointView]:
    """Derives a `PointView` for every staged point, in play order.

    Args:
        record: The staged (or database-read) match.
        finalized: Whether the record was read from the finalized database.

    Returns:
        One view per point.
    """
    winners = game_winners(record)
    ad = games_review.ad_scoring(record)
    views = []
    for set_record in record.sets:
        tally: dict[int, list[bool | None]] = {}
        for point in set_record.points:
            earlier_games = [
                winners[(set_record.set_number, g)][0]
                for g in range(1, point.game_number)
                if (set_record.set_number, g) in winners
            ]
            earlier = tally.setdefault(point.game_number, [])
            score = ScoreState(
                set_number=set_record.set_number,
                game_number=point.game_number,
                point_number=point.point_number,
                tiebreak=point.is_tiebreak_game,
                games_host=sum(1 for w in earlier_games if w is True),
                games_guest=sum(1 for w in earlier_games if w is False),
                games_unknown=sum(1 for w in earlier_games if w is None),
                points_host=sum(1 for w in earlier if w is True),
                points_guest=sum(1 for w in earlier if w is False),
                points_unknown=sum(1 for w in earlier if w is None),
                host_serving=point.is_serving,
                ad_scoring=ad,
            )
            earlier.append(point.point_won)
            block = point.tracking or {}
            folded = block.get("folded_fault")
            start = end = rally_start = None
            rally_length = None
            if "start" in block:
                rally_start = float(block["start"])
                start = float(folded["start"]) if isinstance(folded, Mapping) else rally_start
                end = float(block["end"])
                rally_length = len(block.get("shots") or ())
            views.append(
                PointView(
                    point_id=point_id(set_record.set_number, point),
                    set_number=set_record.set_number,
                    point=point,
                    status=review_status(point, finalized),
                    score=score,
                    start=start,
                    end=end,
                    rally_start=rally_start,
                    rally_length=rally_length,
                    attempts=point_attempts(point),
                )
            )
    return views


def attempt_owner(views: Sequence[PointView]) -> dict[int, tuple[str, str]]:
    """Which staged point each tracker attempt belongs to, and in what role.

    Args:
        views: The match's point views.

    Returns:
        Attempt number -> (point_id, "fault" or "rally").
    """
    owner: dict[int, tuple[str, str]] = {}
    for view in views:
        for index, number in enumerate(view.attempts):
            role = "fault" if index < len(view.attempts) - 1 else "rally"
            owner[number] = (view.point_id, role)
    return owner


def host_name(record: MatchRecord) -> str:
    """The tracked player's display name, as the tracker or export gave it.

    Args:
        record: The match.

    Returns:
        The host's name, or "Tracked player" when none is recorded.
    """
    settings = (record.tracking or {}).get("settings") or {}
    return str(settings.get("host_name") or "Tracked player")


def guest_name(record: MatchRecord) -> str:
    """The opponent's display name.

    Args:
        record: The match.

    Returns:
        The tracker's guest name, else the record's opponent.
    """
    settings = (record.tracking or {}).get("settings") or {}
    return str(settings.get("guest_name") or record.opponent or "Opponent")


def attempt_blocks(record: MatchRecord) -> dict[int, Mapping]:
    """Every tracker attempt block by its number.

    Args:
        record: The match.

    Returns:
        Attempt number -> its stored block; empty for a non-tracker match.
    """
    attempts = (record.tracking or {}).get("attempts") or ()
    return {int(a["number"]): a for a in attempts if "number" in a}
