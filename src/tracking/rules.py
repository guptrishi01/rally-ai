"""Rules: what the rules of tennis say about a tracked match, as one check.

The footage is the truth; the rules are how it is read. They are used
three ways here and no other:

1. **To read what was seen correctly.** A point served from the other end
   in the middle of a game is not a point of that game; a tiebreak's
   server changes after the first point and every two after it.
2. **To find where something was missed or made up.** Within a game the
   server alternates deuce, ad, deuce... from the first point, so the
   sides seen say how many points there were; a game is four points two
   clear; a set is six games two clear or a tiebreak at six-all.
3. **To settle a fact nobody saw, only when every legal reading agrees.**
   `settle` enumerates every way the unseen winners of a game could have
   gone, keeps the ways that make a legal game, then keeps the ways the
   whole *set* allows (its games must add up to a legal set, and to the
   score the user entered when there is one), and settles an unseen
   winner only if every reading left agrees on it.

A rule is never used to add an event the footage does not show. Where
the rules say "something is wrong here" but not what, a `Finding` says so
in plain words - what is unknown, why, and what would resolve it - and
nothing is changed.

Two kinds of rule are kept apart, because recreational players break one
kind and not the other:

* **How points make games and sets** - a game's length, the serving
  side, one server per game, the tiebreak's rotation. Players cannot
  break these without the score going wrong, so they are used to settle
  things.
* **What players are supposed to do between games** - who serves first
  in the next set, changing ends after odd games. Players get these
  wrong (on the real recording the same player served the last point of
  the tiebreak and then the first game of the next set, with no change
  of ends - seen on the footage). They are only ever reported.

What this module cannot know, stated once: a foot fault (the camera does
not resolve the baseline under a foot); a service let as opposed to a
fault (both are a serve followed by another from the same side); whether
a ball a player called out was out (players call their own lines, and
the call is what the score follows); a point the players agreed to
replay for a reason nobody can see.

A score entered by the user is `user_entered`: a legitimate constraint
on which readings are legal, never a reason to overwrite something seen.
When what was seen contradicts it, that is reported and the entered
score is set aside for that set.

Nothing here ever gives a point a winner it has no grounds for. Where
the readings left disagree, `Verdict.shares` says in how many of them
each unseen point went to player A - the caller may show that as a
suggestion, never as the point's value.
"""

from __future__ import annotations

import itertools
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

from . import endings
from .config import ScoringConfig

logger = logging.getLogger(__name__)

SOURCE = "rules-v1"
PEOPLE = ("A", "B")
DEUCE = endings.DEUCE_SIDE
AD = endings.AD_SIDE

DROPPED = "dropped"
SERVER_CORRECTED = "server_corrected"
STRAY_UNDETERMINED = "stray_undetermined"
SIDES_WRONG = "serving_sides"
GAME_LENGTH = "game_length"
NOT_A_TIEBREAK = "not_a_tiebreak"
SERVE_ORDER = "serve_order"
ENDS = "ends"
ENTERED_SCORE = "entered_score"
SET_ILLEGAL = "set_illegal"
SET_ENDS = "set_ends"
NO_SERVER = "no_server"
MISSING_POINT = "missing_point"
OPENING_TIEBREAK = "opening_tiebreak"

_TIEBREAK_PROBE = 4
# Points that must fit, side and end included, before the start of a
# recording with no score entered is read as a tiebreak: enough to span a
# change of ends, which ordinary games never make within seven points.
_OPEN_PROBE = 7
_SCORE = re.compile(r"(\d+)\s*-\s*(\d+)\s*(?:\(\s*(\d+)\s*\))?")


def other(person: str) -> str:
    """The other tracked person.

    Args:
        person: "A" or "B".

    Returns:
        "B" or "A".
    """
    return "B" if person == "A" else "A"


# --------------------------------------------------------------------------
# A score the user entered
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class EnteredSet:
    """One set of a score the user entered (`user_entered` provenance).

    Attributes:
        host: Games the host won - or points, for a match tiebreak.
        guest: Games (or points) the guest won.
        tiebreak: The points the *loser* of the set's tiebreak won, as
            "7-6(2)" is written; None when not stated or not a tiebreak
            set.
    """

    host: int
    guest: int
    tiebreak: int | None = None

    @property
    def games(self) -> int:
        """Games in the set, the tiebreak counted as one."""
        return self.host + self.guest


def parse_score(text: str | None) -> tuple[EnteredSet, ...]:
    """Reads a score as people write it, the host's (your) games first.

    Args:
        text: E.g. "7-6(2), 6-2" - sets separated by commas or spaces,
            the tiebreak loser's points in brackets. Empty or None for no
            score.

    Returns:
        One entry per set, in order.

    Raises:
        ValueError: If a set is not written `games-games` (optionally
            with `(points)`).
    """
    if text is None or not text.strip():
        return ()
    if _SCORE.sub("", text).strip(" ,;"):
        raise ValueError(
            f"cannot read the score {text.strip()!r}: write each set as 6-4, or 7-6(2) with "
            "the tiebreak loser's points in brackets, your games first."
        )
    sets = tuple(
        EnteredSet(int(host), int(guest), int(tiebreak) if tiebreak else None)
        for host, guest, tiebreak in _SCORE.findall(text)
    )
    for one in sets:
        high, low = max(one.host, one.guest), min(one.host, one.guest)
        # A match tiebreak is written in points: first to 10 (10-8, 10-3),
        # or two clear beyond it (12-10).
        match_tiebreak = one.tiebreak is None and (
            (high == 10 and high - low >= 2) or (high > 10 and high - low == 2)
        )
        if high > 7 and not match_tiebreak:
            raise ValueError(
                f"cannot read the score {text.strip()!r}: no set has {one.host}-{one.guest} "
                "games (a set ends by 7 games; a match tiebreak is written in points, "
                "e.g. 10-8)."
            )
        if one.tiebreak is not None and (high, low) != (7, 6):
            raise ValueError(
                f"cannot read the score {text.strip()!r}: only a 7-6 set has a tiebreak score "
                f"in brackets, not {one.host}-{one.guest}."
            )
    return sets


# --------------------------------------------------------------------------
# The rules themselves
# --------------------------------------------------------------------------


def serving_side(points_played: int) -> str:
    """The side a point is served from, in a game or a tiebreak.

    Args:
        points_played: Points already played in the game (or tiebreak).

    Returns:
        "deuce" when it is even, "ad" when odd.
    """
    return DEUCE if points_played % 2 == 0 else AD


def tiebreak_server(number: int, first: str) -> str:
    """Who serves a point of a tiebreak: one point, then two each.

    Args:
        number: The point, counted from 1.
        first: Who served the first point.

    Returns:
        The server of point `number`.
    """
    return first if (number // 2) % 2 == 0 else other(first)


def tiebreak_ends_change_before(number: int) -> bool:
    """Whether the players change ends just before a tiebreak point.

    Args:
        number: The point, counted from 1.

    Returns:
        True for points 7, 13, 19...: ends change after every six points.
    """
    return number > 1 and (number - 1) % 6 == 0


def tiebreak_over_at(winners: Sequence[str], target: int) -> int | None:
    """Says after which point a tiebreak ended.

    Args:
        winners: Each point's winner, in order.
        target: Points needed to win it (seven, or ten for a match
            tiebreak), two clear.

    Returns:
        The 1-based number of the point that ended it, or None.
    """
    tally = {person: 0 for person in PEOPLE}
    for number, winner in enumerate(winners, start=1):
        tally[winner] += 1
        if max(tally.values()) >= target and abs(tally["A"] - tally["B"]) >= 2:
            return number
    return None


def game_over_at(winners: Sequence[str], ad_scoring: bool = True) -> int | None:
    """Says after which point a game ended, whoever served it.

    Args:
        winners: Each point's winner, in order.
        ad_scoring: Two clear after deuce, or sudden death at three-all.

    Returns:
        The 1-based number of the point that ended it, or None.
    """
    return endings.game_over_at([winner == "A" for winner in winners], ad_scoring)


def set_over(first: int, second: int, scoring: ScoringConfig) -> bool:
    """Whether a set is over at a score in games.

    Args:
        first: One player's games.
        second: The other's.
        scoring: The format.

    Returns:
        True at six games two clear (or more, in an advantage set), and
        at seven-six, which only a tiebreak produces.
    """
    lead, trail = max(first, second), min(first, second)
    if lead >= scoring.games_per_set and lead - trail >= 2:
        return True
    return scoring.tiebreak_at is not None and (lead, trail) == (
        scoring.tiebreak_at + 1,
        scoring.tiebreak_at,
    )


def changes_ends_after(games_played: int) -> bool:
    """Whether the players change ends after a game of a set.

    Args:
        games_played: Games played in the set so far, a tiebreak counted
            as one.

    Returns:
        True after the first, third, fifth... game - so also after a set
        whose games add up to an odd number, and after any tiebreak set.
    """
    return games_played % 2 == 1


# --------------------------------------------------------------------------
# Structure: games, tiebreaks and sets from who served, from where
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RulePoint:
    """One point, as far as the rules are concerned.

    Attributes:
        key: The caller's identifier for it.
        server: Who served it ("A" or "B"); None when unknown.
        end: The end it was served from ("near" or "far"); None when
            unknown.
        zone: The side served from, "deuce" or "ad"; None when unknown.
        start: When it began, seconds.
        finish: When it ended.
    """

    key: int
    server: str | None
    end: str | None
    zone: str | None
    start: float = 0.0
    finish: float = 0.0


@dataclass(frozen=True)
class Game:
    """One game, or one tiebreak.

    Attributes:
        keys: Its points, in order.
        server: Who served it - a tiebreak's first server.
        end: The end its first point was served from.
        tiebreak: Whether it is a tiebreak.
        target: Points needed to win a tiebreak; 0 for a game.
        trusted: Whether its count of points can be relied on: the
            serving sides alternate from deuce and its server is known.
        problem: Why not, in a few words; "" when trusted.
    """

    keys: tuple[int, ...]
    server: str | None
    end: str | None
    tiebreak: bool = False
    target: int = 0
    trusted: bool = True
    problem: str = ""

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field.
        """
        return {**self.__dict__, "keys": list(self.keys)}


@dataclass(frozen=True)
class SetSpan:
    """A run of games that is one set.

    Attributes:
        first: Index of its first game in `Structure.games`.
        stop: Index just past its last.
        complete: Whether the set is known to end at `stop`: it ends in
            a tiebreak, or the user's entered score says so.
        entered: The user's score for it, when one was entered and fits.
    """

    first: int
    stop: int
    complete: bool
    entered: EnteredSet | None = None

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field, the entered score as a dict.
        """
        entered = None if self.entered is None else dict(self.entered.__dict__)
        return {**self.__dict__, "entered": entered}


@dataclass(frozen=True)
class Finding:
    """One thing the rules had to say.

    Attributes:
        kind: What sort of thing (one of this module's kind constants).
        keys: The points it is about.
        text: The sentence for the reviewer. Anything left undecided
            starts "UNDETERMINED" and says what is unknown, why, and
            what would resolve it.
    """

    kind: str
    keys: tuple[int, ...]
    text: str

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field.
        """
        return {"kind": self.kind, "keys": list(self.keys), "text": self.text}


@dataclass(frozen=True)
class Structure:
    """The match's games and sets, as the serving pattern gives them.

    Attributes:
        games: Every game and tiebreak, in order.
        sets: The sets they fall into.
        dropped: Point key -> why it is not a point, for every point the
            rules leave no room for.
        servers: Point key -> (server, end) the rules say it was served
            by, for every point whose server was misread.
        findings: Everything the rules had to say, in match order.
        entered_used: Whether the entered score fitted the games found
            and was used.
    """

    games: tuple[Game, ...] = ()
    sets: tuple[SetSpan, ...] = ()
    dropped: dict[int, str] = field(default_factory=dict)
    servers: dict[int, tuple[str, str | None]] = field(default_factory=dict)
    findings: tuple[Finding, ...] = ()
    entered_used: bool = False

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            The games, sets, drops, corrections and findings.
        """
        return {
            "games": [game.to_dict() for game in self.games],
            "sets": [span.to_dict() for span in self.sets],
            "dropped": {str(key): why for key, why in self.dropped.items()},
            "servers": {str(key): list(value) for key, value in self.servers.items()},
            "findings": [finding.to_dict() for finding in self.findings],
            "entered_used": self.entered_used,
        }


def _same(one: RulePoint, two: RulePoint) -> bool:
    """Whether two points were served by the same player from the same end."""
    ends = one.end is None or two.end is None or one.end == two.end
    return one.server is not None and one.server == two.server and ends


_OTHER_END = {"near": "far", "far": "near"}


def _tiebreak_expects(
    number: int, first: str, first_end: str | None, swapped: bool
) -> tuple[str, str | None, str]:
    """Who serves a tiebreak's point `number`, from which end and side.

    Args:
        number: The point, counted from 1.
        first: Who served the first point.
        first_end: The end the first point was served from; None when
            unknown.
        swapped: Whether the tracker is known to have the two players the
            other way round by now (a change of ends it missed).

    Returns:
        (the server as the tracker would name them, the end they serve
        from - None when the first end is unknown -, the serving side).
    """
    server = tiebreak_server(number, first)
    changes = (number - 1) // 6
    end = first_end
    if first_end is not None and (server == first) != (changes % 2 == 0):
        end = _OTHER_END.get(first_end)
    named = other(server) if swapped else server
    return named, end, serving_side(number - 1)


def _fits_number(point: RulePoint, number: int, first: str, swapped: bool = False) -> bool:
    """Whether a point is served as a tiebreak's point `number` is."""
    named, _, side = _tiebreak_expects(number, first, None, swapped)
    return point.server == named and point.zone in (None, side)


def _fits_tiebreak(points: Sequence[RulePoint], start: int) -> bool:
    """Whether the points from `start` are served as a tiebreak's first few are.

    One point may be missing among them (a serve the tracker did not see):
    the points either side of the gap must then fit the rotation as the
    points before and after it.
    """
    first = points[start].server
    probe = points[start : start + _TIEBREAK_PROBE]
    if first is None or len(probe) < _TIEBREAK_PROBE - 1:
        return False
    number = 1
    missed = False
    for point in probe:
        if not _fits_number(point, number, first):
            if missed or number == 1 or not _fits_number(point, number + 1, first):
                return False
            missed, number = True, number + 1
        number += 1
    return True


def _opening_fits(
    points: Sequence[RulePoint], start: int, number: int
) -> tuple[str, str, int] | None:
    """How the points from `start` fit a tiebreak whose point `number` is the first.

    Server, end and side are all checked, so ends must change where the
    rotation says.

    Returns:
        (the tiebreak's first server, the end its first point was served
        from, how many of the `_OPEN_PROBE` points from `start` fit), or
        None when `start`'s point has no server, end or side to place.
    """
    head = points[start]
    if head.server is None or head.end not in _OTHER_END or head.zone is None:
        return None
    first = head.server if tiebreak_server(number, "A") == "A" else other(head.server)
    first_end = next(
        end for end in _OTHER_END if _tiebreak_expects(number, first, end, False)[1] == head.end
    )
    fitting = sum(
        (point.server, point.end, point.zone)
        == _tiebreak_expects(number + place, first, first_end, False)
        for place, point in enumerate(points[start : start + _OPEN_PROBE])
    )
    return first, first_end, fitting


def _opening_tiebreak(
    points: Sequence[RulePoint], start: int, under_way: bool
) -> tuple[int, str, str] | None:
    """Whether the points from `start` are a tiebreak, with nothing to say a set reached six-all.

    For a recording with no score entered, which may have begun part-way
    through a set. The rotation (one point, then two each, from deuce,
    ends changing after every six) must fit `_OPEN_PROBE` points exactly,
    across a change of ends. A tiebreak already under way (its first
    point before the recording) is considered only when `under_way`:
    nothing was recorded before `start`.

    Args:
        points: Every point.
        start: Where the tiebreak would begin in the recording.
        under_way: Whether it may have begun before the recording.

    Returns:
        (the number of `start`'s point in the tiebreak, the tiebreak's
        first server, the end its first point was served from), or None.
    """
    if len(points) - start < _OPEN_PROBE:
        return None
    for number in range(1, 13 if under_way else 2):
        fit = _opening_fits(points, start, number)
        if fit is not None and fit[2] == _OPEN_PROBE:
            return number, fit[0], fit[1]
    return None


def _nearly_opening(points: Sequence[RulePoint], start: int) -> int | None:
    """Where one point keeps the points from `start` from fitting a tiebreak's first seven.

    Returns:
        The index of the one point that does not fit, or None when more
        or none do not.
    """
    if len(points) - start < _OPEN_PROBE:
        return None
    fit = _opening_fits(points, start, 1)
    if fit is None or fit[2] != _OPEN_PROBE - 1:
        return None
    return next(
        start + place
        for place, point in enumerate(points[start : start + _OPEN_PROBE])
        if (point.server, point.end, point.zone)
        != _tiebreak_expects(place + 1, fit[0], fit[1], False)
    )


def tiebreak_length(entered: EnteredSet | None, target: int) -> int | None:
    """How many points a tiebreak had, from the score the user entered.

    Args:
        entered: The set's entered score, if any.
        target: Points needed to win the tiebreak.

    Returns:
        The number of points when the loser's points were entered
        ("7-6(2)" is nine points; "7-6(8)" is eighteen); None otherwise.
    """
    if entered is None or entered.tiebreak is None:
        return None
    lost = entered.tiebreak
    return lost + max(target, lost + 2)


@dataclass(frozen=True)
class _Tiebreak:
    """A tiebreak as `_take_tiebreak` read it.

    Attributes:
        stop: Index just past its last point.
        keys: Its points' keys, in order.
        dropped: Key -> why, for each point read first as a point and left
            out of it.
        missing: (number, when the point before it ended, when the point
            after it began) for each point the rotation shows was played
            but the tracker did not find.
        swapped: (number, point) from which the tracker has the two
            players the other way round (a change of ends it missed), or
            None.
    """

    stop: int
    keys: tuple[int, ...]
    dropped: dict[int, str]
    missing: tuple[tuple[int, float, float], ...] = ()
    swapped: tuple[int, RulePoint] | None = None


def _take_tiebreak(
    points: Sequence[RulePoint],
    start: int,
    target: int,
    length: int | None = None,
    opening: tuple[int, str, str] | None = None,
) -> _Tiebreak:
    """Takes the points of a tiebreak beginning at `start`.

    A point belongs while it is served by whoever the rotation says, from
    the side the count says. Before the tiebreak can be over - `target`
    points, or `length` when the user's entered tiebreak score gives it -
    two things are read rather than ending it: a point that does not fit,
    with the one after it fitting in its place, is not a tiebreak point;
    and a point that fits the place after its own is one served after a
    point the tracker did not find (the missing point is reported, never
    added). From then on the first point that does not fit ends it - and
    so does reaching `length`, even when the next point would fit.

    Ends change before points 7, 13, 19...: a point there served from the
    end the rotation says, but by the player the tracker names the other
    one, shows the tracker missed that change of ends. The rest of the
    tiebreak is read with the two players the other way round; nothing
    is changed, and it is reported.

    Args:
        points: Every point.
        start: The tiebreak's first point in the recording.
        target: Points needed to win it.
        length: Its points, when the entered score gives them.
        opening: For a tiebreak already under way when the recording
            began (`_opening_tiebreak`): the number of `start`'s point,
            the first server and the first end.

    Returns:
        The tiebreak's points, what was left out of it, missing points and
        where the players were found swapped.
    """
    first = points[start].server
    first_end = points[start].end
    number = 1
    if opening is not None:
        number, first, first_end = opening
    limit = length or target
    keys: list[int] = []
    dropped: dict[int, str] = {}
    missing: list[tuple[int, float, float]] = []
    swapped_at = None
    last = points[start]
    at = start
    while at < len(points) and (length is None or number <= length):
        point = points[at]
        swapped = swapped_at is not None
        named, end, side = _tiebreak_expects(number, first, first_end, swapped)
        nxt = points[at + 1] if at + 1 < len(points) else None
        if _fits_number(point, number, first, swapped):
            keys.append(point.key)
            last = point
            number += 1
        elif (
            tiebreak_ends_change_before(number)
            and not swapped
            and end is not None
            and point.end == end
            and point.server == other(named)
            and point.zone in (None, side)
        ):
            swapped_at = (number, point)
            keys.append(point.key)
            last = point
            number += 1
        elif number <= limit and nxt is not None and _fits_number(nxt, number, first, swapped):
            dropped[point.key] = (
                f"in a tiebreak the server changes after the first point and every two after "
                f"it, and point {number} is served from the {side} side: "
                "this one fits neither and the next one does, so it is not a tiebreak point"
            )
        elif number < limit and _fits_number(point, number + 1, first, swapped):
            missing.append((number, last.finish, point.start))
            keys.append(point.key)
            last = point
            number += 2
        else:
            break
        at += 1
    return _Tiebreak(at, tuple(keys), dropped, tuple(missing), swapped_at)


def _tiebreak_findings(
    taken: _Tiebreak, names: Mapping[str, str]
) -> tuple[list[Finding], str]:
    """What a tiebreak read with missing points or swapped players needs to say.

    Returns:
        (the findings, the tiebreak's problem in a few words - "" when it
        can be counted on).
    """
    findings = []
    problems = []
    for number, before, after in taken.missing:
        span = f"{before:.0f}-{after:.0f}s"
        findings.append(
            Finding(
                MISSING_POINT,
                taken.keys,
                f"UNDETERMINED - tiebreak point {number}: the points either side of "
                f"{span} fit the tiebreak's rotation as its points {number - 1} and "
                f"{number + 1}, so point {number} was played there and not found. It is not "
                "added, and no unseen winner in this tiebreak is settled by the score. What "
                f"would resolve it: watching {span}.",
            )
        )
        problems.append(f"point {number} not found")
    if taken.swapped is not None:
        number, point = taken.swapped
        findings.append(
            Finding(
                ENDS,
                (point.key,),
                f"UNDETERMINED - who is who from {point.start:.0f}s: in a tiebreak the players "
                "change ends after every six points, and from there the points are served from "
                "the ends the rotation says by the player the tracker names the other one - "
                "the tracker missed that change of ends. The rest of the tiebreak was read "
                f"that way round; nothing was changed, so whatever is credited to "
                f"{names['A']} or {names['B']} from {point.start:.0f}s belongs to the other "
                "until the tracker's next change of ends. What would resolve it: looking at who "
                f"serves at {point.start:.0f}s.",
            )
        )
        problems.append(f"players swapped from point {number}")
    return findings, "; ".join(problems)


def _opening_finding(
    taken: _Tiebreak,
    number: int,
    before: int,
    by_key: Mapping[int, RulePoint],
    names: Mapping[str, str],
) -> Finding:
    """What reading a tiebreak at the start of a set's recording needs to say.

    Args:
        taken: The tiebreak as read.
        number: The number of its first recorded point.
        before: Games recorded before it in the set.
        by_key: The points.
        names: Display name per person.

    Returns:
        An UNDETERMINED finding on the games before the recording.
    """
    first = by_key[taken.keys[0]]
    began = (
        f"it was under way when the recording began - its first recorded point is its point "
        f"{number}, and points 1-{number - 1} were not recorded"
        if number > 1
        else f"{before} game(s) of the set were recorded before it"
    )
    return Finding(
        OPENING_TIEBREAK,
        taken.keys,
        f"UNDETERMINED - how set 1 began: no score was entered, and from {first.start:.0f}s "
        f"the points are served exactly as a tiebreak's are (one point, then two each, from "
        "the deuce side, the players changing ends after every six), so the recording began "
        f"part-way through a set and this is its tiebreak; {began}. It is read as the end of "
        "set 1. How many games of the set came before the recording, and who won them, is not "
        "known. What would resolve it: entering the final score.",
    )


def _stray(before: RulePoint, stray: RulePoint, after: RulePoint) -> tuple[str, str]:
    """Decides what a single point by another server inside a game is.

    Returns:
        (kind, why): `DROPPED` when the serving sides on either side of
        it already alternate, so there is no room for it;
        `SERVER_CORRECTED` when they leave exactly its side missing, so
        it was a point of this game with its server misread;
        `STRAY_UNDETERMINED` otherwise.
    """
    where = f"at {stray.start:.0f}s"
    if before.zone is not None and after.zone is not None and before.zone != after.zone:
        return DROPPED, (
            f"a single point {where} served from the other end in the middle of a game, whose "
            "serving sides alternate without it: a game has one server, so this was a ball "
            "hit back between points"
        )
    if before.zone is not None and before.zone == after.zone and stray.zone not in (
        None,
        before.zone,
    ):
        return SERVER_CORRECTED, (
            f"a point {where} read as served from the other end in the middle of a game, "
            f"between two points both served from the {before.zone} side: it is the "
            f"{stray.zone}-side point between them, served by the game's server - its serve "
            "was not seen and another hit was taken for it"
        )
    return STRAY_UNDETERMINED, (
        f"UNDETERMINED - whether the point {where} belongs to its game: it was read as served "
        "from the other end by the other player, and the serving sides around it do not say "
        "whether it is a missed-serve point of this game or a ball hit back between points. "
        "It is left in the count. What would resolve it: watching it."
    )


def _game(points: Sequence[RulePoint]) -> tuple[Game, list[Finding]]:
    """Builds one game from its points and checks its sides and length."""
    keys = tuple(point.key for point in points)
    first = points[0]
    findings = []
    problem = ""
    wrong = [
        (number, point)
        for number, point in enumerate(points, start=1)
        if point.zone is not None and point.zone != serving_side(number - 1)
    ]
    span = f"{first.start:.0f}-{points[-1].finish:.0f}s"
    if wrong:
        number, point = wrong[0]
        problem = f"point {number} was served from the {point.zone} side"
        findings.append(
            Finding(
                SIDES_WRONG,
                keys,
                f"UNDETERMINED - how many points the game at {span} had: its point {number} "
                f"(at {point.start:.0f}s) was served from the {point.zone} side, and by the "
                f"rules point {number} of a game is served from the "
                f"{serving_side(number - 1)} side. A point before it was missed, an extra one "
                "was found, a side was misread, or the players served from the wrong side. "
                "Nothing was changed, and no unseen winner in this game is settled by the "
                "score. What would resolve it: watching "
                f"{_before(points, number)}.",
            )
        )
    return Game(keys, first.server, first.end, trusted=not problem, problem=problem), findings


def _before(points: Sequence[RulePoint], number: int) -> str:
    """Where to look for the point missing before a game's point `number`."""
    if number == 1:
        return f"the minute before {points[0].start:.0f}s, where the game's first point should be"
    return (
        f"{points[number - 2].finish:.0f}-{points[number - 1].start:.0f}s, the break the "
        "missing point would be in"
    )


def _fit_entered(
    games: Sequence[Game],
    entered: Sequence[EnteredSet],
    scoring: ScoringConfig,
    by_key: Mapping[int, RulePoint],
) -> tuple[list[SetSpan] | None, str]:
    """Splits the games into sets as the entered score says, if it fits.

    Returns:
        (the sets, "") when it fits; (None, where it first fails to, in
        words) otherwise.
    """
    spans = []
    at = 0

    def when(index: int) -> str:
        """When game `index` began."""
        return f"{by_key[games[index].keys[0]].start:.0f}s"

    for number, one in enumerate(entered, start=1):
        length = 1 if _is_match_tiebreak(one, scoring) else one.games
        chunk = games[at : at + length]
        name = f"set {number} ({one.host}-{one.guest})"
        if len(chunk) != length:
            return None, (
                f"{name} needs {length} game(s) from game {at + 1} on, and {len(chunk)} "
                "were found"
            )
        early = next((place for place, game in enumerate(chunk[:-1]) if game.tiebreak), None)
        if early is not None:
            return None, (
                f"a tiebreak was found as game {at + early + 1} (from {when(at + early)}), "
                f"before {name}'s {length} games were played"
            )
        tiebreak_set = length == 1 or (
            scoring.tiebreak_at is not None and length == 2 * scoring.tiebreak_at + 1
        )
        if chunk[-1].tiebreak != tiebreak_set:
            last = at + length - 1
            what = "ends in a tiebreak, and" if tiebreak_set else "has no tiebreak, and"
            found = "is not one" if tiebreak_set else "is one"
            return None, (
                f"{name} {what} its last game, game {last + 1} (from {when(last)}), {found}"
            )
        spans.append(SetSpan(at, at + length, True, one))
        at += length
    if at != len(games):
        return None, (
            f"{len(games) - at} game(s) from {when(at)} are left over after the last "
            "entered set"
        )
    return spans, ""


def _is_match_tiebreak(entered: EnteredSet, scoring: ScoringConfig) -> bool:
    """Whether an entered set is a match tiebreak, written in points or as 1-0."""
    if not scoring.match_tiebreak:
        return False
    return entered.games == 1 or max(entered.host, entered.guest) >= scoring.match_tiebreak_points


def _spans(set_starts: Sequence[int], total: int, games: Sequence[Game]) -> list[SetSpan]:
    """Turns the set starts found while reading the games into set spans.

    Args:
        set_starts: Game index where each set begins, first one 0.
        total: Number of games.
        games: The games, to tell a set ended by a tiebreak.

    Returns:
        One span per set; a span is complete when the next set's start is
        known to follow it (or it ends in a tiebreak).
    """
    if total == 0:
        return []
    starts = sorted(set(start for start in set_starts if start < total)) or [0]
    spans = []
    for index, first in enumerate(starts):
        stop = starts[index + 1] if index + 1 < len(starts) else total
        complete = index + 1 < len(starts) or (stop > first and games[stop - 1].tiebreak)
        spans.append(SetSpan(first, stop, complete))
    return spans


def _sets(games: Sequence[Game]) -> list[SetSpan]:
    """Splits the games into sets where a tiebreak ends one."""
    spans = []
    first = 0
    for index, game in enumerate(games):
        if game.tiebreak:
            spans.append(SetSpan(first, index + 1, True))
            first = index + 1
    if first < len(games):
        spans.append(SetSpan(first, len(games), False))
    return spans


def _between_games(
    games: Sequence[Game],
    spans: Sequence[SetSpan],
    by_key: Mapping[int, RulePoint],
    names: Mapping[str, str],
) -> list[Finding]:
    """What players are supposed to do between games - reported, never used."""
    findings = []
    set_first = {index: span.first for span in spans for index in range(span.first, span.stop)}
    for index in range(1, len(games)):
        before, after = games[index - 1], games[index]
        new_set = set_first[index] == index
        played = index - set_first[index - 1]
        if before.server is None or after.server is None:
            continue
        when = f"{by_key[after.keys[0]].start:.0f}s"
        if after.server == before.server:
            what = "the first game of the next set" if new_set else "two games running"
            findings.append(
                Finding(
                    SERVE_ORDER,
                    after.keys[:1],
                    f"{names[after.server]} served {what} (from {when}) straight after serving "
                    f"{'the tiebreak first' if before.tiebreak else 'the game before'}. By the "
                    "rules the serve alternates every game, and whoever served first in a "
                    "tiebreak receives first in the next set. Players do get this wrong, so "
                    "nothing was changed; if instead the tracker has the two players swapped "
                    f"from there on, every point after {when} is credited to the wrong player. "
                    "What would resolve it: looking at who serves at that time.",
                )
            )
        if before.end is None or after.end is None or before.tiebreak:
            continue
        changed = (before.end == after.end) == (before.server != after.server)
        if changed != changes_ends_after(played):
            did, should = ("changed", "stay") if changed else ("did not change", "change")
            findings.append(
                Finding(
                    ENDS,
                    after.keys[:1],
                    f"By the serving ends, the players {did} ends before the game at {when}; "
                    f"by the rules they {should} there (ends change after every odd game of a "
                    "set). Players do get this wrong, and a misjudged change of ends looks the "
                    "same, so nothing was changed. What would resolve it: looking at who is at "
                    "each end at that time.",
                )
            )
    return findings


def build_structure(
    points: Sequence[RulePoint],
    scoring: ScoringConfig | None = None,
    entered: Sequence[EnteredSet] = (),
    names: Mapping[str, str] | None = None,
) -> Structure:
    """Works out the match's games, tiebreaks and sets from the serving pattern.

    A game is a run of points served by one player from one end. A
    single point by the other server inside a run is judged by the
    serving sides around it (`_stray`); a single point between two runs
    is not a game. At six-all the points are read as a tiebreak when
    they are served as one (`_take_tiebreak`). Sets end at a tiebreak,
    or where the user's entered score says when it fits the games found.

    Args:
        points: Every point in order - first-serve faults already folded
            into their point.
        scoring: The format; the standard one if omitted.
        entered: The score the user entered, if any.
        names: Display name per person, for the findings; "A"/"B" if
            omitted.

    Returns:
        The structure, with everything the rules found along the way.
    """
    scoring = scoring or ScoringConfig()
    names = names or {person: f"player {person}" for person in PEOPLE}
    points = list(points)
    by_key = {point.key: point for point in points}
    games: list[Game] = []
    findings: list[Finding] = []
    dropped: dict[int, str] = {}
    servers: dict[int, tuple[str, str | None]] = {}
    set_games = sets_done = 0
    six_all = None if scoring.tiebreak_at is None else 2 * scoring.tiebreak_at
    # Where each set begins (game index), and whether the start of the set
    # being played now is known. It is known at the start of the match,
    # after a tiebreak, and where the entered score ends a set; otherwise
    # (no score entered, no tiebreak) the rules cannot say where a set
    # ended - games carry no winners here - so the count of games in the
    # current set is not known either.
    set_starts = [0]
    from_entered: set[int] = set()
    start_known = True
    unknown_ends = False
    said_not_tiebreak = -1
    # No score entered: the recording may have begun part-way through a
    # set, so until a set end is found a tiebreak may come at any count
    # (`_opening_tiebreak`) - read only off an exact fit across a change
    # of ends.
    open_set = not entered and six_all is not None
    said_nearly = False

    def nearly(index: int) -> None:
        """Reports, once, a tiebreak the points from `index` fit but for one point."""
        nonlocal said_nearly
        bad = _nearly_opening(points, index)
        if said_nearly or bad is None:
            return
        said_nearly = True
        odd = points[bad]
        who = "with no server" if odd.server is None else f"by {names[odd.server]}"
        findings.append(
            Finding(
                OPENING_TIEBREAK,
                tuple(point.key for point in points[index : index + _OPEN_PROBE]),
                f"UNDETERMINED - whether a tiebreak began at {points[index].start:.0f}s: no "
                "score was entered, so the recording may have begun part-way through a set. "
                f"Of the {_OPEN_PROBE} points from {points[index].start:.0f}s, "
                f"{_OPEN_PROBE - 1} are served as a tiebreak's first {_OPEN_PROBE} are (one "
                "point, then two each, from the deuce side, the players changing ends after "
                f"the sixth); the point at {odd.start:.0f}s is not - it was read as served "
                f"{who} from the {odd.end} end, {odd.zone} side. They are read as ordinary "
                "games, and nothing is changed. What would resolve it: watching the point at "
                f"{odd.start:.0f}s, or entering the final score with the tiebreak's points in "
                "brackets.",
            )
        )

    at = 0
    while at < len(points):
        point = points[at]
        if point.server is None:
            findings.append(
                Finding(
                    NO_SERVER,
                    (point.key,),
                    f"UNDETERMINED - who served the point at {point.start:.0f}s: no serve was "
                    "seen and the hitter was not identified. It is left out of the games the "
                    "rules check. What would resolve it: watching it.",
                )
            )
            games.append(Game((point.key,), None, point.end, trusted=False, problem="no server"))
            at += 1
            continue
        deciding = (
            scoring.match_tiebreak
            and start_known
            and sets_done == scoring.best_of - 1
            and not set_games
        )
        # With the set's start unknown, a tiebreak can begin at any count
        # that is twelve games after some possible set end: twelve itself,
        # or eighteen and over (an earlier set takes six games at least).
        plausible = six_all is not None and (
            set_games == six_all or (not start_known and set_games >= six_all + 6)
        )
        target = 0
        opening = None
        if open_set and sets_done == 0 and set_games < six_all:
            opening = _opening_tiebreak(points, at, not games)
            if opening is None:
                nearly(at)
        if opening is not None:
            target = scoring.tiebreak_points
        elif deciding and _fits_tiebreak(points, at):
            target = scoring.match_tiebreak_points
        elif plausible and _fits_tiebreak(points, at):
            target = scoring.tiebreak_points
        elif set_games == six_all and start_known and said_not_tiebreak != sets_done:
            said_not_tiebreak = sets_done
            findings.append(
                Finding(
                    NOT_A_TIEBREAK,
                    (point.key,),
                    f"UNDETERMINED - what was played from {point.start:.0f}s: twelve games "
                    "came before it, so by the rules a tiebreak starts here, but the points "
                    "are not served as a tiebreak's are (one point, then two each). A game "
                    "was miscounted before it, or its points were missed. They are read as "
                    "ordinary games. What would resolve it: watching from that time.",
                )
            )
        if target:
            if not start_known and target == scoring.tiebreak_points:
                # Twelve games precede a set's tiebreak, so this set began
                # twelve games ago - which is where the one before it ended.
                begins = len(games) - six_all
                if begins > set_starts[-1]:
                    # Two sets take twelve games at least: a longer stretch
                    # before this one holds a set end nothing here can place.
                    unknown_ends = unknown_ends or begins - set_starts[-1] >= six_all
                    set_starts.append(begins)
                    sets_done += 1
            stated = entered[sets_done] if start_known and sets_done < len(entered) else None
            taken = _take_tiebreak(points, at, target, tiebreak_length(stated, target), opening)
            dropped.update(taken.dropped)
            found, problem = _tiebreak_findings(taken, names)
            findings.extend(found)
            server, end = point.server, point.end
            if opening is not None:
                number, server, end = opening
                findings.append(_opening_finding(taken, number, len(games), by_key, names))
                if number > 1:
                    problem = "; ".join(
                        filter(None, [f"points 1-{number - 1} before the recording", problem])
                    )
            games.append(Game(taken.keys, server, end, True, target, not problem, problem))
            at = taken.stop
            set_games, sets_done = 0, sets_done + 1
            set_starts.append(len(games))
            start_known = True
            continue
        run = [point]
        stop = at + 1
        while stop < len(points):
            nxt = points[stop]
            if _same(nxt, point):
                run.append(nxt)
                stop += 1
                continue
            twelfth = six_all is not None and set_games == six_all - 1
            # This game ends the set by the entered score, and a match
            # tiebreak is what comes next.
            before_match_tiebreak = (
                scoring.match_tiebreak
                and start_known
                and sets_done == scoring.best_of - 2
                and sets_done < len(entered)
                and set_games + 1 == entered[sets_done].games
            )
            # With the set's start unknown, the next game may be a late
            # six-all too (see `plausible` above).
            late = (
                not start_known and six_all is not None and set_games + 1 >= six_all + 6
            )
            starts_tiebreak = (twelfth or before_match_tiebreak or late) and _fits_tiebreak(
                points, stop
            )
            if open_set and sets_done == 0 and set_games + 1 < six_all:
                starts_tiebreak = starts_tiebreak or (
                    _opening_tiebreak(points, stop, False) is not None
                )
                nearly(stop)
            if stop + 1 < len(points) and _same(points[stop + 1], point) and not starts_tiebreak:
                kind, why = _stray(run[-1], nxt, points[stop + 1])
                if kind == DROPPED:
                    dropped[nxt.key] = why
                else:
                    if kind == SERVER_CORRECTED:
                        servers[nxt.key] = (point.server, point.end)
                        nxt = replace(nxt, server=point.server, end=point.end)
                    run.append(nxt)
                    findings.append(Finding(kind, (nxt.key,), why))
                stop += 1
                continue
            break
        if len(run) == 1 and stop < len(points) and games:
            follower = points[stop]
            if follower.server == point.server and (point.zone, follower.zone) == (DEUCE, AD):
                servers[point.key] = (follower.server, follower.end)
                points[at] = replace(point, end=follower.end)
                findings.append(
                    Finding(
                        SERVER_CORRECTED,
                        (point.key,),
                        f"the point at {point.start:.0f}s was read as served from the other "
                        "end, but it is the deuce-side point the next game otherwise lacks: "
                        "taken for that game's first point",
                    )
                )
                continue
            dropped[point.key] = (
                f"a single point at {point.start:.0f}s between two games, served by a different "
                "player or from a different end than either: one point is not a game, so this "
                "was a ball hit between games"
            )
            at = stop
            continue
        game, found = _game(run)
        games.append(game)
        findings.extend(found)
        set_games += 1
        at = stop
        if start_known and sets_done < len(entered):
            # The entered score says how many games this set had; a set
            # that is not decided by a tiebreak ends on its last one.
            one = entered[sets_done]
            ends_in_tiebreak = six_all is not None and one.games == six_all + 1
            if not _is_match_tiebreak(one, scoring) and not ends_in_tiebreak:
                if set_games == one.games:
                    set_games, sets_done = 0, sets_done + 1
                    set_starts.append(len(games))
                    from_entered.add(len(games))
        elif start_known and set_games >= 6:
            # Past six games with no score to say otherwise, the set may
            # have ended on any of them: from here its count is unknown.
            start_known = False
    spans, misfit = _fit_entered(games, entered, scoring, by_key) if entered else (None, "")
    used = spans is not None
    if entered and not used:
        wanted = ", ".join(
            f"{one.host}-{one.guest}" + ("" if one.tiebreak is None else f"({one.tiebreak})")
            for one in entered
        )
        counts = [span.stop - span.first for span in _sets(games)]
        findings.append(
            Finding(
                ENTERED_SCORE,
                (),
                f"UNDETERMINED - how the entered score ({wanted}) lines up with the games "
                f"found: it needs sets of {[_span_games(one, scoring) for one in entered]} "
                f"game(s) (a tiebreak counted as one), and the serving pattern gives {counts}: "
                f"{misfit}. A game was missed or an extra one found, or the score was entered "
                "wrongly. "
                "The entered score was not used. What would resolve it: the game-by-game list "
                "in review shows where a server served twice running or a game is short.",
            )
        )
    if not start_known and six_all is not None and len(games) - set_starts[-1] >= six_all:
        unknown_ends = True
    if not used:
        # An entered score that does not fit the games found is not used,
        # here either: only the set ends the serving pattern itself showed.
        kept = [start for start in set_starts if start not in from_entered]
        spans = _spans(kept, len(games), games)
        if entered and any(
            span.stop - span.first >= (six_all or 12) and not games[span.stop - 1].tiebreak
            for span in spans
        ):
            unknown_ends = True
    if unknown_ends:
        why, fix = "with no final score entered,", "entering the final score"
        if entered:
            why = "the entered score does not fit the games found (see above), and without it"
            fix = "the game-by-game list in review, then the score entered again if it was wrong"
        findings.append(
            Finding(
                SET_ENDS,
                (),
                f"UNDETERMINED - where the sets end: {why} a set "
                "that is not decided by a tiebreak has nothing in the serving pattern to "
                "mark its end (that needs who won each game). Sets were split only at "
                f"tiebreaks. What would resolve it: {fix}.",
            )
        )
    for game in games:
        length = len(game.keys)
        if game.tiebreak or not game.trusted:
            continue
        last = game is games[-1] or game is games[0]
        odd = scoring.ad_scoring and length >= 7 and length % 2 == 1
        if (length < 4 and not last) or odd:
            start = by_key[game.keys[0]].start
            findings.append(
                Finding(
                    GAME_LENGTH,
                    game.keys,
                    f"UNDETERMINED - how many points the game at {start:.0f}s had: {length} "
                    "were found, and no game has that many (a game is four points at least, "
                    "and once it reaches deuce it ends two points later, so an even number). "
                    "A point was missed or an extra one found; the serving sides do not say "
                    "where. No unseen winner in it is settled. What would resolve it: watching "
                    "that game.",
                )
            )
    findings.extend(_between_games(games, spans, by_key, names))
    structure = Structure(tuple(games), tuple(spans), dropped, servers, tuple(findings), used)
    logger.info(
        "Rules: %d game(s) in %d set(s), %d point(s) dropped, %d server(s) corrected, "
        "%d finding(s)",
        len(games),
        len(spans),
        len(dropped),
        len(servers),
        len(findings),
    )
    return structure


def _span_games(entered: EnteredSet, scoring: ScoringConfig) -> int:
    """Games an entered set takes up in the structure."""
    return 1 if _is_match_tiebreak(entered, scoring) else entered.games


# --------------------------------------------------------------------------
# Winners: what every legal reading agrees on
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    """What the rules say about one game's unseen winners.

    Attributes:
        keys: The game's points, in order.
        tiebreak: Whether it is a tiebreak.
        settled: Point key -> who won it, for every unseen winner all
            legal readings agree on.
        shares: Point key -> in how many of the legal readings player A
            won it, for every unseen winner the readings do not agree
            on. Out of `readings`. A count, not a finding.
        readings: How many legal readings are left; None when the game
            was not enumerated (see `reason`).
        winner: Who won the game, when every reading agrees (or every
            winner was given).
        reason: Why nothing, or not everything, was settled; "" when
            every unseen winner was.
    """

    keys: tuple[int, ...]
    tiebreak: bool = False
    settled: dict[int, str] = field(default_factory=dict)
    shares: dict[int, int] = field(default_factory=dict)
    readings: int | None = None
    winner: str | None = None
    reason: str = ""

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field.
        """
        return {
            "keys": list(self.keys),
            "tiebreak": self.tiebreak,
            "settled": {str(key): who for key, who in self.settled.items()},
            "shares": {str(key): count for key, count in self.shares.items()},
            "readings": self.readings,
            "winner": self.winner,
            "reason": self.reason,
        }


def game_readings(
    game: Game,
    winners: Mapping[int, str | None],
    scoring: ScoringConfig,
) -> tuple[list[tuple[str, ...]] | None, str]:
    """Every way a game's points could have gone that makes a legal game.

    Args:
        game: The game or tiebreak.
        winners: Point key -> who won it, None when not known.
        scoring: The format.

    Returns:
        (the readings - each one winner per point - or None when the
        game is not enumerated, why not). An empty list means no legal
        reading exists.
    """
    if not game.trusted:
        return None, f"its points cannot be counted on: {game.problem}"
    known = [winners.get(key) for key in game.keys]
    unknown = [place for place, winner in enumerate(known) if winner is None]
    if len(unknown) > scoring.max_unknown:
        return None, f"{len(unknown)} unseen winners: too many to check"
    found = []
    for guess in itertools.product(PEOPLE, repeat=len(unknown)):
        reading = list(known)
        for place, winner in zip(unknown, guess):
            reading[place] = winner
        if game.tiebreak:
            over = tiebreak_over_at(reading, game.target)
        else:
            over = game_over_at(reading, scoring.ad_scoring)
        if over == len(reading):
            found.append(tuple(reading))
    return found, ""


def _game_winner(reading: Sequence[str]) -> str:
    """Who won a legal game: whoever won its last point."""
    return reading[-1]


def _set_allows(
    games: Sequence[Game],
    winners: Sequence[str],
    entered: EnteredSet | None,
    scoring: ScoringConfig,
    host: str,
) -> bool:
    """Whether a complete set's games can have gone to these winners."""
    if len(games) == 1:
        return entered is None or (winners[0] == host) == (entered.host > entered.guest)
    tally = {person: 0 for person in PEOPLE}
    for game, winner in zip(games, winners):
        level = tally["A"] == tally["B"] == scoring.tiebreak_at
        if set_over(tally["A"], tally["B"], scoring) or (game.tiebreak and not level):
            return False
        tally[winner] += 1
    if not set_over(tally["A"], tally["B"], scoring):
        return False
    return entered is None or tally[host] == entered.host


def _whole_set(span: SetSpan, scoring: ScoringConfig) -> bool:
    """Whether a span is known to be exactly one set, so it can be checked as one."""
    length = span.stop - span.first
    if not span.complete or length > scoring.max_set_games:
        return False
    if span.entered is not None or length == 1:
        return True
    return scoring.tiebreak_at is not None and length == 2 * scoring.tiebreak_at + 1


def _tiebreak_matches(reading: Sequence[str], entered: EnteredSet | None) -> bool:
    """Whether a tiebreak reading has the loser's points the user entered."""
    if entered is None or entered.tiebreak is None:
        return True
    return len(reading) - reading.count(reading[-1]) == entered.tiebreak


def settle(
    structure: Structure,
    winners: Mapping[int, str | None],
    scoring: ScoringConfig | None = None,
    host: str = "A",
) -> tuple[list[Verdict], list[Finding]]:
    """Settles the unseen winners every legal reading of the match agrees on.

    Each game's readings are found (`game_readings`), then cut down to
    those whose game winner some legal reading of the whole set allows:
    the set's games must not run on past its end, it must end on its
    last game, a tiebreak comes at six-all, and the host's games must
    match the entered score when there is one. Only a stretch known to
    be exactly one set is checked that way - one that ends in a tiebreak
    after twelve games, or one the entered score marks out. An unseen
    winner is settled when every reading left agrees on it; for the
    others the verdict says in how many readings each went to player A.

    The first and last games of the match are not settled unless the
    entered score fitted: the recording may cut them short.

    What is settled is only as sound as the winners handed in: hand in
    only winners that can be relied on.

    Args:
        structure: From `build_structure`.
        winners: Point key -> who won it ("A"/"B"), None when not known.
        scoring: The format; the standard one if omitted.
        host: Which person the entered score's first number belongs to.

    Returns:
        (one verdict per game, findings about sets that do not add up).
    """
    scoring = scoring or ScoringConfig()
    games = structure.games
    found: list[tuple[list[tuple[str, ...]] | None, str]] = []
    for index, game in enumerate(games):
        edge = index in (0, len(games) - 1) and not structure.entered_used
        if edge and not game.tiebreak:
            found.append((None, "may be cut short: the first or last game tracked"))
        else:
            found.append(game_readings(game, winners, scoring))
    findings = []
    for span in structure.sets:
        indexes = range(span.first, span.stop)
        if not _whole_set(span, scoring):
            continue
        options = [
            sorted({_game_winner(r) for r in found[i][0]}) if found[i][0] else list(PEOPLE)
            for i in indexes
        ]
        chunk = games[span.first : span.stop]
        legal = [
            combo
            for combo in itertools.product(*options)
            if _set_allows(chunk, combo, span.entered, scoring, host)
        ]
        allowed = [{combo[place] for combo in legal} for place in range(len(chunk))]
        if not legal:
            first = games[span.first].keys[:1]
            score = "" if span.entered is None else (
                f" at the entered score of {span.entered.host}-{span.entered.guest}"
            )
            findings.append(
                Finding(
                    SET_ILLEGAL if span.entered is None else ENTERED_SCORE,
                    first,
                    f"UNDETERMINED - how the set of {len(chunk)} game(s) went: with the "
                    f"winners that were seen, no way of filling in the rest makes a legal set"
                    f"{score}. A seen winner is wrong, a game was miscounted"
                    f"{', or the score was entered wrongly' if score else ''}. Each game is "
                    "settled on its own instead. What would resolve it: confirming the seen "
                    "winners of its games in review.",
                )
            )
            continue
        for place, index in enumerate(indexes):
            readings, why = found[index]
            if not readings:
                continue
            kept = [r for r in readings if _game_winner(r) in allowed[place]]
            if games[index].tiebreak and kept:
                fitting = [r for r in kept if _tiebreak_matches(r, span.entered)]
                if not fitting:
                    findings.append(
                        Finding(
                            ENTERED_SCORE,
                            games[index].keys[:1],
                            "UNDETERMINED - how many points the tiebreak had: the entered "
                            f"score gives its loser {span.entered.tiebreak} point(s), and no "
                            f"tiebreak of the {len(games[index].keys)} points found ends that "
                            "way. A point of it was missed or an extra one found, or the "
                            "tiebreak score was entered wrongly. The entered tiebreak score "
                            "was not used. What would resolve it: watching the tiebreak.",
                        )
                    )
                kept = fitting or kept
            found[index] = (kept or readings, why)
    verdicts = []
    for game, (readings, why) in zip(games, found):
        unknown = [key for key in game.keys if winners.get(key) is None]
        if readings is None:
            verdicts.append(Verdict(game.keys, game.tiebreak, reason=why if unknown else ""))
            continue
        if not readings:
            verdicts.append(
                Verdict(
                    game.keys,
                    game.tiebreak,
                    readings=0,
                    reason="no way for these points to make one "
                    f"{'tiebreak' if game.tiebreak else 'game'}: a point was missed, an extra "
                    "one found, or a seen winner is wrong",
                )
            )
            continue
        place_of = {key: place for place, key in enumerate(game.keys)}
        counts = {key: sum(r[place_of[key]] == "A" for r in readings) for key in unknown}
        settled = {
            key: "A" if count else "B"
            for key, count in counts.items()
            if count in (0, len(readings))
        }
        loose = {key: count for key, count in counts.items() if key not in settled}
        game_winners = {_game_winner(reading) for reading in readings}
        verdicts.append(
            Verdict(
                keys=game.keys,
                tiebreak=game.tiebreak,
                settled=settled,
                shares=loose,
                readings=len(readings),
                winner=game_winners.pop() if len(game_winners) == 1 else None,
                reason=""
                if not loose
                else f"{len(loose)} unseen winner(s) could go more than one way "
                f"({len(readings)} legal readings)",
            )
        )
    logger.info(
        "Rules: %d unseen winner(s) settled, %d left with more than one legal reading",
        sum(len(v.settled) for v in verdicts),
        sum(len(v.shares) for v in verdicts),
    )
    return verdicts, findings
