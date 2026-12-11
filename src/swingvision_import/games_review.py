"""The "Games & sets" review step for a SwingVision Shots reconstruction.

Point review settles who won each point; this settles what the points add
up to. A reconstruction takes its game boundaries from changes of server
(`reconstruct.assign_boundaries_by_server`) - seen, not inferred - but a
game's *winner* and a set's tally still rest on the point winners, and a
recording can drop a point, keep a stray one, or join two games. So:

- `view` builds the match's games and sets from the staged points, the
  score they must add up to (the Sets sheet, or a score the uploader
  entered - `target`), and the reviewer's own decisions, and lists every
  **discrepancy**: a game whose points do not finish a game by the rules,
  a game served by both players, a set whose games do not add up to the
  score, games beyond the score.
- `apply_action` records a reviewer's decision - a game won by one
  player, a point that was not played, two games merged or one split, a
  set's score accepted as the sheet has it or as counted - each with an
  audit entry (who, when, what). Staged JSON only
  (`MatchRecord.games_review`), never a database column.
- `unresolved` is the finalize gate, in the same style as
  `review.unresolved_flags`: a match with an open discrepancy cannot be
  loaded.
- `rebuild` writes the resolved structure onto the record's sets (game
  and point numbers, tiebreak marks, set rows), and drops points marked
  not played. `review.retally_sets` calls it at finalize.

Nothing here fills in a game winner on its own. When exactly one way of
giving the open games of a set adds up to its score, that is offered as a
**suggestion** the reviewer can accept (recorded as their decision, with
`via: "suggestion"`), never applied silently.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .records import MatchRecord, PointRecord, SetRecord

HOST = "host"
GUEST = "guest"
NOBODY = "none"
WINNERS = (HOST, GUEST)

UNFINISHED_GAME = "unfinished_game"
MIXED_SERVER = "mixed_server"
SET_SCORE = "set_score"
EXTRA_GAMES = "extra_games"

ACTIONS = ("game_won", "not_played", "merge", "split", "accept_set", "undo")

_SET_GAMES = 6
_TIEBREAK_POINTS = 7
_MATCH_TIEBREAK_POINTS = 10
_GAME_POINTS = 4


def applies(record: MatchRecord) -> bool:
    """Whether a record gets this review: a SwingVision Shots reconstruction.

    Args:
        record: A staged match.

    Returns:
        True when it was not tracked and every point traces back to its
        shots (`source_point_number`); a direct (Pro) parse and the
        tracker's own staging have their own structure.
    """
    if record.tracking is not None:
        return False
    points = [point for set_record in record.sets for point in set_record.points]
    return bool(points) and all(point.source_point_number is not None for point in points)


def build_target(
    sheet_sets: Iterable[tuple[int, int]] | None,
    entered: Sequence | None = None,
) -> dict | None:
    """The score a match's games must add up to, and where it came from.

    An entered score (the uploader's own, `rules.parse_score`) outranks
    the Sets sheet, which is SwingVision's own summary and has been wrong
    before.

    Args:
        sheet_sets: (host games, guest games) per set from the Sets sheet,
            or None/empty when there is no usable sheet (a merged
            multi-part match has none).
        entered: `rules.EnteredSet`s the uploader typed in, or None.

    Returns:
        `{"source": "entered" | "sets_sheet", "sets": [...]}`, each set
        `{"set_number", "games_won", "games_lost"}` - a match tiebreak
        written in points (10-8) is one game, 1-0 or 0-1, marked
        `"match_tiebreak": True`; None when neither is available.
    """
    if entered:
        sets = [(one.host, one.guest) for one in entered]
        source = "entered"
    else:
        sets = list(sheet_sets or [])
        source = "sets_sheet"
    if not sets:
        return None
    rows = []
    for number, (won, lost) in enumerate(sets, start=1):
        if max(won, lost) >= _MATCH_TIEBREAK_POINTS:
            rows.append(
                {
                    "set_number": number,
                    "games_won": int(won > lost),
                    "games_lost": int(lost > won),
                    "match_tiebreak": True,
                }
            )
        else:
            rows.append({"set_number": number, "games_won": won, "games_lost": lost})
    return {"source": source, "sets": rows}


def new_block(target: dict | None) -> dict:
    """An empty `MatchRecord.games_review` block for a fresh import."""
    return {"target": target, "decisions": [], "audit": []}


# --------------------------------------------------------------------------
# The view
# --------------------------------------------------------------------------


@dataclass
class GameView:
    """One game as the review step sees it.

    Attributes:
        set_number: Its set, as the view cuts sets.
        game_number: Its number within that set.
        points: Its points (those marked not played left out), in order.
        tiebreak: Whether it is a set's tiebreak.
        server: HOST or GUEST, or "mixed" when both served points of it.
        winner: HOST, GUEST, NOBODY (left unfinished by the reviewer:
            the match stopped during it) or None when not known.
        decided: Whether the winner is the reviewer's decision rather
            than counted from the points.
    """

    set_number: int
    game_number: int
    points: list[PointRecord]
    tiebreak: bool
    server: str
    winner: str | None
    decided: bool = False

    @property
    def first(self) -> int:
        """The source point number the game begins with."""
        return self.points[0].source_point_number


@dataclass
class SetView:
    """One set as the review step sees it.

    Attributes:
        set_number: 1-based.
        games: Its games, in order.
        target: (host games, guest games) it must add up to, or None.
        accepted: "score" or "counted" when the reviewer accepted the
            set as the target has it or as its games count; None.
    """

    set_number: int
    games: list[GameView]
    target: tuple[int, int] | None = None
    accepted: str | None = None

    @property
    def counted(self) -> tuple[int, int]:
        """(host games, guest games) from the games whose winner is known."""
        return (
            sum(game.winner == HOST for game in self.games),
            sum(game.winner == GUEST for game in self.games),
        )

    @property
    def tally(self) -> tuple[int, int]:
        """The set row that will be stored: the target if accepted as such."""
        if self.accepted == "score" and self.target is not None:
            return self.target
        return self.counted


@dataclass
class View:
    """The whole match as the review step sees it.

    Attributes:
        sets: The sets, each with its games.
        not_played: Source point numbers the reviewer marked not played.
        discrepancies: Everything that does not add up, each a dict with
            `id`, `kind`, `set_number`, `games` (game numbers in that
            set), `message`, and for an open game `suggestion` (or None).
        target: The block's target, as stored.
    """

    sets: list[SetView] = field(default_factory=list)
    not_played: list[int] = field(default_factory=list)
    discrepancies: list[dict] = field(default_factory=list)
    target: dict | None = None

    @property
    def games(self) -> list[GameView]:
        """Every game, in order."""
        return [game for one in self.sets for game in one.games]


def _block(record: MatchRecord) -> dict:
    """The record's games_review block, with every key present."""
    block = dict(record.games_review or {})
    block.setdefault("target", None)
    block.setdefault("decisions", [])
    block.setdefault("audit", [])
    return block


def _ordered_points(record: MatchRecord) -> list[tuple[tuple[int, int], PointRecord]]:
    """((staged set, staged game), point) for every point, in play order."""
    pairs = [
        ((set_record.set_number, point.game_number), point)
        for set_record in record.sets
        for point in set_record.points
    ]
    return sorted(pairs, key=lambda pair: pair[1].source_point_number)


def _game_winner(
    points: list[PointRecord], tiebreak: bool, ad_scoring: bool, first_to: int | None = None
) -> str | None:
    """Who won a game, when its known winners finish it exactly at its last point.

    Args:
        points: The game's points, in order.
        tiebreak: Whether it is a tiebreak (first to seven, two clear).
        ad_scoring: Advantage (two clear) or no-ad scoring.
        first_to: Points a tiebreak is played to, when not seven (a match
            tiebreak is played to ten).

    Returns:
        HOST or GUEST; None when a winner is not known, the points do
        not finish the game, or the game runs on past its end.
    """
    if any(point.point_won is None for point in points):
        return None
    target = (first_to or _TIEBREAK_POINTS) if tiebreak else _GAME_POINTS
    mine = theirs = 0
    for index, point in enumerate(points):
        mine += bool(point.point_won)
        theirs += not point.point_won
        two_clear = abs(mine - theirs) >= 2 or (not ad_scoring and not tiebreak)
        if max(mine, theirs) >= target and two_clear:
            if index != len(points) - 1:
                return None
            return HOST if mine > theirs else GUEST
    return None


def _set_over(won: int, lost: int, tiebreak_played: bool) -> bool:
    """Whether a set is over at this tally, by the standard rules."""
    leader, margin = max(won, lost), abs(won - lost)
    return tiebreak_played or (leader >= _SET_GAMES and margin >= 2) or leader == _SET_GAMES + 1


def view(record: MatchRecord) -> View:
    """Builds the match's games and sets, and lists what does not add up.

    Games start from the staged boundaries (changes of server at import),
    with the reviewer's merges and splits applied and points marked not
    played left out. Sets are cut at the target's game counts when there
    is a target, else by the rules from the known game winners.

    Args:
        record: A staged reconstruction (`applies`).

    Returns:
        The view. Empty for a record this review does not apply to.
    """
    block = _block(record)
    result = View(target=block["target"])
    if not applies(record):
        return result
    decisions = block["decisions"]
    not_played = {d["point"] for d in decisions if d["action"] == "not_played"}
    merges = {d["before"] for d in decisions if d["action"] == "merge"}
    splits = {d["before"] for d in decisions if d["action"] == "split"}
    won_by = {}
    for decision in decisions:
        if decision["action"] == "game_won":
            won_by[decision["point"]] = decision["winner"]
    accepted = {d["set_number"]: d["use"] for d in decisions if d["action"] == "accept_set"}
    result.not_played = sorted(not_played)

    games: list[list[PointRecord]] = []
    previous = None
    for staged, point in _ordered_points(record):
        number = point.source_point_number
        if number in not_played:
            continue
        boundary = previous is None or staged != previous
        if number in merges:
            boundary = False
        if number in splits:
            boundary = True
        if boundary or not games:
            games.append([point])
        else:
            games[-1].append(point)
        previous = staged

    rows = (block["target"] or {}).get("sets", [])
    target_sets = [(one["games_won"], one["games_lost"]) for one in rows]
    match_tiebreaks = {one["set_number"] for one in rows if one.get("match_tiebreak")}
    sets = _cut_sets(games, target_sets, won_by, record.ad_scoring, match_tiebreaks)
    for number, one in enumerate(sets, start=1):
        one.accepted = accepted.get(number)
    result.sets = sets
    result.discrepancies = _discrepancies(result, target_sets, block["target"])
    return result


def _make_game(
    points: list[PointRecord],
    set_number: int,
    game_number: int,
    tiebreak: bool,
    won_by: dict[int, str],
    ad_scoring: bool,
    first_to: int | None = None,
) -> GameView:
    """One GameView, its winner decided by the reviewer or counted."""
    servers = {point.is_serving for point in points}
    server = "mixed" if len(servers) > 1 else (HOST if servers.pop() else GUEST)
    decided = [won_by[p.source_point_number] for p in points if p.source_point_number in won_by]
    if decided:
        winner, is_decided = decided[-1], True
    else:
        winner, is_decided = _game_winner(points, tiebreak, ad_scoring, first_to), False
    return GameView(set_number, game_number, points, tiebreak, server, winner, is_decided)


def _cut_sets(
    games: list[list[PointRecord]],
    target_sets: list[tuple[int, int]],
    won_by: dict[int, str],
    ad_scoring: bool,
    match_tiebreaks: frozenset[int] | set[int] = frozenset(),
) -> list[SetView]:
    """Cuts the games into sets: at the target's game counts, else by the rules.

    A set the target marks as a match tiebreak is one tiebreak game played
    to ten points.
    """
    sets: list[SetView] = []
    index = 0
    if target_sets:
        for number, (won, lost) in enumerate(target_sets, start=1):
            super_tiebreak = number in match_tiebreaks
            if super_tiebreak:
                # Its serve changes every two points, so changes of server
                # cut it into short "games": everything left is the one
                # match tiebreak.
                chunk = [[point for game in games[index:] for point in game]]
                chunk = chunk if chunk[0] else []
                index = len(games)
            else:
                count = won + lost
                chunk = games[index : index + count]
                index += count
            seven_six = {won, lost} == {_SET_GAMES + 1, _SET_GAMES}
            views = [
                _make_game(
                    points,
                    number,
                    position,
                    super_tiebreak or (seven_six and position == 2 * _SET_GAMES + 1),
                    won_by,
                    ad_scoring,
                    _MATCH_TIEBREAK_POINTS if super_tiebreak else None,
                )
                for position, points in enumerate(chunk, start=1)
            ]
            sets.append(SetView(number, views, (won, lost)))
        if index < len(games):
            extra = len(target_sets) + 1
            views = [
                _make_game(points, extra, position, False, won_by, ad_scoring)
                for position, points in enumerate(games[index:], start=1)
            ]
            sets.append(SetView(extra, views, None))
        return sets
    current: list[GameView] = []
    for points in games:
        tiebreak = bool(points[0].is_tiebreak_game)
        game = _make_game(
            points, len(sets) + 1, len(current) + 1, tiebreak, won_by, ad_scoring
        )
        current.append(game)
        won = sum(g.winner == HOST for g in current)
        lost = sum(g.winner == GUEST for g in current)
        if _set_over(won, lost, tiebreak):
            sets.append(SetView(len(sets) + 1, current))
            current = []
    if current:
        sets.append(SetView(len(sets) + 1, current))
    return sets


def _where(game: GameView) -> str:
    return f"Set {game.set_number} game {game.game_number}"


def _points_text(game: GameView) -> str:
    numbers = [p.source_point_number for p in game.points]
    return f"point(s) {numbers[0]}-{numbers[-1]}" if len(numbers) > 1 else f"point {numbers[0]}"


def _discrepancies(result: View, target_sets: list, target: dict | None) -> list[dict]:
    """Everything in the view that does not add up, in play order."""
    found: list[dict] = []
    source = "the score you entered" if (target or {}).get("source") == "entered" else (
        "the Sets sheet"
    )
    all_games = result.games
    last = all_games[-1] if all_games else None
    for one in result.sets:
        suggestions = _suggest(one, source)
        for game in one.games:
            if game.decided:
                continue
            if game.server == "mixed" and not game.tiebreak:
                found.append(
                    {
                        "id": f"mixed:{game.first}",
                        "kind": MIXED_SERVER,
                        "set_number": one.set_number,
                        "games": [game.game_number],
                        "message": (
                            f"{_where(game)} ({_points_text(game)}) has points served by both "
                            "players - a game has one server. Split it where the server "
                            "changes, mark a stray point as not played, or say who won it."
                        ),
                        "suggestion": None,
                    }
                )
            if game.winner is None:
                unknown = sum(p.point_won is None for p in game.points)
                why = (
                    f"{unknown} of its points {'has' if unknown == 1 else 'have'} no winner yet"
                    if unknown
                    else "its points do not finish a game by the rules (one may be "
                    "missing from the recording, or a stray one included)"
                )
                if game is last:
                    why += "; it is the last game recorded, so the match may have stopped in it"
                found.append(
                    {
                        "id": f"game:{game.first}",
                        "kind": UNFINISHED_GAME,
                        "set_number": one.set_number,
                        "games": [game.game_number],
                        "message": (
                            f"{_where(game)} ({_points_text(game)}, {len(game.points)} "
                            f"point{'' if len(game.points) == 1 else 's'}) is unfinished: "
                            f"{why}."
                        ),
                        "suggestion": suggestions.get(game.first),
                    }
                )
        found.extend(_set_discrepancy(one, source, bool(target_sets)))
    return found


def _set_discrepancy(one: SetView, source: str, has_target: bool) -> list[dict]:
    """A set-level discrepancy, if its games do not add up to its score."""
    if one.accepted is not None:
        return []
    numbers = [game.game_number for game in one.games]
    if one.target is None:
        if not has_target:
            return []
        return [
            {
                "id": f"set:{one.set_number}",
                "kind": EXTRA_GAMES,
                "set_number": one.set_number,
                "games": numbers,
                "message": (
                    f"{len(one.games)} game(s) come after the last set of {source}. Mark "
                    "their points as not played if they were not part of the match, merge "
                    "games that were split, or keep them as counted."
                ),
                "suggestion": None,
            }
        ]
    won, lost = one.target
    counted = one.counted
    if len(one.games) != won + lost:
        message = (
            f"Set {one.set_number} has {len(one.games)} game(s), but {source} says "
            f"{won}-{lost} ({won + lost} games). A game may be missing from the recording, "
            "or two games joined or one split."
        )
    elif all(game.winner is not None for game in one.games) and counted != (won, lost):
        message = (
            f"Set {one.set_number} counts {counted[0]}-{counted[1]} from its games, but "
            f"{source} says {won}-{lost}."
        )
    else:
        return []
    return [
        {
            "id": f"set:{one.set_number}",
            "kind": SET_SCORE,
            "set_number": one.set_number,
            "games": numbers,
            "message": message,
            "suggestion": None,
        }
    ]


def _suggest(one: SetView, source: str) -> dict[int, dict]:
    """Game winners the set's score forces, when exactly one way adds up.

    Args:
        one: The set.
        source: How to name the score in the reason.

    Returns:
        First source point number of each open game -> `{"winner",
        "reason"}`; empty unless the open games can be given in exactly
        one way that makes the target (all to one player).
    """
    if one.target is None or len(one.games) != sum(one.target):
        return {}
    open_games = [game for game in one.games if game.winner is None and not game.decided]
    if not open_games:
        return {}
    won, lost = one.counted
    need_host, need_guest = one.target[0] - won, one.target[1] - lost
    if need_host < 0 or need_guest < 0 or need_host + need_guest != len(open_games):
        return {}
    if need_host and need_guest:
        return {}  # several ways to share them out: nothing is forced
    winner = HOST if need_host else GUEST
    who = "you" if winner == HOST else "your opponent"
    reason = (
        f"the only way set {one.set_number} adds up to {one.target[0]}-{one.target[1]} "
        f"({source}) is for {who} to have won "
        + ("this game" if len(open_games) == 1 else f"all {len(open_games)} open games")
        + " - a count from the score, not a sighting"
    )
    return {game.first: {"winner": winner, "reason": reason} for game in open_games}


def unresolved(record: MatchRecord) -> list[str]:
    """The finalize gate: every discrepancy still open, as sentences.

    Args:
        record: A staged match.

    Returns:
        One sentence per open discrepancy; empty when the games and sets
        add up (or the review does not apply to this record).
    """
    return [item["message"] for item in view(record).discrepancies]


# --------------------------------------------------------------------------
# Decisions
# --------------------------------------------------------------------------


class GamesReviewError(ValueError):
    """Raised when a games-and-sets decision is invalid."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _int(action: dict, key: str) -> int:
    value = action.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise GamesReviewError(f"{key} must be a whole number.")
    return value


def apply_action(record: MatchRecord, action: dict, *, by: str = "human") -> dict:
    """Records one reviewer decision on the games and sets.

    Args:
        record: The staged reconstruction, updated in place (not saved).
        action: `{"action": ...}` plus its fields:

            * `game_won`: `point` (any source point number in the game),
              `winner` "host" / "guest" - or "none" for the last game
              recorded, when the match stopped during it; optional
              `via` "suggestion" when accepting the suggestion shown.
            * `not_played`: `point`.
            * `merge`: `before` - the source point number that begins
              the later of two games; the two become one.
            * `split`: `before` - a point inside a game, which then
              begins a game of its own.
            * `accept_set`: `set_number`, `use` "score" (store the
              target's tally) or "counted" (store what its games count).
            * `undo`: `decision` - the id of an earlier decision.
        by: Who decided; always "human" from the review UI.

    Returns:
        The audit entry written.

    Raises:
        GamesReviewError: If the review does not apply to this record, the
            action is unknown, or its fields do not fit the match.
    """
    if not applies(record):
        raise GamesReviewError("Games & sets review applies only to a SwingVision import.")
    if not isinstance(action, dict) or action.get("action") not in ACTIONS:
        raise GamesReviewError(f"action must be one of {', '.join(ACTIONS)}.")
    block = _block(record)
    current = view(record)
    kind = action["action"]
    played = {
        p.source_point_number for g in current.games for p in g.points
    }
    entry: dict = {"action": kind}
    if kind == "game_won":
        point = _int(action, "point")
        winner = action.get("winner")
        game = next(
            (g for g in current.games if point in {p.source_point_number for p in g.points}),
            None,
        )
        if game is None:
            raise GamesReviewError(f"No played point {point} in this match.")
        if winner not in (*WINNERS, NOBODY):
            raise GamesReviewError("winner must be host, guest or none.")
        if winner == NOBODY and game is not current.games[-1]:
            raise GamesReviewError(
                "Only the last game recorded can be left unfinished: every other game was "
                "followed by another, so somebody won it."
            )
        via = action.get("via")
        if via not in (None, "suggestion"):
            raise GamesReviewError("via must be 'suggestion' when given.")
        entry.update(point=game.first, winner=winner)
        if via:
            entry["via"] = via
        named = {HOST: "you", GUEST: "your opponent", NOBODY: "nobody (the match stopped)"}
        what = f"{_where(game)} ({_points_text(game)}) marked won by {named[winner]}"
        if via:
            what += ", accepting the suggestion from the score"
    elif kind == "not_played":
        point = _int(action, "point")
        if point not in played:
            raise GamesReviewError(f"No played point {point} in this match.")
        entry["point"] = point
        what = f"Point {point} marked as not played"
    elif kind in ("merge", "split"):
        before = _int(action, "before")
        if before not in played:
            raise GamesReviewError(f"No played point {before} in this match.")
        starts = {g.first for g in current.games}
        if kind == "merge":
            if before not in starts or before == current.games[0].first:
                raise GamesReviewError(f"Point {before} does not begin a game after the first.")
            what = f"The game beginning at point {before} merged into the game before it"
        else:
            if before in starts:
                raise GamesReviewError(f"Point {before} already begins a game.")
            what = f"The game split before point {before}"
        entry["before"] = before
    elif kind == "accept_set":
        number = _int(action, "set_number")
        use = action.get("use")
        one = next((s for s in current.sets if s.set_number == number), None)
        if one is None:
            raise GamesReviewError(f"No set {number} in this match.")
        if use not in ("score", "counted"):
            raise GamesReviewError("use must be 'score' or 'counted'.")
        if use == "score" and one.target is None:
            raise GamesReviewError(f"Set {number} has no score to accept.")
        entry.update(set_number=number, use=use)
        tally = one.target if use == "score" else one.counted
        what = (
            f"Set {number} accepted as {tally[0]}-{tally[1]} "
            + ("(the score given)" if use == "score" else "(as its games count)")
        )
    else:
        decision = _int(action, "decision")
        undone = next((d for d in block["decisions"] if d.get("id") == decision), None)
        if undone is None:
            raise GamesReviewError(f"No active decision {decision}.")
        block["decisions"] = [d for d in block["decisions"] if d is not undone]
        entry["decision"] = decision
        what = f"Undid: {undone.get('what', undone['action'])}"
    entry["id"] = 1 + max((e.get("id", 0) for e in block["audit"]), default=0)
    entry.update(by=by, at=_now(), what=what)
    if kind == "game_won":
        # A newer decision on the same game replaces the older one.
        block["decisions"] = [
            d
            for d in block["decisions"]
            if not (d["action"] == "game_won" and d["point"] == entry["point"])
        ]
    if kind == "accept_set":
        block["decisions"] = [
            d
            for d in block["decisions"]
            if not (d["action"] == "accept_set" and d["set_number"] == entry["set_number"])
        ]
    if kind in ("merge", "split"):
        # Merging where a split was made (or splitting where games were
        # merged) takes the earlier decision back rather than stacking two.
        opposite = "split" if kind == "merge" else "merge"
        cancelled = [
            d
            for d in block["decisions"]
            if d["action"] == opposite and d["before"] == entry["before"]
        ]
        if cancelled:
            block["decisions"] = [d for d in block["decisions"] if d not in cancelled]
            entry["cancels"] = [d["id"] for d in cancelled]
    if kind != "undo" and "cancels" not in entry:
        block["decisions"].append(entry)
    block["audit"].append(entry)
    record.games_review = block
    return entry


# --------------------------------------------------------------------------
# Writing the structure
# --------------------------------------------------------------------------


def rebuild(record: MatchRecord) -> MatchRecord:
    """Writes the resolved games and sets onto the record's sets.

    Every point gets its game and point number from the view, tiebreak
    marks follow the view, each set row is its tally (`SetView.tally`),
    and points marked not played are left out. Called at finalize (after
    the gate) and once at import, so the staged numbering matches what
    the review step shows.

    Args:
        record: A staged reconstruction.

    Returns:
        The same record, updated in place; untouched when the review
        does not apply.
    """
    if not applies(record):
        return record
    current = view(record)
    rebuilt = []
    for one in current.sets:
        points = []
        for game in one.games:
            for number, point in enumerate(game.points, start=1):
                point.game_number = game.game_number
                point.point_number = number
                point.is_tiebreak_game = game.tiebreak
                points.append(point)
        won, lost = one.tally
        tiebreak = bool(one.games) and one.games[-1].tiebreak
        rebuilt.append(SetRecord(one.set_number, won, lost, tiebreak, points))
    # The decisions stay as they are: applied again to the rebuilt sets
    # they change nothing (a merged boundary is already gone, a split one
    # already there, a point left out no longer present).
    record.sets = rebuilt
    return record


def summary_notes(record: MatchRecord) -> list[str]:
    """Import notes on the games and sets, for `MatchRecord.import_notes`.

    Args:
        record: A freshly staged reconstruction.

    Returns:
        A line on how the games were found and how many were served by
        both players, then one per open discrepancy. Empty when the
        review does not apply.
    """
    if not applies(record):
        return []
    current = view(record)
    games = current.games
    mixed = sum(g.server == "mixed" and not g.tiebreak for g in games)
    unfinished = [d for d in current.discrepancies if d["kind"] == UNFINISHED_GAME]
    target = current.target
    # A set with no games exists only because the score names it (sets cut
    # by the rules are never empty); the recording never reached it, so it
    # is not counted as found and its 0-0 is not shown as a tally.
    played = [s for s in current.sets if s.games]
    score = expected = ""
    if target:
        named = "the score you entered" if target["source"] == "entered" else "the Sets sheet"
        score = " against " + named + " (" + ", ".join(
            f"{s['games_won']}-{s['games_lost']}" for s in target["sets"]
        ) + ")"
        if len(played) < len(current.sets):
            expected = f" ({named} has {len(target['sets'])})"
    notes = [
        f"Games come from changes of server: {len(games)} game(s) in {len(played)} "
        f"set(s){expected}, {mixed} served by both players. Set tallies, counting only the "
        "games whose points finish them with the winners as reconstructed (unreviewed): "
        + ", ".join(f"{s.counted[0]}-{s.counted[1]}" for s in played)
        + score
        + ". The \"Games & sets\" step in review must be cleared before finalize."
    ]
    if unfinished:
        shown = " ".join(d["message"] for d in unfinished[:12])
        more = f" And {len(unfinished) - 12} more." if len(unfinished) > 12 else ""
        notes.append(f"Unfinished games ({len(unfinished)}): {shown}{more}")
    notes.extend(
        d["message"] for d in current.discrepancies if d["kind"] != UNFINISHED_GAME
    )
    return notes


# --------------------------------------------------------------------------
# What the review UI is sent
# --------------------------------------------------------------------------


def payload(record: MatchRecord, shots_by_point: dict | None = None) -> dict:
    """The "Games & sets" step as JSON for the review UI.

    Args:
        record: A staged match.
        shots_by_point: source point number -> its shots
            (`pipeline.shots_by_point`), for each point's serving side
            and each game's start time in the footage; None when the
            exports cannot be read again.

    Returns:
        `applies`, the `target`, every set (target, counted tally, what
        will be stored, each game's winner and server), the open
        `discrepancies` - each with `details`: the games it concerns,
        every point in them (its staged set/game/point key for the
        per-point confirm, server, serving side, winner, whether it still
        needs review, Claude's suggested ending if any) and the game's
        start time and recording part - plus the active `decisions`, the
        full `audit`, and `open` (how many discrepancies remain).
    """
    shots_by_point = shots_by_point or {}
    current = view(record)
    if not applies(record):
        return {
            "applies": False,
            "target": None,
            "sets": [],
            "discrepancies": [],
            "decisions": [],
            "audit": [],
            "not_played": [],
            "open": 0,
        }
    staged = {
        id(point): set_record.set_number
        for set_record in record.sets
        for point in set_record.points
    }
    last = current.games[-1] if current.games else None

    def serve_of(point: PointRecord):
        shots = shots_by_point.get(point.source_point_number) or []
        return next((s for s in shots if s.shot_type in ("first_serve", "second_serve")), None)

    def game_detail(game: GameView) -> dict:
        first_shots = shots_by_point.get(game.first) or []
        start = next((s for s in first_shots if s.video_time is not None), None)
        points = []
        for point in game.points:
            serve = serve_of(point)
            points.append(
                {
                    "source_point_number": point.source_point_number,
                    "set_number": staged[id(point)],
                    "game_number": point.game_number,
                    "point_number": point.point_number,
                    "server": HOST if point.is_serving else GUEST,
                    "side": None if serve is None else serve.hit_zone,
                    "point_won": point.point_won,
                    "point_end_type": point.point_end_type,
                    "needs_review": point.needs_review,
                    "suggested_end_type": point.ai_suggested_point_end_type,
                    "video_time": None if serve is None else serve.video_time,
                }
            )
        return {
            "set_number": game.set_number,
            "game_number": game.game_number,
            "first": game.first,
            "server": game.server,
            "winner": game.winner,
            "decided": game.decided,
            "tiebreak": game.tiebreak,
            "last": game is last,
            "start_time": None if start is None else start.video_time,
            "part": None if start is None else start.source_part,
            "points": points,
        }

    by_set = {one.set_number: one for one in current.sets}
    items = []
    for item in current.discrepancies:
        one = by_set[item["set_number"]]
        details = [game_detail(g) for g in one.games if g.game_number in item["games"]]
        items.append({**item, "details": details})
    block = _block(record)
    return {
        "applies": True,
        "target": current.target,
        "sets": [
            {
                "set_number": one.set_number,
                "target": None if one.target is None else list(one.target),
                "counted": list(one.counted),
                "tally": list(one.tally),
                "accepted": one.accepted,
                "games": [
                    {
                        "game_number": g.game_number,
                        "first": g.first,
                        "server": g.server,
                        "winner": g.winner,
                        "decided": g.decided,
                        "tiebreak": g.tiebreak,
                        "points": len(g.points),
                    }
                    for g in one.games
                ],
            }
            for one in current.sets
        ],
        "discrepancies": items,
        "decisions": list(block["decisions"]),
        "audit": list(block["audit"]),
        "not_played": current.not_played,
        "open": len(items),
    }
