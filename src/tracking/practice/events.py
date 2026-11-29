"""Wall-practice events: the player's hits, the wall's rebounds, ground bounces.

The match tracker's `events.detect_events` reads a ball between two players
on a calibrated court. None of that holds at a wall, so this module reads
the same `BallTrack` with different rules, **entirely in image space** -
it needs no calibration.

The camera geometry it relies on
--------------------------------
The phone is behind the player, facing the wall (see
`docs/practice-sessions.md`). From there a ball travelling *to* the wall,
off the racket, moves **up** the picture toward the horizon, and one
coming back off the wall moves **down** it, falling as it approaches. That
holds while the ball is below the camera's height, which is why the
protocol puts the camera high (on a fence, 1.5-2m). It is **not** a depth
reading everywhere: after a ground bounce the approaching ball rises, and
so also moves up the picture. That is why the rules below lean on the
rally's order, not on direction alone.

Where the path turns
--------------------
As in the match tracker, events are where the ball's image path turns
(`_Turn`): a *kink* inside a tracked segment (`measured`), a *junction*
across a short unseen stretch where both paths extended into the gap meet
(`interpolated`), or an *appearance*, where a segment starts with nothing
leading in.

What each turn is
-----------------
Hits are the anchor; everything else is read around them.

* **Hit** (`read_turns`) - at the player (inside their box grown by
  `reach_pad` sideways and `reach_above` upward), the ball leaves up the
  picture faster than `min_hit_speed`. Speed is what separates a hit from
  a ground bounce: a ball rising off the floor as it approaches also moves
  up the picture, but slowly. Contact is often hidden by the player's
  body, so a ball that *appears* at the player already moving fast up the
  picture is also a hit, `inferred`; so is a ball that vanished coming
  down and reappears going up (`returned`). Of hit-like turns closer than
  `min_exchange_seconds` the **later** is the hit - the match tracker's "a
  bounce in front of a player comes before their hit, never after".
* **Ground bounce** - a ball coming down the picture pushed upward with
  little sideways change, that was not taken as a hit.
* **Wall rebound** (`find_walls`) - seen from behind, the rebound rarely
  shows as a turn: the far ball is small and slow in the picture and its
  highest point in the picture comes *before* the wall. So after each hit
  it is placed where the ball moved slowest in the picture - its farthest
  point - `inferred`, unless the ball is seen being turned back upward at
  its far end (then that turn, `measured`). A sound fixes its time.
* Anything else is **unclassified**, with the reason kept. A ball that
  reappears after a long unseen stretch is not explained away.

Two hits closer than `min_hit_interval` are one.

Sound
-----
Wall practice audio is clean: racket, wall, floor. A sound onset never
creates an event on its own. One within `audio_window_seconds` of a hit
confirms it (cue "audio") and fixes its time when the picture was vague
about it (a hidden contact); an inferred rebound takes the sound nearest
it before the ball's floor bounce. **Telling the racket from the wall by
sound alone is not attempted**: they alternate, but bounces break the
alternation and no footage exists yet to measure loudness on.

Rallies
-------
A rally is a run of hits no further apart than `max_hit_gap`, with the
ball never unseen for longer than `lost_seconds` between two of them: it
ends when the ball is lost (a miss, a mishit, a catch).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from ..ball import BallObservation, BallTrack
from ..court import Point
from ..events import AudioOnsets
from ..provenance import Provenance, trust_rank
from .config import PracticeConfig
from .player import PlayerSighting, PlayerTrack

logger = logging.getLogger(__name__)

HIT = "hit"
WALL = "wall"
BOUNCE = "bounce"

KINK = "kink"
JUNCTION = "junction"
APPEARANCE = "appearance"

_AWAY = -1  # moving up the picture: toward the wall
_TOWARD = 1  # moving down the picture: back toward the player


@dataclass(frozen=True)
class PracticeEvent:
    """One hit, wall rebound or ground bounce.

    Attributes:
        kind: `HIT`, `WALL` or `BOUNCE`.
        pts: When, seconds on the video's own clock.
        time_uncertainty: How far off that may be, seconds.
        image_xy: Where the ball was, processed-frame pixels; None for an
            event placed in time only (an inferred hit between rebounds).
        provenance: `MEASURED` (a kink seen in the track),
            `INTERPOLATED` (in a short unseen stretch) or `INFERRED`
            (concluded from what came before and after).
        confidence: 0 to 1; a ranking heuristic, not a probability.
        cues: What supported it: "kink", "junction", "appearance",
            "returned", "between rebounds", "audio".
        reason: The reasoning, in words.
        audio_strength: The matched onset's strength, or None.
    """

    kind: str
    pts: float
    time_uncertainty: float
    image_xy: Point | None
    provenance: Provenance
    confidence: float
    cues: tuple[str, ...]
    reason: str
    audio_strength: float | None = None

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field, enums as their values, numbers rounded.
        """
        return {
            "kind": self.kind,
            "pts": round(self.pts, 4),
            "time_uncertainty": round(self.time_uncertainty, 4),
            "image_xy": None if self.image_xy is None else [round(v, 1) for v in self.image_xy],
            "provenance": self.provenance.value,
            "confidence": round(self.confidence, 3),
            "cues": list(self.cues),
            "reason": self.reason,
            "audio_strength": (
                None if self.audio_strength is None else round(self.audio_strength, 3)
            ),
        }


@dataclass(frozen=True)
class Unclassified:
    """A turn in the ball's path that was not read as any event.

    Attributes:
        pts: When.
        image_xy: Where, processed-frame pixels.
        reason: Why it was not a hit, rebound or bounce.
    """

    pts: float
    image_xy: Point
    reason: str

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field.
        """
        return {
            "pts": round(self.pts, 4),
            "image_xy": [round(v, 1) for v in self.image_xy],
            "reason": self.reason,
        }


@dataclass(frozen=True)
class Rally:
    """A run of hits with the ball kept in play.

    Attributes:
        index: Its position in the session, from 0.
        hits: Indexes of its hits in `SessionEvents.hits`.
        start: The first hit's time.
        end: The last moment the ball was seen before it was lost (at
            least the last hit's time).
        ended: Why it ended: "ball lost", "gap between hits" or "end of
            range".
    """

    index: int
    hits: tuple[int, ...]
    start: float
    end: float
    ended: str

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field plus the hit count.
        """
        return {
            "index": self.index,
            "hits": len(self.hits),
            "hit_indexes": list(self.hits),
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "ended": self.ended,
        }


@dataclass(frozen=True)
class SessionEvents:
    """Everything read from the ball's path.

    Attributes:
        hits: The player's hits, in time order.
        walls: Wall rebounds, in time order.
        bounces: Ground bounces, in time order.
        unclassified: Turns read as nothing, with reasons.
        rallies: The hits grouped into rallies.
    """

    hits: tuple[PracticeEvent, ...]
    walls: tuple[PracticeEvent, ...]
    bounces: tuple[PracticeEvent, ...]
    unclassified: tuple[Unclassified, ...]
    rallies: tuple[Rally, ...] = field(default_factory=tuple)


@dataclass
class _Turn:
    """A place the ball's image path changes (internal).

    Attributes:
        pts: When.
        xy: Where, pixels.
        before: Image velocity leading in, px/s; None for an appearance.
        after: Image velocity leading out, px/s.
        kind: `KINK`, `JUNCTION` or `APPEARANCE`.
        gap: Seconds of unseen ball before it (0 for a kink).
        gap_start: When the ball was last seen before it.
        prior: For an appearance, the velocity the previous segment ended
            with; None when there was none.
        confidence: Mean confidence of the ball positions around it.
        step: The frame interval, seconds.
    """

    pts: float
    xy: np.ndarray
    before: np.ndarray | None
    after: np.ndarray
    kind: str
    gap: float = 0.0
    gap_start: float | None = None
    prior: np.ndarray | None = None
    confidence: float = 0.0
    step: float = 1 / 60

    @property
    def jump(self) -> float:
        """Size of the velocity change (the speed out, for an appearance)."""
        if self.before is None:
            return float(np.hypot(*self.after))
        return float(np.hypot(*(self.after - self.before)))


def _fit(times: np.ndarray, points: np.ndarray, origin: float) -> tuple[np.ndarray, np.ndarray]:
    """Fits x(t) and y(t) around `origin`: a parabola, or a line when short."""
    degree = 2 if len(times) >= 5 else 1
    shifted = times - origin
    return np.polyfit(shifted, points[:, 0], degree), np.polyfit(shifted, points[:, 1], degree)


def _at(fit: tuple[np.ndarray, np.ndarray], offset: float) -> np.ndarray:
    """A fitted path's position `offset` seconds from its origin."""
    return np.array([np.polyval(fit[0], offset), np.polyval(fit[1], offset)])


def _speed_of(fit: tuple[np.ndarray, np.ndarray], offset: float) -> np.ndarray:
    """A fitted path's velocity `offset` seconds from its origin."""
    return np.array(
        [np.polyval(np.polyder(fit[0]), offset), np.polyval(np.polyder(fit[1]), offset)]
    )


def _arrays(run: Sequence[BallObservation]) -> tuple[np.ndarray, np.ndarray]:
    """A run's times and image positions."""
    return np.array([o.pts for o in run]), np.array([o.image_xy for o in run], dtype=float)


def _edge(run: Sequence[BallObservation], seconds: float, first: bool) -> list[BallObservation]:
    """The first or last `seconds` of a run (at least two positions)."""
    if first:
        chosen = [o for o in run if o.pts <= run[0].pts + seconds]
        return chosen if len(chosen) >= 2 else list(run[:2])
    chosen = [o for o in run if o.pts >= run[-1].pts - seconds]
    return chosen if len(chosen) >= 2 else list(run[-2:])


def _eventful(turn: _Turn, width: float, config: PracticeConfig) -> bool:
    """Whether a velocity change is big enough to be anything."""
    if turn.before is None:
        return True
    fastest = max(float(np.hypot(*turn.before)), float(np.hypot(*turn.after)), 1e-9)
    return turn.jump >= config.min_kink_speed * width and turn.jump / fastest >= (
        config.min_kink_ratio
    )


def _run_kinks(
    run: Sequence[BallObservation], width: float, step: float, config: PracticeConfig
) -> list[_Turn]:
    """The kinks inside one tracked segment."""
    times, points = _arrays(run)
    found = []
    for index in range(1, len(times) - 1):
        left = (times >= times[index] - config.fit_seconds) & (times <= times[index])
        right = (times >= times[index]) & (times <= times[index] + config.fit_seconds)
        if left.sum() < config.min_fit_points or right.sum() < config.min_fit_points:
            continue
        around = run[max(0, index - 4) : index + 5]
        turn = _Turn(
            pts=float(times[index]),
            xy=points[index],
            before=_speed_of(_fit(times[left], points[left], times[index]), 0.0),
            after=_speed_of(_fit(times[right], points[right], times[index]), 0.0),
            kind=KINK,
            confidence=float(np.mean([o.confidence for o in around])),
            step=step,
        )
        if _eventful(turn, width, config):
            found.append(turn)
    return [
        turn
        for turn in found
        if turn.jump
        >= max(o.jump for o in found if abs(o.pts - turn.pts) <= config.kink_separation_seconds)
    ]


def _junction(
    earlier: Sequence[BallObservation],
    later: Sequence[BallObservation],
    width: float,
    step: float,
    config: PracticeConfig,
) -> _Turn | None:
    """The one event joining two segments across a short unseen stretch, if any."""
    start, end = earlier[-1].pts, later[0].pts
    gap = end - start
    if gap > config.max_junction_seconds:
        return None
    tail = _edge(earlier, config.fit_seconds, first=False)
    head = _edge(later, config.fit_seconds, first=True)
    one, two = _fit(*_arrays(tail), start), _fit(*_arrays(head), start)
    offsets = np.linspace(0.0, gap, 21)
    misses = [float(np.hypot(*(_at(one, at) - _at(two, at)))) for at in offsets]
    best = int(np.argmin(misses))
    at = float(offsets[best])
    before, after = _speed_of(one, at), _speed_of(two, at)
    fastest = max(float(np.hypot(*before)), float(np.hypot(*after)))
    if misses[best] > config.junction_miss * width + 0.08 * fastest:
        return None
    return _Turn(
        pts=start + at,
        xy=(_at(one, at) + _at(two, at)) / 2,
        before=before,
        after=after,
        kind=JUNCTION,
        gap=gap,
        gap_start=start,
        confidence=0.5 * float(np.mean([o.confidence for o in tail + head])),
        step=step,
    )


def _appearance(
    run: Sequence[BallObservation],
    previous: Sequence[BallObservation] | None,
    step: float,
    config: PracticeConfig,
) -> _Turn:
    """A segment's first moment, with how the previous one ended."""
    head = _edge(run, config.fit_seconds, first=True)
    times, points = _arrays(head)
    prior = gap_start = None
    gap = float("inf")
    if previous is not None:
        tail = _edge(previous, config.fit_seconds, first=False)
        prior = _speed_of(_fit(*_arrays(tail), tail[-1].pts), 0.0)
        gap_start = previous[-1].pts
        gap = run[0].pts - gap_start
    return _Turn(
        pts=float(times[0]),
        xy=points[0],
        before=None,
        after=_speed_of(_fit(times, points, times[0]), 0.0),
        kind=APPEARANCE,
        gap=gap,
        gap_start=gap_start,
        prior=prior,
        confidence=float(np.mean([o.confidence for o in head])),
        step=step,
    )


def find_turns(ball: BallTrack, config: PracticeConfig | None = None) -> list[_Turn]:
    """Lists every place the ball's image path turns, in time order.

    Args:
        ball: The ball's track (processed-frame pixels).
        config: Thresholds.

    Returns:
        Kinks, junctions and appearances; of turns closer than
        `kink_separation_seconds` only the best supported is kept.
    """
    config = config or PracticeConfig()
    width = float(ball.image_size[0])
    steps = np.diff(ball.frame_pts)
    step = float(np.median(steps)) if len(steps) else 1 / 60
    runs: dict[int, list[BallObservation]] = {}
    for observation in ball.observations:
        runs.setdefault(observation.segment, []).append(observation)
    ordered = sorted((r for r in runs.values() if len(r) >= 2), key=lambda r: r[0].pts)
    turns: list[_Turn] = []
    for number, run in enumerate(ordered):
        previous = ordered[number - 1] if number else None
        joined = None
        if previous is not None and run[0].pts > previous[-1].pts:
            joined = _junction(previous, run, width, step, config)
        if joined is None:
            turns.append(_appearance(run, previous, step, config))
        elif _eventful(joined, width, config):
            turns.append(joined)
        turns.extend(_run_kinks(run, width, step, config))
    turns.sort(key=lambda turn: turn.pts)
    rank = {KINK: 2, JUNCTION: 1, APPEARANCE: 0}
    merged: list[_Turn] = []
    for turn in turns:
        if not merged or turn.pts - merged[-1].pts > config.kink_separation_seconds:
            merged.append(turn)
        elif (rank[turn.kind], turn.jump) > (rank[merged[-1].kind], merged[-1].jump):
            merged[-1] = turn
    return merged


def _direction(velocity: np.ndarray | None, floor: float) -> int:
    """-1 toward the wall (up the picture), +1 back toward the player, 0 unclear."""
    if velocity is None or abs(float(velocity[1])) < floor:
        return 0
    return _AWAY if velocity[1] < 0 else _TOWARD


def _reach(xy: np.ndarray, player: PlayerSighting | None, config: PracticeConfig) -> bool:
    """Whether a ball position is within the player's reach in the picture."""
    if player is None:
        return False
    x0, y0, x1, y1 = player.box
    tall = y1 - y0
    side, above = config.reach_pad * tall, config.reach_above * tall
    return x0 - side <= xy[0] <= x1 + side and y0 - above <= xy[1] <= y1 + 0.1 * tall


def _loudest(audio: AudioOnsets | None, low: float, high: float) -> tuple[float, float] | None:
    """The strongest onset strictly inside (low, high), if any."""
    if audio is None or high <= low:
        return None
    times = np.asarray(audio.times)
    inside = np.flatnonzero((times > low) & (times < high))
    if not len(inside):
        return None
    best = inside[int(np.argmax(np.asarray(audio.strengths)[inside]))]
    return float(times[best]), float(audio.strengths[best])


def _bounce_shape(turn: _Turn, floor: float, config: PracticeConfig) -> bool:
    """Was a falling ball pushed upward with little sideways change?"""
    if turn.before is None:
        return False
    drop = float(turn.before[1] - turn.after[1])
    sideways = abs(float(turn.after[0] - turn.before[0]))
    return (
        turn.before[1] > floor and drop > floor and sideways <= config.bounce_sideways * drop
    )


_BASE = {Provenance.MEASURED: 0.8, Provenance.INTERPOLATED: 0.6, Provenance.INFERRED: 0.4}
_ORIGIN = {KINK: Provenance.MEASURED, JUNCTION: Provenance.INTERPOLATED}


def _event(
    kind: str,
    turn: _Turn,
    provenance: Provenance,
    cues: tuple[str, ...],
    reason: str,
    pts: float | None = None,
    uncertainty: float | None = None,
) -> PracticeEvent:
    """Builds an event from a turn."""
    if uncertainty is None:
        uncertainty = turn.step if turn.kind == KINK else max(turn.step, turn.gap / 2)
    return PracticeEvent(
        kind=kind,
        pts=turn.pts if pts is None else pts,
        time_uncertainty=float(uncertainty),
        image_xy=(float(turn.xy[0]), float(turn.xy[1])),
        provenance=provenance,
        confidence=_BASE[provenance],
        cues=cues,
        reason=reason,
    )


def _in_gap(
    kind: str, turn: _Turn, audio: AudioOnsets | None, reason: str, cue: str
) -> PracticeEvent:
    """An event that happened in the unseen stretch before an appearance."""
    low = turn.gap_start
    heard = _loudest(audio, low, turn.pts)
    if heard is not None:
        return replace(
            _event(kind, turn, Provenance.INFERRED, (cue, "audio"), reason + "; timed by sound",
                   heard[0], 0.05),
            audio_strength=heard[1],
            image_xy=None,
        )
    middle = (low + turn.pts) / 2
    return replace(
        _event(kind, turn, Provenance.INFERRED, (cue,), reason + "; time not seen", middle,
               turn.gap / 2),
        image_xy=None,
    )


def _hit_like(turn: _Turn, near: bool, floor: float, fast: float, config: PracticeConfig) -> bool:
    """Whether a turn could be the player's hit: leaving up the picture, fast."""
    out = _direction(turn.after, floor)
    if out != _AWAY or float(np.hypot(*turn.after)) < fast:
        return False
    if turn.kind == APPEARANCE:
        came = _direction(turn.prior, floor) if turn.gap <= config.lost_seconds else 0
        return near or came == _TOWARD
    return near


def _hit_event(turn: _Turn, near: bool, audio: AudioOnsets | None) -> PracticeEvent:
    """The player's hit from its turn."""
    if turn.kind != APPEARANCE:
        return _event(
            HIT,
            turn,
            _ORIGIN[turn.kind],
            (turn.kind,),
            "at the player, the ball was sent fast up the picture, toward the wall",
        )
    if near:
        reason = (
            "the ball appeared at the player moving fast toward the wall; the contact itself "
            "was hidden"
        )
        heard = None
        if turn.gap_start is not None:
            heard = _loudest(audio, max(turn.gap_start, turn.pts - 0.5), turn.pts + 0.01)
        if heard is not None:
            return replace(
                _event(
                    HIT, turn, Provenance.INFERRED, (APPEARANCE, "audio"),
                    reason + "; timed by sound", heard[0], 0.02,
                ),
                audio_strength=heard[1],
            )
        return _event(
            HIT,
            turn,
            Provenance.INFERRED,
            (APPEARANCE,),
            reason + "; timed when the ball was first seen again, so it is late by up to the "
            "unseen stretch",
            uncertainty=max(turn.step, min(turn.gap, 0.5)),
        )
    return _in_gap(
        HIT,
        turn,
        audio,
        "the ball vanished coming back and reappeared going fast to the wall, so it was "
        "struck while unseen",
        "returned",
    )


def read_turns(
    turns: Sequence[_Turn],
    players: PlayerTrack,
    audio: AudioOnsets | None,
    config: PracticeConfig,
    width: float,
) -> tuple[list[PracticeEvent], list[PracticeEvent], list[Unclassified]]:
    """Reads the turns as hits, ground bounces or nothing.

    A turn is hit-like when the ball leaves it up the picture faster than
    `min_hit_speed` and it is at the player - or it is an appearance
    showing the ball was struck while unseen. Of hit-like turns closer
    together than `min_exchange_seconds` the **later** is the hit: a
    bounce in front of the player comes before their hit, never after
    (the match tracker's rule). Remaining turns with a bounce's shape are
    ground bounces; the rest are unclassified, with the reason.

    Args:
        turns: The turns, in time order.
        players: The player's track.
        audio: Sound onsets, to time what happened in an unseen stretch.
        config: Thresholds.
        width: The processed frame's width.

    Returns:
        (hits, bounces, unclassified).
    """
    floor = config.min_direction_speed * width
    fast = config.min_hit_speed * width
    seen = {id(turn): players.nearest(turn.pts, 0.3) for turn in turns}
    reach = {id(turn): _reach(turn.xy, seen[id(turn)], config) for turn in turns}
    like = {id(turn): _hit_like(turn, reach[id(turn)], floor, fast, config) for turn in turns}
    chosen: list[_Turn] = []
    for turn in reversed(turns):
        if like[id(turn)] and (
            not chosen or chosen[-1].pts - turn.pts >= config.min_exchange_seconds
        ):
            chosen.append(turn)
    picked = {id(turn) for turn in chosen}
    hits, bounces, unclassified = [], [], []
    for turn in turns:
        xy = (float(turn.xy[0]), float(turn.xy[1]))
        quick = _direction(turn.after, floor) == _AWAY and float(np.hypot(*turn.after)) >= fast
        if id(turn) in picked:
            hits.append(_hit_event(turn, reach[id(turn)], audio))
        elif seen[id(turn)] is None and quick:
            unclassified.append(
                Unclassified(
                    turn.pts,
                    xy,
                    "the ball was sent fast toward the wall, but the player was not found, so "
                    "whether it was a hit is not said",
                )
            )
        elif turn.kind != APPEARANCE and _bounce_shape(turn, floor, config):
            bounces.append(
                _event(
                    BOUNCE,
                    turn,
                    _ORIGIN[turn.kind],
                    (turn.kind,),
                    "a ball coming down the picture was pushed upward with little sideways change",
                )
            )
        elif like[id(turn)]:
            unclassified.append(
                Unclassified(
                    turn.pts,
                    xy,
                    "could have been a hit, but a turn just after it was taken as the hit",
                )
            )
        elif turn.kind == APPEARANCE:
            unseen = (
                "it was the first sight of the ball"
                if turn.gap == float("inf")
                else f"after {turn.gap:.2f}s unseen"
            )
            unclassified.append(
                Unclassified(
                    turn.pts,
                    xy,
                    f"the ball reappeared ({unseen}) in a way no hit or bounce explains; what "
                    "happened while it was unseen is not said",
                )
            )
        elif seen[id(turn)] is None:
            unclassified.append(
                Unclassified(turn.pts, xy, "the player was not found, so no hit could be told")
            )
        elif _direction(turn.after, floor) == _AWAY and reach[id(turn)]:
            unclassified.append(
                Unclassified(turn.pts, xy, "at the player, but the ball left too slowly for a hit")
            )
        else:
            unclassified.append(Unclassified(turn.pts, xy, "not a hit or a bounce"))
    return hits, bounces, unclassified


def _confirm(event: PracticeEvent, audio: AudioOnsets | None, config: PracticeConfig):
    """Adds a matching sound to an event and, for a vague one, its time."""
    if audio is None or "audio" in event.cues:
        return event
    window = config.audio_window_seconds
    if event.kind == WALL:
        window = max(window, event.time_uncertainty)
    heard = audio.nearest(event.pts, window)
    if heard is None:
        return event
    moved = event.time_uncertainty > config.audio_retime_seconds
    return replace(
        event,
        pts=heard[0] if moved else event.pts,
        time_uncertainty=min(event.time_uncertainty, 0.02) if moved else event.time_uncertainty,
        cues=event.cues + ("audio",),
        confidence=min(0.95, event.confidence + 0.1),
        audio_strength=heard[1],
    )


def _better(one: PracticeEvent, two: PracticeEvent) -> PracticeEvent:
    """The better supported of two events."""
    key = lambda e: (-trust_rank(e.provenance), e.confidence)  # noqa: E731
    return one if key(one) >= key(two) else two


def _deduplicate(events: Sequence[PracticeEvent], within: float) -> list[PracticeEvent]:
    """Keeps one event of each run closer together than `within`."""
    kept: list[PracticeEvent] = []
    for event in sorted(events, key=lambda e: e.pts):
        if kept and event.pts - kept[-1].pts < within:
            kept[-1] = _better(kept[-1], event)
        else:
            kept.append(event)
    return kept


def _smoothed_speeds(times: np.ndarray, points: np.ndarray, step: float, span: int) -> np.ndarray:
    """Image speed at each position, over `span` frames either side; inf across a gap."""
    out = np.full(len(times), np.inf)
    for index in range(span, len(times) - span):
        low, high = index - span, index + span
        elapsed = times[high] - times[low]
        if elapsed > (2 * span + 0.5) * step:
            continue
        out[index] = float(np.linalg.norm(points[high] - points[low])) / elapsed
    return out


def _thud(
    audio: AudioOnsets | None,
    low: float,
    high: float,
    near: float,
    hits: Sequence[PracticeEvent],
    config: PracticeConfig,
) -> tuple[float, float] | None:
    """The onset in (low, high), not a hit's own, nearest a moment."""
    if audio is None:
        return None
    times = np.asarray(audio.times)
    keep = (times > low) & (times < high)
    for hit in hits:
        keep &= np.abs(times - hit.pts) > config.audio_window_seconds
    inside = np.flatnonzero(keep)
    if not len(inside):
        return None
    best = inside[int(np.argmin(np.abs(times[inside] - near)))]
    return float(times[best]), float(audio.strengths[best])


def find_walls(
    hits: Sequence[PracticeEvent],
    bounces: Sequence[PracticeEvent],
    ball: BallTrack,
    audio: AudioOnsets | None,
    config: PracticeConfig,
) -> tuple[list[PracticeEvent], list[PracticeEvent]]:
    """Places the wall rebound after each hit.

    Seen from behind, the rebound rarely shows as a turn: the far ball is
    small and slow in the picture, and its highest point in the picture
    comes before the wall. What does show is that the ball moves slowest in
    the picture when it is farthest away. So after each hit, up to the next
    hit (or `max_hit_gap`), the rebound is placed where the ball's smoothed
    image speed is lowest - `inferred`, with `wall_uncertainty`.

    When the ball *is* seen being turned back upward at its far end - a
    bounce-shaped turn after the hit and no later than that estimate plus
    its uncertainty, before any other - that turn is the wall (a ground
    bounce comes after the wall, never before) and it is used instead,
    `measured`. An inferred rebound is then timed by the sound nearest it
    between the hit and the ball's first floor bounce (not the hit's own
    sound): the thud. A seen one only takes a sound within the usual window.

    Args:
        hits: The hits, in time order.
        bounces: Bounce-shaped turns found, in time order.
        ball: The ball's track.
        audio: Sound onsets.
        config: Supplies the margins.

    Returns:
        (rebounds, the bounces that were not rebounds). A rebound is placed
        only for a hit whose flight to the wall was followed: enough
        positions, with the slowest not at either end of what was seen
        (which would mean the ball was lost before the wall).
    """
    times = np.array([o.pts for o in ball.observations], dtype=float)
    points = np.array([o.image_xy for o in ball.observations], dtype=float).reshape(-1, 2)
    steps = np.diff(ball.frame_pts)
    step = float(np.median(steps)) if len(steps) else 1 / 60
    walls, taken = [], set()
    for number, hit in enumerate(hits):
        stop = hits[number + 1].pts if number + 1 < len(hits) else hit.pts + config.max_hit_gap
        stop = min(stop, hit.pts + config.max_hit_gap)
        far, floor = [], []
        for index, bounce in enumerate(bounces):
            if not hit.pts + config.wall_margin < bounce.pts < stop:
                continue
            before = points[(times > hit.pts) & (times <= bounce.pts), 1]
            # The wall is the far end: the highest the ball got in the
            # picture since the hit. A floor bounce on the way back is lower.
            if len(before) and bounce.image_xy[1] <= before.min() + 0.03 * ball.image_size[0]:
                far.append((index, bounce))
            else:
                floor.append(bounce.pts)
        if floor:
            # The wall comes before the ball's first floor bounce on its way back.
            stop = min(stop, floor[0] + 0.1)
        inside = np.flatnonzero((times > hit.pts + config.wall_margin) & (times < stop - 0.1))
        if len(inside) < 9:
            continue
        stretch_t, stretch_p = times[inside], points[inside]
        speeds = _smoothed_speeds(stretch_t, stretch_p, step, 2)
        if not np.isfinite(speeds).any():
            continue
        best = int(np.argmin(speeds))
        if best < 3 or best > len(speeds) - 4:
            continue
        at = float(stretch_t[best])
        seen = [(i, b) for i, b in far if b.pts < at + config.wall_uncertainty]
        if seen:
            index, bounce = seen[0]
            taken.add(index)
            wall = replace(
                bounce,
                kind=WALL,
                reason="the ball was turned back upward at its far end, after the hit and "
                "before any ground bounce: the wall",
            )
        else:
            wall = PracticeEvent(
                kind=WALL,
                pts=at,
                time_uncertainty=config.wall_uncertainty,
                image_xy=(float(stretch_p[best][0]), float(stretch_p[best][1])),
                provenance=Provenance.INFERRED,
                confidence=_BASE[Provenance.INFERRED],
                cues=("slowest point",),
                reason="where the ball moved slowest in the picture after the hit - its farthest "
                "point - taken as the wall",
            )
            heard = _thud(audio, hit.pts + config.wall_margin, stop - 0.05, at, hits, config)
            if heard is not None:
                wall = replace(
                    wall,
                    pts=heard[0],
                    time_uncertainty=0.02,
                    cues=wall.cues + ("audio",),
                    confidence=min(0.95, wall.confidence + 0.1),
                    audio_strength=heard[1],
                    reason=wall.reason + "; timed by the sound nearest that point",
                )
        walls.append(_confirm(wall, audio, config))
    left = [bounce for index, bounce in enumerate(bounces) if index not in taken]
    return walls, left


def _longest_unseen(times: np.ndarray, low: float, high: float) -> float:
    """Longest stretch inside [low, high] with no ball position."""
    inside = times[(times > low) & (times < high)]
    edges = np.concatenate([[low], inside, [high]])
    return float(np.max(np.diff(edges)))


def build_rallies(
    hits: Sequence[PracticeEvent], ball: BallTrack, config: PracticeConfig, end: float
) -> tuple[Rally, ...]:
    """Groups hits into rallies.

    Args:
        hits: The hits, in time order.
        ball: The ball's track, to see where it was lost.
        config: Supplies `max_hit_gap` and `lost_seconds`.
        end: The end of the tracked range.

    Returns:
        The rallies, in order.
    """
    times = np.array([o.pts for o in ball.observations], dtype=float)
    groups: list[list[int]] = []
    breaks: list[str] = []
    for index, hit in enumerate(hits):
        if groups:
            previous = hits[groups[-1][-1]]
            if hit.pts - previous.pts > config.max_hit_gap:
                breaks.append("gap between hits")
            elif _longest_unseen(times, previous.pts, hit.pts) > config.lost_seconds:
                breaks.append("ball lost")
            else:
                groups[-1].append(index)
                continue
        groups.append([index])
    rallies = []
    for number, group in enumerate(groups):
        last = hits[group[-1]].pts
        later = times[times > last]
        seen_until = last
        for t in later:
            if t - seen_until > config.lost_seconds:
                break
            seen_until = float(t)
        if number + 1 < len(groups):
            ended = breaks[number]
            seen_until = min(seen_until, hits[groups[number + 1][0]].pts)
        elif end - seen_until <= config.lost_seconds:
            ended = "end of range"
        else:
            ended = "ball lost"
        rallies.append(
            Rally(number, tuple(group), hits[group[0]].pts, max(last, seen_until), ended)
        )
    return tuple(rallies)


def detect_practice_events(
    ball: BallTrack,
    players: PlayerTrack,
    audio: AudioOnsets | None,
    config: PracticeConfig | None = None,
    end: float | None = None,
) -> SessionEvents:
    """Reads a wall session's hits, rebounds, bounces and rallies off the ball.

    Args:
        ball: The ball's track, processed-frame pixels.
        players: The player's track, same pixels.
        audio: Sound onsets on the video's clock, or None without audio.
        config: Thresholds.
        end: End of the tracked range; the last ball frame if omitted.

    Returns:
        The events, with rallies.
    """
    config = config or PracticeConfig()
    width = float(ball.image_size[0])
    hits, bounces, unclassified = read_turns(
        find_turns(ball, config), players, audio, config, width
    )
    hits = _deduplicate([_confirm(h, audio, config) for h in hits], config.min_hit_interval)
    bounces = _deduplicate(bounces, config.kink_separation_seconds)
    walls, bounces = find_walls(hits, bounces, ball, audio, config)
    if end is None:
        end = float(ball.frame_pts[-1]) if len(ball.frame_pts) else 0.0
    rallies = build_rallies(hits, ball, config, end)
    logger.info(
        "Practice events: %d hit(s), %d rebound(s), %d bounce(s), %d unclassified, %d rally(ies)",
        len(hits),
        len(walls),
        len(bounces),
        len(unclassified),
        len(rallies),
    )
    return SessionEvents(
        hits=tuple(hits),
        walls=tuple(walls),
        bounces=tuple(bounces),
        unclassified=tuple(unclassified),
        rallies=rallies,
    )
