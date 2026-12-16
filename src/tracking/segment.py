"""Segmentation: which hits are serves, and which point each hit belongs to.

`segment` reads the events (`events.detect_events`) and the stroke labels
(`strokes.classify_strokes`) and splits the hits into **serve attempts**,
numbered match-wide exactly as SwingVision's `Point` counter is: one number
per serve attempt, so a first-serve fault and the second serve that follows
are two numbers. `reconstruct.reconstruct_all` folds the fault back into
its point; this module only has to get the sequence and the roles right.

How a serve is found
--------------------
A hit is a serve candidate when the other player has not hit it
confidently for `SegmentConfig.serve_quiet_seconds`, the hitter's feet are
behind their baseline and near the centre line, and its stroke label is a
serve, an overhead or unknown (a named forehand or backhand after a quiet
spell is a return of a serve nobody saw, or a ball fed in). Each
candidate is scored from its label's confidence and the hit's.

A quiet spell nobody watched proves nothing: within `serve_quiet_seconds`
of the start of tracking (or `tracking_start`) only a contact seen struck
as a serve or overhead counts. On the real recording an inferred hit 0.12s
into a tracked stretch was otherwise read as a serve, then as a fault.

Candidates by the same player close together with no confident hit by the
other player between them are one serve, and the strongest is kept. That
rule exists because of what the real recording showed: on four of fifteen
windows the server's ball-bounce before serving was taken for a hit, the
events stage then inferred a 0.2-confidence "return" by the other player,
and the real serve that followed lost its quiet and was labelled an
overhead. The weak inferred hit does not break the quiet here, and the
later, stronger candidate wins.

Segmentation, not the classifier, has the last word on which hits are
serves: chosen serves are relabelled `Serve` (tagged inferred when the
classifier said otherwise) and the events are re-judged against the
service box accordingly (`strokes.apply_strokes`).

Points, gaps and play between points
------------------------------------
A serve's attempt runs through the hits that follow it until a silence of
`rally_gap_seconds` or the next serve. Hits outside every attempt are
grouped by the same silence. A group with confident hits by **both**
players (at least `min_unserved_hits`) after `match_start` is a point whose
serve was missed - kind `serve_unseen`; its first hit is taken for the
return. Anything else - a ball hit back to the server, the pre-serve
bounce, warm-up - is kind `excluded` and is emitted with shot type `none`,
so `reconstruct` reports it as a non-match point rather than scoring it.
A `serve_unseen` point's serve is *inferred*, not seen, and its row (made
by `assemble`) says so in every field's provenance. Who served is the
player at the other end from the returner; the side served from is the
returner's half (the receiver stands in the half with the serving side's
name - 144 of 146 returns on the real sheet); the time is the return's
minus `return_delay_seconds` (median 1.14s on the sheet, 90% within
1.0-1.6s). It has no position, bounce or speed. Without it `reconstruct`
would read every such point as served by the guest. Its rally shots are
numbered from 2, the serve being shot 1.

Roles
-----
`shot_type` follows SwingVision's positional roles: serve, return, serve
+1, return +1, then `in_play`. A rally's position is counted **including**
hits the tracker missed: two hits in a row by the same player mean the
other player's hit between them was not seen, so the count moves on by
two. Far-end hits are found about a third of the time on the real
recording, so this matters.

Faults
------
A serve attempt is judged a first-serve fault when the next attempt is
the same player serving again from the same side within
`second_serve_max_seconds`, the server did not play on, and no seen
(or bridged) bounce put the serve in. The next attempt's serve is then a
`second_serve` (its return `second_return`) - the label `reconstruct`
uses to fold the two, alongside the serving side.

Not every attempt served again from the same side is a fault, and the
tracker says which it could tell (`Attempt.fault_kind`):

* `seen` - the serve's bounce or the net was seen: a fault.
* `rule` - nothing was seen of where it went, but the server served
  again from that side and nobody played on: a fault by the rules. A
  service let (clips the net, lands in, replayed) looks exactly the same
  from a fixed camera and is counted here as a fault.
* `unclear` - play went on after it, or its serve was seen in, or its
  serve was not seen at all (a rally whose serve was missed, then the
  same server from the same side within `replay_fold_seconds`): a fault
  knocked back and forth, a let, or a point replayed. It is not a point
  of its own - by the rules the next point is served from the other side
  - but it is not counted as a first-serve fault either.

A lone "serve" at the camera's end that the stroke classifier did not
see struck as one, followed by a serve from the same side, is the server
bouncing the ball or walking in with it (`bounce_before_serve_sides`):
it is taken out as play between points, not folded as a fault. On the
real recording that was all ten such attempts.

Confidence
----------
Every attempt carries a confidence from 0 to 1 and the reasons that
lowered it: a contested serve, a boundary near the silence threshold,
weak inferred hits inside, a fault judged by time alone. It is a ranking
heuristic for review, not a probability. Every point still arrives
`needs_review=True`.
"""

from __future__ import annotations

import bisect
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from .config import SegmentConfig, StrokeConfig
from .court import COURT_LENGTH_M
from .events import RESULT_IN, AudioOnsets, EventTrack, Shot
from .players import FAR, NEAR, PlayerTracks, zone_of
from .provenance import Provenance, Tagged
from .strokes import OVERHEAD, SERVE, UNKNOWN, StrokeLabel, apply_strokes

logger = logging.getLogger(__name__)

SOURCE = "segment-v1"

FIRST_SERVE = "first_serve"
SECOND_SERVE = "second_serve"
FIRST_RETURN = "first_return"
SECOND_RETURN = "second_return"
SERVE_PLUS_ONE = "serve_plus_one"
RETURN_PLUS_ONE = "return_plus_one"
IN_PLAY = "in_play"
NONE = "none"
SHOT_TYPES = (
    FIRST_SERVE,
    SECOND_SERVE,
    FIRST_RETURN,
    SECOND_RETURN,
    SERVE_PLUS_ONE,
    RETURN_PLUS_ONE,
    IN_PLAY,
    NONE,
)

SERVED = "served"
SERVE_UNSEEN = "serve_unseen"
EXCLUDED = "excluded"
KINDS = (SERVED, SERVE_UNSEEN, EXCLUDED)

FAULT_SEEN = "seen"
FAULT_RULE = "rule"
FAULT_UNCLEAR = "unclear"
FAULT_KINDS = (FAULT_SEEN, FAULT_RULE, FAULT_UNCLEAR)

_BOUNDARY_DOUBT_SECONDS = 1.0
_CONTESTED = 0.85
_NEAR_THRESHOLD = 0.8
_WEAK_HIT = 0.9
_UNZONED = 0.85
_UNSERVED_BASE = 0.25
_MAX_WEAK_PENALTIES = 3
# A result read off a bounce - seen, or bridged across a few unseen frames -
# as opposed to one inferred from the other player hitting the ball back.
_BOUNCE_SEEN = (Provenance.MEASURED, Provenance.INTERPOLATED)


def role_for(position: int, second_serve: bool = False) -> str:
    """Names a shot's role from its place in the rally.

    Args:
        position: 0 for the serve, 1 for the return, and so on - counting
            hits the tracker missed.
        second_serve: Whether the rally was played off a second serve.

    Returns:
        One of `SHOT_TYPES` other than "none".

    Raises:
        ValueError: If `position` is negative.
    """
    if position < 0:
        raise ValueError(f"position must be 0 or more, got {position}.")
    if position == 0:
        return SECOND_SERVE if second_serve else FIRST_SERVE
    if position == 1:
        return SECOND_RETURN if second_serve else FIRST_RETURN
    return {2: SERVE_PLUS_ONE, 3: RETURN_PLUS_ONE}.get(position, IN_PLAY)


@dataclass(frozen=True)
class SegmentedShot:
    """One hit, placed in its serve attempt.

    Attributes:
        shot: The shot, as re-judged with this segmentation's serves.
        label: Its stroke label, relabelled where segmentation decided
            whether it is a serve; None when no label was given.
        shot_number: 1-based order among this attempt's emitted shots.
        role: Its `shot_type` - one of `SHOT_TYPES`.
        position: Its place in the rally counting missed hits (0 is the
            serve), or None for play between points.
    """

    shot: Shot
    label: StrokeLabel | None
    shot_number: int
    role: str
    position: int | None

    @property
    def stroke(self) -> str:
        """The stroke's name, "unknown" when there is no label."""
        return UNKNOWN if self.label is None else self.label.stroke.value

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            The shot's index and time, its number, role, place and stroke.
        """
        return {
            "index": self.shot.index,
            "pts": self.shot.hit.pts,
            "shot_number": self.shot_number,
            "role": self.role,
            "position": self.position,
            "stroke": self.stroke,
        }


@dataclass(frozen=True)
class Attempt:
    """One serve attempt - or one group of hits that is not one.

    Attributes:
        number: The match-wide point number, one per attempt, as
            SwingVision's `Point` counter.
        kind: "served", "serve_unseen" (a rally whose serve was missed)
            or "excluded" (play between points, warm-up).
        shots: Its hits, in order.
        server_side: The end the server was at; for a `serve_unseen`
            point, the end opposite the first hit. None when excluded.
        server: The serving person, "A" or "B"; None when unknown.
        serve_zone: "deuce" or "ad", the side served from; None when
            unknown or not served.
        zone_source: "receiver" when the receiver's half named the side
            (the surest: see `Standing.receiving_zone`), "feet" when the
            server's position did, "bounce" when the serve's landing did,
            "return" when the returner's half did (an unseen serve);
            None without a zone.
        second_serve: Whether this attempt is the second serve after a
            fault.
        fault: Whether this attempt was not a point of its own - the next
            attempt being the same server from the same side again.
        fault_kind: For such an attempt, what the tracker could tell:
            "seen" (the fault was seen), "rule" (a fault by the rules:
            served again, nobody played on) or "unclear" (a fault hit
            back, a let or a replayed point). None otherwise.
        confidence: 0 to 1, a ranking heuristic (0 for excluded groups,
            which are not scored).
        reasons: What set or lowered the confidence, in words.
        serve_estimate: For a `serve_unseen` point, when its inferred
            serve was struck, seconds - the return's time less
            `return_delay_seconds`. None otherwise.
    """

    number: int
    kind: str
    shots: tuple[SegmentedShot, ...]
    server_side: str | None
    server: str | None
    serve_zone: str | None
    zone_source: str | None
    second_serve: bool = False
    fault: bool = False
    confidence: float = 0.0
    reasons: tuple[str, ...] = ()
    serve_estimate: float | None = None
    fault_kind: str | None = None

    @property
    def start(self) -> float:
        """The first hit's time, seconds on the video's clock."""
        return self.shots[0].shot.hit.pts

    @property
    def end(self) -> float:
        """The last hit's time."""
        return self.shots[-1].shot.hit.pts

    @property
    def serve(self) -> SegmentedShot | None:
        """The serve, for a served attempt; None otherwise."""
        return self.shots[0] if self.kind == SERVED else None

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field, shots as their own dicts.
        """
        return {
            "number": self.number,
            "kind": self.kind,
            "start": self.start,
            "end": self.end,
            "server_side": self.server_side,
            "server": self.server,
            "serve_zone": self.serve_zone,
            "zone_source": self.zone_source,
            "second_serve": self.second_serve,
            "fault": self.fault,
            "confidence": self.confidence,
            "reasons": list(self.reasons),
            "serve_estimate": self.serve_estimate,
            "fault_kind": self.fault_kind,
            "shots": [shot.to_dict() for shot in self.shots],
        }


@dataclass(frozen=True)
class Segmentation:
    """A stretch of play split into serve attempts.

    Attributes:
        attempts: Every attempt, in time order, numbered from 1.
        events: The events re-judged with the chosen serves.
        labels: The stroke labels, relabelled where segmentation decided
            whether a hit was a serve.
        config: The settings used.
        source: What produced it.
    """

    attempts: tuple[Attempt, ...]
    events: EventTrack
    labels: tuple[StrokeLabel, ...]
    config: SegmentConfig = field(default_factory=SegmentConfig)
    source: str = SOURCE

    def counts(self) -> dict[str, int]:
        """Counts attempts by kind, plus faults and second serves.

        Returns:
            Attempts per kind (every kind present), "faults" (every
            attempt folded into the next), "faults_seen", "faults_rule"
            and "faults_unclear" (the same by `Attempt.fault_kind`) and
            "second_serves".
        """
        found = {kind: sum(a.kind == kind for a in self.attempts) for kind in KINDS}
        found["faults"] = sum(a.fault for a in self.attempts)
        for kind in FAULT_KINDS:
            found[f"faults_{kind}"] = sum(a.fault_kind == kind for a in self.attempts)
        found["second_serves"] = sum(a.second_serve for a in self.attempts)
        return found

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            The source, the counts and every attempt.
        """
        return {
            "source": self.source,
            "counts": self.counts(),
            "attempts": [attempt.to_dict() for attempt in self.attempts],
        }


# --------------------------------------------------------------------------
# Serves
# --------------------------------------------------------------------------


def _stroke_of(label: StrokeLabel | None) -> str:
    """A label's stroke name, "unknown" for no label."""
    return UNKNOWN if label is None else label.stroke.value


def _confident(shot: Shot, config: SegmentConfig) -> bool:
    """Whether a hit is confident enough to count as the player having hit."""
    return shot.hit.confidence >= config.quiet_breaker_confidence


@dataclass(frozen=True)
class LeadIn:
    """What came just before a hit, as far as a serve is concerned.

    Attributes:
        quiet: Seconds since the other player last hit confidently;
            infinity when they have not.
        hits: Hits by anyone just before it, back to the last silence
            longer than `rally_gap_seconds` or the other player's last
            confident hit, whichever came later.
        settled: Whether those hits followed a silence (or the start of
            the track) rather than the other player's hit - a pre-serve
            bounce follows a silence; a rally's next shot follows a hit.
        watched: Seconds of tracked video before the hit; infinity when
            not known. A quiet spell longer than what was watched is not
            a quiet spell anyone saw.
    """

    quiet: float
    hits: int
    settled: bool
    watched: float = float("inf")


def lead_in(
    shots: Sequence[Shot],
    index: int,
    config: SegmentConfig | None = None,
    start: float = float("-inf"),
) -> LeadIn:
    """Measures what came just before one hit.

    Args:
        shots: Shots in time order.
        index: The hit's position in `shots`.
        config: Supplies what counts as confident and as a silence.
        start: When tracking began, seconds; unknown if omitted.

    Returns:
        The quiet, the hits leading in, and whether a silence came first.
    """
    config = config or SegmentConfig()
    hit = shots[index].hit
    quiet, hits, counting, settled, later = float("inf"), 0, True, True, hit.pts
    for earlier in reversed(shots[:index]):
        counting = counting and later - earlier.hit.pts <= config.rally_gap_seconds
        if earlier.hit.side != hit.side and _confident(earlier, config):
            quiet = hit.pts - earlier.hit.pts
            settled = not counting or hits == 0
            break
        hits += counting
        later = earlier.hit.pts
    return LeadIn(quiet, hits, settled, hit.pts - start)


def serve_score(
    shot: Shot,
    label: StrokeLabel | None,
    lead: LeadIn,
    config: SegmentConfig | None = None,
) -> float:
    """Scores how much a hit looks like a serve; 0 when it cannot be one.

    Args:
        shot: The shot.
        label: Its stroke label, if any.
        lead: What came just before it (see `lead_in`).
        config: Thresholds; see `SegmentConfig`.

    Returns:
        The label's confidence (0.3 when it has none) times the hit's,
        weighted 1.0 for a `Serve` label, 0.9 for an `Overhead` and 0.6
        for an unknown stroke. 0 when the stroke cannot be a serve, the
        other player hit too recently, a rally is going on (hits lead in
        from the other player's hit, or too many lead in), or the feet
        were seen somewhere a server does not stand. A hit whose feet
        were not seen counts only if labelled `Serve`, at half weight:
        nothing is left to check that against. Within
        `serve_quiet_seconds` of the start of tracking the quiet was not
        watched, so only a measured serve or overhead contact counts - on
        the real recording an inferred hit 0.12s into a tracked stretch
        was otherwise read as a serve, then as a fault.
    """
    config = config or SegmentConfig()
    stroke = _stroke_of(label)
    if stroke not in config.serve_strokes or lead.quiet < config.serve_quiet_seconds:
        return 0.0
    if lead.hits > config.serve_lead_hits or (lead.hits and not lead.settled):
        return 0.0
    seen_struck = (
        label is not None
        and stroke in (SERVE, OVERHEAD)
        and label.stroke.provenance is Provenance.MEASURED
    )
    if lead.watched < config.serve_quiet_seconds and not seen_struck:
        return 0.0
    hit = shot.hit
    sure = 0.3 if label is None or label.stroke.confidence is None else label.stroke.confidence
    if hit.position is None:
        return 0.5 * sure * hit.confidence if stroke == SERVE else 0.0
    x, y = hit.position
    if hit.side == NEAR:
        behind = y <= config.serve_behind_near_m
    else:
        behind = y >= COURT_LENGTH_M - config.serve_behind_far_m
    if not behind or abs(x) > config.serve_max_x_m:
        return 0.0
    weight = {SERVE: 1.0, OVERHEAD: 0.9}.get(stroke, 0.6)
    return weight * sure * hit.confidence


@dataclass
class Standing:
    """Where the players stood and what was heard, for judging a serve.

    A serve is the one shot both players set up for: the server behind
    the baseline near the centre mark, the receiver back at their own
    baseline. Footage of this recording's phantom points (16 looked at)
    showed none of that - a player walking in, collecting a ball, both at
    the net - so where the *other* player stood is evidence a hit alone
    does not carry.

    Attributes:
        players: The player tracks, or None when there are none (every
            question is then unanswered, and nothing is vetoed).
        audio: Sharp sounds over the same stretch, or None.
        config: Thresholds.
    """

    players: PlayerTracks | None = None
    audio: AudioOnsets | None = None
    config: SegmentConfig = field(default_factory=SegmentConfig)
    _times: dict[str, list[float]] = field(default_factory=dict, repr=False)

    def feet(self, pts: float, side: str) -> tuple[float, float] | None:
        """Where the player at an end stood at a moment.

        Args:
            pts: The moment, seconds.
            side: "near" or "far".

        Returns:
            Their feet on the court, from the detection nearest in time
            within `SegmentConfig.standing_lookup_seconds`; None when
            they were not seen then.
        """
        if self.players is None:
            return None
        observations = self.players.side(side)
        if side not in self._times:
            self._times[side] = [o.pts for o in observations]
        times = self._times[side]
        after = bisect.bisect_left(times, pts)
        nearby = [i for i in (after - 1, after) if 0 <= i < len(times)]
        if not nearby:
            return None
        best = min(nearby, key=lambda i: abs(times[i] - pts))
        if abs(times[best] - pts) > self.config.standing_lookup_seconds:
            return None
        return observations[best].foot_court

    def receiver_out_of_place(self, pts: float, server_side: str) -> bool:
        """Whether the receiver was seen too far up the court to be receiving.

        Args:
            pts: When the serve was struck.
            server_side: The server's end.

        Returns:
            True only when the other player was seen more than
            `receiver_max_inside_m` inside their baseline. Not seen is
            not out of place.
        """
        side = FAR if server_side == NEAR else NEAR
        feet = self.feet(pts, side)
        if feet is None:
            return False
        return _inside_baseline(feet, side) > self.config.receiver_max_inside_m

    def server_out_of_place(self, pts: float, side: str) -> bool:
        """Whether the player at an end was seen somewhere a server does not stand.

        Args:
            pts: When the serve would have been struck.
            side: The server's end.

        Returns:
            True only when they were seen inside the baseline (by the
            end's own allowance), further than `serve_max_x_m` from the
            centre line, or more than `serve_max_behind_m` behind the
            baseline. Not seen is not out of place.
        """
        feet = self.feet(pts, side)
        if feet is None:
            return False
        config = self.config
        inside = _inside_baseline(feet, side)
        allowed = config.serve_behind_near_m if side == NEAR else config.serve_behind_far_m
        return (
            inside > allowed
            or inside < -config.serve_max_behind_m
            or abs(feet[0]) > config.serve_max_x_m
        )

    def receiving_zone(self, pts: float, server_side: str) -> str | None:
        """The serving side, read off where the receiver stood.

        The receiver stands in the half with the serving side's name
        ("deuce" to "deuce" - 144 of 146 returns on the real sheet), two
        to four metres from the centre line, while the server stands
        within a metre of it. So the receiver's half says which side was
        served from far more surely than the server's own feet do.

        Args:
            pts: When the serve was struck.
            server_side: The server's end.

        Returns:
            "deuce" or "ad"; None when the receiver was not seen, or
            stood within `zone_doubt_m` of the centre line.
        """
        side = FAR if server_side == NEAR else NEAR
        feet = self.feet(pts, side)
        if feet is None or abs(feet[0]) < self.config.zone_doubt_m:
            return None
        return zone_of(side, feet[0])

    def serve_heard(self, first_hit: float) -> bool | None:
        """Whether a strike was heard where an unseen serve would have been.

        Args:
            first_hit: When the return (the first hit seen) was struck.

        Returns:
            None without audio; otherwise whether an onset of at least
            `unseen_serve_min_strength` lies in
            `unseen_serve_sound_window` before the return.
        """
        if self.audio is None:
            return None
        latest, earliest = self.config.unseen_serve_sound_window
        times, strengths = self.audio.times, self.audio.strengths
        inside = (times >= first_hit - earliest) & (times <= first_hit - latest)
        return bool((strengths[inside] >= self.config.unseen_serve_min_strength).any())


def _inside_baseline(feet: tuple[float, float], side: str) -> float:
    """Metres inside their own baseline (negative behind it) a player's feet are."""
    return feet[1] if side == NEAR else COURT_LENGTH_M - feet[1]


def _same_serve(shots: Sequence[Shot], first: int, second: int, config: SegmentConfig) -> bool:
    """Whether two serve candidates are one serve and its preparation."""
    one, two = shots[first].hit, shots[second].hit
    if one.side != two.side or one.player != two.player:
        return False
    if two.pts - one.pts > config.serve_cluster_seconds:
        return False
    between = shots[first + 1 : second]
    return not any(s.hit.side != one.side and _confident(s, config) for s in between)


def pick_serves(
    shots: Sequence[Shot],
    labels: dict[int, StrokeLabel],
    config: SegmentConfig | None = None,
    start: float = float("-inf"),
    standing: Standing | None = None,
) -> dict[int, tuple[float, bool]]:
    """Chooses which hits are serves.

    Args:
        shots: Shots in time order.
        labels: Stroke label per shot index (`Shot.index`).
        config: Thresholds; see `SegmentConfig`.
        start: When tracking began, seconds; unknown if omitted.
        standing: Where the players stood. A hit struck while the other
            player was seen well inside their own baseline is not a
            serve - nobody receives from there.

    Returns:
        Position in `shots` -> (serve score, whether another candidate
        competed with it), for every chosen serve.
    """
    config = config or SegmentConfig()
    scores = [
        serve_score(shot, labels.get(shot.index), lead_in(shots, i, config, start), config)
        for i, shot in enumerate(shots)
    ]
    if standing is not None:
        scores = [
            0.0 if score and standing.receiver_out_of_place(shot.hit.pts, shot.hit.side) else score
            for score, shot in zip(scores, shots)
        ]
    chosen: dict[int, tuple[float, bool]] = {}
    group: list[int] = []

    def close() -> None:
        """Keeps the strongest of a group of candidates - the later on a tie."""
        best = max(group, key=lambda i: (scores[i], i))
        chosen[best] = (scores[best], len(group) > 1)

    for i in (i for i, score in enumerate(scores) if score > 0):
        if group and _same_serve(shots, group[-1], i, config):
            group.append(i)
            continue
        if group:
            close()
        group = [i]
    if group:
        close()
    return chosen


def _relabel(
    shots: Sequence[Shot],
    labels: dict[int, StrokeLabel],
    serves: dict[int, float],
) -> tuple[StrokeLabel, ...]:
    """Makes the labels agree with segmentation about which hits are serves.

    Args:
        shots: Every shot.
        labels: Stroke label per shot index.
        serves: Shot index -> serve score, for every chosen serve.

    Returns:
        One label per shot, in shot-index order. A chosen serve the
        classifier named otherwise becomes an inferred `Serve`; a hit the
        classifier called a serve but segmentation did not becomes
        unknown. Every other label is unchanged; a shot with no label and
        not a serve keeps none.
    """
    out = []
    for shot in sorted(shots, key=lambda s: s.index):
        label = labels.get(shot.index)
        said = _stroke_of(label)
        if shot.index in serves and said != SERVE:
            sure = round(min(0.9, max(0.3, serves[shot.index] / max(shot.hit.confidence, 1e-9))), 3)
            label = StrokeLabel(
                index=shot.index,
                stroke=Tagged(SERVE, Provenance.INFERRED, sure, SOURCE),
                spin=None,
                reason=(
                    "segmentation: the first hit after a quiet spell, from behind the baseline "
                    f"near the centre; the classifier said {said}"
                ),
                pose_used=label is not None and label.pose_used,
            )
        elif shot.index not in serves and said == SERVE:
            label = replace(
                label,
                stroke=Tagged(UNKNOWN, Provenance.INFERRED, None, SOURCE),
                reason=f"{label.reason}; segmentation did not take it for a serve",
            )
        if label is not None:
            out.append(label)
    return tuple(out)


def serve_zone(shot: Shot, config: SegmentConfig | None = None) -> tuple[str | None, str | None]:
    """Says which side a serve was struck from.

    A serve lands in the box diagonally opposite, and the receiver's half
    has the same name as the server's ("deuce" to "deuce"), so a seen
    landing names the side too. It decides when the feet were not seen or
    stood within `zone_doubt_m` of the centre line, where a metre-scale
    footpoint cannot.

    Args:
        shot: The serve.
        config: Supplies `zone_doubt_m`.

    Returns:
        (zone, "feet" or "bounce"), or (None, None) when neither says.
    """
    config = config or SegmentConfig()
    hit = shot.hit
    landing = None
    if shot.bounce is not None and shot.bounce.half != hit.side:
        landing = zone_of(shot.bounce.half, shot.bounce.court_xy[0])
    feet = hit.zone if hit.position is not None else None
    doubtful = hit.position is None or abs(hit.position[0]) < config.zone_doubt_m
    if landing is not None and (feet is None or (doubtful and landing != feet)):
        return landing, "bounce"
    if feet is not None:
        return feet, "feet"
    return None, None


# --------------------------------------------------------------------------
# Rallies, faults and attempts
# --------------------------------------------------------------------------


@dataclass
class _Group:
    """Hits that form one attempt, while it is being worked out."""

    kind: str
    members: list[int]
    contested: bool = False
    doubt: bool = False
    reason: str = ""
    fault: bool = False
    second: bool = False
    unzoned: bool = False
    fault_kind: str | None = None


def _doubtful_gap(gap: float, config: SegmentConfig) -> bool:
    """Whether a silence is within a second of the rally threshold."""
    return abs(gap - config.rally_gap_seconds) <= _BOUNDARY_DOUBT_SECONDS


def _rallies(
    shots: Sequence[Shot],
    serves: dict[int, tuple[float, bool]],
    config: SegmentConfig,
    standing: Standing | None = None,
) -> list[_Group]:
    """Groups the hits into served rallies and everything else.

    Args:
        shots: Shots in time order.
        serves: Position -> (score, contested) for every chosen serve.
        config: Thresholds.
        standing: Where the players stood and what was heard, if known.

    Returns:
        Every group, in time order, each kind decided.
    """
    anchors = sorted(serves)
    groups: list[_Group] = []
    taken: set[int] = set()
    for k, anchor in enumerate(anchors):
        stop = anchors[k + 1] if k + 1 < len(anchors) else len(shots)
        members = [anchor]
        doubt = False
        for j in range(anchor + 1, stop):
            gap = shots[j].hit.pts - shots[members[-1]].hit.pts
            doubt = doubt or _doubtful_gap(gap, config)
            if gap > config.rally_gap_seconds:
                break
            members.append(j)
        groups.append(_Group(SERVED, members, contested=serves[anchor][1], doubt=doubt))
        taken.update(members)

    current: list[int] = []
    leftovers: list[list[int]] = []
    for i in (i for i in range(len(shots)) if i not in taken):
        joined = bool(current) and i == current[-1] + 1
        if joined and shots[i].hit.pts - shots[current[-1]].hit.pts <= config.rally_gap_seconds:
            current.append(i)
            continue
        if current:
            leftovers.append(current)
        current = [i]
    if current:
        leftovers.append(current)
    for members in leftovers:
        groups.append(_unserved(shots, members, config, standing))
    return sorted(groups, key=lambda g: g.members[0])


def _not_served(first: Shot, config: SegmentConfig, standing: Standing | None) -> str | None:
    """Why a rally with no serve seen was not played off a serve, if it was not.

    The first hit is taken for the return. So when the point was real,
    the other player served about `return_delay_seconds` before it from
    behind their baseline, and this player returned from their own.

    Returns:
        The reason in words, or None when nothing seen or heard says the
        point was not served.
    """
    if standing is None:
        return None
    hit = first.hit
    server_side = FAR if hit.side == NEAR else NEAR
    served_at = hit.pts - config.return_delay_seconds
    if hit.position is not None:
        inside = _inside_baseline(hit.position, hit.side)
        if inside > config.receiver_max_inside_m:
            return (
                f"its first hit was struck {inside:.1f}m inside the baseline, where nobody "
                "receives a serve"
            )
    if standing.server_out_of_place(served_at, server_side):
        return (
            f"the {server_side} player was not standing where a server stands (behind the "
            "baseline, near the centre mark) when its serve would have been struck"
        )
    if server_side in config.audible_serve_sides and standing.serve_heard(hit.pts) is False:
        return (
            f"no strike was heard when the {server_side} player would have served, and a "
            "serve from the camera's end is loud"
        )
    return None


def _unserved(
    shots: Sequence[Shot],
    members: list[int],
    config: SegmentConfig,
    standing: Standing | None = None,
) -> _Group:
    """Decides whether hits outside every served rally are a point."""
    if config.match_start is not None and shots[members[0]].hit.pts < config.match_start:
        return _Group(EXCLUDED, members, reason="before the match started: warm-up")
    confident = [shots[i] for i in members if _confident(shots[i], config)]
    sides = {shot.hit.side for shot in confident}
    if len(confident) >= config.min_unserved_hits and len(sides) == 2:
        why = _not_served(shots[members[0]], config, standing)
        if why is not None:
            return _Group(
                EXCLUDED,
                members,
                reason=f"hits by both players, but {why}: taken for play between points",
            )
        gaps = [shots[b].hit.pts - shots[a].hit.pts for a, b in zip(members, members[1:])]
        doubt = any(_doubtful_gap(gap, config) for gap in gaps)
        return _Group(SERVE_UNSEEN, members, doubt=doubt)
    return _Group(
        EXCLUDED,
        members,
        reason=(
            f"{len(confident)} confident hit(s), by {len(sides)} player(s): too little for a "
            "point - taken for play between points"
        ),
    )


def _seen_serve(
    shots: Sequence[Shot],
    members: list[int],
    labels: dict[int, StrokeLabel],
    config: SegmentConfig,
    standing: Standing | None,
    rejected: bool,
) -> int | None:
    """Finds a serve that was *seen* inside a group no serve was picked for.

    `pick_serves` asks for a quiet spell before a serve. Play between
    points breaks it - a ball knocked back to the server, a tap on the
    racket - and on the real recording that cost real serves their
    point: footage showed a far-end serve, seen struck overhead from
    behind the baseline, read as "a rally's sixth shot" behind four hits
    that were no rally at all. So a hit seen struck as a serve or
    overhead (not inferred) from where a server stands, with the
    receiver not seen out of place, is taken for the serve when what
    comes before it cannot be the point: either the group was already
    shown not to start with a return (`rejected`), or every earlier hit
    by the other player was inferred rather than seen.

    Returns:
        Its place in `members`, never 0; None when there is none.
    """
    quiet = LeadIn(float("inf"), 0, True)
    for place in range(1, len(members)):
        shot = shots[members[place]]
        label = labels.get(shot.index)
        seen = (
            label is not None
            and label.stroke.value in (SERVE, OVERHEAD)
            and label.stroke.provenance is Provenance.MEASURED
            and shot.hit.provenance is not Provenance.INFERRED
        )
        if not seen or serve_score(shot, label, quiet, config) <= 0:
            continue
        if standing is not None and standing.receiver_out_of_place(shot.hit.pts, shot.hit.side):
            continue
        before = [shots[i].hit for i in members[:place] if shots[i].hit.side != shot.hit.side]
        if rejected or all(hit.provenance is Provenance.INFERRED for hit in before):
            return place
    return None


def late_serves(
    shots: Sequence[Shot],
    serves: dict[int, tuple[float, bool]],
    labels: dict[int, StrokeLabel],
    config: SegmentConfig,
    standing: Standing | None = None,
) -> dict[int, tuple[float, bool]]:
    """Serves seen inside groups of hits no serve was picked for.

    Args:
        shots: Shots in time order.
        serves: The serves `pick_serves` chose.
        labels: Stroke label per shot index.
        config: Thresholds.
        standing: Where the players stood and what was heard, if known.

    Returns:
        Position in `shots` -> (serve score, False) for each serve found
        by `_seen_serve`; add them to `serves`. Warm-up is left alone.
    """
    found = {}
    quiet = LeadIn(float("inf"), 0, True)
    for group in _rallies(shots, serves, config, standing):
        first = shots[group.members[0]].hit.pts
        if group.kind == SERVED or (config.match_start is not None and first < config.match_start):
            continue
        place = _seen_serve(
            shots, group.members, labels, config, standing, group.kind == EXCLUDED
        )
        if place is not None:
            position = group.members[place]
            shot = shots[position]
            found[position] = (serve_score(shot, labels.get(shot.index), quiet, config), False)
    return found


def superseded_serves(
    shots: Sequence[Shot],
    serves: dict[int, tuple[float, bool]],
    labels: dict[int, StrokeLabel],
    config: SegmentConfig,
    standing: Standing | None = None,
) -> tuple[set[int], dict[int, tuple[float, bool]]]:
    """Serves nothing saw, that a serve seen later in their own rally replaces.

    At an end where serves are seen well (`bounce_before_serve_sides`), a
    chosen serve whose contact was not seen and which the stroke classifier
    did not see struck as a serve is only a position and a quiet spell. On
    the footage (2026-08-18 part 2, 273s) that was the near player walking
    back to the baseline while the far player bounced the ball, and the
    real serve - seen struck overhead from behind the far baseline at 284s -
    was read as a rally shot behind it. When `_seen_serve` finds such a
    serve later in the same group, every hit before it by the other player
    inferred, the seen serve is taken and the unseen one dropped; the hits
    before it are play between points.

    Returns:
        (positions of the serves dropped, the serves taken in their place
        as position -> (score, False)).
    """
    dropped: set[int] = set()
    found: dict[int, tuple[float, bool]] = {}
    quiet = LeadIn(float("inf"), 0, True)
    for group in _rallies(shots, serves, config, standing):
        if group.kind != SERVED:
            continue
        first = shots[group.members[0]]
        label = labels.get(first.index)
        unseen = (
            first.hit.side in config.bounce_before_serve_sides
            and first.hit.provenance is Provenance.INFERRED
            and (label is None or label.stroke.provenance is not Provenance.MEASURED)
        )
        if not unseen:
            continue
        place = _seen_serve(shots, group.members, labels, config, standing, False)
        if place is None or shots[group.members[place]].hit.side == first.hit.side:
            continue
        position = group.members[place]
        shot = shots[position]
        dropped.add(group.members[0])
        found[position] = (serve_score(shot, labels.get(shot.index), quiet, config), False)
    return dropped, found


@dataclass(frozen=True)
class _Serve:
    """Who served an attempt, from where and when - seen or inferred."""

    server: str | None
    side: str
    zone: str | None
    zone_source: str | None
    pts: float


def _serve_of(
    group: _Group, shots: Sequence[Shot], config: SegmentConfig, standing: Standing | None = None
) -> _Serve:
    """The serve of a served or `serve_unseen` attempt.

    A seen serve's side is the receiver's half when the receiver was
    seen clear of the centre line (`Standing.receiving_zone`), else as
    `serve_zone` reads it from the bounce or the server's feet.

    For an unseen serve, the first hit is the return: the server is the
    other person at the other end, served from the returner's half, the
    return's delay before it.
    """
    first = shots[group.members[0]]
    if group.kind == SERVED:
        zone, source = serve_zone(first, config)
        if standing is not None:
            received = standing.receiving_zone(first.hit.pts, first.hit.side)
            if received is not None:
                zone, source = received, "receiver"
        return _Serve(first.hit.player, first.hit.side, zone, source, first.hit.pts)
    zone = first.hit.zone if first.hit.position is not None else None
    return _Serve(
        _other(first.hit.player),
        FAR if first.hit.side == NEAR else NEAR,
        zone,
        None if zone is None else "return",
        first.hit.pts - config.return_delay_seconds,
    )


def _judge_faults(
    shots: Sequence[Shot],
    groups: list[_Group],
    config: SegmentConfig,
    standing: Standing | None = None,
) -> None:
    """Marks first-serve faults and the second serves that follow them.

    Only consecutive attempts that are not excluded are compared, exactly
    as `reconstruct.reconstruct_all` does when it folds them. A first serve
    must have been seen to be called a fault (a rally followed an unseen
    one, so it was in); the second serve may be one inferred from its
    return.

    When both serving sides are known and equal, that alone decides: by
    the rules a server serves twice running from the same side only when
    the first serve was not a point - a fault, or a let. Hits the tracker
    placed after the first serve do not outrank that: on the real
    recording five faults went unfolded because an inferred hit made it
    look as if the server had played on. When a side is unknown only the
    time is left, so there a confident hit by the server after the serve,
    or a bounce seen in, still says the serve was played.

    An attempt can be both a second serve and a fault: a let is replayed,
    so three serves running from one side are still one point (seen
    twice on the real footage). `reconstruct_all(fold_chains=True)` folds
    such a chain.

    A rally whose serve was *not* seen is folded too when a seen serve
    by the same server from the same side follows its last hit within
    `replay_fold_seconds`: two points running are never served from one
    side, and that is too soon for a point between them to have been
    missed. Seen three times on the real recording - a first serve the
    tracker missed whose fault was knocked back, and a ball bounced
    before serving - each staged as a point that was never played.

    That holds even for an attempt with a confident return and hits after
    it: players knock a fault back and forth before the second serve.
    Measured on the real recording (2026-11-27 audit, T3): leaving such
    attempts unfolded split five real points in two - three of them
    confirmed on the footage labels - and fixed none of the merged ones.
    Such a fold is never typed a fault "by the rule", though: a rally was
    seen, so what it was is unclear (`_fault_kind`).

    Every fold is given its `fault_kind` (see the module docstring).
    """
    playing = [g for g in groups if g.kind != EXCLUDED]
    for one, two in zip(playing, playing[1:]):
        first = _serve_of(one, shots, config, standing)
        second = _serve_of(two, shots, config, standing)
        if first.server != second.server or first.side != second.side:
            continue
        gap = second.pts - first.pts
        zones = first.zone, second.zone
        if one.kind != SERVED:
            since = second.pts - shots[one.members[-1]].hit.pts
            same_side = zones[0] is not None and zones[0] == zones[1]
            if two.kind == SERVED and same_side and since <= config.replay_fold_seconds:
                one.fault = two.second = True
                one.fault_kind = FAULT_UNCLEAR
            continue
        if zones[0] is not None and zones[1] is not None:
            fault = zones[0] == zones[1] and gap <= config.second_serve_max_seconds
        else:
            result = shots[one.members[0]].result
            played = any(
                shots[i].hit.side == first.side and _confident(shots[i], config)
                for i in one.members[1:]
            )
            seen_in = result.value == RESULT_IN and result.provenance in _BOUNCE_SEEN
            fault = not played and not seen_in and gap <= config.second_serve_unzoned_seconds
            two.unzoned = fault
        one.fault = two.second = fault
        if fault:
            one.fault_kind = _fault_kind(shots, one, config)


def _rally_seen(
    shots: Sequence[Shot], group: _Group, server_side: str, config: SegmentConfig
) -> bool:
    """Whether an attempt holds a seen rally: a confident return, then more.

    Args:
        shots: Every shot.
        group: The attempt.
        server_side: The server's end.
        config: Segmentation settings (what counts as confident).

    Returns:
        True when a confident hit from the receiver's end is followed by
        at least one more confident hit - play nobody plays off a fault.
    """
    hits = [shots[i] for i in group.members[1:] if _confident(shots[i], config)]
    for index, shot in enumerate(hits):
        if shot.hit.side != server_side:
            return index + 1 < len(hits)
    return False


def _fault_kind(shots: Sequence[Shot], group: _Group, config: SegmentConfig) -> str:
    """Says what the tracker could tell about a serve that was served again."""
    result = shots[group.members[0]].result
    seen = result.provenance in _BOUNCE_SEEN
    if seen and result.value is not None and result.value != RESULT_IN:
        return FAULT_SEEN
    after = sum(_confident(shots[i], config) for i in group.members[1:])
    side = shots[group.members[0]].hit.side
    if (
        (seen and result.value == RESULT_IN)
        or after >= config.played_on_hits
        or _rally_seen(shots, group, side, config)
    ):
        return FAULT_UNCLEAR
    return FAULT_RULE


def _bounces_before_serves(
    shots: Sequence[Shot],
    groups: list[_Group],
    labels: dict[int, StrokeLabel],
    config: SegmentConfig,
) -> None:
    """Takes out lone "faults" that were the server bouncing the ball.

    A group judged a fault that is one hit, at an end where serves are
    seen well (`bounce_before_serve_sides`), which the stroke classifier
    did not see struck as a serve (its label is a guess from context,
    the classifier's or segmentation's), is not a serve: it becomes play
    between points, and the serve after it is no longer a second serve
    on its account (it stays one if the attempt before the bounce was
    itself a fault).
    """
    playing = [g for g in groups if g.kind != EXCLUDED]
    for one, two in zip(playing, playing[1:]):
        shot = shots[one.members[0]]
        unseen = labels[shot.index].stroke.provenance is not Provenance.MEASURED
        if not (one.fault and one.kind == SERVED and len(one.members) == 1 and unseen):
            continue
        if shot.hit.side not in config.bounce_before_serve_sides:
            continue
        one.kind, one.fault, one.fault_kind = EXCLUDED, False, None
        one.reason = (
            "a lone hit before a serve from the same side, not seen struck as a serve: taken "
            "for the server bouncing the ball or walking in with it, not for a fault"
        )
        two.second, two.unzoned = one.second, False
        one.second = False


def _positions(shots: Sequence[Shot], start: int) -> list[int]:
    """Places each hit in the rally, counting the other player's missed hits."""
    places = [start]
    for previous, current in zip(shots, shots[1:]):
        places.append(places[-1] + (1 if current.hit.side != previous.hit.side else 2))
    return places


def _other(person: str | None) -> str | None:
    """The other person's label, "A" <-> "B"; None for anything else."""
    return {"A": "B", "B": "A"}.get(person or "")


def _attempt(
    number: int,
    group: _Group,
    shots: Sequence[Shot],
    labels: dict[int, StrokeLabel],
    config: SegmentConfig,
    standing: Standing | None = None,
) -> Attempt:
    """Builds one numbered attempt from a decided group."""
    mine = [shots[i] for i in group.members]
    reasons = [group.reason] if group.reason else []
    if group.kind == EXCLUDED:
        segmented = tuple(
            SegmentedShot(shot, labels.get(shot.index), n, NONE, None)
            for n, shot in enumerate(mine, start=1)
        )
        return Attempt(number, EXCLUDED, segmented, None, None, None, None, reasons=tuple(reasons))
    seen = group.kind == SERVED
    places = _positions(mine, 0 if seen else 1)
    segmented = tuple(
        SegmentedShot(shot, labels.get(shot.index), n, role_for(place, group.second), place)
        for n, (shot, place) in enumerate(zip(mine, places), start=1 if seen else 2)
    )
    first = mine[0].hit
    serve = _serve_of(group, shots, config, standing)
    estimate = None
    if seen:
        label = labels[mine[0].index]
        confidence = first.confidence * (label.stroke.confidence or 0.0)
        reasons.append(f"serve seen at {first.pts:.2f}s ({label.stroke.provenance.value})")
    else:
        estimate = round(serve.pts, 3)
        confidence = _UNSERVED_BASE * max(shot.hit.confidence for shot in mine)
        reasons.append(
            "no serve was seen; the first hit is taken for the return, and the serve is "
            f"inferred from it at about {estimate:.2f}s"
        )
    if group.contested:
        confidence *= _CONTESTED
        reasons.append("another hit just before it also looked like the serve")
    if group.doubt:
        confidence *= _NEAR_THRESHOLD
        reasons.append("a silence within a second of the rally threshold: the boundary is unsure")
    weak = sum(
        shot.hit.provenance is Provenance.INFERRED and not _confident(shot, config)
        for shot in mine[1:]
    )
    if weak:
        confidence *= _WEAK_HIT ** min(weak, _MAX_WEAK_PENALTIES)
        reasons.append(f"{weak} weakly inferred hit(s) inside")
    if group.unzoned:
        confidence *= _UNZONED
        reasons.append("second serve judged by time alone: a serving side was not seen")
    if group.fault:
        reasons.append(
            {
                FAULT_SEEN: "a first-serve fault: seen, and the same server served again from "
                "that side",
                FAULT_RULE: "judged a first-serve fault: the same server served again from that "
                "side (a service let would look the same)",
                FAULT_UNCLEAR: "not a point of its own: the same server served again from that "
                "side - a fault hit back, a let or a replayed point, the tracker cannot tell "
                "which, so it is not counted as a first-serve fault",
            }[group.fault_kind]
        )
    return Attempt(
        number=number,
        kind=group.kind,
        shots=segmented,
        server_side=serve.side,
        server=serve.server,
        serve_zone=serve.zone,
        zone_source=serve.zone_source,
        second_serve=group.second,
        fault=group.fault,
        confidence=round(confidence, 3),
        reasons=tuple(reasons),
        serve_estimate=estimate,
        fault_kind=group.fault_kind,
    )


def demote(attempt: Attempt, reason: str) -> Attempt:
    """Turns an attempt into play between points.

    For a "point" the rules of the game leave no room for (see
    `tracking.rules`): its hits are kept and emitted with shot type
    `none`, so reconstruction reports it rather than scoring it.

    Args:
        attempt: The attempt.
        reason: Why it is not a point, for the reviewer.

    Returns:
        The attempt as kind `excluded`, with no server and that reason.
    """
    shots = tuple(
        replace(shot, shot_number=number, role=NONE, position=None)
        for number, shot in enumerate(attempt.shots, start=1)
    )
    return Attempt(attempt.number, EXCLUDED, shots, None, None, None, None, reasons=(reason,))


def as_unseen(
    attempt: Attempt, server: str, side: str | None, reason: str, config: SegmentConfig
) -> Attempt:
    """Re-reads a served attempt as a point whose serve was not seen.

    For a point the rules say was served by the *other* player: the hit
    taken for its serve was the return (or a hit before it), so the
    serve becomes an inferred one by the game's server, as for any
    `serve_unseen` point. The hit's own result, judged against the
    service box, no longer applies and is dropped.

    Args:
        attempt: The attempt, kind `served`.
        server: Who the rules say served it.
        side: The end they served from.
        reason: Why, for the reviewer.
        config: Supplies the return's delay.

    Returns:
        The attempt as kind `serve_unseen`, its hits numbered from 2.
    """
    first = attempt.shots[0]
    label = first.label
    if label is not None and label.stroke.value == SERVE:
        label = replace(
            label,
            stroke=Tagged(UNKNOWN, Provenance.INFERRED, None, SOURCE),
            reason=f"{label.reason}; by the rules this was not the serve",
        )
    unjudged = replace(first.shot, result=Tagged(None, Provenance.INFERRED, None, SOURCE))
    hits = (replace(first, shot=unjudged, label=label),) + attempt.shots[1:]
    places = _positions([hit.shot for hit in hits], 1)
    shots = tuple(
        replace(hit, shot_number=number, role=role_for(place, attempt.second_serve), position=place)
        for number, (hit, place) in enumerate(zip(hits, places), start=2)
    )
    return replace(
        attempt,
        kind=SERVE_UNSEEN,
        shots=shots,
        server=server,
        server_side=side,
        zone_source=None if attempt.serve_zone is None else "rules",
        confidence=round(attempt.confidence * _UNSERVED_BASE, 3),
        reasons=attempt.reasons + (reason,),
        serve_estimate=round(attempt.start - config.return_delay_seconds, 3),
    )


def segment(
    events: EventTrack,
    labels: Sequence[StrokeLabel],
    config: SegmentConfig | None = None,
    stroke_config: StrokeConfig | None = None,
    tracking_start: float | None = None,
    players: PlayerTracks | None = None,
    audio: AudioOnsets | None = None,
) -> Segmentation:
    """Splits a stretch of play into numbered serve attempts.

    Args:
        events: The events, from `events.detect_events` (with or without
            `strokes.apply_strokes` - they are re-judged here).
        labels: Stroke labels, from `strokes.classify_strokes`; a shot
            with no label is treated as an unknown stroke.
        config: Thresholds; see `SegmentConfig`.
        stroke_config: Handedness, for re-judging directions.
        tracking_start: When the watched stretch began, seconds - the ball
            track's first frame if omitted. Pass an earlier time only when
            the video before the tracked stretch is known to be quiet.
        players: The player tracks. With them, a hit struck while the
            other player stood well up the court is not taken for a
            serve, and a rally with no serve seen is a point only if the
            players stood where a server and a receiver stand.
        audio: Sharp sounds over the stretch. With them, a rally whose
            unseen serve would have come from the camera's end is a
            point only if a strike was heard there.

    Returns:
        The attempts, numbered from 1 in time order, with the re-judged
        events and the relabelled strokes they were built on.
    """
    config = config or SegmentConfig()
    given = {label.index: label for label in labels}
    ordered = sorted(events.shots, key=lambda s: (s.hit.pts, s.index))
    frames = events.ball.frame_pts
    start = float(frames[0]) if len(frames) else float("-inf")
    start = start if tracking_start is None else tracking_start
    standing = None
    if players is not None or audio is not None:
        standing = Standing(players, audio, config)
    picked = pick_serves(ordered, given, config, start, standing)
    picked.update(late_serves(ordered, picked, given, config, standing))
    gone, replacing = superseded_serves(ordered, picked, given, config, standing)
    for position in gone:
        del picked[position]
    picked.update(replacing)
    relabelled = _relabel(
        events.shots, given, {ordered[i].index: score for i, (score, _) in picked.items()}
    )
    judged = apply_strokes(events, relabelled, stroke_config)
    by_index = {shot.index: shot for shot in judged.shots}
    shots = [by_index[shot.index] for shot in ordered]
    groups = _rallies(shots, picked, config, standing)
    for group in groups:
        if group.kind != SERVED and any(position in gone for position in group.members):
            group.kind = EXCLUDED
            group.reason = (
                "a serve nothing saw, replaced by a serve seen struck later in the same play: "
                "taken for play between points"
            )
    final = {label.index: label for label in relabelled}
    _judge_faults(shots, groups, config, standing)
    _bounces_before_serves(shots, groups, final, config)
    attempts = tuple(
        _attempt(number, group, shots, final, config, standing)
        for number, group in enumerate(groups, start=1)
    )
    segmentation = Segmentation(attempts, judged, relabelled, config)
    logger.info("Segmentation: %s", segmentation.counts())
    return segmentation
