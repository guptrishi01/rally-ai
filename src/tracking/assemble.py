"""Assembly: the tracker's shots as `RawShotRow`s - the seam (spec section 3).

`assemble` takes the events, the stroke labels and the match setup, runs
`segment.segment`, and emits a `RawMatchExport` that
`reconstruct.reconstruct_all` consumes unchanged, plus a `TrackedMatch`
sidecar saying, for every value emitted, how it was obtained.

Field by field
--------------
* `point_number` / `shot_number` / `shot_type`: from `segment` - one point
  number per serve attempt, as SwingVision's `Point` counter.
* `player`: the host's or guest's name. Which tracked person ("A", at the
  near end when tracking began, or "B") is the host is **an input**
  (`MatchSetup.host_player`), never guessed. A wrong `EndSwap` in the
  player tracks swaps host and guest from then on; the sidecar tags the
  name `inferred` after an inferred swap.
* `stroke`: the label's stroke. A stroke the classifier could not name
  with any confidence is emitted as `AssembleConfig.unknown_stroke`
  ("Unclear") - not one of SwingVision's strokes, so nobody reads it as a
  finding - and the notes list every one as low-confidence. `reconstruct`
  only looks for volleys and overheads in it, so "Unclear" is tolerated.
* A `serve_unseen` point gets an **inferred serve row** as shot 1 (see
  `segment`): who served, from which side and roughly when, all tagged
  inferred. Without it `reconstruct` reads the point as the guest's serve.
* `result`: the events stage's result where it has one. Where it does not
  (`None`), a guess from context, **always** listed in the sidecar's
  `guesses` with its reason: a shot hit back is `In`; a serve judged a
  fault is `Out` if the ball crossed the net (the receiver swatted it or a
  bounce was seen beyond it) and `Net` otherwise; a lone first serve not
  served again from that side is `In` (unreturned). A bounce too close to
  call leans the way its measured margin points. **A rally's last shot
  whose landing was not seen has no result at all** (`None`), and neither
  has a lone second serve: it used to be written as `Net` ("62% of points
  end on an error"), which was right for 31 of 61 such points on the real
  recording - a coin toss dressed as a finding. `reconstruct` still has
  to give the point to someone and gives it against the last hitter, so
  the point's `tracking` block says `ending: unseen` and the notes count
  them: that winner is a placeholder for review, not a reading. The rules
  of the game then narrow what they can (`rules`): a game's length, its
  seen winners and the set it belongs to often leave one possible winner
  for an unseen point. That is a conclusion from other points, not a
  sighting, so it is offered as a suggestion and nothing is written into
  the row. **No point is given a winner the tracker is not confident
  of**: every point gets a *call* (see `_settle_endings`) - `confident`
  (the ending was seen, or concluded from a far-end shot not seen to
  arrive), `suggestion` (a likely winner, with its reason - the rules'
  only possible winner among them - shown to the reviewer and never
  staged as the value) or `unknown`. For the last two the row's result
  stays as the events stage
  left it and the staged point has no winner at all. A fault
  overrides an *inferred* `In` (the events stage infers `In` whenever the
  other player hits next, and receivers swat faults back); an `In` read
  off a bounce is never overridden.
* `video_time`: the hit's time **on the video's own presentation clock**
  (PTS, seconds from the start of the file), not SwingVision's wall-clock
  `Video Time`. So the footage check needs no offset for tracker output:
  pass `video_clock_offset` as `verify_footage`'s `clock_offset`, which
  reports a zero offset instead of measuring one from the audio.
* `hit_side`: the hitter's end. `hit_zone`: widened to the sheet's
  vocabulary - `deuce` / `ad`, `deuce_alley` / `ad_alley` beyond the
  singles sideline, `center_line` within `center_line_m` of it. A serve's
  zone is always plain `deuce` / `ad` (the side served from, as the sheet
  names it): `reconstruct` folds a fault into its second serve only when
  the two zones are equal strings.
* `hit_x` / `hit_y`: the hitter's feet; `bounce_x` / `bounce_y`: the
  bounce, when seen. Both in `court.py`'s frame, which matches
  SwingVision's on the one real export compared (metres, origin at the
  near baseline's centre mark, +x to the camera's right), so no
  conversion is applied.
* `direction`, `speed_mph`: from the events (speed is an average over the
  flight, not a radar speed). `spin`: always None - not attempted.
* `source_part`: 0. One video is one part.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from swingvision_import.footage import ClockOffset
from swingvision_import.raw import RawMatchExport, RawSettings, RawShotRow
from swingvision_import.reconstruct import ReconstructionResult, reconstruct_all

from . import landing as landing_stage
from . import rules
from .calibrate import Calibration
from .config import AssembleConfig, LandingConfig, StrokeConfig, TrackerConfig
from .court import SINGLES_WIDTH_M
from .events import (
    CROSS_COURT,
    DOWN_THE_LINE,
    DOWN_THE_T,
    OUT_WIDE,
    RESULT_IN,
    RESULT_NET,
    RESULT_OUT,
    RESULTS,
    AudioOnsets,
    EventTrack,
    Shot,
)
from .players import FAR, NEAR, SIDES, PlayerTracks
from .provenance import Provenance, Tagged, provenance_counts
from .segment import (
    EXCLUDED,
    FIRST_SERVE,
    SECOND_SERVE,
    SERVE_UNSEEN,
    SERVED,
    SHOT_TYPES,
    Attempt,
    Segmentation,
    SegmentedShot,
    as_unseen,
    demote,
    segment,
)
from .strokes import INSIDE_IN, INSIDE_OUT, STROKES, UNKNOWN, StrokeLabel

logger = logging.getLogger(__name__)

SOURCE = "assemble-v1"

CENTER_LINE = "center_line"
ZONES = ("deuce", "ad", "deuce_alley", "ad_alley", CENTER_LINE)
DIRECTIONS = (CROSS_COURT, DOWN_THE_LINE, DOWN_THE_T, OUT_WIDE, INSIDE_OUT, INSIDE_IN)
FEED = "Feed"
PEOPLE = ("A", "B")
HANDS = ("right", "left")
_HALF_SINGLES = SINGLES_WIDTH_M / 2


def video_clock_offset(video: Path, shot_times: list[float]) -> ClockOffset:
    """Reports the tracker's clock offset: none, by construction.

    Shaped like `footage.measure_clock_offset`, so it can be passed as
    `SwingVisionImportPipeline.verify_footage(clock_offset=...)` for a
    tracker-produced match. Tracker `video_time` is the video's own PTS,
    so there is nothing to measure. With fewer than 20 shots in a part,
    `verify_footage` still treats the offset as unconfirmed and notes it.

    Args:
        video: The recording (unused).
        shot_times: Each shot's `video_time` in it.

    Returns:
        A zero offset, as certain as an offset can be.
    """
    return ClockOffset(seconds=0.0, strength=float("inf"), shots=len(shot_times))


@dataclass(frozen=True)
class MatchSetup:
    """What the person who recorded the match says about it.

    Attributes:
        host_name: The tracked player's display name (the account
            holder - `RawSettings.host_name`).
        guest_name: The opponent's display name.
        host_player: Which tracked person is the host: "A" (at the near
            end when tracking began) or "B".
        host_hand: The host's playing hand, "right" or "left".
        guest_hand: The guest's.
        score: The final score, set by set with the host's (your) games
            first, when the user entered one (`rules.parse_score`). A
            constraint on which readings of the match are legal, never
            a reason to overwrite something seen.
    """

    host_name: str
    guest_name: str
    host_player: str
    host_hand: str = "right"
    guest_hand: str = "right"
    score: tuple[rules.EnteredSet, ...] = ()

    def __post_init__(self) -> None:
        """Rejects a setup `reconstruct` could not tell the players apart by.

        Raises:
            ValueError: If a name is blank, the names are equal, the host
                is not "A" or "B", or a hand is not "right" or "left".
        """
        if not self.host_name.strip() or not self.guest_name.strip():
            raise ValueError("host_name and guest_name must both be given.")
        if self.host_name == self.guest_name:
            raise ValueError("host_name and guest_name must differ: shots are told apart by name.")
        if self.host_player not in PEOPLE:
            raise ValueError(f"host_player must be 'A' or 'B', got {self.host_player!r}.")
        for hand in (self.host_hand, self.guest_hand):
            if hand not in HANDS:
                raise ValueError(f"a hand must be 'right' or 'left', got {hand!r}.")

    @classmethod
    def from_start_end(
        cls, host_name: str, guest_name: str, host_starts: str, **hands: object
    ) -> MatchSetup:
        """Builds a setup from the end the host was at when tracking began.

        Args:
            host_name: The host's name.
            guest_name: The guest's name.
            host_starts: "near" or "far".
            **hands: `host_hand` / `guest_hand` / `score`, optional.

        Returns:
            The setup: the host is "A" when they started at the near end.

        Raises:
            ValueError: If `host_starts` is neither end.
        """
        if host_starts not in SIDES:
            raise ValueError(f"host_starts must be 'near' or 'far', got {host_starts!r}.")
        player = "A" if host_starts == NEAR else "B"
        return cls(host_name, guest_name, player, **hands)

    def names(self) -> dict[str, str]:
        """Each tracked person's display name."""
        return {person: self.name(person) for person in PEOPLE}

    def name(self, person: str) -> str:
        """Gives a tracked person's display name.

        Args:
            person: "A" or "B".

        Returns:
            The host's or guest's name.

        Raises:
            ValueError: If `person` is neither.
        """
        if person not in PEOPLE:
            raise ValueError(f"person must be 'A' or 'B', got {person!r}.")
        return self.host_name if person == self.host_player else self.guest_name

    def handedness(self) -> tuple[tuple[str, str], ...]:
        """Each tracked person's hand, in `StrokeConfig.handedness` form."""
        guest = "B" if self.host_player == "A" else "A"
        return tuple(sorted(((self.host_player, self.host_hand), (guest, self.guest_hand))))

    def stroke_config(self, base: StrokeConfig | None = None) -> StrokeConfig:
        """A stroke config with this setup's hands.

        Args:
            base: The config to start from; defaults if omitted.

        Returns:
            `base` with its handedness replaced - pass it to
            `strokes.classify_strokes` too, or forehands and backhands of
            a left-hander come out swapped.
        """
        return replace(base or StrokeConfig(), handedness=self.handedness())

    def settings(self) -> RawSettings:
        """The `RawSettings` a SwingVision export would carry."""
        return RawSettings(host_name=self.host_name, guest_name=self.guest_name)


# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------


def validate_row(
    row: RawShotRow, settings: RawSettings, unknown_stroke: str = "Unclear"
) -> list[str]:
    """Checks one row against the vocabularies `reconstruct` and the sheet use.

    Args:
        row: The row.
        settings: The match's names.
        unknown_stroke: The stroke emitted when none could be named.

    Returns:
        One sentence per problem; empty when the row is valid.
    """
    problems = []

    def check(ok: bool, what: str) -> None:
        """Records a problem when `ok` is false."""
        if not ok:
            problems.append(f"point {row.point_number} shot {row.shot_number}: {what}")

    check(isinstance(row.point_number, int) and row.point_number >= 1, "point_number below 1")
    check(isinstance(row.shot_number, int) and row.shot_number >= 1, "shot_number below 1")
    check(row.player in (settings.host_name, settings.guest_name), f"player {row.player!r}")
    check(row.shot_type in SHOT_TYPES, f"shot_type {row.shot_type!r}")
    check(row.stroke in STROKES + (FEED, unknown_stroke), f"stroke {row.stroke!r}")
    check(row.result is None or row.result in RESULTS, f"result {row.result!r}")
    check(row.video_time is not None and row.video_time >= 0, f"video_time {row.video_time!r}")
    check(row.hit_side in SIDES, f"hit_side {row.hit_side!r}")
    check(row.hit_zone is None or row.hit_zone in ZONES, f"hit_zone {row.hit_zone!r}")
    serve = row.shot_type in SHOT_TYPES[:2]
    check(not serve or row.hit_zone in (None, "deuce", "ad"), "a serve's zone is deuce or ad")
    check(not serve or row.stroke == STROKES[0], "a serve's stroke is Serve")
    check(row.source_part == 0, f"source_part {row.source_part!r}")
    check(row.spin is None, "spin is not attempted")
    check(row.speed_mph is None or row.speed_mph >= 0, f"speed_mph {row.speed_mph!r}")
    check(row.direction is None or row.direction in DIRECTIONS, f"direction {row.direction!r}")
    check((row.hit_x is None) == (row.hit_y is None), "hit_x and hit_y come together")
    check((row.bounce_x is None) == (row.bounce_y is None), "bounce_x and bounce_y come together")
    return problems


def validate_export(export: RawMatchExport, unknown_stroke: str = "Unclear") -> list[str]:
    """Checks every row, and the order and numbering between them.

    Args:
        export: The tracker's export.
        unknown_stroke: The stroke emitted when none could be named.

    Returns:
        One sentence per problem; empty when the export is valid.
    """
    if export.settings is None:
        return ["no settings: shots cannot be told apart by player"]
    problems = []
    for row in export.shots:
        problems.extend(validate_row(row, export.settings, unknown_stroke))
    by_point: dict[int, list[RawShotRow]] = {}
    for row in export.shots:
        by_point.setdefault(row.point_number, []).append(row)
    previous_end = float("-inf")
    for number in sorted(by_point):
        rows = by_point[number]
        if [r.shot_number for r in rows] != list(range(1, len(rows) + 1)):
            problems.append(f"point {number}: shot numbers are not 1..{len(rows)} in order")
        times = [r.video_time or 0.0 for r in rows]
        if times != sorted(times) or times[0] < previous_end:
            problems.append(f"point {number}: shots are not in time order")
        previous_end = times[-1]
        serves = [i for i, r in enumerate(rows) if r.shot_type in SHOT_TYPES[:2]]
        if serves and serves != [0]:
            problems.append(f"point {number}: a serve that is not its first shot")
        kinds = {r.shot_type == SHOT_TYPES[-1] for r in rows}
        if len(kinds) > 1:
            problems.append(f"point {number}: mixes play between points with rally shots")
    return problems


# --------------------------------------------------------------------------
# One row, and how each of its values was obtained
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ShotTrace:
    """How every value of one emitted row was obtained (spec section 6.1).

    Attributes:
        point_number: The row's point number.
        shot_number: The row's shot number.
        event_index: The shot's index in `EventTrack.shots`; None for a
            serve inferred from its return (no event exists for it).
        pts: The hit's time, seconds on the video's clock (estimated for
            an inferred serve).
        time_uncertainty: How far off that may be, seconds.
        confidence: The hit's own confidence, 0 to 1.
        tracked: Whether the hit counts as tracked with confidence (seen
            or bridged, not inferred, and confident enough).
        fields: Per emitted field, the value with its provenance,
            confidence and source. A field emitted as None is absent.
        guesses: Fields whose emitted value is a guess from context with
            no evidence of its own - "result", "stroke".
        notes: Why each guess was made, and anything else a reviewer
            should know about this row.
        landing: For a shot whose landing was not seen, the landing
            estimated from its flight and the call made on it
            (`landing.judge_shot`'s record); None otherwise.
    """

    point_number: int
    shot_number: int
    event_index: int | None
    pts: float
    time_uncertainty: float
    confidence: float
    tracked: bool
    fields: dict[str, Tagged]
    guesses: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    landing: dict | None = None

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every attribute, each field as its tagged dict; `landing` only
            when there is one.
        """
        out = {
            "point_number": self.point_number,
            "shot_number": self.shot_number,
            "event_index": self.event_index,
            "pts": self.pts,
            "time_uncertainty": self.time_uncertainty,
            "confidence": self.confidence,
            "tracked": self.tracked,
            "fields": {name: _plain(tagged) for name, tagged in self.fields.items()},
            "guesses": list(self.guesses),
            "notes": list(self.notes),
        }
        if self.landing is not None:
            out["landing"] = self.landing
        return out

    @classmethod
    def from_dict(cls, data: dict) -> ShotTrace:
        """Reads a trace back from `to_dict`'s form (e.g. the staged JSON).

        Args:
            data: A dict as `to_dict` writes it.

        Returns:
            The trace; court positions come back as tuples.
        """
        return cls(
            point_number=int(data["point_number"]),
            shot_number=int(data["shot_number"]),
            event_index=None if data["event_index"] is None else int(data["event_index"]),
            pts=float(data["pts"]),
            time_uncertainty=float(data["time_uncertainty"]),
            confidence=float(data["confidence"]),
            tracked=bool(data["tracked"]),
            fields={name: Tagged.from_dict(value) for name, value in data["fields"].items()},
            guesses=tuple(data.get("guesses", ())),
            notes=tuple(data.get("notes", ())),
            landing=data.get("landing"),
        )


@dataclass(frozen=True)
class AttemptBlock:
    """One serve attempt's `tracking` block, read back from the staged JSON.

    Attributes:
        number: Its point number (one per serve attempt).
        kind: "served", "serve_unseen" or "excluded".
        start: Its first hit's time, seconds on the video's clock.
        end: Its last hit's time.
        server_side: The server's end, or None.
        server: The server's display name, or None.
        serve_zone: "deuce" / "ad", or None.
        zone_source: "feet" / "bounce", or None.
        second_serve: Whether it is a second serve.
        fault: Whether its serve was judged a first-serve fault.
        fault_kind: What the tracker could tell about that: "seen",
            "rule" or "unclear" (`segment.Attempt.fault_kind`); None
            otherwise, and for blocks staged before it existed.
        confidence: Segmentation's 0..1 ranking heuristic.
        reasons: What set or lowered that confidence.
        shots: A trace per emitted row, in order.
        folded_fault: The first-serve fault reconstruction folded into
            this attempt, when there was one.
        serve_estimate: For a serve inferred from its return, when it was
            struck (seconds); None otherwise.
        ending: How the point's ending is known: `{"known": "seen" |
            "rules" | "unseen", "note": ...}`; None for a fault or play
            between points, and for blocks staged before it existed.
    """

    number: int
    kind: str
    start: float
    end: float
    server_side: str | None
    server: str | None
    serve_zone: str | None
    zone_source: str | None
    second_serve: bool
    fault: bool
    confidence: float
    reasons: tuple[str, ...]
    shots: tuple[ShotTrace, ...]
    folded_fault: AttemptBlock | None = None
    serve_estimate: float | None = None
    ending: dict | None = None
    fault_kind: str | None = None

    def to_dict(self) -> dict:
        """Serialises to the form `TrackedMatch.attempt_block` writes.

        Returns:
            Every attribute; `folded_fault` and `ending` only when there
            is one.
        """
        out = {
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
            "shots": [trace.to_dict() for trace in self.shots],
        }
        if self.folded_fault is not None:
            out["folded_fault"] = self.folded_fault.to_dict()
        if self.ending is not None:
            out["ending"] = dict(self.ending)
        return out

    @classmethod
    def from_dict(cls, data: dict) -> AttemptBlock:
        """Reads an attempt block back.

        Args:
            data: A dict as `TrackedMatch.attempt_block` (or `to_dict`)
                writes it.

        Returns:
            The block.
        """
        folded = data.get("folded_fault")
        return cls(
            number=int(data["number"]),
            kind=data["kind"],
            start=float(data["start"]),
            end=float(data["end"]),
            server_side=data.get("server_side"),
            server=data.get("server"),
            serve_zone=data.get("serve_zone"),
            zone_source=data.get("zone_source"),
            second_serve=bool(data.get("second_serve", False)),
            fault=bool(data.get("fault", False)),
            confidence=float(data.get("confidence", 0.0)),
            reasons=tuple(data.get("reasons", ())),
            shots=tuple(ShotTrace.from_dict(shot) for shot in data.get("shots", ())),
            folded_fault=None if folded is None else cls.from_dict(folded),
            serve_estimate=data.get("serve_estimate"),
            ending=data.get("ending"),
            fault_kind=data.get("fault_kind"),
        )


@dataclass(frozen=True)
class TrackingBlock:
    """A match's `tracking` block, read back from the staged JSON.

    Attributes:
        source: What produced it (`SOURCE`).
        summary: Counts, provenance, model versions and quality.
        notes: The tracker's informational notes.
        attempts: Every serve attempt's block, in order.
        extra: Every other key the block carried (the pipeline adds the
            video, the run and the emitted rows), kept as stored.
    """

    source: str
    summary: dict
    notes: tuple[str, ...]
    attempts: tuple[AttemptBlock, ...]
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Serialises back to the stored form.

        Returns:
            The block, `extra`'s keys included.
        """
        return {
            **self.extra,
            "source": self.source,
            "summary": self.summary,
            "notes": list(self.notes),
            "attempts": [attempt.to_dict() for attempt in self.attempts],
        }

    @classmethod
    def from_dict(cls, data: dict) -> TrackingBlock:
        """Reads a match-level block back.

        Args:
            data: A dict as `TrackedMatch.tracking_block` writes it,
                possibly with more keys.

        Returns:
            The block.
        """
        known = {"source", "summary", "notes", "attempts"}
        return cls(
            source=data.get("source", SOURCE),
            summary=dict(data.get("summary", {})),
            notes=tuple(data.get("notes", ())),
            attempts=tuple(AttemptBlock.from_dict(a) for a in data.get("attempts", ())),
            extra={key: value for key, value in data.items() if key not in known},
        )


def _plain(tagged: Tagged) -> dict:
    """A tagged value as JSON-ready types, tuples as lists."""
    out = tagged.to_dict()
    if isinstance(out["value"], tuple):
        out["value"] = [float(v) for v in out["value"]]
    return out


def _crossed(shot: Shot) -> bool:
    """Whether the ball is known to have got past the net."""
    landed_beyond = shot.bounce is not None and shot.bounce.half != shot.hit.side
    return shot.returned or landed_beyond


def _guess(value: str, reason: str, confidence: float = 0.3) -> tuple[Tagged, str]:
    """A guessed result, tagged inferred at low confidence, with its reason."""
    return Tagged(value, Provenance.INFERRED, confidence, SOURCE), reason


def _result(attempt: Attempt, place: int) -> tuple[Tagged, str | None]:
    """Decides the result emitted for one shot of an attempt.

    Args:
        attempt: The attempt.
        place: The shot's position in `attempt.shots`.

    Returns:
        (the result, tagged), and the reason when it is a guess - None
        when the events stage's own result is kept.
    """
    segmented = attempt.shots[place]
    shot = segmented.shot
    known = shot.result
    after = place + 1 < len(attempt.shots)
    if attempt.fault and place == 0 and attempt.kind == SERVED:
        if known.value in (RESULT_OUT, RESULT_NET):
            return known, None
        value = RESULT_OUT if _crossed(shot) else RESULT_NET
        was = "" if known.value is None else f"; overrides an inferred {known.value}"
        reason = (
            f"judged a first-serve fault (the same server served again from that side): "
            f"{value} because the ball {'did' if value == RESULT_OUT else 'was not seen to'} "
            f"cross the net{was}"
        )
        return _guess(value, reason)
    if known.value is not None:
        return known, None
    if attempt.kind == EXCLUDED:
        return _guess(RESULT_IN, "play between points: not judged")
    if after:
        return _guess(RESULT_IN, "the ball came back: another hit followed in the rally")
    call = shot.call
    if call is not None and call.value is None:
        lean = RESULT_IN if call.margin_m >= 0 else RESULT_OUT
        where = "inside" if call.margin_m >= 0 else "beyond"
        return _guess(
            lean,
            f"the bounce was {abs(call.margin_m):.2f}m {where} the {call.line}, within its "
            f"{call.uncertainty_m:.2f}m uncertainty: leaning {lean}",
            0.4,
        )
    if segmented.position == 0 and not attempt.second_serve:
        return _guess(RESULT_IN, "a lone first serve not served again from that side: unreturned")
    what = "a lone second serve" if segmented.position == 0 else "the last shot of the rally"
    side = "crossed the net" if _crossed(shot) else "was not seen past the net"
    return Tagged(None, Provenance.INFERRED, None, SOURCE), (
        f"{what}: the ball {side} and its landing was not seen, so no result is given and who "
        "won the point is not known"
    )


def _zone(attempt: Attempt, segmented: SegmentedShot, config: AssembleConfig) -> Tagged | None:
    """The sheet-vocabulary zone of one shot, tagged; None when unknown."""
    hit = segmented.shot.hit
    if attempt.kind == SERVED and segmented.position == 0:
        if attempt.serve_zone is None:
            return None
        if attempt.zone_source != "feet":
            # Named from the receiver's half, the bounce or the return - a
            # deduction about the serve, whatever the server's own feet
            # were tagged; the source says which.
            return Tagged(
                attempt.serve_zone,
                Provenance.INFERRED,
                None,
                f"segment-v1:{attempt.zone_source or 'unknown'}",
            )
        return Tagged(attempt.serve_zone, hit.position_provenance or Provenance.INFERRED)
    if hit.position is None or hit.zone is None:
        return None
    x = hit.position[0]
    if abs(x) > _HALF_SINGLES:
        value = f"{hit.zone}_alley"
    elif abs(x) < config.center_line_m:
        value = CENTER_LINE
    else:
        value = hit.zone
    return Tagged(value, hit.position_provenance or Provenance.INFERRED)


def _who(hit_pts: float, provenance: Provenance, players: PlayerTracks | None) -> Provenance:
    """How well a hit's person is known: no better than an inferred end swap."""
    swaps = () if players is None else players.swaps
    inferred = any(s.pts <= hit_pts and s.provenance is Provenance.INFERRED for s in swaps)
    return Provenance.INFERRED if inferred else provenance


def _emit(
    attempt: Attempt,
    place: int,
    setup: MatchSetup,
    players: PlayerTracks | None,
    config: AssembleConfig,
    landings: _Landings | None = None,
) -> tuple[RawShotRow, ShotTrace]:
    """Emits one row and its trace."""
    segmented = attempt.shots[place]
    shot, hit = segmented.shot, segmented.shot.hit
    guesses, notes = [], []
    tagged: dict[str, Tagged] = {}
    landed = None

    name = setup.name(hit.player)
    tagged["player"] = Tagged(name, _who(hit.pts, hit.provenance, players), hit.confidence)
    tagged["hit_side"] = Tagged(hit.side, hit.provenance, hit.confidence)
    tagged["video_time"] = Tagged(hit.pts, hit.provenance, hit.confidence)
    tagged["shot_type"] = Tagged(
        segmented.role, Provenance.INFERRED, attempt.confidence, "segment-v1"
    )

    stroke = segmented.stroke
    if stroke == UNKNOWN:
        stroke = config.unknown_stroke
        guesses.append("stroke")
        why = "no stroke label" if segmented.label is None else segmented.label.reason
        notes.append(f"stroke too low-confidence to name ({why}): shown as {stroke}")
        tagged["stroke"] = Tagged(stroke, Provenance.INFERRED, None, SOURCE)
    else:
        tagged["stroke"] = segmented.label.stroke

    result, reason = _result(attempt, place)
    if result.value is None and landings is not None:
        # The landing was not seen: the ball's flight may still say where
        # it came down. Never reached where a bounce was seen.
        estimated, landed = landings.judge(attempt, segmented)
        if landed is not None:
            where = landed["estimate"]["court_xy"]
            if where is not None:
                tagged["landing_xy"] = Tagged(
                    tuple(where), Provenance.INFERRED, None, landing_stage.SOURCE
                )
            if estimated is not None:
                result, reason = estimated, None
                notes.append(f"result estimated from the ball's flight: {landed['call']['reason']}")
            else:
                notes.append(f"landing estimated, no call: {landed['call']['reason']}")
    tagged["result"] = result
    if reason is not None:
        guesses.append("result")
        notes.append(f"result guessed: {reason}")

    zone = _zone(attempt, segmented, config)
    if zone is not None:
        tagged["hit_zone"] = zone
    if hit.position is not None:
        tagged["hit_xy"] = Tagged(tuple(hit.position), hit.position_provenance)
        if hit.foot_clipped:
            notes.append("the hitter's feet were cut off: they stood further back than hit_y")
    if shot.bounce is not None:
        bounce = shot.bounce
        tagged["bounce_xy"] = Tagged(tuple(bounce.court_xy), bounce.provenance, bounce.confidence)
    if shot.speed_mph is not None:
        tagged["speed_mph"] = shot.speed_mph
    if shot.direction is not None:
        tagged["direction"] = shot.direction

    position = hit.position
    row = RawShotRow(
        point_number=attempt.number,
        shot_number=segmented.shot_number,
        player=name,
        shot_type=segmented.role,
        stroke=stroke,
        result=result.value,
        video_time=round(float(hit.pts), 3),
        hit_side=hit.side,
        hit_zone=None if zone is None else zone.value,
        source_part=0,
        spin=None,
        speed_mph=None if shot.speed_mph is None else round(float(shot.speed_mph.value), 2),
        bounce_x=None if shot.bounce is None else round(float(shot.bounce.court_xy[0]), 3),
        bounce_y=None if shot.bounce is None else round(float(shot.bounce.court_xy[1]), 3),
        hit_x=None if position is None else round(float(position[0]), 3),
        hit_y=None if position is None else round(float(position[1]), 3),
        direction=None if shot.direction is None else shot.direction.value,
    )
    tracked = hit.provenance is not Provenance.INFERRED and hit.confidence >= config.confident_hit
    trace = ShotTrace(
        point_number=attempt.number,
        shot_number=segmented.shot_number,
        event_index=shot.index,
        pts=float(hit.pts),
        time_uncertainty=float(hit.time_uncertainty),
        confidence=float(hit.confidence),
        tracked=tracked,
        fields=tagged,
        guesses=tuple(guesses),
        notes=tuple(notes),
        landing=landed,
    )
    return row, trace


@dataclass(frozen=True)
class _Landings:
    """Landings estimated from the ball's flight (`landing`), and how to judge them."""

    estimates: dict
    court: str
    config: LandingConfig
    held: str | None = None

    def judge(
        self, attempt: Attempt, segmented: SegmentedShot
    ) -> tuple[Tagged | None, dict | None]:
        """The result an unseen landing gives one shot, and its record.

        Returns:
            (the result, or None when unclear; the record for the trace,
            or None when the shot has no estimate).
        """
        shot = segmented.shot
        estimate = self.estimates.get(landing_stage.key(shot.hit.pts))
        if estimate is None or shot.bounce is not None:
            return None, None
        serve = attempt.kind == SERVED and segmented.position == 0
        zone = attempt.serve_zone if serve else None
        tagged, _, record = landing_stage.judge_shot(
            estimate, shot.hit.side, self.court, zone, serve, self.config
        )
        if self.held is not None and record["call"]["wide"]:
            # Light the estimate was never checked in: a call with room to
            # spare is held back for review (`landing.held_light`).
            record["held"] = self.held
        return tagged, record


def _inferred_serve(
    attempt: Attempt, setup: MatchSetup, config: AssembleConfig
) -> tuple[RawShotRow, ShotTrace]:
    """Emits the serve of a `serve_unseen` point, inferred from its return.

    Who served is the player at the other end from the returner, the side
    the returner's half, the time the return's less the measured delay
    (see `segment`). It is a conclusion, not a sighting: every field is
    tagged inferred, and it has no position, bounce, speed or direction.
    It is shot 1; the return is shot 2.
    """
    returned = attempt.shots[0].shot.hit
    role = SECOND_SERVE if attempt.second_serve else FIRST_SERVE
    name = setup.name(attempt.server)
    pts = float(attempt.serve_estimate)
    origin = Provenance.INFERRED
    tagged = {
        "player": Tagged(name, origin, None, "segment-v1"),
        "hit_side": Tagged(attempt.server_side, origin, None, "segment-v1"),
        "video_time": Tagged(pts, origin, None, "segment-v1"),
        "shot_type": Tagged(role, origin, attempt.confidence, "segment-v1"),
        "stroke": Tagged(STROKES[0], origin, None, "segment-v1"),
        "result": Tagged(RESULT_IN, origin, 0.5, SOURCE),
    }
    if attempt.serve_zone is not None:
        tagged["hit_zone"] = Tagged(attempt.serve_zone, origin, None, "segment-v1")
    row = RawShotRow(
        point_number=attempt.number,
        shot_number=1,
        player=name,
        shot_type=role,
        stroke=STROKES[0],
        result=RESULT_IN,
        video_time=round(pts, 3),
        hit_side=attempt.server_side,
        hit_zone=attempt.serve_zone,
        source_part=0,
    )
    trace = ShotTrace(
        point_number=attempt.number,
        shot_number=1,
        event_index=None,
        pts=pts,
        time_uncertainty=0.3,
        confidence=0.0,
        tracked=False,
        fields=tagged,
        guesses=("serve_row",),
        notes=(
            f"serve not seen: inferred from the return at {returned.pts:.2f}s - served by "
            f"{name} from the {attempt.server_side} end, {attempt.serve_zone or 'unknown'} "
            "side, about 1.1s before the return; In because it was returned",
        ),
    )
    return row, trace


# --------------------------------------------------------------------------
# The rules of the game: structure, and the endings they decide
# --------------------------------------------------------------------------


def _rule_points(segmentation: Segmentation) -> list[rules.RulePoint]:
    """The attempts that are points, as `rules` wants them."""
    return [
        rules.RulePoint(a.number, a.server, a.server_side, a.serve_zone, a.start, a.end)
        for a in segmentation.attempts
        if a.kind != EXCLUDED and not a.fault
    ]


def _apply_structure(
    segmentation: Segmentation, structure: rules.Structure, config: TrackerConfig
) -> Segmentation:
    """Makes the attempts agree with what the rules found.

    A "point" the rules leave no room for becomes play between points,
    with any attempts folded into it; a point whose server was misread
    is re-read as one whose serve was not seen, served by its game's
    server (`segment.as_unseen`) - unless its first hit is by that very
    player, in which case it is left as it was.

    Args:
        segmentation: The attempts.
        structure: From `rules.build_structure` on them.
        config: Supplies the segmentation settings.

    Returns:
        The segmentation with those attempts replaced.
    """
    if not structure.dropped and not structure.servers:
        return segmentation
    changed: dict[int, Attempt] = {}
    chain: list[Attempt] = []
    for attempt in segmentation.attempts:
        if attempt.kind == EXCLUDED:
            continue
        if attempt.fault:
            chain.append(attempt)
            continue
        why = structure.dropped.get(attempt.number)
        corrected = structure.servers.get(attempt.number)
        misread = corrected is not None and attempt.server != corrected[0]
        if misread and attempt.kind == SERVED and attempt.shots[0].shot.hit.player != corrected[0]:
            reason = (
                "by the rules this game's server served it: the serve was not seen and another "
                "hit was taken for it"
            )
            changed[attempt.number] = as_unseen(
                attempt, corrected[0], corrected[1], reason, config.segment
            )
            why = "an attempt before a point whose serve was misread: not a serve"
        elif why is not None:
            changed[attempt.number] = demote(attempt, f"by the rules not a point - {why}")
        if why is not None:
            for earlier in chain:
                changed[earlier.number] = demote(earlier, f"by the rules not a point - {why}")
        chain = []
    attempts = tuple(changed.get(a.number, a) for a in segmentation.attempts)
    return replace(segmentation, attempts=attempts)


# How the tracker's rows are reconstructed, everywhere: chains of
# attempts fold, a change of server is a game boundary, and an attempt is
# folded into the next exactly when segmentation labelled that next serve
# a second serve - so reconstruction and the tracker never disagree about
# which attempts are points.
# A last shot with no result lost the point here: the tracker leaves out a
# loss's net-or-long when it did not see which (and the staged winner comes
# from its own calls, never from this).
RECONSTRUCTION = {
    "fold_chains": True,
    "boundaries": "serve",
    "trust_serve_labels": True,
    "unknown_result_loses": True,
}

CONFIDENT = "confident"
SUGGESTION = "suggestion"
HELD_LIGHT = "estimated_held_light"
UNKNOWN_CALL = "unknown"
CALLS = (CONFIDENT, SUGGESTION, UNKNOWN_CALL)
_SEEN_RESULT = (Provenance.MEASURED, Provenance.INTERPOLATED)


@dataclass(frozen=True)
class WinnerCall:
    """What the tracker says about who won one point, and how surely.

    Attributes:
        call: "confident" - staged as the point's winner; "suggestion" -
            a likely winner shown to the reviewer, never staged;
            "unknown" - nothing to suggest.
        winner: The person ("A"/"B") called or suggested; None when
            unknown.
        basis: What it rests on: "seen" (the ending was seen),
            "not_arrived" (a far-end last shot not seen to arrive, taken as
            into the net - concluded, not seen), "estimated" (the landing
            was not seen; it was estimated from the ball's flight and its
            95% region clears the deciding line by
            `LandingConfig.wide_margin_m`; `landing`), "rules"
            (the only winner the rules allow, given the endings that
            were seen, in a game with one legal reading left),
            "weak_reading" (an ending read without the evidence to rely
            on it), "estimated_held_light" (a landing estimated with room
            to spare, held back for review because the recording's light
            is unlike any the estimate was checked in;
            `landing.held_light`), "rules_partial" (settled by the rules in a game
            with several readings left), "rules_on_weak" (the rules settle
            it only if such readings are right), "readings" (most legal
            readings of its game go that way) or "none".
        reason: The sentence shown to the reviewer.
        readings: How many legal readings its game has left; None when
            the game was not enumerated.
    """

    call: str
    winner: str | None
    basis: str
    reason: str
    readings: int | None = None


@dataclass(frozen=True)
class RuleReview:
    """What the rules of the game said about a tracked match.

    Attributes:
        structure: Its games, tiebreaks and sets (`rules.Structure`).
        verdicts: What was settled in each game from the endings that
            can be relied on (`rules.Verdict`).
        findings: Everything the rules had to say, structure first.
        calls: Attempt number -> the winner call of every point.
    """

    structure: rules.Structure = field(default_factory=rules.Structure)
    verdicts: tuple[rules.Verdict, ...] = ()
    findings: tuple[rules.Finding, ...] = ()
    calls: dict[int, WinnerCall] = field(default_factory=dict)

    def to_dict(self, names: dict[str, str]) -> dict:
        """Serialises to plain JSON-ready types.

        Args:
            names: Display name per person.

        Returns:
            The structure, the verdicts and the findings, with who the
            people are. (Each point's call is in its own block.)
        """
        return {
            "source": rules.SOURCE,
            "people": dict(names),
            **self.structure.to_dict(),
            "findings": [finding.to_dict() for finding in self.findings],
            "verdicts": [verdict.to_dict() for verdict in self.verdicts],
        }


def _evidence(trace: ShotTrace, config: AssembleConfig) -> str:
    """How far a point's last result can be relied on: "strong", "weak" or "none".

    Strong: a result read off a bounce or the net that was seen or
    bridged, not a guess - or "into the net" concluded for a shot struck
    at an end in `unseen_net_sides`, where the ball not arriving is
    itself seen. Weak: any other result (a bounce too close to call, a
    lone first serve taken as unreturned, "not seen to arrive" from the
    near end). None: no result at all.

    A result estimated from the ball's flight (`landing`) is "estimated"
    when its 95% region clears the deciding line by
    `LandingConfig.wide_margin_m` - it then counts as an ending that can
    be relied on - and "weak" otherwise; an estimated "Net" is always weak,
    and so is one held back because the recording's light is unlike any the
    estimate was checked in (`landing.held_light`).
    """
    result = trace.fields["result"]
    if result.value is None:
        return "none"
    if result.source == landing_stage.SOURCE:
        landed = trace.landing or {}
        wide = bool((landed.get("call") or {}).get("wide")) and "held" not in landed
        return ESTIMATED if wide and result.value != RESULT_NET else "weak"
    if "result" in trace.guesses:
        return "weak"
    if result.provenance in _SEEN_RESULT:
        return "strong"
    side = trace.fields["hit_side"].value
    return "strong" if result.value == RESULT_NET and side in config.unseen_net_sides else "weak"


def _not_arrived(trace: ShotTrace, config: AssembleConfig) -> bool:
    """Whether a strong ending rests only on the ball not arriving.

    "Into the net" for a last shot struck at an end in `unseen_net_sides`,
    concluded because the ball was not seen to arrive - not seen to hit
    the net. Strong by `_evidence`, but it is a conclusion, so it gets its
    own basis rather than "seen".

    Args:
        trace: The point's last shot.
        config: Assembly settings.

    Returns:
        True for that case.
    """
    result = trace.fields["result"]
    return (
        result.value == RESULT_NET
        and "result" not in trace.guesses
        and result.provenance not in _SEEN_RESULT
        and trace.fields["hit_side"].value in config.unseen_net_sides
    )


def _weak_reason(trace: ShotTrace) -> str:
    """Why a weak reading is only a suggestion, in words."""
    if trace.fields["result"].source == landing_stage.SOURCE:
        call = (trace.landing or {}).get("call") or {}
        if "held" in (trace.landing or {}):
            return (
                "the landing was not seen; it was estimated from the ball's flight with room to "
                "spare, but held back for review because this recording's light is unlike any "
                f"the estimate was checked in: {trace.landing['held']}"
            )
        return (
            "the landing was not seen; it was estimated from the ball's flight, but not with "
            f"room to spare: {call.get('reason', 'no reason recorded')}"
        )
    guessed = [note for note in trace.notes if note.startswith("result guessed: ")]
    if guessed:
        return f"the ending was read, but not surely: {guessed[-1][16:]}"
    return (
        f"the last shot was read as {trace.fields['result'].value} only because the ball was "
        "not seen to arrive at the far end, where it is lost about half the time"
    )


def _settle_endings(
    segmentation: Segmentation,
    structure: rules.Structure,
    spans: dict[int, tuple[int, int]],
    rows: list[RawShotRow],
    traces: list[ShotTrace],
    setup: MatchSetup,
    config: TrackerConfig,
) -> RuleReview:
    """Calls each point's winner as far as the evidence goes, and no further.

    Every point's last result is weighed (`_evidence`). The rules are
    then run twice (`rules.settle`): once on the endings that can be
    relied on, once with the weaker readings added. Each point gets a
    `WinnerCall`:

    * **confident** - its ending was seen (strong evidence), including a
      far-end last shot concluded into the net because it was not seen
      to arrive (basis `not_arrived`; the owner kept these as calls),
      or its landing was not seen but estimated from the ball's flight
      with the 95% region clearing the line by `wide_margin_m` (basis
      `estimated`; option A, 2026-11-27). Such an estimate is also given
      to the rules as an ending to rely on - but what the rules derive
      from it stays a suggestion, like any rule-derived winner.
    * **suggestion** - the rules settle it from strong endings alone and
      pin its whole game down (basis `rules`: one legal reading left;
      measured 16 in 20 agreeing with the reference export - a
      conclusion from other points, so, by the owner's decision of
      2026-11-27, not staged); a weak reading of its own (an estimated landing without room to
      spare, or any estimated "Net", included); the rules
      settle it in a game that is not pinned down, or only when weak
      readings are taken as right; or at least
      `ScoringConfig.suggest_share` of its game's legal readings give it
      to one player. Nothing is written into its row.
    * **unknown** - none of those.

    Args:
        segmentation: The attempts.
        structure: The games and sets the rules found.
        spans: Attempt number -> (first row index, end row index).
        rows: Every emitted row.
        traces: Their traces.
        setup: For telling the host from the guest.
        config: Supplies the scoring format and what counts as seen.

    Returns:
        The structure, the verdict on every game, and every point's call.
    """
    read = reconstruct_all(list(rows), setup.host_name, **RECONSTRUCTION)
    host_won = {point.point_number: point.point_won for point in read.points}
    guest = _other_person(setup.host_player)
    last = {number: spans[number][1] - 1 for game in structure.games for number in game.keys}
    strength = {n: _evidence(traces[index], config.assemble) for n, index in last.items()}
    shown = {
        n: setup.host_player if host_won[n] else guest
        for n in last
        if strength[n] != "none" and n in host_won
    }
    relied = ("strong", ESTIMATED)
    strong = {n: shown.get(n) if strength[n] in relied else None for n in last}
    verdicts, findings = rules.settle(structure, strong, config.scoring, setup.host_player)
    with_weak, _ = rules.settle(
        structure, {n: shown.get(n) for n in last}, config.scoring, setup.host_player
    )
    calls: dict[int, WinnerCall] = {}
    for verdict, weaker in zip(verdicts, with_weak):
        what = "tiebreak" if verdict.tiebreak else "game"
        for number in verdict.keys:
            count = verdict.readings
            if strong[number] is not None and strength[number] == ESTIMATED:
                # Option A (owner's decision, 2026-11-27): a landing estimated
                # with room to spare is a call, said for what it is.
                landed = traces[last[number]].landing or {}
                reason = (
                    "the landing was not seen; it was estimated from the ball's flight and its "
                    f"95% region clears the line by at least {landed.get('wide_margin_m', 0):.1f}m"
                    f" ({(landed.get('call') or {}).get('reason', '')})"
                )
                calls[number] = WinnerCall(CONFIDENT, strong[number], ESTIMATED, reason, count)
            elif strong[number] is not None:
                if _not_arrived(traces[last[number]], config.assemble):
                    # A call (owner's decision, 2026-11-27), but said for
                    # what it is: the ball was not seen to arrive.
                    calls[number] = WinnerCall(
                        CONFIDENT,
                        strong[number],
                        NOT_ARRIVED,
                        "the last shot was not seen to arrive at the far end and was taken "
                        "as into the net - concluded, not seen",
                        count,
                    )
                else:
                    calls[number] = WinnerCall(
                        CONFIDENT, strong[number], "seen", "the ending was seen", count
                    )
            elif number in verdict.settled and count == 1:
                # The only winner the rules allow - a conclusion from other
                # points' endings, not a sighting, so a suggestion (owner's
                # decision, 2026-11-27): nothing is written into its row.
                winner = verdict.settled[number]
                reason = (
                    f"the ending was not seen; {setup.name(winner)} is the only winner the "
                    f"rules allow for its {len(verdict.keys)}-point {what} and set, given the "
                    "endings that were seen"
                )
                calls[number] = WinnerCall(SUGGESTION, winner, "rules", reason, count)
            elif number in shown:
                held = "held" in (traces[last[number]].landing or {})
                calls[number] = WinnerCall(
                    SUGGESTION,
                    shown[number],
                    HELD_LIGHT if held else "weak_reading",
                    _weak_reason(traces[last[number]]),
                    count,
                )
            elif number in verdict.settled:
                winner = verdict.settled[number]
                reason = (
                    f"{setup.name(winner)} wins it in every one of the {count} ways its {what} "
                    "can legally have gone, but other points of that game are still open, so "
                    "it rests on the pattern of the endings seen rather than on the game being "
                    "pinned down"
                )
                calls[number] = WinnerCall(SUGGESTION, winner, "rules_partial", reason, count)
            elif number in weaker.settled:
                winner = weaker.settled[number]
                reason = (
                    f"{setup.name(winner)} is the only winner the rules allow for its {what} "
                    "if the less certain endings in that game and set were read right"
                )
                calls[number] = WinnerCall(SUGGESTION, winner, "rules_on_weak", reason, count)
            else:
                calls[number] = _by_readings(number, verdict, setup, config.scoring, what)
    return RuleReview(
        structure, tuple(verdicts), structure.findings + tuple(findings), calls
    )


def _by_readings(
    number: int, verdict: rules.Verdict, setup: MatchSetup, scoring, what: str
) -> WinnerCall:
    """A suggestion from the share of legal readings, or an unknown."""
    total = verdict.readings
    if number in verdict.shares and total:
        for_a = verdict.shares[number]
        winner, most = ("A", for_a) if for_a * 2 >= total else ("B", total - for_a)
        if most / total >= scoring.suggest_share:
            reason = (
                f"the ending was not seen; {setup.name(winner)} wins it in {most} of the "
                f"{total} ways its {what} can legally have gone - a count, not a sighting"
            )
            return WinnerCall(SUGGESTION, winner, "readings", reason, total)
    why = verdict.reason or "nothing was seen of how it ended"
    reason = f"the ending was not seen and the rules do not settle it ({why})"
    return WinnerCall(UNKNOWN_CALL, None, "none", reason, total)


def _other_person(person: str) -> str:
    """The other tracked person."""
    return "B" if person == "A" else "A"


# --------------------------------------------------------------------------
# The match
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TrackedMatch:
    """The tracker's output: the export, and how every value of it was got.

    Attributes:
        export: Settings and shots for `reconstruct.reconstruct_all`.
        segmentation: The serve attempts the shots were split into.
        traces: One per emitted row, in row order.
        setup: The match setup it was built with.
        notes: Informational notes for the reviewer (never blocking).
        summary: Counts, provenance, model versions and quality - the
            match-level `tracking` block.
        source: What produced it.
        endings: Attempt number -> how its ending is known (see
            `point_endings`), for every attempt that is a point.
        review: What the rules of the game said about it.
    """

    export: RawMatchExport
    segmentation: Segmentation
    traces: tuple[ShotTrace, ...]
    setup: MatchSetup
    notes: tuple[str, ...] = ()
    summary: dict = field(default_factory=dict)
    source: str = SOURCE
    endings: dict[int, dict] = field(default_factory=dict)
    review: RuleReview = field(default_factory=RuleReview)

    def attempt_block(self, number: int) -> dict | None:
        """The `tracking` block of one serve attempt.

        Args:
            number: The attempt's point number.

        Returns:
            The attempt (kind, server's name, confidence, reasons) with
            its shots' traces; None when no attempt has that number.
        """
        attempt = next((a for a in self.segmentation.attempts if a.number == number), None)
        if attempt is None:
            return None
        block = attempt.to_dict()
        del block["shots"]
        block["server"] = None if attempt.server is None else self.setup.name(attempt.server)
        block["shots"] = [t.to_dict() for t in self.traces if t.point_number == number]
        if number in self.endings:
            block["ending"] = dict(self.endings[number])
        return block

    def point_blocks(self, result: ReconstructionResult) -> dict[int, dict]:
        """The `tracking` block of every reconstructed point (spec section 6.3).

        `reconstruct` folds a first-serve fault into the attempt after it,
        keeping the later number as `PointRecord.source_point_number`;
        the fault's own block is kept under `folded_fault`.

        Args:
            result: `reconstruct.reconstruct_all` on this match's export.

        Returns:
            source_point_number -> its block.
        """
        numbers = sorted(point.point_number for point in result.points)
        blocks = {n: self.attempt_block(n) for n in numbers}
        for fault in sorted(result.merged_fault_points):
            into = next((n for n in numbers if n > fault), None)
            if into is not None and blocks[into] is not None:
                folded = self.attempt_block(fault)
                # A chain (fault, let, serve): the earlier attempt hangs
                # under the later one, nearest first.
                if folded is not None and "folded_fault" in blocks[into]:
                    folded["folded_fault"] = blocks[into]["folded_fault"]
                blocks[into]["folded_fault"] = folded
        return {n: block for n, block in blocks.items() if block is not None}

    def tracking_block(self) -> dict:
        """The match-level `tracking` block for the staged JSON.

        Returns:
            The summary, the notes, what the rules found and every
            attempt's block, JSON-ready.
        """
        return {
            "source": self.source,
            "summary": self.summary,
            "notes": list(self.notes),
            "rules": self.review.to_dict(self.setup.names()),
            "attempts": [self.attempt_block(a.number) for a in self.segmentation.attempts],
        }


SEEN = "seen"
NOT_ARRIVED = "not_arrived"
RULES = "rules"
UNSEEN = "unseen"
ESTIMATED = "estimated"


def point_endings(
    traces: Sequence[ShotTrace],
    segmentation: Segmentation,
    review: RuleReview | None = None,
    setup: MatchSetup | None = None,
) -> dict[int, dict]:
    """Says, for every attempt that is a point, how its ending is known.

    Args:
        traces: One per emitted row, after `_settle_endings`.
        segmentation: The attempts.
        review: The winner calls; without it every point with a result
            is taken as seen and the rest as unknown.
        setup: For saying whether the called player is the host; "A" is
            taken for the host without it.

    Returns:
        Attempt number -> a dict with:

        * `known`: "seen" (the last shot has a result of its own),
          "not_arrived" (its result is "into the net" only because the
          ball was not seen to arrive at the far end), "estimated" (the
          landing was not seen; the result was estimated from the ball's
          flight, `landing` - confident only when it clears the line by
          the wide margin), "rules" (the rules left one possible winner;
          a suggestion) or "unseen";
        * `call`: "confident", "suggestion" or "unknown" - only a
          confident call is staged as the point's winner;
        * `host_won`: the called or suggested winner as "did the host
          win", None when unknown;
        * `basis`, `reason`, `readings`: see `WinnerCall`;
        * `note`: a sentence for the reviewer.

        Faults and play between points are left out.
    """
    calls = {} if review is None else review.calls
    host = "A" if setup is None else setup.host_player
    last = {}
    for trace in traces:
        last[trace.point_number] = trace
    found = {}
    for attempt in segmentation.attempts:
        if attempt.kind == EXCLUDED or attempt.fault:
            continue
        result = last[attempt.number].fields["result"]
        seen = result.value is not None and result.source != rules.SOURCE
        call = calls.get(attempt.number)
        if call is None:
            call = WinnerCall(
                CONFIDENT if seen else UNKNOWN_CALL, None, "seen" if seen else "none", ""
            )
        known = RULES if result.source == rules.SOURCE else (SEEN if seen else UNSEEN)
        if known == SEEN and call.basis == NOT_ARRIVED:
            known = NOT_ARRIVED
        if result.source == landing_stage.SOURCE:
            known = ESTIMATED
        if call.call == CONFIDENT:
            if call.basis == "seen":
                note = ""
            elif call.basis == ESTIMATED:
                note = f"The landing was not seen: {call.reason}."
            else:
                # The only other confident basis (rule-settled winners are
                # suggestions since T4, 2026-11-27).
                note = (
                    "The ending was concluded, not seen: the last shot was not seen to arrive "
                    "at the far end and was taken as into the net."
                )
        elif call.call == SUGGESTION:
            note = (
                "UNDETERMINED - who won: staged with no winner. Suggestion only: "
                f"{call.reason}. Watch the point to decide it."
            )
        else:
            note = (
                "UNDETERMINED - who won: staged with no winner; "
                f"{call.reason}. Watch the point to decide it."
            )
        found[attempt.number] = {
            "known": known,
            "note": note,
            "call": call.call,
            "host_won": None if call.winner is None else call.winner == host,
            "basis": call.basis,
            "reason": call.reason,
            "readings": call.readings,
        }
    return found


def _ball_notes(events: EventTrack, attempts: Sequence[Attempt]) -> list[str]:
    """Ball-tracking notes over the stretches that were play."""
    playing = [a for a in attempts if a.kind != EXCLUDED]
    overall = None
    if playing:
        overall = events.ball.quality(playing[0].start - 0.5, playing[-1].end + 1.5)
    if overall is None or overall.frames == 0:
        return []  # no frames were tracked here: nothing to say about the ball
    notes = [] if overall.notice() is None else [overall.notice()]
    weak = sum(events.ball.quality(a.start - 0.5, a.end + 1.5).weak for a in playing)
    if weak:
        notes.append(f"Ball tracking was weak on {weak} of {len(playing)} points.")
    return notes


def tracking_notes(
    traces: Sequence[ShotTrace],
    segmentation: Segmentation,
    players: PlayerTracks | None = None,
    calibration: Calibration | None = None,
    config: AssembleConfig | None = None,
    review: RuleReview | None = None,
    known: dict[int, dict] | None = None,
) -> list[str]:
    """Informational notes on what the tracker could and could not see.

    Like `quality_check`'s notes: for the reviewer's awareness, never a
    gate. Every count is stated against its denominator.

    Args:
        traces: One per emitted row.
        segmentation: The attempts.
        players: The player tracks, for end-swap notes.
        calibration: The calibration, for its warnings.
        config: Supplies the far-end threshold and the unknown stroke.
        review: What the rules of the game found and settled, if
            checked.
        known: How each point's ending is known (`point_endings`).

    Returns:
        Sentences, most important first. Anything the tracker could not
        determine starts "UNDETERMINED" and says what is unknown, why,
        and what would resolve it.
    """
    config = config or AssembleConfig()
    attempts = segmentation.attempts
    counts = segmentation.counts()
    playing = [t for t in traces if t.fields["shot_type"].value != "none"]
    inferred_serves = sum("serve_row" in t.guesses for t in playing)
    playing = [t for t in playing if "serve_row" not in t.guesses]
    tracked = sum(t.tracked for t in playing)
    notes = [
        f"Tracked {tracked} of {len(playing)} shots with confidence (a hit seen or bridged, "
        f"not inferred, at confidence {config.confident_hit:.2f} or more)."
    ]
    points = counts[SERVED] + counts[SERVE_UNSEEN]
    notes.append(
        f"{points} serve attempts: the serve was seen on {counts[SERVED]} and missed on "
        f"{counts[SERVE_UNSEEN]}."
    )
    if inferred_serves:
        notes.append(
            f"{inferred_serves} serve row(s) were inferred, not seen: the server is the player "
            "at the other end from the return, the side is the returner's half, and the time "
            "is estimated about 1.1s before the return. They have no position or speed."
        )
    if counts["faults"]:
        notes.append(
            f"{counts['faults']} serve attempt(s) were followed by the same player serving "
            "again from the same side, so by the rules were not points of their own and are "
            f"folded into the point that followed: {counts['faults_seen']} a fault that was "
            f"seen (the ball in the net or out); {counts['faults_rule']} a fault by the rules "
            "alone (nobody played on - a service let would look the same and is counted here "
            f"as a fault); {counts['faults_unclear']} unclear - play went on, or the serve "
            "was not seen: a fault hit back, a let or a replayed point. The unclear ones are "
            "not counted as first-serve faults; their point's first serve is left unknown "
            "unless a clear fault came with them."
        )
    bounces = sum("bouncing the ball" in " ".join(a.reasons) for a in attempts)
    if bounces:
        notes.append(
            f"{bounces} lone hit(s) before a serve at the camera's end were taken for the "
            "server bouncing the ball or walking in with it, not for first-serve faults: the "
            "stroke was not seen struck as a serve."
        )
    unseen = [n for n, ending in (known or {}).items() if ending["call"] != CONFIDENT]
    if unseen:
        shown = ", ".join(str(n) for n in unseen[:20]) + (" and more" if len(unseen) > 20 else "")
        suggested = sum(known[n]["call"] == SUGGESTION for n in unseen)
        by_rules = sum(known[n]["basis"] == RULES for n in unseen)
        notes.insert(
            1,
            f"UNDETERMINED - who won {len(unseen)} of {len(known)} points: their ending was not "
            "seen surely enough to call. They are staged with NO winner and no ending type - "
            "nothing is filled in for them, not even where the rules of the game leave only "
            f"one possible winner - and need a person to choose in review. {suggested} of them "
            f"carry a suggestion with its reason ({by_rules} the rules' only possible winner); "
            f"{len(unseen) - suggested} have none (point numbers {shown}). Why: "
            "the ball is lost over "
            "the far court "
            "and whenever it stops moving, so a ball into the net and a winner past the other "
            "player look the same - the track just ends. What would resolve it: watching those "
            "points in review; a learned ball model; a camera placed higher and centred behind "
            "the baseline.",
        )
    if counts[EXCLUDED]:
        hits = sum(len(a.shots) for a in attempts if a.kind == EXCLUDED)
        notes.append(
            f"{hits} hit(s) in {counts[EXCLUDED]} group(s) were taken for play between points "
            "or warm-up and are excluded from the score."
        )
        doubtful = [
            a
            for a in attempts
            if a.kind == EXCLUDED and "hits by both players" in " ".join(a.reasons)
        ]
        if doubtful:
            shown = ", ".join(f"{a.start:.0f}s" for a in doubtful[:20])
            more = " and more" if len(doubtful) > 20 else ""
            notes.append(
                f"UNDETERMINED - whether {len(doubtful)} of those groups were points: both "
                "players hit the ball, but nobody was standing to serve or receive, or no serve "
                f"was heard (at {shown}{more}). They are left out of the score. Why: the serve "
                "itself was not seen, and a ball knocked back between points looks the same. "
                "What would resolve it: if a point is missing from the score, look at those "
                "times first."
            )
    by_side = {
        side: sum(t.tracked for t in playing if t.fields["hit_side"].value == side)
        for side in SIDES
    }
    if by_side[NEAR] and by_side[FAR] < config.far_weak_ratio * by_side[NEAR]:
        notes.append(
            f"The far end is weak: {by_side[FAR]} far-end hits tracked with confidence against "
            f"{by_side[NEAR]} at the near end. Far-end strokes, results and positions need a "
            "person to look."
        )
    guessed_results = sum("result" in t.guesses for t in playing)
    if guessed_results:
        notes.append(
            f"{guessed_results} of {len(playing)} shot results were guessed from context, not "
            "seen; each says why in its trace."
        )
    notes.extend(_rule_notes(review or RuleReview()))
    unclear = [t for t in playing if "stroke" in t.guesses]
    if unclear:
        named = ", ".join(f"point {t.point_number} shot {t.shot_number}" for t in unclear[:15])
        more = f" and {len(unclear) - 15} more" if len(unclear) > 15 else ""
        notes.append(
            f"Low confidence: {len(unclear)} of {len(playing)} strokes could not be named with "
            f"any confidence and are shown as {config.unknown_stroke!r} ({named}{more}). "
            "Treat them as unknown."
        )
    notes.extend(_ball_notes(segmentation.events, attempts))
    quality = segmentation.events.quality().notice()
    if quality is not None:
        notes.append(quality)
    if players is not None:
        inferred = sum(s.provenance is Provenance.INFERRED for s in players.swaps)
        if inferred:
            notes.append(
                f"{inferred} change(s) of ends were inferred from the players' clothing; a wrong "
                "one swaps host and guest from that moment on."
            )
    if calibration is not None:
        notes.extend(calibration.quality.warnings)
    return notes


def _rule_notes(review: RuleReview, most: int = 12) -> list[str]:
    """The notes on what the rules of the game settled, found and could not say."""
    notes = []
    verdicts, structure = review.verdicts, review.structure
    settled = sum(call.basis == "rules" for call in review.calls.values())
    if settled:
        notes.append(
            f"{settled} unseen point ending(s) have only one winner the rules of the game allow "
            "- their game is pinned down to a single legal reading by the endings that were "
            "seen"
            + (" and the score that was entered" if structure.entered_used else "")
            + ". That is a conclusion from other points, not a sighting, so each is offered "
            "as a suggestion in review and staged with no winner."
        )
    loose = [v for v in verdicts if v.shares]
    if loose:
        notes.append(
            f"{sum(len(v.shares) for v in loose)} unseen ending(s) in {len(loose)} "
            "game(s) have more than one legal reading (between "
            f"{min(v.readings for v in loose)} and {max(v.readings for v in loose)} per game): "
            "the rules narrow them and do not decide them."
        )
    broken = [v for v in verdicts if v.readings == 0]
    if broken:
        notes.append(
            f"{len(broken)} game(s) do not add up as tracked - a point was missed, an extra one "
            "found, or a winner that was seen is wrong - so their unseen endings stay guesses."
        )
    if structure.dropped:
        notes.append(
            f"{len(structure.dropped)} stretch(es) first read as points were taken out by the "
            "rules of the game (a single point served from the other end inside a game, or "
            "one that does not fit a tiebreak's rotation): they are listed with play between "
            "points, each with its reason."
        )
    if structure.servers:
        notes.append(
            f"{len(structure.servers)} point(s) had their server set by the rules: a game has "
            "one server, and the serving sides show the point belongs to its game."
        )
    texts = [finding.text for finding in review.findings]
    texts = [text for text in texts if text.startswith("UNDETERMINED")] + [
        text
        for finding, text in zip(review.findings, texts)
        if not text.startswith("UNDETERMINED")
        and finding.kind in (rules.SERVE_ORDER, rules.ENDS)
    ]
    notes.extend(texts[:most])
    if len(texts) > most:
        notes.append(
            f"{len(texts) - most} more thing(s) the rules found are in the tracking block."
        )
    return notes


def _landing_summary(traces: Sequence[ShotTrace], known: dict[int, dict]) -> dict:
    """Counts what the landing estimates (`landing`) did on this match."""
    records = [t.landing for t in traces if t.landing is not None]
    calls = [(r.get("call") or {}) for r in records]
    summary = {
        "source": landing_stage.SOURCE,
        "shots": len(records),
        "abstained": sum(not (r.get("estimate") or {}).get("ok") for r in records),
        "called": {
            name: sum(c.get("value") == name for c in calls)
            for name in (RESULT_IN, RESULT_OUT, RESULT_NET)
        },
        "unclear": sum(c.get("value") is None for c in calls),
        "wide": sum(bool(c.get("wide")) for c in calls),
        "confident_points": sum(e["basis"] == ESTIMATED for e in known.values()),
    }
    held = [r["held"] for r in records if "held" in r]
    if held:
        summary["held_light"] = {"reason": held[0], "wide_calls": len(held)}
    return summary


def _held_light_note(held: dict) -> str:
    """The import note for landings held back in light they were never checked in.

    Args:
        held: `_landing_summary`'s "held_light" block.

    Returns:
        One plain sentence or two.
    """
    return (
        "Landings estimated from the ball's flight are held back for review on this "
        f"recording: {held['reason']}. The estimate has only been checked in daylight, so "
        f"{held['wide_calls']} landing(s) it called with room to spare are not used to stage a "
        f"winner: {held['points']} point(s) that would have been called from them are staged with "
        "no winner and shown as suggestions instead."
    )


def _summary(
    traces: Sequence[ShotTrace],
    segmentation: Segmentation,
    players: PlayerTracks | None,
    calibration: Calibration | None,
    review: RuleReview | None = None,
) -> dict:
    """The match-level numbers of the `tracking` block."""
    events = segmentation.events
    review = review or RuleReview()
    verdicts = review.verdicts
    names = sorted({name for t in traces for name in t.fields})
    stroke_sources = sorted({s.stroke.source for s in segmentation.labels if s.stroke.source})
    return {
        "video_clock": "pts",
        "shots": len(traces),
        "tracked_shots": sum(t.tracked for t in traces),
        "attempts": segmentation.counts(),
        "guesses": {
            "result": sum("result" in t.guesses for t in traces),
            "stroke": sum("stroke" in t.guesses for t in traces),
            "serve_row": sum("serve_row" in t.guesses for t in traces),
            "settled_by_scoring": sum(c.basis == "rules" for c in review.calls.values()),
        },
        "rules": {
            "games": len(review.structure.games),
            "sets": len(review.structure.sets),
            "entered_score_used": review.structure.entered_used,
            "dropped": len(review.structure.dropped),
            "servers_corrected": len(review.structure.servers),
            "settled": sum(call.basis == "rules" for call in review.calls.values()),
            "undetermined": sum(call.call != CONFIDENT for call in review.calls.values()),
            "games_that_do_not_add_up": sum(v.readings == 0 for v in verdicts),
            "findings": len(review.findings),
        },
        "provenance": {
            name: provenance_counts(t.fields[name].provenance for t in traces if name in t.fields)
            for name in names
        },
        "models": {
            "ball": events.ball.source,
            "events": events.source,
            "strokes": stroke_sources,
            "players": None if players is None else players.source,
            "segment": segmentation.source,
            "rules": rules.SOURCE,
            "assemble": SOURCE,
        },
        "calibration": None if calibration is None else calibration.quality.to_dict(),
        "event_quality": events.quality().to_dict(),
        "player_quality": None if players is None else players.quality().to_dict(),
    }


def assemble(
    events: EventTrack,
    labels: Sequence[StrokeLabel],
    setup: MatchSetup,
    *,
    players: PlayerTracks | None = None,
    calibration: Calibration | None = None,
    config: TrackerConfig | None = None,
    tracking_start: float | None = None,
    audio: AudioOnsets | None = None,
    landings: dict | None = None,
    light_hold: str | None = None,
) -> TrackedMatch:
    """Turns the tracker's events and strokes into a `RawMatchExport`.

    Args:
        events: From `events.detect_events` (and optionally
            `strokes.apply_strokes`).
        labels: From `strokes.classify_strokes`, classified with
            `setup.stroke_config(...)` so the hands are right.
        setup: Names, which tracked person is the host, and hands.
        players: The player tracks, for identity provenance and notes.
        calibration: The calibration, for the `tracking` block.
        config: Segmentation and assembly settings.
        tracking_start: Passed to `segment.segment`.
        audio: Sharp sounds over the stretch, passed to `segment.segment`
            (as `players` is): what was heard and where the players stood
            decide whether a hit was a serve.
        landings: Landings estimated from the ball's flight
            (`landing.estimate_shots`), by `landing.key` of the hit time;
            used only for a shot whose landing was not seen and whose
            result is otherwise unknown. None for none.
        light_hold: Why estimated landings are held back for review on
            this recording (`landing.held_light`); None in light the
            estimate was checked in.

    Returns:
        The export, the segmentation, a trace per row, notes and summary.
    """
    config = config or TrackerConfig()
    judged = None
    if landings:
        judged = _Landings(landings, config.events.court, config.landing, light_hold)
    segmentation = segment(
        events,
        labels,
        config.segment,
        setup.stroke_config(config.strokes),
        tracking_start,
        players,
        audio,
    )
    structure = rules.build_structure(
        _rule_points(segmentation), config.scoring, setup.score, setup.names()
    )
    segmentation = _apply_structure(segmentation, structure, config)
    rows, traces = [], []
    spans = {}
    for attempt in segmentation.attempts:
        begin = len(rows)
        if attempt.kind == SERVE_UNSEEN and attempt.server is not None:
            row, trace = _inferred_serve(attempt, setup, config.assemble)
            rows.append(row)
            traces.append(trace)
        for place in range(len(attempt.shots)):
            row, trace = _emit(attempt, place, setup, players, config.assemble, judged)
            rows.append(row)
            traces.append(trace)
        spans[attempt.number] = (begin, len(rows))
    review = _settle_endings(segmentation, structure, spans, rows, traces, setup, config)
    export = RawMatchExport(settings=setup.settings(), shots=rows)
    known = point_endings(traces, segmentation, review, setup)
    notes = tracking_notes(
        traces, segmentation, players, calibration, config.assemble, review, known
    )
    summary = _summary(traces, segmentation, players, calibration, review)
    summary["endings"] = {
        name: sum(ending["known"] == name for ending in known.values())
        for name in (SEEN, NOT_ARRIVED, ESTIMATED, RULES, UNSEEN)
    }
    summary["landings"] = _landing_summary(traces, known)
    held = summary["landings"].get("held_light")
    if held is not None:
        # Points the held-back landings would have called with confidence.
        ends = [traces[end - 1] for number, (_, end) in spans.items() if number in known]
        held["points"] = sum(
            "held" in (t.landing or {}) and t.fields["result"].value != RESULT_NET for t in ends
        )
        held["suggested"] = sum(e["basis"] == HELD_LIGHT for e in known.values())
        notes = [*notes, _held_light_note(held)]
    summary["calls"] = {
        name: sum(ending["call"] == name for ending in known.values()) for name in CALLS
    }
    logger.info("Assembled %d shot rows in %d attempts", len(rows), len(segmentation.attempts))
    return TrackedMatch(
        export, segmentation, tuple(traces), setup, tuple(notes), summary, endings=known,
        review=review,
    )
