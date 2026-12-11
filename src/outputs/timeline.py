"""What an overlay shows at a given moment of the video - the timing logic.

`Timeline.state(pts)` answers, for one presentation timestamp, everything an
overlay frame draws: the point and score on, the latest shot's caption, the
hitter labels and bounce markers still on screen, the ball's recent path,
and the placements so far. It is pure - no video, no drawing - so the timing
rules are tested on their own with synthetic data, and the renderer calls it
with each decoded frame's *own* PTS, which is what keeps the overlay in step
with the pixels on a variable-frame-rate recording.

Every element keeps how it was obtained: a shot's stroke, speed and position
carry their provenance from the tracker's trace, the ball path keeps which
frames were measured and which were bridged, and a bounce whose time the
tracker did not keep is shown from the next hit with its time marked
inferred - never at a made-up instant presented as seen.

Only the app's own tracking feeds this (`MatchRecord.tracking`); a match
imported from a SwingVision export has no tracking block and is refused.
"""

from __future__ import annotations

import bisect
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from swingvision_import.records import MatchRecord

from . import match_view
from .artifacts import BRIDGED_STATE, MEASURED_STATE, TrackerArtifacts, match_bounce
from .config import OverlayConfig

logger = logging.getLogger(__name__)

# A ball position counts as "now" if it is this close to the frame's PTS.
_NOW_SECONDS = 0.04
# Consecutive ball positions further apart than this are not joined.
_JOIN_SECONDS = 0.1
# A bounce whose time is unknown is placed this long after its hit when
# there is no next hit to wait for.
_UNKNOWN_BOUNCE_DELAY = 1.0


class NotTrackedError(ValueError):
    """The match has no tracking of the app's own to draw from."""


@dataclass(frozen=True)
class Value:
    """A shown value and how it was obtained.

    Attributes:
        value: The value, or None when unknown.
        provenance: "measured" / "interpolated" / "inferred" /
            "user_entered", or None when not stated.
    """

    value: object = None
    provenance: str | None = None

    @property
    def known(self) -> bool:
        """Whether there is a value."""
        return self.value is not None


@dataclass(frozen=True)
class ShotMark:
    """One shot as the overlay draws it.

    Attributes:
        shot_id: "a<attempt>s<shot>".
        point_id: The staged point it belongs to.
        shot_number: Within its attempt.
        pts: Hit time, seconds on the video's clock.
        is_host: Whether the tracked player hit it; None if unknown.
        player: The hitter's name.
        shot_type: first_serve / ... .
        stroke: Stroke label.
        speed_mph: Average trajectory speed.
        result: In / Out / Net, or unknown.
        hit_court: Hitter's feet, court metres.
        hit_image: The same, projected into the picture.
        bounce_court: First bounce, court metres.
        bounce_image: The same in the picture (the tracker's own image
            position when its event was matched, else projected).
        bounce_pts: When the bounce was, if the tracker kept it.
        bounce_time: How `bounce_pts` is known; "inferred" when the marker
            is shown from the next hit because the time was not kept.
        shown_from: When the bounce marker appears.
    """

    shot_id: str
    point_id: str | None
    shot_number: int
    pts: float
    is_host: bool | None
    player: Value
    shot_type: Value
    stroke: Value
    speed_mph: Value
    result: Value
    hit_court: Value
    hit_image: tuple[float, float] | None
    bounce_court: Value
    bounce_image: tuple[float, float] | None
    bounce_pts: float | None
    bounce_time: str | None
    shown_from: float | None


@dataclass(frozen=True)
class PointMark:
    """One staged point as the overlay draws it.

    Attributes:
        view: The shared reading of the point (score, status, times).
        shots: Its shots in time order (a folded fault's first).
        suggestion: The tracker's suggested winner, when it made one.
    """

    view: match_view.PointView
    shots: tuple[ShotMark, ...]
    suggestion: dict | None

    @property
    def start(self) -> float:
        """First hit, seconds."""
        return float(self.view.start)

    @property
    def end(self) -> float:
        """Last hit, seconds."""
        return float(self.view.end)


@dataclass(frozen=True)
class TrailPoint:
    """One ball position on the drawn path.

    Attributes:
        pts: When.
        xy: Where in the picture.
        measured: True when seen; False when bridged across a gap.
    """

    pts: float
    xy: tuple[float, float]
    measured: bool


@dataclass(frozen=True)
class FrameState:
    """Everything one overlay frame draws.

    Attributes:
        pts: The frame's presentation timestamp.
        point: The point on screen, or None between points.
        shot: The shot whose caption is shown, or None.
        hitter_labels: Shots whose hitter label is still up, with its age.
        trail: The ball's recent path, oldest first.
        ball: The ball now, or None when it is not tracked at this frame.
        ball_data: Whether a ball path exists at all for this window.
        bounces: Bounce markers still up, with their age.
        placements: Bounces of the current point shown so far.
        outcome: The point's outcome line once it is over, else None.
    """

    pts: float
    point: PointMark | None
    shot: ShotMark | None
    hitter_labels: tuple[tuple[ShotMark, float], ...]
    trail: tuple[TrailPoint, ...]
    ball: TrailPoint | None
    ball_data: bool
    bounces: tuple[tuple[ShotMark, float], ...]
    placements: tuple[ShotMark, ...]
    outcome: str | None


def project(homography: np.ndarray | None, xy: tuple[float, float] | None) -> tuple | None:
    """Projects a court position into the picture.

    Args:
        homography: 3x3 court-metres-to-pixels matrix, or None.
        xy: The court position, or None.

    Returns:
        (x, y) pixels, or None when either input is missing or the point
        projects behind the camera.
    """
    if homography is None or xy is None:
        return None
    vector = homography @ np.array([xy[0], xy[1], 1.0])
    if vector[2] <= 1e-9:
        return None
    return (float(vector[0] / vector[2]), float(vector[1] / vector[2]))


def _tagged(fields: Mapping, name: str, value: object) -> Value:
    """A row value with its trace's provenance."""
    if value is None:
        return Value()
    return Value(value, (fields.get(name) or {}).get("provenance"))


def outcome_text(point: PointMark, host: str, guest: str) -> str:
    """The line shown once a point is over - never a suggestion as a fact.

    Args:
        point: The point.
        host: The tracked player's name.
        guest: The opponent's name.

    Returns:
        e.g. "Point to Tamsin - tracker call, unconfirmed"; "Point winner
        unknown - not called (suggestion: Opponent; ...)".
    """
    view = point.view
    status = view.status
    labels = {
        match_view.CONFIRMED_HUMAN: "confirmed in review",
        match_view.CONFIRMED_FOOTAGE: "confirmed by footage check",
        match_view.FINALIZED: "finalized",
        match_view.AUTO_ACCEPTED: "auto-tagged",
        match_view.UNCONFIRMED: "tracker call, unconfirmed",
    }
    if view.winner is not None:
        who = host if view.winner else guest
        return f"Point to {who} - {labels.get(status, status)}"
    if point.suggestion is not None:
        lean = host if point.suggestion["tracked_player_won"] else guest
        return f"Winner not called - suggestion only: {lean}"
    return "Winner unknown - not called"


class Timeline:
    """The overlay's timing for a stretch of one tracked match.

    Attributes:
        record: The staged match.
        points: Point marks in time order.
        shots: Every shot mark in time order.
        artifacts: The ball path and events, or None.
        config: Overlay settings.
        host: The tracked player's name.
        guest: The opponent's name.
    """

    def __init__(
        self,
        record: MatchRecord,
        artifacts: TrackerArtifacts | None = None,
        config: OverlayConfig | None = None,
        homography: np.ndarray | None = None,
    ) -> None:
        """Builds the timeline from a staged match.

        Args:
            record: A match staged by the app's own tracker.
            artifacts: Ball path and events for the window, if available.
            config: Overlay settings.
            homography: Court-to-image matrix; the record's calibration
                when omitted.

        Raises:
            NotTrackedError: If the match has no tracking block (e.g. a
                SwingVision import) - overlays draw only the app's own data.
        """
        if not record.tracking:
            raise NotTrackedError(
                "Overlays draw only Rally AI's own tracking; this match was not tracked from "
                "video (it was imported from an export)."
            )
        self.record = record
        self.artifacts = artifacts
        self.config = config or OverlayConfig()
        if homography is None:
            matrix = (record.tracking.get("calibration") or {}).get("homography")
            homography = np.asarray(matrix, dtype=float) if matrix is not None else None
        self.homography = homography
        self.host = match_view.host_name(record)
        self.guest = match_view.guest_name(record)
        self.points, self.shots = self._build()
        self._point_starts = [p.start for p in self.points]
        self._shot_times = [s.pts for s in self.shots]

    def _build(self) -> tuple[list[PointMark], list[ShotMark]]:
        """Joins the staged rows, their traces and the checkpoint events."""
        record = self.record
        views = match_view.build_views(record)
        owner = match_view.attempt_owner(views)
        blocks = match_view.attempt_blocks(record)
        traces: dict[tuple[int, int], Mapping] = {}
        for number, block in blocks.items():
            for trace in block.get("shots") or ():
                traces[(number, int(trace["shot_number"]))] = trace
        rows: dict[int, list[Mapping]] = {}
        for raw in record.tracking.get("shots") or ():
            rows.setdefault(int(raw["point_number"]), []).append(raw)
        bounces = self.artifacts.bounces if self.artifacts else ()
        by_point: dict[str, list[ShotMark]] = {}
        shots: list[ShotMark] = []
        for attempt in sorted(rows):
            members = sorted(rows[attempt], key=lambda r: int(r["shot_number"]))
            point = owner.get(attempt, (None, ""))[0]
            for index, raw in enumerate(members):
                shot = self._shot(attempt, raw, members, index, traces, bounces, point)
                shots.append(shot)
                if point is not None:
                    by_point.setdefault(point, []).append(shot)
        points = [
            PointMark(
                view=view,
                shots=tuple(sorted(by_point.get(view.point_id, ()), key=lambda s: s.pts)),
                suggestion=match_view.suggestion(view.point),
            )
            for view in views
            if view.start is not None and view.end is not None
        ]
        points.sort(key=lambda p: p.start)
        shots.sort(key=lambda s: s.pts)
        return points, shots

    def _shot(
        self,
        attempt: int,
        raw: Mapping,
        members: Sequence[Mapping],
        index: int,
        traces: Mapping,
        bounces: Sequence,
        point: str | None,
    ) -> ShotMark:
        """One shot mark from its row, trace and the matching bounce event."""
        number = int(raw["shot_number"])
        fields = (traces.get((attempt, number)) or {}).get("fields") or {}
        pts = float(raw["video_time"])
        hit = (float(raw["hit_x"]), float(raw["hit_y"])) if raw.get("hit_x") is not None else None
        bounce = (
            (float(raw["bounce_x"]), float(raw["bounce_y"]))
            if raw.get("bounce_x") is not None
            else None
        )
        following = float(members[index + 1]["video_time"]) if index + 1 < len(members) else None
        mark = match_bounce(pts, following, bounce, bounces) if bounce else None
        if mark is not None:
            bounce_pts, bounce_time, shown_from = mark.pts, mark.provenance, mark.pts
            bounce_image = mark.image_xy or project(self.homography, bounce)
        elif bounce is not None:
            bounce_pts, bounce_time = None, "inferred"
            shown_from = following if following is not None else pts + _UNKNOWN_BOUNCE_DELAY
            bounce_image = project(self.homography, bounce)
        else:
            bounce_pts = bounce_time = shown_from = None
            bounce_image = None
        player = raw.get("player")
        return ShotMark(
            shot_id=f"a{attempt}s{number}",
            point_id=point,
            shot_number=number,
            pts=pts,
            is_host=None if player is None else player == self.host,
            player=_tagged(fields, "player", player),
            shot_type=_tagged(fields, "shot_type", raw.get("shot_type")),
            stroke=_tagged(fields, "stroke", raw.get("stroke")),
            speed_mph=_tagged(fields, "speed_mph", raw.get("speed_mph")),
            result=_tagged(fields, "result", raw.get("result")),
            hit_court=_tagged(fields, "hit_xy", hit),
            hit_image=project(self.homography, hit),
            bounce_court=_tagged(fields, "bounce_xy", bounce),
            bounce_image=bounce_image,
            bounce_pts=bounce_pts,
            bounce_time=bounce_time,
            shown_from=shown_from,
        )

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def point_by_id(self, wanted: str) -> PointMark | None:
        """Finds a point mark by its id.

        Args:
            wanted: e.g. "s1g4p3".

        Returns:
            The point, or None.
        """
        return next((p for p in self.points if p.view.point_id == wanted), None)

    def point_at(self, pts: float) -> PointMark | None:
        """The point on screen at a moment.

        A point is on from `point_margin_seconds` before its first hit to
        the end of its outcome line after its last; where two overlap, the later
        point wins once its margin has begun.

        Args:
            pts: The moment.

        Returns:
            The point, or None between points.
        """
        margin = self.config.point_margin_seconds
        tail = self.config.outcome_delay_seconds + self.config.outcome_seconds
        # The latest point whose margin has begun; it is on until its outcome
        # line ends. (An earlier point is never on screen at the same time.)
        index = bisect.bisect_right(self._point_starts, pts + margin) - 1
        if index < 0:
            return None
        point = self.points[index]
        return point if pts <= point.end + tail else None

    def _ball(self, pts: float) -> tuple[tuple[TrailPoint, ...], TrailPoint | None]:
        """The ball's recent path and where it is now."""
        if self.artifacts is None or not len(self.artifacts.ball_pts):
            return (), None
        times, xy, state = self.artifacts.ball_between(pts - self.config.trail_seconds, pts)
        trail = tuple(
            TrailPoint(float(t), (float(p[0]), float(p[1])), int(s) == MEASURED_STATE)
            for t, p, s in zip(times, xy, state)
            if int(s) in (MEASURED_STATE, BRIDGED_STATE)
        )
        now = trail[-1] if trail and pts - trail[-1].pts <= _NOW_SECONDS else None
        return trail, now

    def state(self, pts: float) -> FrameState:
        """Everything the overlay shows at one moment.

        Args:
            pts: The frame's presentation timestamp, seconds.

        Returns:
            The frame's state.
        """
        config = self.config
        point = self.point_at(pts)
        last = bisect.bisect_right(self._shot_times, pts) - 1
        shot = None
        if last >= 0:
            candidate = self.shots[last]
            same_point = point is not None and candidate.point_id == point.view.point_id
            if same_point and pts - candidate.pts <= config.shot_caption_seconds:
                shot = candidate
        labels = []
        index = last
        while index >= 0 and pts - self.shots[index].pts <= config.hit_label_seconds:
            labels.append((self.shots[index], pts - self.shots[index].pts))
            index -= 1
        bounces = []
        lookback = max(config.bounce_seconds, 4.0) + _UNKNOWN_BOUNCE_DELAY
        index = last
        while index >= 0 and pts - self.shots[index].pts <= lookback:
            candidate = self.shots[index]
            if candidate.shown_from is not None:
                age = pts - candidate.shown_from
                if 0.0 <= age <= config.bounce_seconds:
                    bounces.append((candidate, age))
            index -= 1
        placements: tuple[ShotMark, ...] = ()
        if point is not None:
            placements = tuple(
                s for s in point.shots if s.shown_from is not None and s.shown_from <= pts
            )
        outcome = None
        shown = point.end + config.outcome_delay_seconds if point is not None else 0.0
        if point is not None and shown <= pts <= shown + config.outcome_seconds:
            outcome = outcome_text(point, self.host, self.guest)
        trail, ball = self._ball(pts)
        return FrameState(
            pts=pts,
            point=point,
            shot=shot,
            hitter_labels=tuple(reversed(labels)),
            trail=trail,
            ball=ball,
            ball_data=self.artifacts is not None and len(self.artifacts.ball_pts) > 0,
            bounces=tuple(reversed(bounces)),
            placements=placements,
            outcome=outcome,
        )
