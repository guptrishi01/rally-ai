"""What the staged match leaves out: the ball's path and when each bounce was.

The staged JSON keeps every shot's hit time and bounce *position*, but not
the ball's per-frame path, nor *when* each bounce happened. Both live in the
tracker's own checkpoints (`tracking.pipeline.CheckpointStore`, one pickle per
chunk in the run's work folder). This module reads them back for a window of
the video, one chunk at a time and keeping only that window, so a 20-second
overlay never holds the whole match's arrays.

Checkpoints are this program's own files: `CheckpointStore` refuses anything
in another format, and nothing here loads a pickle from anywhere else.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# The states stitch.CompactBallTrack stores per frame.
UNKNOWN_STATE, MEASURED_STATE, BRIDGED_STATE = 0, 1, 2

# A bounce counts as a shot's bounce only within this many metres of it.
BOUNCE_MATCH_METRES = 2.0
# ...and no later than this after the hit when there is no next hit.
BOUNCE_MATCH_SECONDS = 3.0


@dataclass(frozen=True)
class BounceMark:
    """One bounce the tracker saw, as the outputs need it.

    Attributes:
        pts: When, seconds on the video's clock.
        court_xy: Where on the court, metres.
        image_xy: Where in the picture, pixels.
        provenance: "measured" or "interpolated".
        confidence: 0 to 1.
        time_uncertainty: How far off `pts` may be, seconds.
    """

    pts: float
    court_xy: tuple[float, float]
    image_xy: tuple[float, float] | None
    provenance: str
    confidence: float
    time_uncertainty: float = 0.0


@dataclass(frozen=True)
class NetMark:
    """The ball stopping at the net.

    Attributes:
        pts: When, seconds.
        image_xy: Where in the picture, pixels.
        provenance: How it was obtained.
        confidence: 0 to 1.
    """

    pts: float
    image_xy: tuple[float, float] | None
    provenance: str
    confidence: float


@dataclass(frozen=True)
class TrackerArtifacts:
    """The ball's path and the bounce/net events over one window.

    Attributes:
        start: The window's first moment, seconds.
        end: Its last.
        ball_pts: (N,) frame timestamps with a ball state, in order.
        ball_xy: (N, 2) the ball's image position; NaN where unknown.
        ball_state: (N,) `UNKNOWN_STATE` / `MEASURED_STATE` /
            `BRIDGED_STATE`.
        bounces: Bounces in the window, in time order.
        nets: Net contacts in the window, in time order.
        source: Where they were read from (the work folder's name).
    """

    start: float
    end: float
    ball_pts: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ball_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    ball_state: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int8))
    bounces: tuple[BounceMark, ...] = ()
    nets: tuple[NetMark, ...] = ()
    source: str = ""

    def ball_between(self, start: float, end: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The ball's known positions in a stretch.

        Args:
            start: First moment.
            end: Last moment (inclusive).

        Returns:
            (pts, xy, state) for frames in the stretch whose state is not
            unknown.
        """
        lo = int(np.searchsorted(self.ball_pts, start, side="left"))
        hi = int(np.searchsorted(self.ball_pts, end, side="right"))
        state = self.ball_state[lo:hi]
        keep = state != UNKNOWN_STATE
        return self.ball_pts[lo:hi][keep], self.ball_xy[lo:hi][keep], state[keep]


def _value(provenance: object) -> str:
    """A provenance enum or string as its plain value."""
    return str(getattr(provenance, "value", provenance))


def _pair(value: object) -> tuple[float, float] | None:
    """An (x, y) pair as floats, or None."""
    if value is None:
        return None
    x, y = value
    return (float(x), float(y))


def chunk_indices(chunks: Sequence[Mapping], start: float, end: float) -> list[int]:
    """Which of a run's chunks overlap a window.

    Args:
        chunks: The run's chunk descriptions (`tracking["run"]["chunks"]`),
            each with "index", "start" and "end".
        start: The window's first moment.
        end: Its last.

    Returns:
        The overlapping chunks' indices, in order.
    """
    return [
        int(chunk["index"])
        for chunk in chunks
        if float(chunk["end"]) >= start and float(chunk["start"]) <= end
    ]


def load_artifacts(
    work_folder: Path | str,
    start: float,
    end: float,
    chunks: Sequence[Mapping] | None = None,
    include_ball: bool = True,
    store: object | None = None,
) -> TrackerArtifacts | None:
    """Reads the ball path and bounce/net events for a window from checkpoints.

    Args:
        work_folder: The run's work folder (`tracking["run"]["work_folder"]`).
        start: The window's first moment, seconds on the video's clock.
        end: Its last.
        chunks: The run's chunk descriptions; when omitted, every
            `chunk_*.pkl` in the folder is read in turn.
        include_ball: Whether to keep the per-frame ball path (False keeps
            only the events - all a whole-match export needs).
        store: Something with `load_chunk(index)` (a
            `tracking.pipeline.CheckpointStore`); built from `work_folder`
            when omitted. Tests inject a fake.

    Returns:
        The window's artifacts, or None when the folder holds no readable
        checkpoint for it.
    """
    folder = Path(work_folder)
    if store is None:
        if not folder.is_dir():
            logger.info("No tracker work folder at %s; ball path unavailable.", folder)
            return None
        from tracking.pipeline import CheckpointStore  # the tracker, only when asked

        store = CheckpointStore(folder)
    if chunks is not None:
        indices = chunk_indices(chunks, start, end)
    else:
        indices = sorted(int(path.stem.split("_")[1]) for path in folder.glob("chunk_*.pkl"))
    pts_parts, xy_parts, state_parts = [], [], []
    bounces: dict[int, BounceMark] = {}
    nets: dict[int, NetMark] = {}
    found = False
    for index in indices:
        result = store.load_chunk(index)
        if result is None:
            continue
        found = True
        if include_ball:
            ball = result.ball
            pts = np.asarray(ball.frame_pts, dtype=float)
            inside = (pts >= start) & (pts <= end)
            if inside.any():
                pts_parts.append(pts[inside])
                xy_parts.append(np.asarray(ball.image_xy, dtype=float)[inside])
                state_parts.append(np.asarray(ball.state, dtype=np.int8)[inside])
        for bounce in result.bounces:
            if start <= bounce.pts <= end:
                # Chunks overlap by a stitch margin: the same bounce can be
                # in two of them. One per millisecond.
                bounces.setdefault(
                    round(bounce.pts * 1000),
                    BounceMark(
                        pts=float(bounce.pts),
                        court_xy=_pair(bounce.court_xy),
                        image_xy=_pair(bounce.image_xy),
                        provenance=_value(bounce.provenance),
                        confidence=float(bounce.confidence),
                        time_uncertainty=float(getattr(bounce, "time_uncertainty", 0.0)),
                    ),
                )
        for net in result.nets:
            if start <= net.pts <= end:
                nets.setdefault(
                    round(net.pts * 1000),
                    NetMark(
                        pts=float(net.pts),
                        image_xy=_pair(net.image_xy),
                        provenance=_value(net.provenance),
                        confidence=float(net.confidence),
                    ),
                )
    if not found:
        return None
    if pts_parts:
        pts = np.concatenate(pts_parts)
        order = np.argsort(pts, kind="stable")
        pts = pts[order]
        xy = np.concatenate(xy_parts)[order]
        state = np.concatenate(state_parts)[order]
        unique = np.concatenate([[True], np.diff(pts) > 1e-9])
        pts, xy, state = pts[unique], xy[unique], state[unique]
    else:
        pts, xy, state = np.zeros(0), np.zeros((0, 2)), np.zeros(0, dtype=np.int8)
    return TrackerArtifacts(
        start=start,
        end=end,
        ball_pts=pts,
        ball_xy=xy,
        ball_state=state,
        bounces=tuple(bounces[k] for k in sorted(bounces)),
        nets=tuple(nets[k] for k in sorted(nets)),
        source=folder.name,
    )


def match_bounce(
    hit_pts: float,
    next_pts: float | None,
    bounce_xy: tuple[float, float] | None,
    bounces: Sequence[BounceMark],
) -> BounceMark | None:
    """Finds the tracker bounce event behind a shot's staged bounce position.

    The staged shot says *where* its ball bounced; the checkpoint event says
    *when*. They are paired only when the event falls after the hit and
    before the next hit, within `BOUNCE_MATCH_METRES` of the staged position
    - otherwise the time stays unknown rather than borrowed from another
    bounce.

    Args:
        hit_pts: The shot's hit time.
        next_pts: The next shot's hit time, or None.
        bounce_xy: The staged bounce position, metres; None if none.
        bounces: Candidate bounce events, any order.

    Returns:
        The nearest qualifying event, or None.
    """
    if bounce_xy is None:
        return None
    limit = next_pts if next_pts is not None else hit_pts + BOUNCE_MATCH_SECONDS
    best, best_distance = None, BOUNCE_MATCH_METRES
    for bounce in bounces:
        if not (hit_pts < bounce.pts <= limit):
            continue
        distance = float(
            np.hypot(bounce.court_xy[0] - bounce_xy[0], bounce.court_xy[1] - bounce_xy[1])
        )
        if distance <= best_distance:
            best, best_distance = bounce, distance
    return best


def work_folder_of(tracking: Mapping | None) -> Path | None:
    """The tracker run's work folder, as the staged match recorded it.

    Args:
        tracking: The match-level tracking block.

    Returns:
        Its path, or None when the block names none.
    """
    run = (tracking or {}).get("run") or {}
    folder = run.get("work_folder")
    return Path(folder) if folder else None
