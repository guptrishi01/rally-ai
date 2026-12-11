"""Camera movement inside a tracked chunk: looked for at staging, warned about.

The pipeline re-calibrates the court at the start of every chunk after the
first (`pipeline.TrackerPipeline._chunk_calibration`), so a camera that
creeps, is bumped or slips is noticed at the next chunk start - and never
inside a chunk. A run shorter than one chunk (150 s by default) is never
checked at all, nor is the first chunk of every match. The robustness
bench's `creep` clip ended with the court 40 px from where the tracker
thought it was, and nothing was said.

This module looks inside each chunk, **at staging** - from the chunk
checkpoints' own calibrations and a few decoded frames - so a re-stage
(`--restage`) of a match tracked before it existed is checked too, and
tracking itself is untouched: nothing here changes the settings
fingerprint, a calibration in use, or any tracked value. It only warns.

How a probe works (`judge_probe`), cheapest test first:

1. A few frames a second or so apart are blended by median (players move;
   painted lines stay) and the calibration in use for
   that chunk is laid over them: `calibrate.line_alignment_px`, the mean
   distance of the template lines from the painted lines. On the
   reference recording a calibration reads 0.1-0.4 px on its own frames
   and 0.1-1.8 px over the whole 95 minutes (the camera crept about 5 px);
   a court moved 6 px diagonally reads 1.9 px, 6 px sideways only 0.9 px.
2. When that is worse than `PipelineConfig.drift_screen_px`, the same
   calibration is laid over the chunk's own opening frames, once per chunk
   (`start_alignment_px`): some recordings simply read higher. On
   2026-08-18 part 1 a calibration read 3.5 px on frames 30 s after it was
   made, and a fresh calibration 75 s later put the court 9 px away while
   the one in use fitted those frames no worse (3.0 px) than its own - fit
   noise, not movement. A look counts as moved only when its alignment has
   risen by more than `drift_rise_px` above that.
3. Only then is the court calibrated afresh on the same blended frame and compared
   (`calibrate.drift_px`). A movement counts only when it is larger than
   `drift_warn_px` **and** the fresh calibration lies closer to the
   painted lines than the one in use - so a wrong re-calibration (another
   court, a fence) on footage that did not move is not enough to warn -
   and no larger than the jump that `max_recalibrate_jump` takes for a
   different placement altogether.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from . import calibrate
from .calibrate import Calibration, CalibrationResult
from .config import TrackerConfig
from .court import median_frame

logger = logging.getLogger(__name__)

STEADY = "steady"
MOVED = "moved"
NOT_CONFIRMED = "not_confirmed"
OTHER_PLACEMENT = "other_placement"
UNJUDGED = "unjudged"

# The import note's first words. `tracking.robustness` reads "The court
# moved in the picture" as the drift warning, as it does the chunk-start note.
NOTE_START = "The court moved in the picture inside a tracked chunk"
# Seconds short of the run's end the last look's frames stop: a clip's last
# frame is shown just before its end, so a frame "at" the end is not there.
END_MARGIN = 0.5


@dataclass(frozen=True)
class DriftProbe:
    """One look, inside one chunk, at whether the court has moved.

    Attributes:
        chunk: The chunk's index.
        since: The previous look in the chunk (or the chunk's start): the
            court was last seen in place - or last checked - then.
        at: Where the frames looked at begin, seconds.
        status: `STEADY`, `MOVED`, `NOT_CONFIRMED` (a fresh calibration
            put the court elsewhere but fitted the painted lines no
            better), `OTHER_PLACEMENT` (so far away it is another court or
            a fence, not the camera moving) or `UNJUDGED` (no frames, no
            visible line, or the court could not be calibrated afresh).
        alignment_px: Mean distance of the calibration in use from the
            painted lines in those frames.
        drift_px: How far a fresh calibration moved the court, when one
            was made.
        fresh_alignment_px: The fresh calibration's own distance from the
            painted lines.
        reason: Why the look could not be judged, when it could not.
        start_alignment_px: The calibration in use on the chunk's opening
            frames, when it was needed.
    """

    chunk: int
    since: float
    at: float
    status: str
    alignment_px: float | None = None
    drift_px: float | None = None
    fresh_alignment_px: float | None = None
    reason: str | None = None
    start_alignment_px: float | None = None

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field, distances rounded to 0.01 px.
        """
        out = asdict(self)
        for name in ("alignment_px", "drift_px", "fresh_alignment_px", "start_alignment_px"):
            if out[name] is not None:
                out[name] = round(out[name], 2)
        return out


def probe_moments(
    start: float, end: float, run_end: float, every: float | None, span: float
) -> list[float]:
    """Where inside one chunk's stretch to look.

    Every `every` seconds from the chunk's start, and once at its end (the
    frames looked at finish where the chunk does, or `END_MARGIN` before
    the run's end, where a recording may hold no further frame). A regular
    look closer than `span` to the last one is dropped: they would see the
    same frames.

    Args:
        start: The chunk's first moment.
        end: Where its stretch ends.
        run_end: The run's last moment.
        every: Seconds between looks; None or 0 turns the check off.
        span: Seconds of video one look's frames are spread over.

    Returns:
        The moments the looks' frames begin at, in order; empty when the
        check is off or the chunk is shorter than one look.
    """
    if not every or every <= 0:
        return []
    last = min(end, run_end - END_MARGIN) - span
    if last < start:
        return []
    moments = []
    k = 1
    while start + k * every < last - span:
        moments.append(start + k * every)
        k += 1
    return moments + [last]


def frame_times(at: float, span: float, count: int) -> list[float]:
    """The moments one look's frames are decoded at.

    Args:
        at: The first.
        span: Seconds they are spread over.
        count: How many (at least one).

    Returns:
        `count` moments from `at` to `at + span`.
    """
    count = max(1, count)
    if count == 1:
        return [at]
    return [at + span * k / (count - 1) for k in range(count)]


def _jump_limit(calibration: Calibration, fraction: float | None) -> float:
    """The movement past which a fresh calibration is another placement."""
    return math.inf if fraction is None else fraction * math.hypot(*calibration.image_size)


def judge_probe(
    frame: np.ndarray,
    in_use: Calibration,
    *,
    chunk: int,
    since: float,
    at: float,
    config: TrackerConfig,
    calibrator: Callable[[np.ndarray, TrackerConfig], CalibrationResult] | None = None,
    start: Callable[[], float | None] | None = None,
) -> DriftProbe:
    """Judges one look: has the court moved away from the calibration in use?

    Args:
        frame: The look's frames blended by median, (H, W, 3) uint8 RGB.
        in_use: The calibration the chunk was tracked with.
        chunk: The chunk's index.
        since: The previous look's moment (or the chunk's start).
        at: This look's moment.
        config: Supplies the line settings, `drift_screen_px`,
            `drift_warn_px` and `max_recalibrate_jump`.
        calibrator: (frame, config) -> a fresh calibration;
            `calibrate.calibrate_frame` by default.
        start: () -> the calibration in use's alignment on the chunk's
            opening frames (None when it cannot be measured); asked only
            for a look past the screen. Without it, no rise is required.

    Returns:
        The probe.
    """
    pipeline = config.pipeline
    aligned = calibrate.line_alignment_px(in_use, frame, config)
    if aligned is None:
        return DriftProbe(chunk, since, at, UNJUDGED, reason="no painted line was visible")
    if aligned <= pipeline.drift_screen_px:
        return DriftProbe(chunk, since, at, STEADY, alignment_px=aligned)
    opening = start() if start is not None else None
    if opening is not None and aligned - opening <= pipeline.drift_rise_px:
        return DriftProbe(chunk, since, at, STEADY, aligned, start_alignment_px=opening)
    result = (calibrator or calibrate.calibrate_frame)(frame, config)
    if not result.ok:
        return DriftProbe(
            chunk, since, at, UNJUDGED, aligned, reason=result.reason, start_alignment_px=opening
        )
    fresh = result.calibration
    moved = calibrate.drift_px(in_use, fresh)
    if moved > _jump_limit(in_use, pipeline.max_recalibrate_jump):
        return DriftProbe(
            chunk, since, at, OTHER_PLACEMENT, aligned, moved, start_alignment_px=opening
        )
    fitted = calibrate.line_alignment_px(fresh, frame, config)
    if moved <= pipeline.drift_warn_px:
        status = STEADY
    elif fitted is not None and fitted < aligned:
        status = MOVED
    else:
        status = NOT_CONFIRMED
    return DriftProbe(chunk, since, at, status, aligned, moved, fitted, None, opening)


def look(
    read: Callable[[float], np.ndarray],
    times: Iterable[float],
) -> np.ndarray:
    """Blends one look's frames by median.

    Args:
        read: moment -> that frame (raises `video.VideoError` when it
            cannot be decoded).
        times: The moments.

    Returns:
        The blended frame.
    """
    return median_frame([read(t) for t in times])


def drift_notes(probes: Sequence[DriftProbe], span: float) -> list[str]:
    """The import note for a court that moved inside a chunk.

    Args:
        probes: Every look made.
        span: Seconds one look's frames covered (the movement was seen by
            the end of them).

    Returns:
        One note when any look found the court moved; none otherwise.
    """
    moved = [p for p in probes if p.status == MOVED]
    if not moved:
        return []
    shown = "; ".join(
        f"between {p.since:.0f}s and {p.at + span:.0f}s, by {p.drift_px:.0f}px" for p in moved[:8]
    )
    more = f" and {len(moved) - 8} more" if len(moved) > 8 else ""
    largest = max(p.drift_px for p in moved)
    return [
        f"{NOTE_START}, where the tracker does not re-calibrate: {shown}{more} (largest "
        f"{largest:.0f}px from the calibration in use there - the camera crept, was bumped or "
        "slipped). Positions, bounces and line calls after each of those moments may be off "
        "by up to that much. This check only warns: nothing was re-calibrated or changed. "
        "Tracking again with shorter chunks (--chunk-seconds, with --force) re-calibrates "
        "more often."
    ]


def drift_block(probes: Sequence[DriftProbe], span: float) -> dict:
    """The staged match's record of the looks.

    Args:
        probes: Every look made.
        span: Seconds one look's frames covered.

    Returns:
        Counts by status, how many were calibrated afresh, and each look
        (at most 500).
    """
    counts = {
        status: sum(p.status == status for p in probes)
        for status in (STEADY, MOVED, NOT_CONFIRMED, OTHER_PLACEMENT, UNJUDGED)
    }
    return {
        "looks": len(probes),
        "span_seconds": span,
        "recalibrated": sum(p.drift_px is not None for p in probes),
        **counts,
        "largest_px": max((p.drift_px for p in probes if p.status == MOVED), default=None),
        "probes": [p.to_dict() for p in probes[:500]],
    }
