"""A human-labelled benchmark for the tracker: sampling, labels, and their file.

Every accuracy number so far has been agreement with a SwingVision export (a
weak reference) or with a handful of points labelled from footage. This
module is the benchmark those numbers should come from instead: frames and
stretches of a tracked match **sampled so they cover the match fairly**,
labelled by a person in the labelling tool (`webapp/benchmark_api.py`) with
the tracker's output prefilled - so labelling is confirming or adjusting -
and saved to a versioned JSON file outside the repository (labels are
personal match data).

What is sampled (`sample_match`), stratified so no one kind of moment
dominates and spread over the whole match:

* **ball frames** - single frames inside rallies, by the image half the
  ball is in (near / far / unknown), serve or rally, and how sure the
  tracker was of the ball (confident / weak / none);
* **rally windows** - one tracked point each, by the server's end, a
  serve-only point or a rally, and whether the tracker called the winner;
  a person confirms every hit, bounce and net event in it and the point's
  boundaries, server, side and winner;
* **gap windows** - stretches of play where the tracker found no point,
  and attempts it set aside as not a point. Without these a benchmark
  could never count a point the tracker missed.

Every label says whether it was **changed** from the tracker's prefill, and
keeps the prefill itself, so "the person just pressed Enter" and "the
person moved it 40 pixels" stay distinguishable. `uncertain` marks a label
its labeller was not sure of; scoring reports those apart.

Matches, not frames, are split between train / val / test
(`assign_split`, a manifest beside the label files): adjacent frames leak,
so a match's labels all live in one split, and a test-split match's labels
are refused for training (`ball_training_rows`). Training uses take a
split only from the manifest, by the recording's SHA-256
(`check_export_split`, `check_label_file_split`, `check_recording_split`),
and fail closed.

A label file is bound to its recording, not to its name: staged names
collide (2026-08-18 part 1 and part 2), so `label_path` gives a match whose
plain name another recording's file holds a file keyed by its own video's
SHA-256, and `open_labels` refuses a file that names another recording.

The label file's schema is `LABEL_FORMAT` version `LABEL_VERSION`; see
`new_label_file` for its shape. Times are on the video's own clock (PTS,
seconds); image positions are pixels of the full-size, display-oriented
frame.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from swingvision_import import corrections as corrections_module
from swingvision_import.raw import RawShotRow

from . import dataset
from . import evaluate as evaluate_module

logger = logging.getLogger(__name__)

LABEL_FORMAT = "rally-ai-benchmark-labels"
LABEL_VERSION = 1
MANIFEST_FORMAT = "rally-ai-benchmark-manifest"
SPLITS = ("train", "val", "test")
VISIBILITIES = ("visible", "not_visible")
# Optional finer state of a ball label (added without a version bump: older
# files simply lack it, and older readers ignore it). Each tier implies one
# `visibility`: a partly hidden ball still has a position; a hidden one is
# there but cannot be placed (behind a player or the net tape); "absent"
# means no ball in play in the frame.
VISIBILITY_TIERS = {
    "visible": "visible",
    "partly_hidden": "visible",
    "hidden": "not_visible",
    "absent": "not_visible",
}
EVENT_KINDS = ("hit", "bounce", "net")
NOT_REAL_AS = ("none", "bounce", "hit", "net")
SIDES = ("host", "guest")
RESULTS = ("in", "out", "net")
SERVING_SIDES = ("deuce", "ad")
STROKES = corrections_module.VALID_STROKES
SAMPLE_KINDS = ("ball_frame", "rally", "gap")
SOURCES = ("labeller", "correction")
_NET_Y_M = 11.885
_NET_HALF_WIDTH_M = 6.4


def default_labels_dir() -> Path:
    """Where label files live by default: beside the cached models, never the repo.

    Returns:
        `%LOCALAPPDATA%\\rally-ai\\benchmark` on Windows, or
        `~/.local/share/rally-ai/benchmark` elsewhere.
    """
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) if base else Path.home() / ".local" / "share"
    return root / "rally-ai" / "benchmark"


@dataclass(frozen=True)
class BenchmarkConfig:
    """How a match is sampled for labelling, and where labels are kept.

    Attributes:
        labels_dir: The folder of label files and the split manifest.
        ball_frames: Ball frames to sample per match.
        rally_windows: Tracked points to sample per match.
        gap_windows: Stretches without a tracked point to sample.
        pad_before: Seconds a rally window starts before its first shot.
        pad_after: Seconds it runs past its last.
        gap_seconds: Length of a gap window.
        serve_phase_seconds: A ball frame this soon after a point's first
            shot counts as the serve phase.
        frame_stride: Every how many frames a ball-frame candidate is taken.
        min_confidence: The tracker's ball is "confident" at or above this.
        seed: Seeds the sampler, so the same match samples the same way.
        default_split: The split a match with no manifest entry joins.
        far_weight: Ball-frame places a far-end stratum gets for each one
            a near-end stratum gets. The far end is where the tracker is
            weakest (one pixel covers ~20x more court there), so it is
            sampled more heavily.
        event_tolerance_s: Event matching tolerance in seconds; frames =
            round(tolerance x fps), the rule the public tennis
            bounce/hit benchmark uses (0.15 s), so numbers compare.
    """

    labels_dir: Path = field(default_factory=default_labels_dir)
    ball_frames: int = 120
    rally_windows: int = 24
    gap_windows: int = 6
    pad_before: float = 1.0
    pad_after: float = 1.5
    gap_seconds: float = 6.0
    serve_phase_seconds: float = 1.2
    frame_stride: int = 3
    min_confidence: float = 0.4
    seed: int = 7
    default_split: str = "test"
    far_weight: int = 2
    event_tolerance_s: float = 0.15


class LabelFileError(ValueError):
    """Raised when a label file or a label is malformed."""


def utc_now() -> str:
    """The current time, ISO 8601 in UTC to the second."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# --------------------------------------------------------------------------
# What the tracker said, gathered once per match
# --------------------------------------------------------------------------


@dataclass
class BallLookup:
    """The tracker's ball, frame by frame (from a run's checkpoints).

    Attributes:
        frame_numbers: (N,) frame numbers, ascending.
        frame_pts: (N,) their timestamps.
        state: (N,) 0 unknown, 1 measured, 2 bridged (`stitch` states).
        confidence: (N,) confidence; 0 where unknown.
        image_xy: (N, 2) positions; NaN where unknown.
    """

    frame_numbers: np.ndarray
    frame_pts: np.ndarray
    state: np.ndarray
    confidence: np.ndarray
    image_xy: np.ndarray

    @classmethod
    def from_track(cls, track) -> BallLookup:
        """Keeps only what lookups need from a `stitch.CompactBallTrack`.

        Args:
            track: The track.

        Returns:
            The lookup.
        """
        order = np.argsort(track.frame_numbers, kind="stable")
        return cls(
            np.asarray(track.frame_numbers)[order],
            np.asarray(track.frame_pts, dtype=float)[order],
            np.asarray(track.state)[order],
            np.asarray(track.confidence, dtype=float)[order],
            np.asarray(track.image_xy, dtype=float)[order],
        )

    def index_of(self, frame: int | None = None, pts: float | None = None) -> int | None:
        """The row for a frame number, or else the nearest frame to a time.

        Args:
            frame: The frame number.
            pts: A time, used when no frame number is given; the nearest
                frame within 25 ms is taken.

        Returns:
            The row, or None when the track has no such frame.
        """
        if not len(self.frame_numbers):
            return None
        if frame is not None:
            at = int(np.searchsorted(self.frame_numbers, frame))
            if at < len(self.frame_numbers) and int(self.frame_numbers[at]) == int(frame):
                return at
            return None
        if pts is None:
            return None
        if getattr(self, "_order", None) is None or len(self._order) != len(self.frame_pts):
            self._order = np.argsort(self.frame_pts, kind="stable")
            self._times = self.frame_pts[self._order]
        order, times = self._order, self._times
        at = int(np.searchsorted(times, pts))
        best = None
        for k in (at - 1, at):
            if 0 <= k < len(times) and abs(times[k] - pts) <= 0.025:
                if best is None or abs(times[k] - pts) < abs(times[best] - pts):
                    best = k
        return None if best is None else int(order[best])

    def at(self, frame: int | None = None, pts: float | None = None) -> dict | None:
        """The tracker's ball at a frame, as a prefill.

        Args:
            frame: The frame number.
            pts: A time, when no frame number is given.

        Returns:
            `{"frame", "pts", "state", "x", "y", "confidence"}` with
            "state" one of "measured", "bridged", "none" (x/y None), or
            None when the track does not cover the frame.
        """
        k = self.index_of(frame, pts)
        if k is None:
            return None
        state = {1: "measured", 2: "bridged"}.get(int(self.state[k]), "none")
        x, y = (float(v) for v in self.image_xy[k])
        known = state != "none" and math.isfinite(x) and math.isfinite(y)
        return {
            "frame": int(self.frame_numbers[k]),
            "pts": float(self.frame_pts[k]),
            "state": state if known else "none",
            "x": round(x, 2) if known else None,
            "y": round(y, 2) if known else None,
            "confidence": round(float(self.confidence[k]), 3) if known else None,
        }


@dataclass
class TrackerView:
    """Everything sampling, prefilling and scoring need from one tracked match.

    Built from a staged match (`tracker_view`); tests build one directly.

    Attributes:
        rows: The tracker's own shot rows (never the corrected ones).
        host: The host's name.
        guest: The guest's name.
        calls: The tracker's winner calls (`evaluate.winner_calls`).
        attempts: The staged serve attempts (`tracking["attempts"]`).
        active: Stretches of play (`tracking["dead_time"]["active"]`).
        homography: 3x3 court-metres-to-pixels matrix, or None.
        image_size: (width, height) of the full-size frames.
        fps: The nominal frame rate.
        start_time: The video's first timestamp.
        range: (start, end) the tracker covered.
        ball: The tracker's ball per frame, when checkpoints were read.
        bounces: Tracker bounces `{"pts", "image_xy", "half",
            "confidence"}`, or None when checkpoints were not read.
        nets: Tracker net contacts `{"pts", "image_xy", "confidence"}`, or
            None likewise.
        swaps: When the tracker says the players changed ends.
    """

    rows: list[RawShotRow]
    host: str
    guest: str
    calls: dict = field(default_factory=dict)
    attempts: list[dict] = field(default_factory=list)
    active: list[tuple[float, float]] = field(default_factory=list)
    homography: np.ndarray | None = None
    image_size: tuple[int, int] = (1920, 1080)
    fps: float = 30.0
    start_time: float = 0.0
    range: tuple[float, float] | None = None
    ball: BallLookup | None = None
    bounces: list[dict] | None = None
    nets: list[dict] | None = None
    swaps: list[float] = field(default_factory=list)
    _spans: list | None = field(default=None, repr=False, compare=False)

    def spans(self) -> list[evaluate_module.PointSpan]:
        """The tracker's points placed in time, as the scorer reads them (worked out once)."""
        if self._spans is None:
            self._spans, _ = evaluate_module.point_spans(
                self.rows, self.host, tracker=True, calls=self.calls or None
            )
        return self._spans

    def side_of(self, player: str | None) -> str | None:
        """'host' or 'guest' for a display name; None for anyone else."""
        if player == self.host:
            return "host"
        if player == self.guest:
            return "guest"
        return None

    def name_of(self, side: str | None) -> str | None:
        """The display name for 'host' or 'guest'."""
        return {"host": self.host, "guest": self.guest}.get(side or "")

    def image_end(self, x: float | None, y: float | None) -> str | None:
        """Which half of the picture a point is in, split at the net line.

        An approximation for a ball in the air: a high ball at the near end
        can show above the net line. It is what "far / near" means for a
        ball label - the half of the image, which is what decides how many
        pixels the ball covers.

        Args:
            x: Pixels from the left.
            y: Pixels from the top.

        Returns:
            "far" above the net line, "near" below it, None without a
            calibration or a position.
        """
        if self.homography is None or x is None or y is None:
            return None
        ends = []
        for court_x in (-_NET_HALF_WIDTH_M, _NET_HALF_WIDTH_M):
            point = self.homography @ np.array([court_x, _NET_Y_M, 1.0])
            ends.append(point[:2] / point[2])
        (x0, y0), (x1, y1) = ends
        net_y = y0 if abs(x1 - x0) < 1e-9 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        return "far" if y < net_y else "near"

    def frame_of(self, pts: float) -> int | None:
        """The frame number shown at a time: exact from the ball track, else None."""
        if self.ball is not None:
            k = self.ball.index_of(pts=pts)
            if k is not None:
                return int(self.ball.frame_numbers[k])
        return None


def load_checkpoint_events(work_folder: Path | str) -> tuple[BallLookup | None, list, list]:
    """Reads the tracker's ball, bounces and net contacts from a run's checkpoints.

    Chunks overlap; each event is kept from the chunk that owns its moment.
    Chunks are read one at a time and only the small parts kept.

    Args:
        work_folder: The run's checkpoint folder.

    Returns:
        (ball lookup or None, bounces, nets); empty when there are no
        readable checkpoints.
    """
    from .pipeline import CheckpointStore  # the tracker's own reader; imported lazily
    from .stitch import CompactBallTrack

    store = CheckpointStore(Path(work_folder))
    balls, bounces, nets = [], [], []
    for path in sorted(Path(work_folder).glob("chunk_*.pkl")):
        chunk = store.load_chunk(int(path.stem.split("_")[1]))
        if chunk is None:
            continue
        window = chunk.window

        def owned(pts: float, window=window) -> bool:
            """Whether this chunk owns a moment."""
            return window.start <= pts < window.end or (window.last and pts == window.end)

        balls.append(chunk.ball)
        bounces.extend(
            {
                "pts": float(b.pts),
                "image_xy": [float(v) for v in b.image_xy],
                "half": b.half,
                "confidence": float(b.confidence),
            }
            for b in chunk.bounces
            if owned(b.pts)
        )
        nets.extend(
            {
                "pts": float(n.pts),
                "image_xy": [float(v) for v in n.image_xy],
                "confidence": float(n.confidence),
            }
            for n in chunk.nets
            if owned(n.pts)
        )
        del chunk
    if not balls:
        return None, [], []
    lookup = BallLookup.from_track(CompactBallTrack.concatenate(balls))
    return lookup, sorted(bounces, key=lambda b: b["pts"]), sorted(nets, key=lambda n: n["pts"])


def tracker_view(record, *, read_checkpoints: bool = True) -> TrackerView:
    """Gathers what the benchmark needs from a staged tracked match.

    Args:
        record: A `MatchRecord` staged by the tracker.
        read_checkpoints: Read the run's checkpoints for the ball, bounces
            and nets (skipped, with those left None, when the folder is
            gone).

    Returns:
        The view. The rows are the tracker's own - corrections never
        reach it, so scoring measures the tracker.

    Raises:
        LabelFileError: If the match was not staged by the tracker.
    """
    tracking = record.tracking
    if not tracking or tracking.get("shots") is None:
        raise LabelFileError("Only a match staged by the tracker can be benchmarked.")
    settings = tracking.get("settings") or {}
    video = tracking.get("video") or {}
    calibration = tracking.get("calibration") or {}
    view = TrackerView(
        rows=[RawShotRow(**row) for row in tracking["shots"]],
        host=settings.get("host_name", ""),
        guest=settings.get("guest_name", ""),
        calls=evaluate_module.winner_calls(record),
        attempts=list(tracking.get("attempts") or []),
        active=[tuple(a) for a in (tracking.get("dead_time") or {}).get("active") or []],
        homography=(
            np.asarray(calibration["homography"], dtype=float)
            if calibration.get("homography")
            else None
        ),
        image_size=tuple(
            calibration.get("image_size") or (video.get("width", 1920), video.get("height", 1080))
        ),
        fps=float(video.get("nominal_fps") or 30.0),
        start_time=float(video.get("start_time") or 0.0),
        range=tuple(tracking["range"]) if tracking.get("range") else None,
        swaps=[s["pts"] for s in (tracking.get("ends") or {}).get("swaps") or []],
    )
    folder = (tracking.get("run") or {}).get("work_folder")
    if read_checkpoints and folder and Path(folder).is_dir():
        view.ball, view.bounces, view.nets = load_checkpoint_events(folder)
    return view


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------


def _spread(items: list, n: int, rng: random.Random, when) -> list:
    """Picks up to n items spread over time: one at random from each of n time bins."""
    if n <= 0 or not items:
        return []
    ordered = sorted(items, key=when)
    if n >= len(ordered):
        return ordered
    picked = []
    for k in range(n):
        low = (k * len(ordered)) // n
        high = max(low + 1, ((k + 1) * len(ordered)) // n)
        picked.append(ordered[rng.randrange(low, high)])
    return picked


def stratified(items: list, n: int, rng: random.Random, stratum, when, weight=None) -> list:
    """Takes n items, shared between the strata by weight, each spread over time.

    A stratum with fewer items than its share gives its spare places to
    the others, so the total is n whenever there are n items.

    Args:
        items: The candidates.
        n: How many to take.
        rng: Random source.
        stratum: item -> hashable stratum key.
        when: item -> time, for spreading.
        weight: stratum key -> whole number of places it gets per round
            (1 for every stratum when omitted).

    Returns:
        The picks, in time order.
    """
    groups: dict = {}
    for item in items:
        groups.setdefault(stratum(item), []).append(item)
    quota = dict.fromkeys(groups, 0)
    left = min(n, len(items))
    keys = sorted(groups, key=str)
    while left:
        open_keys = [k for k in keys if quota[k] < len(groups[k])]
        for key in open_keys:
            for _ in range(max(1, int(weight(key))) if weight else 1):
                if not left or quota[key] >= len(groups[key]):
                    break
                quota[key] += 1
                left -= 1
    picked = []
    for key in keys:
        picked.extend(_spread(groups[key], quota[key], rng, when))
    return sorted(picked, key=when)


def _rally_stratum(span) -> dict:
    """The strata a tracked point falls in."""
    return {
        "end": span.server_side or "unknown",
        "phase": "serve_only" if span.shots <= 2 else "rally",
        "tracker": "called" if span.call in (None, evaluate_module.CONFIDENT) else "not_called",
    }


def _key(stratum: Mapping) -> tuple:
    """A stratum as a sortable key."""
    return tuple(sorted(stratum.items()))


def _gap_candidates(view: TrackerView, spans, config: BenchmarkConfig) -> list[dict]:
    """Stretches of play with no tracked point, and attempts set aside."""
    taken = [(s.start - config.pad_before, s.end + config.pad_after) for s in spans]
    found = []
    for low, high in view.active:
        moment = low
        while moment + config.gap_seconds <= high:
            stop = moment + config.gap_seconds
            if not any(a < stop and b > moment for a, b in taken):
                found.append({"start": moment, "end": stop, "why": "no_tracked_point"})
            moment = stop
    for attempt in view.attempts:
        if attempt.get("kind") == "excluded" and attempt.get("start") is not None:
            middle = (float(attempt["start"]) + float(attempt["end"])) / 2
            found.append(
                {
                    "start": middle - config.gap_seconds / 2,
                    "end": middle + config.gap_seconds / 2,
                    "why": "tracker_excluded",
                    "attempt": int(attempt["number"]),
                }
            )
    return found


def _ball_candidates(view: TrackerView, spans, config: BenchmarkConfig) -> list[dict]:
    """Frames inside tracked points, each with its strata."""
    found = []
    step = max(1, int(config.frame_stride))
    for span in spans:
        low, high = span.start - 0.3, span.end + 0.8
        if view.ball is not None:
            inside = np.flatnonzero((view.ball.frame_pts >= low) & (view.ball.frame_pts <= high))
            moments = [
                (int(view.ball.frame_numbers[k]), float(view.ball.frame_pts[k]))
                for k in inside[::step]
            ]
        else:
            count = int((high - low) * view.fps / step)
            moments = [(None, low + k * step / view.fps) for k in range(count + 1)]
        for frame, pts in moments:
            ball = (
                view.ball.at(frame=frame) if view.ball is not None and frame is not None else None
            )
            state = "none" if ball is None else ball["state"]
            if state == "measured" and ball["confidence"] >= config.min_confidence:
                tracker = "confident"
            elif state in ("measured", "bridged"):
                tracker = "weak"
            else:
                tracker = "none"
            end = view.image_end(ball["x"], ball["y"]) if ball and ball["x"] is not None else None
            found.append(
                {
                    "frame": frame,
                    "pts": pts,
                    "point_number": span.number,
                    "stratum": {
                        "end": end or "unknown",
                        "phase": "serve"
                        if pts - span.start <= config.serve_phase_seconds
                        else "rally",
                        "tracker": tracker,
                    },
                }
            )
    return found


def sample_match(view: TrackerView, config: BenchmarkConfig | None = None) -> list[dict]:
    """Chooses what a person labels in one match.

    Args:
        view: The tracker's output for the match.
        config: Sizes and seed.

    Returns:
        Samples (see the module docstring), ids "b####" (ball frames),
        "r####" (rally windows) and "g####" (gap windows), each with its
        `stratum`, in time order within each kind.
    """
    config = config or BenchmarkConfig()
    rng = random.Random(config.seed)
    spans = view.spans()
    samples = []
    rallies = stratified(
        spans,
        config.rally_windows,
        rng,
        lambda s: _key(_rally_stratum(s)),
        lambda s: s.start,
    )
    for k, span in enumerate(rallies, start=1):
        samples.append(
            {
                "id": f"r{k:04d}",
                "kind": "rally",
                "start": round(span.start - config.pad_before, 3),
                "end": round(span.end + config.pad_after, 3),
                "point_number": span.number,
                "stratum": _rally_stratum(span),
            }
        )
    gaps = stratified(
        _gap_candidates(view, spans, config),
        config.gap_windows,
        rng,
        lambda g: g["why"],
        lambda g: g["start"],
    )
    for k, gap in enumerate(gaps, start=1):
        sample = {
            "id": f"g{k:04d}",
            "kind": "gap",
            "start": round(gap["start"], 3),
            "end": round(gap["end"], 3),
            "point_number": gap.get("attempt"),
            "stratum": {"why": gap["why"]},
        }
        samples.append(sample)
    frames = stratified(
        _ball_candidates(view, spans, config),
        config.ball_frames,
        rng,
        lambda b: _key(b["stratum"]),
        lambda b: b["pts"],
        weight=lambda key: config.far_weight if ("end", "far") in key else 1,
    )
    for k, frame in enumerate(frames, start=1):
        samples.append(
            {
                "id": f"b{k:04d}",
                "kind": "ball_frame",
                "pts": round(frame["pts"], 6),
                "frame": frame["frame"],
                "point_number": frame["point_number"],
                "stratum": frame["stratum"],
            }
        )
    return samples


def strata_counts(samples: Iterable[Mapping]) -> dict:
    """How many samples fall in each stratum, per kind.

    Args:
        samples: The samples.

    Returns:
        kind -> "a=x,b=y" stratum -> count.
    """
    counts: dict[str, Counter] = {}
    for sample in samples:
        key = ",".join(f"{k}={v}" for k, v in sorted(sample["stratum"].items()))
        counts.setdefault(sample["kind"], Counter())[key] += 1
    return {kind: dict(sorted(c.items())) for kind, c in counts.items()}


# --------------------------------------------------------------------------
# Prefill: the tracker's answer, for the person to confirm or adjust
# --------------------------------------------------------------------------


def _hit_prefill(view: TrackerView, row: RawShotRow) -> dict:
    """A tracker shot row as a hit-event prefill."""
    result = (row.result or "").lower() or None
    return {
        "kind": "hit",
        "pts": float(row.video_time),
        "hitter": view.side_of(row.player),
        "stroke": row.stroke if row.stroke in STROKES and row.stroke != "Unclear" else None,
        "result": result if result in RESULTS else None,
        "tracker_ref": f"p{row.point_number}s{row.shot_number}",
    }


def prefill(view: TrackerView, sample: Mapping) -> dict:
    """What the tracker said about a sample, shaped as labels.

    Args:
        view: The tracker's output.
        sample: One sample.

    Returns:
        For a ball frame, `{"ball": ...}` (`BallLookup.at`, or None);
        for a window, `{"events": [...], "point": ... or None}` - every
        tracker hit, bounce and net contact inside it, and the tracker's
        point there.
    """
    if sample["kind"] == "ball_frame":
        ball = None
        if view.ball is not None:
            ball = view.ball.at(frame=sample.get("frame"), pts=sample.get("pts"))
        return {"ball": ball}
    low, high = float(sample["start"]), float(sample["end"])
    events = [
        _hit_prefill(view, row)
        for row in sorted(view.rows, key=lambda r: (r.video_time is None, r.video_time or 0))
        if row.video_time is not None and low <= row.video_time <= high
    ]
    for bounce in view.bounces or []:
        if low <= bounce["pts"] <= high:
            events.append({"kind": "bounce", "pts": bounce["pts"], "result": None})
    for net in view.nets or []:
        if low <= net["pts"] <= high:
            events.append({"kind": "net", "pts": net["pts"]})
    events.sort(key=lambda e: e["pts"])
    point = None
    for span in view.spans():
        if span.end >= low and span.start <= high and span.number == sample.get("point_number"):
            point = _span_prefill(span)
    if point is None and sample["kind"] == "rally":
        inside = [s for s in view.spans() if s.end >= low and s.start <= high]
        point = _span_prefill(inside[0]) if inside else None
    return {"events": events, "point": point}


def _span_prefill(span) -> dict:
    """A tracker point as a point-label prefill."""
    return {
        "real": True,
        "start": round(span.start, 4),
        "end": round(span.end, 4),
        "server": "host" if span.host_serving else "guest",
        "side": span.zone if span.zone in SERVING_SIDES else None,
        "host_won": span.host_won if span.call in (None, evaluate_module.CONFIDENT) else None,
        "attempts": span.attempts,
        "call": span.call,
        "suggested": span.suggested,
    }


# --------------------------------------------------------------------------
# The label file
# --------------------------------------------------------------------------


def match_key(record) -> str:
    """The label file's stem for a match: its staged file's stem."""
    name = record.pending_name or f"{record.date}_{record.opponent}.json"
    return Path(name).stem


def record_checksum(record) -> str | None:
    """The SHA-256 of the recording a staged match was tracked from, if it has one.

    Args:
        record: The staged match.

    Returns:
        The video's SHA-256, or None when the record carries no valid one.
    """
    video = (getattr(record, "tracking", None) or {}).get("video") or {}
    checksum = video.get("checksum")
    return checksum if is_sha256(checksum) else None


def label_recording(data: Mapping) -> str | None:
    """The SHA-256 of the recording a label file says it labels.

    Args:
        data: A parsed label file.

    Returns:
        Its `match.video.sha256`, or None when it names no valid one (an
        older or hand-made file).
    """
    match = data.get("match") if isinstance(data.get("match"), Mapping) else {}
    video = match.get("video") if isinstance(match.get("video"), Mapping) else {}
    checksum = video.get("sha256")
    return checksum if is_sha256(checksum) else None


def _file_recording(path: Path) -> str | None:
    """The recording a label file on disk names; None when unreadable or unnamed."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return label_recording(data) if isinstance(data, Mapping) else None


def label_path(config: BenchmarkConfig, record) -> Path:
    """Where a match's label file lives - bound to its recording, not only its name.

    Staged-file stems collide (08-18 part 1, a train recording, and part 2,
    a test recording, stage under the same name), so the plain
    `<match key>.labels.json` is this match's file only when it is free or
    names this match's recording. When it already belongs to another
    recording, this match's file is `<match key>.<sha256[:12]>.labels.json`,
    keyed by its own video's SHA-256; once that file exists it is always
    the one used. A plain file that names no recording, or cannot be read,
    is still returned: `open_labels` then refuses it or says it is
    unverified, never silently. A record with no SHA-256 gets the plain
    name, which `open_labels` likewise reports as unverified.

    Args:
        config: The benchmark settings.
        record: The staged match.

    Returns:
        The label file's path.
    """
    folder = Path(config.labels_dir)
    plain = folder / f"{match_key(record)}.labels.json"
    checksum = record_checksum(record)
    if checksum is None:
        return plain
    keyed = folder / f"{match_key(record)}.{checksum[:12]}.labels.json"
    if keyed.exists() or (plain.exists() and _file_recording(plain) not in (None, checksum)):
        return keyed
    return plain


def check_label_file_for(data: Mapping, record, *, name: str = "The label file") -> str | None:
    """Refuses a label file that labels another recording than this match's.

    For labelling and scoring. A file and a match that both name a
    recording must name the same one. When either names none, the file
    is allowed - for labelling and scoring only - and a note says so;
    training uses refuse such a file (`check_label_file_split`).

    Args:
        data: The label file.
        record: The staged match it is opened for.
        name: How to call the file in messages.

    Returns:
        None when the recording is confirmed, else a note saying why it
        could not be.

    Raises:
        LabelFileError: When the file names another recording.
    """
    labelled = label_recording(data)
    own = record_checksum(record)
    if labelled is not None and own is not None:
        if labelled != own:
            match = data.get("match") if isinstance(data.get("match"), Mapping) else {}
            raise LabelFileError(
                f"{name} labels another recording ({labelled[:16]}..., "
                f"{match.get('key')!r}) than this match's ({own[:16]}..., "
                f"{match_key(record)!r}); staged names collide, so it was not opened."
            )
        return None
    if labelled is None:
        return (
            f"{name} does not say which recording it labels (no match.video.sha256; an older "
            "file), so it is opened by its name only: fine for labelling and scoring, but it "
            "is refused for training."
        )
    return (
        f"This match carries no SHA-256 of its video, so it cannot be checked that {name} "
        f"(for recording {labelled[:16]}...) is about the same recording; opened by its name "
        "only."
    )


def open_labels(config: BenchmarkConfig, record) -> tuple[Path, dict | None, str | None]:
    """A match's label file, checked to be about the match's own recording.

    Args:
        config: The benchmark settings.
        record: The staged match.

    Returns:
        `(path, label file or None when there is none yet, note or None)`
        - the note from `check_label_file_for` when the recording could not
        be confirmed.

    Raises:
        LabelFileError: When the file is invalid or labels another recording.
    """
    path = label_path(config, record)
    if not path.exists():
        return path, None, None
    data = load_labels(path)
    return path, data, check_label_file_for(data, record, name=path.name)


def new_label_file(
    record,
    view: TrackerView,
    samples: list[dict],
    *,
    split: str,
    config: BenchmarkConfig,
    created: str | None = None,
) -> dict:
    """A fresh label file for a match, with its samples and no labels yet.

    Shape (all times video PTS seconds, positions full-frame pixels)::

        {"format", "version", "created", "updated",
         "match": {"key", "pending", "video": {...}, "host_name",
                   "guest_name"},
         "split", "clock",
         "sampling": {"config", "strata"},
         "samples": [...],                  # what to label
         "ball":    [ball labels],          # one per ball frame
         "events":  [event labels],         # hits, bounces, nets
         "windows": [{"sample", "complete", "by", "at"}],
         "points":  [point labels]}

    An optional top-level ``"blind": true`` (set by
    `ball_task`-made files, never by this function) means the labelling
    tool shows no tracker answer and no stratum, and ball labels record
    no prefill.

    Args:
        record: The staged match.
        view: Its tracker view.
        samples: From `sample_match`.
        split: "train", "val" or "test" - for the whole match.
        config: The settings it was sampled with.
        created: ISO time; now when omitted.

    Returns:
        The label file as a dict.

    Raises:
        LabelFileError: For an unknown split.
    """
    if split not in SPLITS:
        raise LabelFileError(f"split must be one of {SPLITS}, not {split!r}.")
    stamp = created or utc_now()
    video = (record.tracking or {}).get("video") or {}
    settings = asdict(config)
    settings["labels_dir"] = None  # where the file is says where; not worth leaking a path
    return {
        "format": LABEL_FORMAT,
        "version": LABEL_VERSION,
        "created": stamp,
        "updated": stamp,
        "match": {
            "key": match_key(record),
            "pending": record.pending_name,
            "video": {
                "name": video.get("name"),
                "sha256": video.get("checksum"),
                "width": video.get("width"),
                "height": video.get("height"),
                "nominal_fps": video.get("nominal_fps"),
            },
            "host_name": view.host,
            "guest_name": view.guest,
        },
        "split": split,
        "clock": "the video's own presentation time (PTS), seconds",
        "sampling": {"config": settings, "strata": strata_counts(samples)},
        "samples": samples,
        "ball": [],
        "events": [],
        "windows": [],
        "points": [],
    }


def validate(data: Mapping) -> dict:
    """Checks a label file's shape and every label in it.

    Args:
        data: A parsed label file.

    Returns:
        The same data, as a dict.

    Raises:
        LabelFileError: On another format, a newer version, or a malformed
            label - naming which.
    """
    if data.get("format") != LABEL_FORMAT:
        raise LabelFileError("This is not a Rally AI benchmark label file.")
    if int(data.get("version", 0)) > LABEL_VERSION:
        raise LabelFileError(
            f"This label file is version {data.get('version')}; this code reads up to "
            f"{LABEL_VERSION}."
        )
    if data.get("split") not in SPLITS:
        raise LabelFileError(f"split must be one of {SPLITS}.")
    if not isinstance(data.get("blind", False), bool):
        raise LabelFileError("blind must be true or false.")
    for name in ("samples", "ball", "events", "windows", "points"):
        if not isinstance(data.get(name), list):
            raise LabelFileError(f"The label file has no {name!r} list.")
    for label in data["ball"]:
        _check_ball(label)
    for label in data["events"]:
        _check_event(label)
    for label in data["points"]:
        _check_point(label)
    return dict(data)


def load_labels(path: Path | str) -> dict:
    """Reads and validates a label file.

    Args:
        path: The file.

    Returns:
        The label file.

    Raises:
        LabelFileError: If it is not valid (see `validate`).
        OSError: If it cannot be read.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise LabelFileError(f"{Path(path).name} is not valid JSON: {error}") from error
    return validate(data)


def save_labels(path: Path | str, data: Mapping) -> Path:
    """Writes a label file atomically (a crash never leaves half a file).

    Args:
        path: The file.
        data: The label file; validated first.

    Returns:
        The path written.
    """
    path = Path(path)
    validated = validate(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(validated, indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return path


def _check_common(label: Mapping, what: str) -> None:
    """Checks the fields every label has."""
    if label.get("source") not in SOURCES:
        raise LabelFileError(f"A {what} label has source {label.get('source')!r}.")
    if not label.get("by"):
        raise LabelFileError(f"A {what} label does not say who made it.")


def _number(value, what: str) -> float:
    """A finite number, or a LabelFileError naming it."""
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise LabelFileError(f"{what} must be a number.") from error
    if not math.isfinite(number):
        raise LabelFileError(f"{what} must be finite.")
    return number


def _check_ball(label: Mapping) -> None:
    """Checks one ball label."""
    _check_common(label, "ball")
    _number(label.get("pts"), "A ball label's pts")
    if label.get("visibility") not in VISIBILITIES:
        raise LabelFileError(f"visibility must be one of {VISIBILITIES}.")
    if label["visibility"] == "visible":
        _number(label.get("x"), "A visible ball's x")
        _number(label.get("y"), "A visible ball's y")
    tier = label.get("visibility_tier")
    if tier is not None:
        if tier not in VISIBILITY_TIERS:
            raise LabelFileError(f"visibility_tier must be one of {tuple(VISIBILITY_TIERS)}.")
        if VISIBILITY_TIERS[tier] != label["visibility"]:
            raise LabelFileError(
                f"visibility_tier {tier!r} needs visibility {VISIBILITY_TIERS[tier]!r}."
            )


def _check_event(label: Mapping) -> None:
    """Checks one event label."""
    _check_common(label, "event")
    _number(label.get("pts"), "An event's pts")
    if label.get("kind") not in EVENT_KINDS:
        raise LabelFileError(f"An event's kind must be one of {EVENT_KINDS}.")
    if not label.get("real", True) and label.get("really") not in NOT_REAL_AS:
        raise LabelFileError(f"A rejected event's 'really' must be one of {NOT_REAL_AS}.")
    if label.get("hitter") not in (None, *SIDES):
        raise LabelFileError("An event's hitter must be 'host', 'guest' or null.")
    if label.get("stroke") not in (None, *STROKES):
        raise LabelFileError(f"An event's stroke must be one of {STROKES} or null.")
    if label.get("result") not in (None, *RESULTS):
        raise LabelFileError(f"An event's result must be one of {RESULTS} or null.")
    if label.get("end") not in (None, "near", "far"):
        raise LabelFileError("An event's end must be 'near', 'far' or null.")


def _check_point(label: Mapping) -> None:
    """Checks one point label."""
    _check_common(label, "point")
    if label.get("real", True):
        start = _number(label.get("start"), "A point's start")
        end = _number(label.get("end"), "A point's end")
        if end < start:
            raise LabelFileError("A point ends before it starts.")
    if label.get("server") not in (None, *SIDES):
        raise LabelFileError("A point's server must be 'host', 'guest' or null.")
    if label.get("side") not in (None, *SERVING_SIDES):
        raise LabelFileError("A point's side must be 'deuce', 'ad' or null.")
    if label.get("host_won") not in (None, True, False):
        raise LabelFileError("A point's host_won must be true, false or null.")


def _sample(data: Mapping, sample_id: str, kinds: Sequence[str]) -> dict:
    """A sample by id, of one of the given kinds."""
    for sample in data["samples"]:
        if sample["id"] == sample_id:
            if sample["kind"] not in kinds:
                raise LabelFileError(f"Sample {sample_id} is a {sample['kind']}, not {kinds}.")
            return sample
    raise LabelFileError(f"No sample {sample_id!r} in this label file.")


def is_hidden(label: Mapping) -> bool:
    """Whether a ball label says the ball is there but cannot be seen.

    Such a label (tier "hidden") is neither a position nor a no-ball frame:
    training exports must not make it a negative, and scoring must not
    count a tracker ball on it as a false ball.

    Args:
        label: A ball label.

    Returns:
        True when the label is not visible and its tier is "hidden".
    """
    return label.get("visibility") != "visible" and label.get("visibility_tier") == "hidden"


def _ball_changed(label: Mapping, before: Mapping | None, tolerance_px: float = 3.0) -> bool:
    """Whether a ball label differs from the tracker's prefill."""
    if before is None or before.get("state") in (None, "none"):
        return label["visibility"] == "visible"
    if label["visibility"] != "visible":
        return True
    return math.hypot(label["x"] - before["x"], label["y"] - before["y"]) > tolerance_px


def set_ball_label(
    data: dict,
    view: TrackerView,
    sample_id: str,
    *,
    visibility: str,
    x: float | None = None,
    y: float | None = None,
    pts: float | None = None,
    frame: int | None = None,
    uncertain: bool = False,
    by: str,
    at: str | None = None,
    visibility_tier: str | None = None,
) -> dict:
    """Records (or replaces) the label for one ball frame.

    Args:
        data: The label file; changed in place.
        view: The tracker view, for the prefill and the image half.
        sample_id: The ball-frame sample.
        visibility: "visible" (x and y given) or "not_visible".
        x: Pixels from the left of the full-size frame.
        y: Pixels from the top.
        pts: The decoded frame's own timestamp; the sample's when omitted.
        frame: Its frame number, when known.
        uncertain: The labeller was not sure.
        by: Who labelled it.
        at: ISO time; now when omitted.
        visibility_tier: Optional finer state (`VISIBILITY_TIERS`), which
            must agree with `visibility`; stored as None when not given.

    Returns:
        The label. Its `pts`/`frame` are the frame actually shown when
        saved, so a label on a frame the labeller stepped to is told apart
        from one on the sampled frame by comparing with the sample's.

    Raises:
        LabelFileError: For an unknown sample or a malformed label.
    """
    sample = _sample(data, sample_id, ("ball_frame",))
    blind = bool(data.get("blind"))
    # A blind task never showed the tracker's answer, so none is recorded
    # as "what the person saw" and "changed" has no meaning.
    before = None if blind else prefill(view, sample)["ball"]
    label = {
        "sample": sample_id,
        "pts": float(pts if pts is not None else sample["pts"]),
        "frame": frame if frame is not None else sample.get("frame"),
        "visibility": visibility,
        "visibility_tier": visibility_tier,
        "x": None if visibility != "visible" else round(float(x), 2),
        "y": None if visibility != "visible" else round(float(y), 2),
        "end": view.image_end(x, y) if visibility == "visible" else None,
        "uncertain": bool(uncertain),
        "prefill": before,
        "source": "labeller",
        "by": by,
        "at": at or utc_now(),
    }
    _check_ball(label)
    label["changed"] = None if blind else _ball_changed(label, before)
    data["ball"] = [b for b in data["ball"] if b.get("sample") != sample_id] + [label]
    data["updated"] = label["at"]
    return label


def _event_changed(label: Mapping, before: Mapping | None, tolerance_s: float) -> bool:
    """Whether an event label differs from the tracker's candidate it came from."""
    if before is None:
        return True
    if not label.get("real", True):
        return True
    if abs(float(label["pts"]) - float(before["pts"])) > tolerance_s:
        return True
    if label["kind"] != before["kind"]:
        return True
    return any(
        label.get(name) != before.get(name)
        for name in ("hitter", "stroke", "result")
        if before.get(name) is not None and label.get(name) is not None
    )


def set_window_labels(
    data: dict,
    view: TrackerView,
    sample_id: str,
    *,
    events: Sequence[Mapping],
    point: Mapping | None,
    complete: bool,
    by: str,
    at: str | None = None,
) -> dict:
    """Records (or replaces) every label for one rally or gap window.

    Each event may name the tracker candidate it confirms or adjusts
    (`tracker_ref` for a hit, else `prefill_index` into the window's
    prefill list); `changed` is worked out against it, and the candidate
    is kept beside the label. A candidate the person rejected comes as
    `real: false` with what it `really` was.

    Args:
        data: The label file; changed in place.
        view: The tracker view, for the prefill.
        sample_id: The window sample.
        events: The event labels: `{"kind", "pts", "frame", "hitter",
            "stroke", "result", "uncertain", "real", "really",
            "tracker_ref" | "prefill_index"}`.
        point: The point label (`{"real", "start", "end", "server",
            "side", "host_won", "attempts", "uncertain", "note"}`), or
            None when not labelled.
        complete: Whether every event in the window is labelled - only
            complete windows count towards event recall.
        by: Who labelled it.
        at: ISO time; now when omitted.

    Returns:
        `{"events": [...], "point": ... or None, "window": ...}` as saved.

    Raises:
        LabelFileError: For an unknown sample or a malformed label.
    """
    sample = _sample(data, sample_id, ("rally", "gap"))
    stamp = at or utc_now()
    tracker = prefill(view, sample)
    candidates = tracker["events"]
    by_ref = {c.get("tracker_ref"): c for c in candidates if c.get("tracker_ref")}
    tolerance = 1.5 / max(view.fps, 1.0)
    saved_events = []
    for event in events:
        before = None
        if event.get("tracker_ref") in by_ref:
            before = by_ref[event["tracker_ref"]]
        elif event.get("prefill_index") is not None:
            index = int(event["prefill_index"])
            if not 0 <= index < len(candidates):
                raise LabelFileError(f"prefill_index {index} is not in this window.")
            before = candidates[index]
        label = {
            "sample": sample_id,
            "kind": event.get("kind"),
            "pts": float(event.get("pts")) if event.get("pts") is not None else None,
            "frame": event.get("frame"),
            "real": bool(event.get("real", True)),
            "really": event.get("really") if not event.get("real", True) else None,
            "hitter": event.get("hitter") if event.get("kind") == "hit" else None,
            "stroke": event.get("stroke") if event.get("kind") == "hit" else None,
            "result": event.get("result") if event.get("kind") in ("hit", "bounce") else None,
            "uncertain": bool(event.get("uncertain", False)),
            "prefill": before,
            "source": "labeller",
            "by": by,
            "at": stamp,
        }
        if event.get("end") is not None:  # optional: the court end it happened at
            label["end"] = event["end"]
        _check_event(label)
        label["changed"] = _event_changed(label, before, tolerance)
        saved_events.append(label)
    saved_point = None
    if point is not None:
        saved_point = {
            "sample": sample_id,
            "real": bool(point.get("real", True)),
            "start": point.get("start"),
            "end": point.get("end"),
            "server": point.get("server"),
            "side": point.get("side"),
            "host_won": point.get("host_won"),
            "attempts": point.get("attempts"),
            "uncertain": bool(point.get("uncertain", False)),
            "note": point.get("note"),
            "prefill": tracker["point"],
            "source": "labeller",
            "by": by,
            "at": stamp,
        }
        _check_point(saved_point)
        before = tracker["point"]
        saved_point["changed"] = (
            before is None
            or any(
                saved_point.get(name) != before.get(name)
                for name in ("real", "server", "side", "host_won", "attempts")
            )
            or any(
                saved_point.get(name) is not None
                and abs(float(saved_point[name]) - float(before[name])) > tolerance
                for name in ("start", "end")
            )
        )
    window = {"sample": sample_id, "complete": bool(complete), "by": by, "at": stamp}
    data["events"] = [e for e in data["events"] if e.get("sample") != sample_id] + saved_events
    data["points"] = [p for p in data["points"] if p.get("sample") != sample_id]
    if saved_point is not None:
        data["points"].append(saved_point)
    data["windows"] = [w for w in data["windows"] if w.get("sample") != sample_id] + [window]
    data["updated"] = stamp
    return {"events": saved_events, "point": saved_point, "window": window}


def progress(data: Mapping) -> dict:
    """How far labelling has got.

    Args:
        data: The label file.

    Returns:
        Per kind, samples and how many are labelled; plus how many labels
        were changed from the prefill and how many came from corrections.
    """
    done = {b["sample"] for b in data["ball"]} | {w["sample"] for w in data["windows"]}
    out: dict = {}
    for sample in data["samples"]:
        entry = out.setdefault(sample["kind"], {"samples": 0, "labelled": 0})
        entry["samples"] += 1
        entry["labelled"] += sample["id"] in done
    labels = [*data["ball"], *data["events"], *data["points"]]
    out["changed_from_tracker"] = sum(bool(label.get("changed")) for label in labels)
    out["labels"] = len(labels)
    out["from_corrections"] = sum(label.get("source") == "correction" for label in labels)
    return out


# --------------------------------------------------------------------------
# Corrections made in review are labels too
# --------------------------------------------------------------------------


def labels_from_corrections(record) -> list[dict]:
    """Turns a tracked match's review corrections into event labels.

    The latest state of each corrected shot becomes one label: an edited
    or added shot is a hit (with its hitter, stroke and result), a shot
    deleted as a bounce is a rejected hit that was really a bounce, and
    one deleted as no event is a rejected hit. The tracker's own values
    are kept as the prefill. These labels are not *complete* windows: a
    reviewer fixes what they noticed, so they score hitter, stroke,
    result, timing and false hits - never recall.

    Args:
        record: A staged tracked match.

    Returns:
        Event labels, `source: "correction"`, in time order.
    """
    tracking = record.tracking or {}
    block = tracking.get("corrections") or {}
    names = tracking.get("settings") or {}
    side = {names.get("host_name"): "host", names.get("guest_name"): "guest"}
    latest: dict[str, dict] = {}
    for entry in block.get("history") or []:
        latest[entry["shot"]] = entry
    out = []
    for ident, entry in latest.items():
        state = (block.get("shots") or {}).get(ident)
        original = next(
            (
                row
                for row in tracking.get("shots") or []
                if corrections_module.shot_id(row["point_number"], row["shot_number"]) == ident
            ),
            None,
        )
        before = None
        if original is not None:
            result = (original.get("result") or "").lower() or None
            before = {
                "kind": "hit",
                "pts": original.get("video_time"),
                "hitter": side.get(original.get("player")),
                "stroke": original.get("stroke") if original.get("stroke") in STROKES else None,
                "result": result if result in RESULTS else None,
                "tracker_ref": ident,
            }
        if state is None:
            continue  # reverted: the tracker's shot stands, and no claim was made about it
        common = {
            "sample": None,
            "point_number": entry["point_number"],
            "frame": None,
            "uncertain": False,
            "prefill": before,
            "source": "correction",
            "correction": {"shot": ident, "seq": entry["seq"]},
            "by": entry["by"],
            "at": entry["at"],
            "changed": True,
        }
        if state["op"] == "delete":
            out.append(
                {
                    **common,
                    "kind": "hit",
                    "pts": float(original["video_time"]),
                    "real": False,
                    "really": "bounce" if state.get("kind") == "bounce" else "none",
                    "hitter": None,
                    "stroke": None,
                    "result": None,
                }
            )
            continue
        row = {**(original or {}), **(state.get("values") or {})}
        result = (row.get("result") or "").lower() or None
        stroke = row.get("stroke")
        out.append(
            {
                **common,
                "kind": "hit",
                "pts": float(row["video_time"]),
                "real": True,
                "really": None,
                "hitter": side.get(row.get("player")),
                "stroke": None if stroke in (None, "Unclear") else stroke,
                "result": result if result in RESULTS else None,
                "changed": before is None
                or any(
                    row.get(name) != original.get(name)
                    for name in ("video_time", "player", "stroke", "result")
                ),
            }
        )
    return sorted(out, key=lambda label: label["pts"])


def merge_correction_labels(data: dict, record) -> int:
    """Replaces a label file's correction labels with the match's current ones.

    Args:
        data: The label file; changed in place.
        record: The staged match.

    Returns:
        How many correction labels it now holds.
    """
    fresh = labels_from_corrections(record)
    for label in fresh:
        _check_event(label)
    data["events"] = [e for e in data["events"] if e.get("source") != "correction"] + fresh
    if fresh:
        data["updated"] = max(label["at"] for label in fresh)
    return len(fresh)


# --------------------------------------------------------------------------
# Splits: whole matches, never frames
# --------------------------------------------------------------------------


def manifest_path(config: BenchmarkConfig) -> Path:
    """The split manifest beside the label files."""
    return Path(config.labels_dir) / "splits.json"


def read_manifest(config: BenchmarkConfig) -> dict:
    """Reads the split manifest, or an empty one when there is none yet.

    An absent manifest reads as empty on purpose: the labelling tool and
    `assign_split` start one. A training export never uses this reading -
    it goes through `check_export_split`, which refuses an absent
    manifest (`require_manifest`).

    Args:
        config: The benchmark settings.

    Returns:
        `{"format", "rule", "matches": {video sha256 or key: {"split",
        "match", "label_file"}}}`.

    Raises:
        LabelFileError: If the file exists but cannot be read, is not JSON,
            or is not a manifest.
    """
    path = manifest_path(config)
    if not path.exists():
        return {
            "format": MANIFEST_FORMAT,
            "rule": "One split per whole match (never per frame): adjacent frames leak.",
            "matches": {},
        }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise LabelFileError(
            f"The split manifest {path} could not be read ({error}); fix or restore it."
        ) from error
    if not isinstance(data, dict) or data.get("format") != MANIFEST_FORMAT:
        raise LabelFileError(f"{path.name} is not a benchmark split manifest.")
    if not isinstance(data.get("matches"), dict):
        raise LabelFileError(f"The split manifest {path} has no 'matches' object.")
    return data


def _register_hint(config: BenchmarkConfig, split: str) -> str:
    """How to register a recording's split, for a refusal message."""
    return (
        f"Register the recording deliberately first: python scripts/register_split.py "
        f"<video> --split {split} --name <label> --labels-dir \"{config.labels_dir}\" "
        "(a test recording is never registered as train). Nothing was exported."
    )


def require_manifest(config: BenchmarkConfig, split: str) -> dict:
    """The split manifest, for a training export: absent means refuse.

    Args:
        config: The benchmark settings.
        split: The split being exported (named in the message).

    Returns:
        The manifest.

    Raises:
        LabelFileError: If there is no manifest, or it is unreadable or
            malformed. Never an empty one: "no manifest" must not read as
            "no match is held out".
    """
    path = manifest_path(config)
    if not path.is_file():
        raise LabelFileError(
            f"No split manifest at {path}, so it cannot be checked that this recording is not "
            "held out for testing. Point --labels-dir at the folder that holds the real "
            "splits.json. " + _register_hint(config, split)
        )
    return read_manifest(config)


def _write_manifest(config: BenchmarkConfig, manifest: Mapping) -> Path:
    """Writes the split manifest atomically (temp file, then replace).

    Args:
        config: The benchmark settings.
        manifest: The whole manifest.

    Returns:
        The manifest's path.
    """
    path = manifest_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)
    return path


def split_keys(record, checksum: str | None = None) -> list[str]:
    """Every manifest key a match may be recorded under, most specific first.

    A match is recorded by its video's SHA-256 when that was known, else by
    its staged file's stem (`match_key`). Looking under only one of them
    would miss a match recorded by the other - a recording registered
    before tracking (`register_video`) has no staged file yet, and a match
    staged without a checksum has no SHA-256 - and could then record a
    test match a second time, as train.

    Args:
        record: The staged match.
        checksum: The video's SHA-256 when the caller hashed the file
            itself because the record has none. Looked up as well when the
            record has one.

    Returns:
        The distinct keys: the record's checksum, the given checksum, the
        match key, in that order.
    """
    video = (getattr(record, "tracking", None) or {}).get("video") or {}
    out: list[str] = []
    for key in (video.get("checksum"), checksum, match_key(record)):
        if key and key not in out:
            out.append(key)
    return out


def lookup_split(
    config: BenchmarkConfig, record, *, checksum: str | None = None
) -> tuple[str, dict] | None:
    """The split a match is already recorded in, read-only.

    Args:
        config: The benchmark settings.
        record: The staged match.
        checksum: The video's SHA-256 when the record has none (see
            `split_keys`).

    Returns:
        `(key, entry)` for the recorded entry, or None when the match is
        not in the manifest under any of its keys.

    Raises:
        LabelFileError: If the manifest is malformed, or the match is
            recorded under two keys in different splits (fail closed: which
            one is right is the owner's call).
    """
    matches = read_manifest(config)["matches"]
    found = [(key, matches[key]) for key in split_keys(record, checksum) if key in matches]
    if not found:
        return None
    if len({entry.get("split") for _, entry in found}) > 1:
        where = ", ".join(f"{key[:16]} -> {entry.get('split')}" for key, entry in found)
        raise LabelFileError(
            f"This match is recorded in more than one split ({where}); fix the split manifest "
            f"{manifest_path(config)} by hand before exporting or labelling it."
        )
    return found[0]


def export_checksum(record, checksum: str | None = None) -> str:
    """The one SHA-256 identifying the recording a training export reads.

    Args:
        record: The staged match.
        checksum: The video's SHA-256 when the caller hashed it.

    Returns:
        The SHA-256.

    Raises:
        LabelFileError: When none is known, or the record and the caller
            name two different recordings.
    """
    video = (getattr(record, "tracking", None) or {}).get("video") or {}
    known = {value for value in (video.get("checksum"), checksum) if is_sha256(value)}
    if len(known) > 1:
        raise LabelFileError(
            f"The staged record and the video name two different recordings "
            f"({', '.join(sorted(v[:16] + '...' for v in known))}); nothing was exported."
        )
    if not known:
        raise LabelFileError(
            f"{match_key(record)} carries no SHA-256 of its video and the video could not be "
            "hashed, so which recording it is cannot be checked against the split manifest; "
            "give the recording with --video. Nothing was exported."
        )
    return known.pop()


def check_export_split(
    config: BenchmarkConfig, record, requested: str, *, checksum: str | None = None
) -> str:
    """Refuses a training export unless the recording is registered in that split.

    It fails closed. The export goes ahead only when the split manifest
    exists and reads, the recording's video SHA-256 is known, that SHA-256
    is listed in the manifest, and it is listed in the split asked for.
    Everything else is a refusal: no manifest (which must never read as
    "nothing is held out"), an unreadable one, a recording not listed, a
    recording listed only by its staged file's name (names collide: 08-18
    part 2's labels share part 1's stem), and a name this recording shares
    with another recording's entry.

    Above all, a match recorded as **test** is never exported for train or
    val - not its human labels, not its corrections, and not the tracker's
    pseudo-labels from its footage, which are held-out frames all the
    same. A match recorded in train or val is likewise exported only for
    that split (a match never moves between splits). Nothing here records
    anything: registering a recording is a deliberate act
    (`register_video`, `scripts/register_split.py`), and there is no
    override - releasing a test match for training would be a separate,
    explicit decision by the owner, made in the manifest itself.

    Args:
        config: The benchmark settings.
        record: The staged match.
        requested: The split being exported.
        checksum: The video's SHA-256 when the record has none.

    Returns:
        The recorded split (always `requested`).

    Raises:
        LabelFileError: For an unknown split, a missing or malformed
            manifest, an unidentified or unregistered recording, an
            ambiguous name, a contradiction with the manifest, or a
            conflicting manifest.
    """
    if requested not in SPLITS:
        raise LabelFileError(f"split must be one of {SPLITS}, not {requested!r}.")
    matches = require_manifest(config, requested)["matches"]
    # Looked up under every key first (record's checksum, the caller's,
    # the staged name), so a test match gets the test-set refusal even
    # when it cannot be identified by SHA-256.
    found = lookup_split(config, record, checksum=checksum)
    if found is not None and found[1].get("split") == "test" and requested != "test":
        _refuse_split(record, found, requested)
    sha = export_checksum(record, checksum)
    if sha not in matches:
        if found is not None:
            raise LabelFileError(
                f"Recording {sha[:16]}... is in the split manifest {manifest_path(config)} "
                f"only by its staged file's name ({found[0]!r}), and names are not unique. "
                + _register_hint(config, found[1].get("split") or requested)
            )
        raise LabelFileError(
            f"Recording {sha[:16]}... ({match_key(record)}) is not in the split manifest "
            f"{manifest_path(config)}, so it is not known to be outside the test set. "
            + _register_hint(config, requested)
        )
    key = match_key(record)
    label_file = label_path(config, record).name
    others = [
        (other, entry)
        for other, entry in matches.items()
        if other != sha
        and is_sha256(other)
        and isinstance(entry, Mapping)
        and (entry.get("match") == key or entry.get("label_file") == label_file)
    ]
    if others:
        where = ", ".join(
            f"{other[:16]}... ({entry.get('split')}, {entry.get('match')!r})"
            for other, entry in others
        )
        raise LabelFileError(
            f"The name {key!r} is ambiguous: the split manifest {manifest_path(config)} also "
            f"gives it to another recording ({where}). Rename the staged file or fix the "
            "manifest by hand; nothing was exported."
        )
    found = (sha, matches[sha])
    if found[1].get("split") != requested:
        _refuse_split(record, found, requested)
    return requested


def _refuse_split(record, found: tuple[str, Mapping], requested: str) -> None:
    """Raises the refusal for a recording recorded in another split.

    Args:
        record: The staged match.
        found: `(key, entry)` from the manifest.
        requested: The split asked for.

    Raises:
        LabelFileError: Always.
    """
    key, entry = found
    recorded = entry.get("split")
    why = (
        "its footage is held out for testing, and exporting any of it - human labels, "
        "corrections or tracker pseudo-labels - for training leaks the test set"
        if recorded == "test"
        else "a match never moves between splits"
    )
    raise LabelFileError(
        f"Match {entry.get('match') or match_key(record)!r} (split manifest key "
        f"{key[:16]}...) is recorded in the {recorded} split, so it cannot be exported "
        f"for {requested}: {why}."
    )


def check_label_file_recording(data: Mapping, checksum: str | None) -> None:
    """Refuses a label file that is not about the recording being exported.

    Label files are named after a staged file's stem, and stems collide
    (08-18 part 2's blind labels carry part 1's stem), so the file's own
    record of its video's SHA-256 is what says whose labels they are.

    Args:
        data: The label file.
        checksum: The exported recording's SHA-256.

    Raises:
        LabelFileError: When the file names no SHA-256, names another
            recording, or the exported recording's SHA-256 is unknown.
    """
    if not is_sha256(checksum):
        raise LabelFileError(
            "The exported recording has no SHA-256, so a label file cannot be matched to it; "
            "nothing was exported."
        )
    match = data.get("match") if isinstance(data.get("match"), Mapping) else {}
    video = match.get("video") if isinstance(match.get("video"), Mapping) else {}
    labelled = video.get("sha256")
    if not is_sha256(labelled):
        raise LabelFileError(
            "The label file does not say which recording it labels (no match.video.sha256), "
            "so it cannot be shown to belong to this one; nothing was exported."
        )
    if labelled != checksum:
        raise LabelFileError(
            f"The label file is for another recording ({labelled[:16]}..., "
            f"{match.get('key')!r}), not this one ({checksum[:16]}...); nothing was exported."
        )


def check_label_file_split(config: BenchmarkConfig, data: Mapping, requested: str) -> str:
    """Refuses a label file for training unless its recording is registered in that split.

    The label file's own `split` field and its name are not trusted: the
    split comes from the manifest, looked up by the SHA-256 of the
    recording the file says it labels. A file that names no recording (an
    older one) is refused here, though the labelling tool still opens it.

    Args:
        config: The benchmark settings (the manifest's folder).
        data: The label file.
        requested: The split being exported or trained.

    Returns:
        The recording's SHA-256.

    Raises:
        LabelFileError: For an unknown split, a missing or malformed
            manifest, a file naming no recording, a recording not
            registered, or one registered in another split.
    """
    sha = label_recording(data)
    if sha is None:
        raise LabelFileError(
            "The label file does not say which recording it labels (no match.video.sha256), "
            "so its split cannot be looked up in the manifest; it is never used for training. "
            "Nothing was exported."
        )
    check_recording_split(config, sha, requested, what="The label file")
    return sha


def check_recording_split(
    config: BenchmarkConfig, checksum: str | None, requested: str, *, what: str
) -> dict:
    """Refuses a training input unless its recording is registered in that split.

    For inputs that are not a staged match (a tracking run's checkpoint
    folder, say): the recording is known only by its SHA-256, which must
    be a key of the manifest, in the split asked for. Fails closed like
    `check_export_split`.

    Args:
        config: The benchmark settings (the manifest's folder).
        checksum: The recording's SHA-256, or None when it is unknown.
        requested: The split being trained or exported.
        what: What is being refused, for the message (e.g. "Stroke training").

    Returns:
        The recording's manifest entry.

    Raises:
        LabelFileError: For an unknown split, a missing or malformed
            manifest, an unknown or unregistered recording, or one
            registered in another split.
    """
    if requested not in SPLITS:
        raise LabelFileError(f"split must be one of {SPLITS}, not {requested!r}.")
    matches = require_manifest(config, requested)["matches"]
    if not is_sha256(checksum):
        raise LabelFileError(
            f"{what}: the recording's SHA-256 is not known, so it cannot be checked against "
            f"the split manifest {manifest_path(config)}; refused."
        )
    entry = matches.get(checksum)
    if not isinstance(entry, Mapping):
        raise LabelFileError(
            f"{what}: recording {checksum[:16]}... is not in the split manifest "
            f"{manifest_path(config)}, so it is not known to be outside the test set. "
            + _register_hint(config, requested).replace("Nothing was exported.", "Refused.")
        )
    if entry.get("split") != requested:
        reason = (
            "it is held out for testing, and training on it leaks the test set"
            if entry.get("split") == "test"
            else "a match never moves between splits"
        )
        raise LabelFileError(
            f"{what}: recording {checksum[:16]}... ({entry.get('match')!r}) is in the "
            f"{entry.get('split')} split, not {requested}: {reason}. Refused."
        )
    return dict(entry)


def assign_split(
    config: BenchmarkConfig,
    record,
    requested: str | None = None,
    *,
    checksum: str | None = None,
) -> str:
    """The split a match belongs to, recorded once and then kept.

    A match already in the manifest - under its video's SHA-256 or its
    match key, whichever it was recorded by (`split_keys`) - keeps its
    split: moving a labelled match between splits after a model has been
    tuned on it is how test data leaks. Asking for a different split than
    the recorded one is an error, so a recording registered as test before
    it was tracked (`register_video`) is never quietly recorded again as
    train under another key.

    Args:
        config: The benchmark settings.
        record: The staged match.
        requested: The split asked for; `config.default_split` when None.
        checksum: The video's SHA-256 when the record has none.

    Returns:
        The match's split.

    Raises:
        LabelFileError: For an unknown split, one that contradicts the
            manifest, or a conflicting manifest.
    """
    found = lookup_split(config, record, checksum=checksum)
    if found is not None:
        known = found[1]
        if requested is not None and requested != known["split"]:
            raise LabelFileError(
                f"This match is already in the {known['split']} split; a match never moves "
                "between splits."
            )
        return known["split"]
    split = requested or config.default_split
    if split not in SPLITS:
        raise LabelFileError(f"split must be one of {SPLITS}, not {split!r}.")
    manifest = read_manifest(config)
    manifest["matches"][split_keys(record, checksum)[0]] = {
        "split": split,
        "match": match_key(record),
        "label_file": label_path(config, record).name,
    }
    _write_manifest(config, manifest)
    return split


def is_sha256(value) -> bool:
    """Whether a value is a lowercase hex SHA-256 digest.

    Args:
        value: Anything.

    Returns:
        True for a 64-character lowercase hex string.
    """
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def register_video(
    config: BenchmarkConfig,
    checksum: str,
    split: str,
    name: str,
    *,
    video_name: str | None = None,
    registered_on: str | None = None,
    dry_run: bool = False,
) -> tuple[dict, bool]:
    """Records a recording's split by its SHA-256, before it is tracked.

    Registering a held-out match before anything is made from it is what
    keeps it held out: `assign_split` and `check_export_split` look under
    the video's SHA-256 too, so the tracked match is found in this split
    later whatever its staged file is called. Same rule as `assign_split`:
    an entry is never changed.

    Args:
        config: The benchmark settings (the manifest's folder).
        checksum: The recording's SHA-256, from
            `tracking.video.file_checksum` (the tracker's own).
        split: "train", "val" or "test".
        name: A human label for the match, kept as the entry's `match`.
        video_name: The file's name, kept for the reader.
        registered_on: ISO time; now when omitted.
        dry_run: Return the entry without writing anything.

    Returns:
        `(entry, written)`: the manifest entry for the recording, and
        whether this call wrote it (False when it was already there in the
        same split, and on a dry run).

    Raises:
        LabelFileError: For a malformed checksum, an unknown split, an
            empty name, or a recording already recorded in another split.
    """
    if not is_sha256(checksum):
        raise LabelFileError("checksum must be a lowercase hex SHA-256 (64 characters).")
    if split not in SPLITS:
        raise LabelFileError(f"split must be one of {SPLITS}, not {split!r}.")
    if not str(name).strip():
        raise LabelFileError("A registered match needs a name.")
    manifest = read_manifest(config)
    known = manifest["matches"].get(checksum)
    if known is not None:
        if known.get("split") != split:
            raise LabelFileError(
                f"This recording is already in the {known.get('split')} split (as "
                f"{known.get('match')!r}); a match never moves between splits."
            )
        return dict(known), False
    entry = {
        "split": split,
        "match": str(name).strip(),
        "label_file": None,
        "registered": {
            "by": "register_split",
            "on": registered_on or utc_now(),
            "video_name": video_name,
        },
    }
    if dry_run:
        return entry, False
    manifest["matches"][checksum] = entry
    _write_manifest(config, manifest)
    return entry, True


# --------------------------------------------------------------------------
# Feeding other consumers
# --------------------------------------------------------------------------


def to_footage_labels(data: Mapping) -> dict:
    """Point labels in `evaluate.compare_footage`'s format.

    Args:
        data: The label file.

    Returns:
        `{"points": [...]}`, one entry per point label (a gap window
        labelled with no point is a stretch with no point: `real` false).
    """
    points = []
    windows = {s["id"]: s for s in data["samples"]}
    for label in data["points"]:
        sample = windows.get(label.get("sample"), {})
        real = bool(label.get("real", True))
        points.append(
            {
                "start": float(label["start"] if real else sample.get("start")),
                "end": float(label["end"] if real else sample.get("end")),
                "real": real,
                "server": label.get("server"),
                "host_won": label.get("host_won"),
                "side": label.get("side"),
                "attempts": label.get("attempts"),
                "uncertain": bool(label.get("uncertain")),
                "note": label.get("note"),
            }
        )
    return {"points": points}


def ball_training_rows(data: Mapping, record, *, split: str) -> list[dataset.LabelRow]:
    """A person's ball labels as training rows that outrank the tracker's.

    Each becomes a `dataset.LabelRow` with `label_source` "human" in the
    clip of the tracked point it falls in (the same clip names as
    `dataset.clips_from_record`, so `dataset.apply_corrections` replaces
    the tracker's row for that frame), or a clip of its own. A "not
    visible" label is a real negative (visibility 0) - unless its tier is
    "hidden" (the ball is there but cannot be placed): that one is
    visibility -1, nothing known, so an occluded ball never teaches a model
    that the ball is absent, while still replacing the tracker's own row
    for the frame. Uncertain labels are left out of training.

    Args:
        data: The label file.
        record: The staged match it labels.
        split: The split being exported.

    Returns:
        The rows, in time order.

    Raises:
        LabelFileError: If the match's labels are in the test split and a
            training split is asked for - that is how test data leaks -
            or a ball label has no frame number.
    """
    if data["split"] == "test" and split != "test":
        raise LabelFileError(
            "These labels are the match's benchmark (test split); exporting them for "
            f"{split} would train on the test set."
        )
    clips = dataset.clips_from_record(record)
    rows = []
    for label in data["ball"]:
        if label.get("uncertain"):
            continue
        if label.get("frame") is None:
            raise LabelFileError(
                f"Ball label {label['sample']} has no frame number; it cannot be matched to "
                "an image."
            )
        pts = float(label["pts"])
        clip = next((c for c in clips if c.start <= pts <= c.end), None)
        name = clip.name if clip else f"h{label['sample']}"
        visible = label["visibility"] == "visible"
        rows.append(
            dataset.LabelRow(
                clip=name,
                frame=int(label["frame"]),
                pts=pts,
                file=f"frames/{name}/{int(label['frame']):07d}.jpg",
                visibility=1 if visible else (-1 if is_hidden(label) else 0),
                x=label["x"] if visible else None,
                y=label["y"] if visible else None,
                label_source=dataset.HUMAN,
                confidence=None,
                point_number=clip.point_number if clip else -1,
                confirmed_point=bool(clip and clip.confirmed),
                split=split,
            )
        )
    return sorted(rows, key=lambda row: row.pts)


# --------------------------------------------------------------------------
# Interchange formats
# --------------------------------------------------------------------------

_BH_STROKES = {
    "Serve": "serve",
    "Forehand": "FH",
    "Backhand": "BH",
    "Forehand Volley": "volley",
    "Backhand Volley": "volley",
    "Overhead": "smash",
}


def tracknet_csv(data: Mapping, *, include_uncertain: bool = False) -> str:
    """Ball labels as TrackNet-style CSV, the common interchange for ball datasets.

    Columns `Frame,Visibility,X,Y` (visibility 1 seen, 0 a person said not
    in the frame; X/Y full-frame pixels, empty when not visible), one row
    per labelled frame in frame order. Only labels with a frame number are
    written. A ball labelled hidden (tier "hidden": there, but cannot be
    placed) is left out, since the format has no "unknown" and 0 would
    mark an occluded ball as absent.

    Args:
        data: The label file.
        include_uncertain: Also write labels marked uncertain.

    Returns:
        The CSV text.
    """
    lines = ["Frame,Visibility,X,Y"]
    labels = [
        b
        for b in data["ball"]
        if b.get("frame") is not None
        and not is_hidden(b)
        and (include_uncertain or not b.get("uncertain"))
    ]
    for label in sorted(labels, key=lambda b: int(b["frame"])):
        if label["visibility"] == "visible":
            lines.append(f"{int(label['frame'])},1,{label['x']:.2f},{label['y']:.2f}")
        else:
            lines.append(f"{int(label['frame'])},0,,")
    return "\n".join(lines) + "\n"


def end_of(view: TrackerView, side: str | None, pts: float) -> str | None:
    """The end ("near"/"far") a player stood at around a moment, from the tracker's rows.

    Args:
        view: The tracker view.
        side: "host" or "guest".
        pts: The moment.

    Returns:
        The hit side of that player's tracker shot nearest in time (within
        30 s), or None.
    """
    name = view.name_of(side)
    near = [
        r
        for r in view.rows
        if r.player == name and r.video_time is not None and r.hit_side in ("near", "far")
    ]
    if not near:
        return None
    best = min(near, key=lambda r: abs(r.video_time - pts))
    return best.hit_side if abs(best.video_time - pts) <= 30.0 else None


def to_bounce_hit_gt(data: Mapping, view: TrackerView) -> list[dict]:
    """Complete windows as the public tennis bounce/hit benchmark's ground-truth sidecars.

    That benchmark (github.com/David-dsv/tennis-bounce-hit-benchmark, data
    CC BY 4.0) stores `{"video", "fps", "n_frames", "width", "height",
    "frame_offset", "annotator", "created", "policy_version", "notes",
    "events": [{"frame", "label": "H"|"B", "tag", "player", "stroke"}]}`
    per clip, with `frame` 0-based in the clip. Writing ours the same way
    lets one scorer read both. Net contacts have no label there and are
    left out (counted in `notes`); rejected tracker candidates are not
    events. A hit's `player` is the end the hitter stood at.

    Args:
        data: The label file.
        view: The tracker view, for frame rate and ends.

    Returns:
        One sidecar per complete window, in time order.
    """
    samples = {s["id"]: s for s in data["samples"]}
    out = []
    complete = [w["sample"] for w in data["windows"] if w.get("complete")]
    for sample_id in sorted(complete, key=lambda s: samples[s]["start"]):
        sample = samples[sample_id]
        offset = int(round((float(sample["start"]) - view.start_time) * view.fps))
        n_frames = int(round((float(sample["end"]) - float(sample["start"])) * view.fps)) + 1
        events, nets = [], 0
        for label in data["events"]:
            if label.get("sample") != sample_id or not label.get("real", True):
                continue
            if label["kind"] == "net":
                nets += 1
                continue
            frame = int(round((float(label["pts"]) - view.start_time) * view.fps)) - offset
            entry = {"frame": frame, "label": "H" if label["kind"] == "hit" else "B"}
            if label["kind"] == "hit":
                stroke = _BH_STROKES.get(label.get("stroke") or "")
                entry.update(
                    tag="serve" if stroke == "serve" else None,
                    player=end_of(view, label.get("hitter"), float(label["pts"])),
                    stroke=stroke,
                )
            else:
                entry["tag"] = "out" if label.get("result") == "out" else None
            events.append(entry)
        out.append(
            {
                "video": data["match"]["video"].get("name"),
                "fps": view.fps,
                "n_frames": n_frames,
                "width": view.image_size[0],
                "height": view.image_size[1],
                "frame_offset": offset,
                "annotator": "",
                "created": data["updated"],
                "policy_version": 1,
                "notes": f"rally-ai sample {sample_id}; {nets} net contact(s) not exported",
                "events": sorted(events, key=lambda e: e["frame"]),
            }
        )
    return out
