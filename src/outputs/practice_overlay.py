"""A skeleton overlay for a tracked wall-practice session.

`render_practice_overlay(session, video, out)` draws, over the original
recording:

* the player's body as joints and limbs (17 COCO keypoints from the pinned
  pose model, run only on the player's crop);
* the ball - its recent path and where it is now - and a mark at each hit
  with the stroke the session recorded;
* a small running panel: hits so far, forehand / backhand counts (and the
  hits whose side was not told), and the current rally's length;
* a legend and the frame's own PTS.

**Efficiency.** Pose runs only on frames that are rendered, every
`pose_stride`-th of them, and only on the player's box as the session
tracked it (`session["tracks"]`, written by `track_practice.py`) - never on
the whole frame and never on stretches that are skipped. By default only
the rallies (plus a short pad) are rendered, with a title card between
them. Frames are decoded straight at the output size. The output is encoded
in MPEG-TS segments and joined by stream copy (`media.concat`).

**Nothing is invented.** A keypoint the model found in a frame is drawn
solid; a keypoint between two pose frames is interpolated linearly, drawn
dashed, and only when both pose frames found it and they are at most
`max_pose_gap_seconds` apart; a keypoint below the confidence floor is not
drawn, and a limb needs both its ends. A frame with no tracked player box
gets no skeleton, and neither does a frame where the model found nobody.

**What is never shown.** Practice mode measures no ball speed (positions
are image-space), so none is computed or drawn. Strokes are shown exactly
as the session recorded them; an unknown one is shown as unknown.

The clock is the video's own PTS, as everywhere in the tracker outputs:
output frame k of a stretch shows the source frame on screen at
`start + k / fps` (`render.paced`), and everything drawn on it is looked up
at that frame's own timestamp.
"""

from __future__ import annotations

import bisect
import json
import logging
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from tracking.practice.positions import IMAGE_SPACE, positions_statement

from . import media
from .overlay import _dashed, _panel, _text, marker, styled, text_size
from .render import even_size, output_ticks, paced, render_title_segment
from .timeline import Value

logger = logging.getLogger(__name__)

MANIFEST_SCHEMA = "rally-ai/render-manifest"
MANIFEST_VERSION = "1.0.0"
KIND = "practice_overlay"

# COCO keypoints: 0 nose, 1-2 eyes, 3-4 ears, 5-6 shoulders, 7-8 elbows,
# 9-10 wrists, 11-12 hips, 13-14 knees, 15-16 ankles; left before right.
KEYPOINTS = 17
LIMBS: tuple[tuple[int, int], ...] = (
    (5, 7), (7, 9), (11, 13), (13, 15),  # left arm, left leg
    (6, 8), (8, 10), (12, 14), (14, 16),  # right arm, right leg
    (5, 6), (11, 12), (5, 11), (6, 12),  # trunk
    (0, 1), (0, 2), (1, 3), (2, 4),  # head
)  # fmt: skip
_LEFT = frozenset({1, 3, 5, 7, 9, 11, 13, 15})
_RIGHT = frozenset({2, 4, 6, 8, 10, 12, 14, 16})

UNKNOWN_STROKES = ("unknown", "Unclear")
_HIT_RGB = (255, 120, 110)


class PracticeOverlayError(ValueError):
    """A practice overlay cannot be made as asked; the message says why."""


@dataclass(frozen=True)
class PracticeOverlayConfig:
    """What to render and how.

    Attributes:
        start: First moment, video PTS seconds; the session's range when None.
        end: Last moment; the session's range when None.
        longest_rallies: Render only the N longest rallies (by hits) instead
            of a time range. Not combined with `start`/`end`.
        rallies_only: Render only rallies (each padded by `pad_seconds`)
            within the range, skipping the stretches between them. False
            renders the whole range as one stretch.
        pad_seconds: Footage kept before a rally's first hit and after its
            end.
        merge_gap_seconds: Padded rallies closer than this are rendered as
            one stretch rather than cut apart.
        title_seconds: A title card before each stretch of rallies; 0 for a
            plain cut. Never used when `rallies_only` is False.
        pose_stride: Run pose on every n-th rendered frame; keypoints in
            between are interpolated.
        max_pose_gap_seconds: Keypoints are never interpolated between two
            pose frames further apart than this.
        output_height: Output height in pixels; a smaller source is never
            upscaled.
        min_keypoint_confidence: Keypoints below this are not drawn.
        min_box_height_px: A player box shorter than this (at output size)
            is too small to pose.
        output_fps: The output's constant frame rate.
        trail_seconds: How much of the ball's recent path is drawn.
        hit_mark_seconds: How long a hit's mark and stroke label stay.
        x264_preset: libx264 preset.
        crf: Quality factor.
        audio_bitrate: AAC bitrate for the recording's sound.
        text_scale: Base text scale at 1080 rows; scaled with frame height.
        panel_alpha: Opacity of the dark panels text sits on.
        ball_rgb: The ball's colour.
        left_rgb: The body's left side.
        right_rgb: The body's right side.
        centre_rgb: Head and trunk lines.
    """

    start: float | None = None
    end: float | None = None
    longest_rallies: int | None = None
    rallies_only: bool = True
    pad_seconds: float = 1.0
    merge_gap_seconds: float = 2.0
    title_seconds: float = 1.0
    pose_stride: int = 2
    max_pose_gap_seconds: float = 0.25
    output_height: int = 720
    min_keypoint_confidence: float = 0.3
    min_box_height_px: int = 40
    output_fps: float = 30.0
    trail_seconds: float = 0.5
    hit_mark_seconds: float = 0.8
    x264_preset: str = "veryfast"
    crf: int = 23
    audio_bitrate: str = "128k"
    text_scale: float = 0.8
    panel_alpha: float = 0.62
    ball_rgb: tuple[int, int, int] = (240, 255, 120)
    left_rgb: tuple[int, int, int] = (255, 176, 59)
    right_rgb: tuple[int, int, int] = (90, 200, 255)
    centre_rgb: tuple[int, int, int] = (235, 235, 235)

    def __post_init__(self) -> None:
        """Checks the settings make sense.

        Raises:
            ValueError: On an impossible combination or value.
        """
        if self.longest_rallies is not None and (self.start is not None or self.end is not None):
            raise ValueError("Give a time range or a number of longest rallies, not both.")
        if self.longest_rallies is not None and self.longest_rallies < 1:
            raise ValueError("longest_rallies must be at least 1.")
        if self.pose_stride < 1:
            raise ValueError("pose_stride must be at least 1.")
        if self.output_height < 16:
            raise ValueError("output_height must be at least 16 pixels.")
        if self.output_fps <= 0:
            raise ValueError("output_fps must be positive.")
        if self.start is not None and self.end is not None and self.end <= self.start:
            raise ValueError("end must be after start.")


@dataclass(frozen=True)
class PlannedSegment:
    """One stretch of the recording to render.

    Attributes:
        start: First moment, PTS seconds.
        end: Last moment.
        rallies: Indexes of the rallies it shows.
        title: The title card's lines; empty for none.
    """

    start: float
    end: float
    rallies: tuple[int, ...] = ()
    title: tuple[str, ...] = ()


@dataclass
class PracticeRenderProgress:
    """How far a render has got.

    Attributes:
        stage: "planning", "pose", "title", "rendering", "joining",
            "verifying" or "done".
        fraction: Share of all output frames written, 0 to 1.
        message: One line for a person.
    """

    stage: str
    fraction: float = 0.0
    message: str = ""


def format_progress(progress: PracticeRenderProgress) -> str:
    """One `[stage NN%] message` line, as `track_practice.py` prints them.

    Args:
        progress: The report.

    Returns:
        The line.
    """
    return f"[{progress.stage} {progress.fraction:.0%}] {progress.message}".rstrip()


@dataclass(frozen=True)
class PoseFrame:
    """The pose model's answer for one frame.

    Attributes:
        pts: The frame's timestamp.
        keypoints: (17, 2) output-frame pixels.
        confidence: (17,) 0 to 1.
    """

    pts: float
    keypoints: np.ndarray
    confidence: np.ndarray


@dataclass(frozen=True)
class Skeleton:
    """The keypoints to draw on one frame.

    Attributes:
        points: (17, 2) output-frame pixels.
        visible: (17,) which keypoints may be drawn.
        provenance: "measured" (found in this frame) or "interpolated".
    """

    points: np.ndarray
    visible: np.ndarray
    provenance: str


def measured_skeleton(pose: PoseFrame | None, floor: float) -> Skeleton | None:
    """A pose frame's own skeleton.

    Args:
        pose: The model's answer, or None when it found nobody.
        floor: Least keypoint confidence drawn.

    Returns:
        The skeleton, or None when no keypoint clears the floor.
    """
    if pose is None:
        return None
    visible = np.asarray(pose.confidence, dtype=float) >= floor
    if not visible.any():
        return None
    return Skeleton(np.asarray(pose.keypoints, dtype=float), visible, "measured")


def interpolated_skeleton(
    before: PoseFrame | None,
    after: PoseFrame | None,
    pts: float,
    floor: float,
    max_gap: float,
) -> Skeleton | None:
    """Keypoints between two pose frames, interpolated linearly.

    Args:
        before: The pose frame before (None when the model found nobody).
        after: The pose frame after.
        pts: The moment wanted, between the two.
        floor: Least keypoint confidence; a keypoint is drawn only when
            both pose frames found it at least this sure.
        max_gap: Pose frames further apart than this are not bridged.

    Returns:
        The skeleton, or None when it cannot be had without inventing.
    """
    if before is None or after is None or after.pts - before.pts > max_gap:
        return None
    visible = (np.asarray(before.confidence) >= floor) & (np.asarray(after.confidence) >= floor)
    if not visible.any():
        return None
    span = after.pts - before.pts
    share = 0.0 if span <= 0 else min(1.0, max(0.0, (pts - before.pts) / span))
    start = np.asarray(before.keypoints, dtype=float)
    points = start + (np.asarray(after.keypoints, dtype=float) - start) * share
    return Skeleton(points, visible, "interpolated")


def output_size(width: int, height: int, target_height: int) -> tuple[int, int]:
    """The output's size: the source scaled to a height, never upscaled.

    Args:
        width: Source width (as displayed).
        height: Source height.
        target_height: Wanted height.

    Returns:
        (width, height), both even.
    """
    if height <= target_height:
        return even_size(width, height, None)
    scaled_width = round(width * target_height / height)
    scaled_width -= scaled_width % 2
    # The height the decoder's "scale=<width>:-2" gives, so frames need no resize.
    scaled_height = round(height * scaled_width / width)
    return scaled_width, scaled_height - scaled_height % 2


def _rally_title(rallies: Sequence[Mapping]) -> tuple[str, ...]:
    """A title card's lines for one or more rallies."""
    hits = sum(int(r["hits"]) for r in rallies)
    if len(rallies) == 1:
        rally = rallies[0]
        return (f"Rally {int(rally['index']) + 1}", f"{hits} hit(s)", f"ended: {rally['ended']}")
    numbers = ", ".join(str(int(r["index"]) + 1) for r in rallies)
    return (f"Rallies {numbers}", f"{hits} hit(s)")


def plan_segments(
    session: Mapping, config: PracticeOverlayConfig, duration: float
) -> list[PlannedSegment]:
    """Lays out what to render.

    Args:
        session: The staged practice session.
        config: The range or rally choice, padding and titles.
        duration: The video's length, to clamp to.

    Returns:
        The stretches, in time order.

    Raises:
        PracticeOverlayError: If the range is empty or holds no rally.
    """
    first, last = (float(v) for v in session["video"]["range"])
    low = max(0.0, first if config.start is None else float(config.start))
    high = min(duration, last if config.end is None else float(config.end))
    if high <= low:
        raise PracticeOverlayError(
            f"Nothing to render between {low:.2f}s and {high:.2f}s: the session covers "
            f"{first:.2f}s to {last:.2f}s and the video lasts {duration:.2f}s."
        )
    rallies = list(session.get("rallies") or [])
    if not config.rallies_only and config.longest_rallies is None:
        inside = tuple(int(r["index"]) for r in rallies if r["end"] >= low and r["start"] <= high)
        return [PlannedSegment(low, high, inside)]
    if config.longest_rallies is not None:
        ranked = sorted(rallies, key=lambda r: (-int(r["hits"]), float(r["start"])))
        chosen = sorted(ranked[: config.longest_rallies], key=lambda r: float(r["start"]))
    else:
        chosen = [r for r in rallies if r["end"] >= low and r["start"] <= high]
    if not chosen:
        raise PracticeOverlayError(
            f"No rally between {low:.2f}s and {high:.2f}s; pass --all to render the stretch anyway."
        )
    groups: list[list] = []
    for rally in chosen:
        start = max(low, float(rally["start"]) - config.pad_seconds)
        end = min(high, float(rally["end"]) + config.pad_seconds)
        if groups and start - groups[-1][1] <= config.merge_gap_seconds:
            groups[-1][1] = max(groups[-1][1], end)
            groups[-1][2].append(rally)
        else:
            groups.append([start, end, [rally]])
    segments = []
    for start, end, members in groups:
        if end <= start:
            continue
        title = _rally_title(members) if config.title_seconds > 0 else ()
        segments.append(PlannedSegment(start, end, tuple(int(r["index"]) for r in members), title))
    return segments


def _stroke_text(hit: Mapping) -> str:
    """A hit's stroke as the session recorded it, provenance marked."""
    stroke = (hit.get("stroke") or {}).get("stroke") or {}
    name = stroke.get("value")
    if name is None or name in UNKNOWN_STROKES:
        return "stroke unknown"
    return styled(Value(name, stroke.get("provenance")))


def _side(hit: Mapping) -> str:
    """The hit's side as the session's stats count it: forehand, backhand or not told."""
    side = (hit.get("stroke") or {}).get("side") or {}
    return str(side.get("value") or "not told")


class SessionView:
    """A staged session indexed for drawing frame by frame.

    Attributes:
        scale: (x, y) from the session's processed pixels to output pixels.
        player: The player's track (`tracking.practice.player.PlayerTrack`).
        hits: The session's hits, in time order.
        rallies: Its rallies.
    """

    def __init__(self, session: Mapping, size: tuple[int, int]) -> None:
        """Indexes a session for an output size.

        Args:
            session: The staged session, with its `tracks` block.
            size: The output's (width, height).
        """
        from tracking.practice.session import player_from_tracks

        tracks = session["tracks"]
        frame_w, frame_h = tracks["frame_size"]
        self.scale = (size[0] / float(frame_w), size[1] / float(frame_h))
        self.player = player_from_tracks(tracks)
        ball = tracks["ball"]
        self._ball_pts = np.asarray(ball["pts"], dtype=float)
        xy = np.asarray(ball["xy"], dtype=float).reshape(-1, 2)
        self._ball_xy = xy * np.array(self.scale) if len(xy) else xy
        self._ball_measured = np.asarray(ball["measured"], dtype=bool)
        self.hits = sorted(session.get("hits") or [], key=lambda h: float(h["pts"]))
        self._hit_pts = [float(h["pts"]) for h in self.hits]
        self.rallies = list(session.get("rallies") or [])

    def box_at(self, pts: float) -> tuple[float, float, float, float] | None:
        """The player's box at a moment, in output pixels.

        Args:
            pts: The moment.

        Returns:
            The box, or None when the player was not tracked then.
        """
        found = self.player.at(pts)
        if found is None:
            return None
        sx, sy = self.scale
        x0, y0, x1, y1 = found.box
        return (x0 * sx, y0 * sy, x1 * sx, y1 * sy)

    def ball_trail(self, pts: float, seconds: float) -> list[tuple[float, tuple, bool]]:
        """The ball's known positions over the last `seconds`, oldest first.

        Args:
            pts: Now.
            seconds: How far back.

        Returns:
            (pts, (x, y) output pixels, seen) per known frame.
        """
        lo = int(np.searchsorted(self._ball_pts, pts - seconds - 1e-6, side="left"))
        hi = int(np.searchsorted(self._ball_pts, pts + 2e-3, side="right"))
        return [
            (float(self._ball_pts[i]), tuple(self._ball_xy[i]), bool(self._ball_measured[i]))
            for i in range(lo, hi)
        ]

    def recent_hits(self, pts: float, seconds: float) -> list[Mapping]:
        """Hits struck in the last `seconds`.

        Args:
            pts: Now.
            seconds: How far back.

        Returns:
            The hits, oldest first.
        """
        lo = bisect.bisect_left(self._hit_pts, pts - seconds - 1e-6)
        hi = bisect.bisect_right(self._hit_pts, pts + 1e-6)
        return self.hits[lo:hi]

    def panel_lines(self, pts: float) -> list[str]:
        """The running panel: hits so far, sides, the current rally.

        Args:
            pts: Now.

        Returns:
            Lines, top to bottom. Counts only - never a speed.
        """
        done = self.hits[: bisect.bisect_right(self._hit_pts, pts + 1e-6)]
        inferred = sum(1 for h in done if h.get("provenance") == "inferred")
        sides = {"forehand": 0, "backhand": 0, "not told": 0}
        for hit in done:
            side = _side(hit)
            sides[side] = sides.get(side, 0) + 1
        first = f"Hits so far: {len(done)}"
        if inferred:
            first += f" ({inferred} inferred)"
        lines = [
            first,
            f"Forehand {sides['forehand']}   Backhand {sides['backhand']}   "
            f"side not told {sides['not told']}",
        ]
        rally = next(
            (r for r in self.rallies if float(r["start"]) - 0.3 <= pts <= float(r["end"]) + 0.3),
            None,
        )
        if rally is None:
            lines.append("Between rallies")
        else:
            members = set(rally.get("hit_indexes") or [])
            so_far = sum(1 for h in done if h.get("index") in members)
            lines.append(f"Rally {int(rally['index']) + 1}: {so_far} hit(s)")
        return lines


def _scale(image: np.ndarray, config: PracticeOverlayConfig) -> float:
    """Text scale for this frame size."""
    return config.text_scale * image.shape[0] / 1080.0


def _limb_color(a: int, b: int, config: PracticeOverlayConfig) -> tuple[int, int, int]:
    """A limb's colour: the body's left, right, or centre."""
    if a in _LEFT and b in _LEFT:
        return config.left_rgb
    if a in _RIGHT and b in _RIGHT:
        return config.right_rgb
    return config.centre_rgb


def draw_skeleton(image: np.ndarray, skeleton: Skeleton, config: PracticeOverlayConfig) -> None:
    """Draws joints and limbs in place, styled by provenance.

    Measured: solid limbs and filled joints. Interpolated: dashed limbs and
    ring joints. A limb is drawn only when both its ends are visible.

    Args:
        image: The frame, drawn on in place.
        skeleton: What to draw.
        config: Colours.
    """
    scale = image.shape[0] / 1080.0
    width = max(2, round(4 * scale))
    radius = max(3, round(6 * scale))
    measured = skeleton.provenance == "measured"
    points = skeleton.points
    for a, b in LIMBS:
        if not (skeleton.visible[a] and skeleton.visible[b]):
            continue
        color = _limb_color(a, b, config)
        start, end = tuple(points[a]), tuple(points[b])
        if measured:
            p0 = (int(round(start[0])), int(round(start[1])))
            p1 = (int(round(end[0])), int(round(end[1])))
            cv2.line(image, p0, p1, (16, 22, 22), width + 2, cv2.LINE_AA)
            cv2.line(image, p0, p1, color, width, cv2.LINE_AA)
        else:
            _dashed(image, start, end, color, width, dash=max(5, round(9 * scale)))
    for index in range(KEYPOINTS):
        if not skeleton.visible[index]:
            continue
        color = (
            config.left_rgb
            if index in _LEFT
            else config.right_rgb
            if index in _RIGHT
            else config.centre_rgb
        )
        marker(image, tuple(points[index]), radius, color, skeleton.provenance)


def draw_ball(
    image: np.ndarray, view: SessionView, pts: float, config: PracticeOverlayConfig
) -> bool | None:
    """Draws the ball's recent path and where it is now.

    Args:
        image: The frame, drawn on in place.
        view: The session.
        pts: The frame's own timestamp.
        config: Trail length and colour.

    Returns:
        True when the ball was seen at this frame, False when its position
        there was bridged, None when it is not known.
    """
    trail = view.ball_trail(pts, config.trail_seconds)
    scale = image.shape[0] / 1080.0
    width = max(2, round(3 * scale))
    for previous, current in zip(trail, trail[1:]):
        if current[0] - previous[0] > 0.1:
            continue
        if previous[2] and current[2]:
            p0 = tuple(int(v) for v in previous[1])
            p1 = tuple(int(v) for v in current[1])
            cv2.line(image, p0, p1, config.ball_rgb, width, cv2.LINE_AA)
        else:
            _dashed(image, previous[1], current[1], config.ball_rgb, width, dash=6)
    now = trail[-1] if trail and abs(trail[-1][0] - pts) <= 2e-3 else None
    if now is None:
        return None
    provenance = "measured" if now[2] else "interpolated"
    marker(image, now[1], max(5, round(9 * scale)), config.ball_rgb, provenance)
    return now[2]


def draw_hits(
    image: np.ndarray, view: SessionView, pts: float, config: PracticeOverlayConfig
) -> None:
    """Marks recent hits where the ball was struck, with the recorded stroke.

    Args:
        image: The frame, drawn on in place.
        view: The session.
        pts: The frame's own timestamp.
        config: How long a mark stays; text settings.
    """
    scale = _scale(image, config) * 0.7
    sx, sy = view.scale
    for hit in view.recent_hits(pts, config.hit_mark_seconds):
        xy = hit.get("image_xy")
        if xy is None:
            continue
        center = (float(xy[0]) * sx, float(xy[1]) * sy)
        provenance = hit.get("provenance")
        marker(image, center, max(6, round(12 * image.shape[0] / 1080)), _HIT_RGB, provenance)
        label = f"hit: {_stroke_text(hit)}"
        if provenance == "interpolated":
            label = f"~{label}"
        elif provenance == "inferred":
            label = f"{label} (inferred)"
        text_w, text_h = text_size(label, scale)
        left = int(min(max(4, center[0] + 14), image.shape[1] - text_w - 8))
        top = int(min(max(text_h + 8, center[1] - 10), image.shape[0] - 6))
        _panel(image, left - 5, top - text_h - 3, left + text_w + 5, top + 6, config.panel_alpha)
        _text(image, label, (left, top), scale, _HIT_RGB)


def legend_lines(pts: float, ball: bool | None, skeleton: Skeleton | None) -> list[str]:
    """The legend's lines: provenance styling, what is drawn now, the clock.

    Args:
        pts: The frame's own timestamp.
        ball: `draw_ball`'s answer.
        skeleton: The skeleton drawn, or None.

    Returns:
        Lines, top to bottom.
    """
    if skeleton is None:
        body = "body: no pose at this frame"
    elif skeleton.provenance == "measured":
        body = "body: pose found in this frame"
    else:
        body = "body: between pose frames (dashed)"
    if ball is None:
        ball_text = "ball: not tracked at this frame"
    else:
        ball_text = "ball: seen" if ball else "ball: bridged (ring)"
    return [
        "solid = found in this frame   dashed / ring = interpolated   broken = inferred",
        f"{body}   |   {ball_text}",
        f"PTS {pts:9.3f} s  |  Rally AI practice tracker, image space",
    ]


def _draw_lines(
    image: np.ndarray,
    lines: Sequence[str],
    corner: str,
    scale: float,
    config: PracticeOverlayConfig,
) -> None:
    """Draws lines of text on a dark panel at the top-left or bottom-left."""
    line_h = text_size("Ag", scale)[1] + max(4, int(8 * scale))
    width = max(text_size(text, scale)[0] for text in lines)
    x = int(16 * image.shape[0] / 1080)
    if corner == "top":
        top = int(16 * image.shape[0] / 1080)
    else:
        top = image.shape[0] - int(14 * image.shape[0] / 1080) - line_h * len(lines)
    _panel(image, x - 8, top - 6, x + width + 10, top + line_h * len(lines) + 6, config.panel_alpha)
    for index, text in enumerate(lines):
        _text(image, text, (x, top + line_h * (index + 1) - 4), scale)


def compose(
    image: np.ndarray,
    pts: float,
    view: SessionView,
    skeleton: Skeleton | None,
    config: PracticeOverlayConfig,
) -> np.ndarray:
    """Draws every overlay element on a copy of one frame.

    Args:
        image: (H, W, 3) uint8 RGB at output size; not modified.
        pts: Its own timestamp.
        view: The session.
        skeleton: The body to draw, or None.
        config: Settings.

    Returns:
        The drawn frame.
    """
    out = np.array(image, dtype=np.uint8, copy=True)
    if skeleton is not None:
        draw_skeleton(out, skeleton, config)
    ball = draw_ball(out, view, pts, config)
    draw_hits(out, view, pts, config)
    scale = _scale(out, config)
    _draw_lines(out, view.panel_lines(pts), "top", scale * 0.85, config)
    _draw_lines(out, legend_lines(pts, ball, skeleton), "bottom", scale * 0.55, config)
    return out


@dataclass
class PoseStats:
    """What the pose step did, for the manifest.

    Attributes:
        runs: Frames the model was run on.
        found: Of those, frames where it found the player.
        no_box: Pose frames skipped because the player was not tracked
            there (or the box was too small).
        measured_frames: Distinct frames drawn with a pose of their own.
        interpolated_frames: Distinct frames drawn with interpolated keypoints.
        bare_frames: Distinct frames drawn with no skeleton.
        seconds: Time spent in the model.
    """

    runs: int = 0
    found: int = 0
    no_box: int = 0
    measured_frames: int = 0
    interpolated_frames: int = 0
    bare_frames: int = 0
    seconds: float = 0.0

    def to_dict(self) -> dict:
        """JSON-ready counts."""
        return {
            "runs": self.runs,
            "found": self.found,
            "no_player_box": self.no_box,
            "frames_with_measured_pose": self.measured_frames,
            "frames_with_interpolated_pose": self.interpolated_frames,
            "frames_without_skeleton": self.bare_frames,
            "model_seconds": round(self.seconds, 2),
            "seconds_per_run": round(self.seconds / self.runs, 4) if self.runs else None,
        }


@dataclass
class _Pending:
    """A distinct source frame waiting to be drawn."""

    pts: float
    image: np.ndarray
    repeats: int = 1
    anchor: bool = False
    pose: PoseFrame | None = None


@dataclass
class _Run:
    """Everything one render shares across its segments."""

    view: SessionView
    estimator: object
    config: PracticeOverlayConfig
    size: tuple[int, int]
    stats: PoseStats = field(default_factory=PoseStats)
    written: int = 0
    total: int = 1
    progress: Callable[[PracticeRenderProgress], None] | None = None


def _estimate(run: _Run, pts: float, image: np.ndarray) -> PoseFrame | None:
    """Runs the pose model on the player's crop of one frame."""
    box = run.view.box_at(pts)
    if box is None or box[3] - box[1] < run.config.min_box_height_px:
        run.stats.no_box += 1
        return None
    began = time.perf_counter()
    pose = run.estimator.estimate(image, box)
    run.stats.seconds += time.perf_counter() - began
    run.stats.runs += 1
    if pose is None:
        return None
    run.stats.found += 1
    return PoseFrame(pts, np.asarray(pose.keypoints, dtype=float), np.asarray(pose.confidence))


def _flush(run: _Run, pending: Sequence[_Pending], after: PoseFrame | None, encoder) -> None:
    """Draws and writes frames from one pose frame up to (not including) the next."""
    config = run.config
    before = pending[0].pose if pending and pending[0].anchor else None
    for entry in pending:
        if entry.anchor:
            skeleton = measured_skeleton(entry.pose, config.min_keypoint_confidence)
        elif run.view.box_at(entry.pts) is None:
            skeleton = None
        else:
            skeleton = interpolated_skeleton(
                before, after, entry.pts, config.min_keypoint_confidence,
                config.max_pose_gap_seconds,
            )  # fmt: skip
        if skeleton is None:
            run.stats.bare_frames += 1
        elif skeleton.provenance == "measured":
            run.stats.measured_frames += 1
        else:
            run.stats.interpolated_frames += 1
        image = compose(entry.image, entry.pts, run.view, skeleton, config)
        for _ in range(entry.repeats):
            encoder.write(image)
            run.written += 1
            if run.progress is not None and run.written % 30 == 0:
                run.progress(
                    PracticeRenderProgress(
                        "rendering",
                        min(1.0, run.written / run.total),
                        f"frame {run.written} of {run.total}",
                    )
                )


def _fit(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """A decoded frame at exactly the output size."""
    if image.shape[1] == size[0] and image.shape[0] == size[1]:
        return image
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def render_segment(
    run: _Run,
    video: Path,
    segment: PlannedSegment,
    out: Path,
    info: media.MediaInfo,
    settings: media.EncodeSettings,
    frame_source: Callable[[Path, float, float, int], Iterable],
    encoder_factory: Callable[..., object],
) -> int:
    """Renders one stretch with the skeleton overlay.

    At most `pose_stride + 1` decoded frames are held: frames wait only
    until the next pose frame, which their keypoints are interpolated
    towards.

    Args:
        run: The render's shared state.
        video: The recording.
        segment: The stretch.
        out: The segment file to write.
        info: The recording's description (for its audio).
        settings: Encoder and container.
        frame_source: (video, start, end, width) -> frames with `.pts`
            and `.image`.
        encoder_factory: Builds the encoder (`media.FrameEncoder`'s
            signature).

    Returns:
        Frames written.

    Raises:
        PracticeOverlayError: If no frame could be decoded in the stretch.
    """
    config = run.config
    ticks = output_ticks(segment.start, segment.end, config.output_fps)
    encoder = encoder_factory(
        out,
        run.size,
        config.output_fps,
        settings,
        audio=(video, segment.start, segment.end, info),
        duration=len(ticks) / config.output_fps,
        audio_bitrate=config.audio_bitrate,
    )
    frames = frame_source(video, max(0.0, segment.start - 0.25), segment.end + 0.05, run.size[0])
    began = run.written
    pending: list[_Pending] = []
    last_frame = None
    distinct = 0
    try:
        for _tick, frame in paced(frames, ticks):
            if frame is last_frame:
                pending[-1].repeats += 1
                continue
            last_frame = frame
            image = _fit(frame.image, run.size)
            entry = _Pending(float(frame.pts), image)
            if distinct % config.pose_stride == 0:
                entry.anchor = True
                entry.pose = _estimate(run, entry.pts, image)
                if pending:
                    _flush(run, pending, entry.pose, encoder)
                pending = [entry]
            else:
                pending.append(entry)
            distinct += 1
        if not pending:
            raise PracticeOverlayError(
                f"No video frames between {segment.start:.2f}s and {segment.end:.2f}s."
            )
        if len(pending) > 1:
            last = pending.pop()
            last.anchor = True
            last.pose = _estimate(run, last.pts, last.image)
            _flush(run, pending, last.pose, encoder)
            pending = [last]
        _flush(run, pending, None, encoder)
        encoder.close()
    except BaseException:
        abort = getattr(encoder, "abort", None)
        if abort is not None:
            abort()
        raise
    finally:
        close = getattr(frames, "close", None)
        if close is not None:
            close()
    return run.written - began


def _default_frames(video: Path, start: float, end: float, width: int) -> Iterable:
    """Decodes a stretch at the output width with the tracker's PTS-exact reader."""
    from tracking.video import iter_frames

    return iter_frames(video, start=start, end=end, width=width)


def load_pose_estimator():
    """The pinned pose model, loaded now so a missing file fails before any work.

    Returns:
        A `tracking.strokes.YoloPoseEstimator`.

    Raises:
        tracking.models.ModelError: If the model or its backend is missing or
            the weights are not the pinned ones.
    """
    from tracking import models
    from tracking.strokes import YoloPoseEstimator

    loaded = models.load_pose_model()
    return YoloPoseEstimator(loaded.model, name=loaded.source)


def check_video(session: Mapping, info: media.MediaInfo) -> list[str]:
    """Checks a video is the recording the session was tracked from.

    Args:
        session: The staged session.
        info: The video's description.

    Returns:
        One sentence per mismatch; empty when it matches.
    """
    video = session.get("video") or {}
    problems = []
    if video.get("width") and sorted((video["width"], video["height"])) != sorted(
        (info.width, info.height)
    ):
        problems.append(
            f"the video is {info.resolution}, but the session was tracked on "
            f"{video['width']}x{video['height']}"
        )
    duration = video.get("duration")
    if duration and abs(float(duration) - info.duration) > 1.0:
        problems.append(
            f"the video lasts {info.duration:.1f} s, but the tracked recording lasted "
            f"{float(duration):.1f} s"
        )
    return problems


def _counts(session: Mapping) -> dict:
    """The session's own totals, for the manifest."""
    stats = session.get("stats") or {}
    return {
        "hits": len(session.get("hits") or []),
        "rallies": len(session.get("rallies") or []),
        "sides": stats.get("sides"),
        "strokes": stats.get("strokes"),
    }


def render_practice_overlay(
    session: Mapping | Path | str,
    video_path: Path | str,
    out_path: Path | str,
    config: PracticeOverlayConfig | None = None,
    pose_estimator=None,
    progress: Callable[[PracticeRenderProgress], None] | None = None,
    *,
    session_name: str | None = None,
    frame_source: Callable[[Path, float, float, int], Iterable] | None = None,
    encoder_factory: Callable[..., object] | None = None,
) -> dict:
    """Renders a tracked practice session with the skeleton overlay.

    Args:
        session: The staged session, or the path of its `.practice.json`.
        video_path: The recording it was tracked from.
        out_path: The MP4 to write (H.264, with the recording's sound).
        config: What to render and how.
        pose_estimator: Anything with `estimate(image, box) -> Pose | None`
            and a `name`; the pinned pose model when None.
        progress: Called as the render goes.
        session_name: The session file's name, for the manifest (taken from
            the path when `session` is one).
        frame_source: (video, start, end, width) -> frames; the tracker's
            decoder when None. Tests inject synthetic frames.
        encoder_factory: Builds each segment's encoder; `media.FrameEncoder`
            when None.

    Returns:
        The manifest, also written to `out_path` with a `.json` suffix.

    Raises:
        PracticeOverlayError: If the session has no hits or no per-frame
            tracks, the video is not its recording, or there is nothing to
            render in the range.
        tracking.models.ModelError: If the pose model cannot be loaded.
        media.MediaError: If the video cannot be read or ffmpeg fails.
    """
    began = time.monotonic()
    config = config or PracticeOverlayConfig()
    tell = progress or (lambda _update: None)
    if not isinstance(session, Mapping):
        from tracking.practice.session import load_session

        session_name = Path(session).name
        session = load_session(session)
    if not session.get("hits"):
        raise PracticeOverlayError("This session has no hits, so there is nothing to draw.")
    if not session.get("tracks"):
        raise PracticeOverlayError(
            "This session was staged without per-frame player and ball tracks; track it again "
            "with scripts/track_practice.py --force to draw an overlay."
        )
    video, out = Path(video_path), Path(out_path)
    tell(PracticeRenderProgress("planning", 0.0, f"Reading {video.name}."))
    info = media.probe(video)
    problems = check_video(session, info)
    if problems:
        raise PracticeOverlayError(
            "This is not the tracked recording: " + "; ".join(problems) + "."
        )
    segments = plan_segments(session, config, info.duration)
    width = int(session["video"].get("width") or info.width)
    height = int(session["video"].get("height") or info.height)
    size = output_size(width, height, config.output_height)
    preset = config.x264_preset
    settings = media.settings_for("h264", "mpegts", preset, preset, config.crf)
    if settings is None:
        raise PracticeOverlayError("No working H.264 encoder (libx264) in this ffmpeg.")
    if pose_estimator is None:
        tell(PracticeRenderProgress("pose", 0.0, "Loading the pinned pose model."))
        pose_estimator = load_pose_estimator()
    total = sum(len(output_ticks(s.start, s.end, config.output_fps)) for s in segments)
    run = _Run(SessionView(session, size), pose_estimator, config, size, total=total)
    run.progress = tell
    source = frame_source or _default_frames
    factory = encoder_factory or media.FrameEncoder
    manifest_segments: list[dict] = []
    out.parent.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="practice_", dir=out.parent))
    parts: list[Path] = []
    render_began = time.monotonic()
    try:
        for number, segment in enumerate(segments, start=1):
            if segment.title:
                part = workdir / f"{number:03d}_title.ts"
                title = " | ".join(segment.title)
                tell(PracticeRenderProgress("title", run.written / total, title))
                result = render_title_segment(
                    part,
                    segment.title,
                    size,
                    config.title_seconds,
                    config.output_fps,
                    settings,
                    info if info.audio_codec else None,
                    encoder_factory=factory,
                )
                parts.append(part)
                manifest_segments.append(
                    {
                        "kind": "title",
                        "rallies": list(segment.rallies),
                        "lines": list(segment.title),
                        "seconds": result.frames / config.output_fps,
                        "method": "title_card",
                    }
                )
            part = workdir / f"{number:03d}_overlay.ts"
            frames = render_segment(run, video, segment, part, info, settings, source, factory)
            parts.append(part)
            manifest_segments.append(
                {
                    "kind": "rallies" if segment.rallies and config.rallies_only else "range",
                    "rallies": list(segment.rallies),
                    "requested_start": round(segment.start, 3),
                    "requested_end": round(segment.end, 3),
                    "actual_start": round(segment.start, 3),
                    "actual_end": round(segment.start + frames / config.output_fps, 3),
                    "method": "encoded_overlay",
                    "frames": frames,
                }
            )
        render_seconds = time.monotonic() - render_began
        tell(PracticeRenderProgress("joining", 1.0, f"Joining {len(parts)} part(s)."))
        # Joined and checked under another name, then moved into place whole:
        # a run stopped part-way never leaves a half-written video under the
        # output's own name (the web app plays what is there).
        joined = workdir / f"joined{out.suffix or '.mp4'}"
        media.concat(parts, joined, "h264")
        tell(PracticeRenderProgress("verifying", 1.0, f"Checking {out.name} decodes cleanly."))
        probed = media.probe(joined)
        decode_errors = media.decode_errors(joined)[:20]
        size_bytes, digest = joined.stat().st_size, media.sha256(joined)
        os.replace(joined, out)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    stats = run.stats
    positions = positions_statement(session)
    notes = [
        "Ball speed is not measured in practice mode, so none is shown.",
        (
            "Positions are image space: the overlay is drawn on the picture, not on a court."
            if positions == IMAGE_SPACE
            else "The overlay is drawn on the picture; the session's positions are in "
            f"{positions}."
        ),
    ]
    if stats.runs and not stats.found:
        notes.append("The pose model found nobody in any frame it was run on; no skeleton drawn.")
    if not stats.runs:
        notes.append("The player was not tracked in any rendered frame; no skeleton drawn.")
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "schema_version": MANIFEST_VERSION,
        "kind": KIND,
        "output": out.name,
        "overlay": True,
        "resolution": probed.resolution,
        "duration_seconds": round(probed.duration, 3),
        "video_codec": probed.video_codec,
        "size_bytes": size_bytes,
        "sha256": digest,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "render_seconds": round(time.monotonic() - began, 1),
        "source_video": video.name,
        "source_video_checksum": None,
        "staged_session": session_name,
        "data_source": "rally-ai-practice-tracker",
        "clock": "video_pts",
        "positions": positions,
        "output_fps": config.output_fps,
        "frames_written": run.written,
        "seconds_per_frame": round(render_seconds / run.written, 4) if run.written else None,
        "pose": {
            "model": getattr(pose_estimator, "name", None),
            "stride": config.pose_stride,
            "min_keypoint_confidence": config.min_keypoint_confidence,
            "max_gap_seconds": config.max_pose_gap_seconds,
            **stats.to_dict(),
        },
        "counts": _counts(session),
        "segments": manifest_segments,
        "decode_errors": decode_errors,
        "notes": notes,
    }
    # Written last, and atomically: its presence beside the overlay is what
    # says the render finished (webapp/practice.py).
    path = out.with_suffix(".json")
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temporary, path)
    tell(
        PracticeRenderProgress(
            "done", 1.0, f"{out.name}: {manifest['resolution']}, {manifest['duration_seconds']} s"
        )
    )
    return manifest
