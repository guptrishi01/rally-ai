"""The pre-match camera check: one photo or a few seconds of video, before recording.

Finding out after a 95-minute match that the far baseline sat behind the net
tape is the expensive way to learn the camera was too low. This module runs
the tracker's own court detection and calibration on a still or a short clip
taken *before* recording and turns the result into adjustments a person can
make with the phone still in their hand.

What it measures, and what it only predicts
-------------------------------------------
* **Measured** (from the picture, through the same code the tracker runs):
  the court's lines, the calibration, its `CalibrationQuality` and the setup
  score (`calibrate._setup_score`) with its three parts, whether the far
  baseline was located, and the conditions (`conditions.compare`).
* **Recovered** (from the measured homography, `court.camera_from_homography`:
  square pixels, principal point at the centre, no lens distortion): the
  camera's height, setback behind the near baseline, sideways offset, tilt,
  yaw, roll and focal length. On the one real recording these agree with the
  3D-printing project's own recovery (2.45 m high, 6.27 m back).
* **Predicted** (geometry, never measured): the height the far baseline
  needs, and the score expected after the advice is followed. Every
  prediction is labelled as one. It keeps the phone and zoom, places the
  camera where the advice says, re-aims it, and assumes every court line in
  frame is then found - an assumption, stated where it is shown.

The height rule
---------------
By similar triangles, the sight line from a camera at height *h*, *s* metres
behind the near baseline, to the far baseline crosses the net plane at
``h * 11.885 / (23.77 + s)``. For the far baseline to show above the tape:

    h = (0.914 + margin) * (23.77 + s) / 11.885

The margin is not a free choice. The detector bars everything it predicts to
be net tape from being read as paint (`court.net_tape_zone`), and that zone
is flat at post height + 2 cm (1.09 m) across the whole net - it does not
model the sag to 0.914 m at the centre. So the margin is 0.176 m to reach the
zone's top, plus the zone's padding and `SetupCheckConfig.min_far_clear_px`
of clearance, converted to metres at the net's distance. On the real
recording the far baseline cleared the *real* tape by about 5 cm (4 px) and
was still not found - this is why.

Moving back does not help: at a fixed height the sight line drops, and the
far end gets coarser.

Abstaining
----------
When the court cannot be found the check says so with the detector's own
reason, plus plain hints measured from the picture (too dark, held upright,
blurred, hardly any line paint in view). It never invents a pose.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from . import calibrate, conditions
from . import court as court_module
from . import pipeline as pipeline_stage
from . import video as video_stage
from .ball import SceneSampler
from .calibrate import Calibration, CalibrationResult
from .config import TrackerConfig
from .court import (
    COURT_LENGTH_M,
    DOUBLES_WIDTH_M,
    NET_HEIGHT_CENTRE_M,
    NET_HEIGHT_POST_M,
    NET_Y_M,
    SINGLES_WIDTH_M,
    court_template,
)

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp"})

# Where `court.net_tape_zone` stops: it bars a flat band up to post height
# plus 2 cm across the whole net. Kept in step with that function by a test.
TAPE_ZONE_TOP_M = NET_HEIGHT_POST_M + 0.02
_HALF_SPAN_M = 5.485 + 0.914  # centre line to a net post
_NET_TO_FAR_M = COURT_LENGTH_M - NET_Y_M

FIX = "fix"
IMPROVE = "improve"
OK = "ok"

# Recording modes a photo can be checked against (a clip states its own).
RECORD_MODES: dict[str, tuple[tuple[int, int], float]] = {
    "720p30": ((1280, 720), 30.0),
    "720p60": ((1280, 720), 60.0),
    "1080p30": ((1920, 1080), 30.0),
    "1080p60": ((1920, 1080), 60.0),
    "4k30": ((3840, 2160), 30.0),
    "4k60": ((3840, 2160), 60.0),
}


class SetupCheckError(Exception):
    """Raised when the input cannot be read at all (not a court question)."""


@dataclass(frozen=True)
class SetupCheckConfig:
    """Settings for the pre-match camera check.

    Attributes:
        record_size: (width, height) the match will be recorded at, assumed
            for a photo (a photo cannot tell). A clip's own size is used
            instead.
        record_fps: Frame rate assumed for a photo; None means "not known".
        clip_seconds: How much of a clip is sampled.
        clip_frames: Frames sampled across it and blended by median, so a
            player walking past does not hide a line.
        min_far_clear_px: Pixels the far baseline must sit above the
            detector's net-tape zone (beyond the zone's own padding) to
            count as clear. Checked against synthetic renders by a test.
        target_far_row: Where the re-aimed far baseline should sit, as a
            fraction of the frame height from the top. Leaves headroom for
            the far player, who stands behind it.
        far_row_band: Far-baseline rows accepted without tilt advice.
        near_row_max: The near baseline must sit above this fraction of the
            frame height (a margin at the bottom edge).
        centre_tolerance_m: Sideways offset from the centre line accepted.
        yaw_tolerance_deg: Aim off the court's axis accepted.
        roll_tolerance_deg: Roll accepted before "level the phone".
        tilt_tolerance_deg: Smallest tilt change worth advising.
        min_fps: Lowest frame rate not advised against (the ball tracker
            was tuned at 60 fps).
        dark_brightness: Mean frame luminance (of 255) below which an
            abstention says "too dark".
        blur_variance: Laplacian variance below which it says "blurred".
        min_line_share: Share of line-like pixels below which it says the
            court is hardly in view.
        preview_width: Width of the annotated preview image.
        min_sampled_frames: A clip with at least this many decoded frames
            is confirmed by reading it several ways (all frames blended,
            and each of `clip_samplings` interleaved subsets blended on its
            own); fewer, and it is confirmed like a photo.
        clip_samplings: Interleaved subsets of a clip's frames read on their
            own, besides all of them together.
        photo_scale: A photo is read again scaled to this size...
        photo_crop: ...and again with this share of its width and height
            cropped off each edge. Neither changes what is in view; a fit
            that moves with them was balanced between two placements.
        front_margin_m: Painted line counts against a fit when it lies this
            far in front of the fit's near baseline on the court (towards
            the camera)...
        front_margin_rows: ...or this share of the frame height below that
            baseline in the picture - the court measure alone misses a fit
            so magnified that the real court's lines are under a metre in
            front of it (2026-08-18 part 2 at 2300 s)...
        max_front_paint: ...and the longest such painted segment, as a
            share of the frame width, a fit may leave unexplained. A court
            fitted to trees, a fence or a building leaves the real court's
            long lines below its own near baseline, where only run-off
            ground can be. Measured on 52 photo readings from three
            recordings (setup-check.md, 2026-12-09): the six fits far from
            the court left 0.39-0.64; right fits left at most 0.15 (a
            player in white, a sunlit strip between shadows).
    """

    record_size: tuple[int, int] = (1920, 1080)
    record_fps: float | None = None
    clip_seconds: float = 5.0
    clip_frames: int = 9
    min_far_clear_px: float = 3.0
    target_far_row: float = 0.15
    far_row_band: tuple[float, float] = (0.07, 0.30)
    near_row_max: float = 0.96
    centre_tolerance_m: float = 0.5
    yaw_tolerance_deg: float = 4.0
    roll_tolerance_deg: float = 1.5
    tilt_tolerance_deg: float = 3.0
    min_fps: float = 50.0
    dark_brightness: float = 50.0
    blur_variance: float = 15.0
    min_line_share: float = 0.0005
    preview_width: int = 1280
    min_sampled_frames: int = 4
    clip_samplings: int = 2
    photo_scale: float = 0.8
    photo_crop: float = 0.03
    front_margin_m: float = 1.5
    front_margin_rows: float = 0.12
    max_front_paint: float = 0.25


@dataclass(frozen=True)
class SourceInfo:
    """What was analysed.

    Attributes:
        kind: "photo" or "clip".
        name: The file's name.
        original_size: (width, height) as supplied.
        analysed_size: (width, height) of the frame the court was found in.
        record_size: (width, height) the match will be recorded at -
            measured for a clip, assumed for a photo.
        record_fps: Frame rate - measured for a clip, assumed (or None)
            for a photo.
        assumed: True when `record_size`/`record_fps` are assumptions.
        frames: Frames blended.
        notes: What was done to the picture, one sentence each.
    """

    kind: str
    name: str
    original_size: tuple[int, int]
    analysed_size: tuple[int, int]
    record_size: tuple[int, int]
    record_fps: float | None
    assumed: bool
    frames: int
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types."""
        return {
            "kind": self.kind,
            "name": self.name,
            "original_size": list(self.original_size),
            "analysed_size": list(self.analysed_size),
            "record_size": list(self.record_size),
            "record_fps": self.record_fps,
            "assumed": self.assumed,
            "frames": self.frames,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class CameraPose:
    """Where the camera is, recovered from the court homography.

    Attributes:
        height_m: Lens height above the court surface.
        setback_m: Distance behind the near baseline (negative: on court).
        lateral_m: Sideways offset from the centre line; + is the camera's
            right.
        tilt_down_deg: How far the optical axis points below horizontal.
        yaw_deg: How far it points right (+) or left (-) of straight down
            the court.
        roll_deg: Rotation about the optical axis; + means the phone's
            right end is high.
        focal_px: Focal length in pixels of the analysed frame.
        hfov_deg: Horizontal field of view.
    """

    height_m: float
    setback_m: float
    lateral_m: float
    tilt_down_deg: float
    yaw_deg: float
    roll_deg: float
    focal_px: float
    hfov_deg: float

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types, rounded for display."""
        return {
            "height_m": round(self.height_m, 2),
            "setback_m": round(self.setback_m, 2),
            "lateral_m": round(self.lateral_m, 2),
            "tilt_down_deg": round(self.tilt_down_deg, 1),
            "yaw_deg": round(self.yaw_deg, 1),
            "roll_deg": round(self.roll_deg, 1),
            "focal_px": round(self.focal_px, 1),
            "hfov_deg": round(self.hfov_deg, 1),
        }


@dataclass(frozen=True)
class FarBaselineView:
    """The far baseline against the net tape, at the centre mark.

    Attributes:
        found: Whether the detector located the far baseline in the pixels.
        sight_height_at_net_m: Where the camera's line of sight to the far
            baseline crosses the net plane.
        tape_top_m: The real tape's top there (0.914 m at the centre).
        clearance_cm: `sight_height_at_net_m - tape_top_m`; + is visible.
        clearance_px: The same in image rows.
        zone_clear_px: How far above the detector's net-tape zone (and its
            padding) the far baseline sits, in rows. The far baseline can be
            found only when this is at least `min_far_clear_px`.
        row_fraction: The far baseline's row as a fraction of frame height.
        height_needed_m: Lens height at which it clears, at this setback.
        margin_m: The margin in the height rule (see the module docstring).
    """

    found: bool | None
    sight_height_at_net_m: float
    tape_top_m: float
    clearance_cm: float
    clearance_px: float
    zone_clear_px: float
    row_fraction: float
    height_needed_m: float
    margin_m: float

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types, rounded for display."""
        return {
            "found": self.found,
            "sight_height_at_net_m": round(self.sight_height_at_net_m, 3),
            "tape_top_m": round(self.tape_top_m, 3),
            "clearance_cm": round(self.clearance_cm, 1),
            "clearance_px": round(self.clearance_px, 1),
            "zone_clear_px": round(self.zone_clear_px, 1),
            "row_fraction": round(self.row_fraction, 3),
            "height_needed_m": round(self.height_needed_m, 2),
            "margin_m": round(self.margin_m, 3),
        }


@dataclass(frozen=True)
class Advice:
    """One adjustment.

    Attributes:
        kind: "height", "centre", "aim", "level", "tilt", "framing",
            "resolution", "frame_rate" or "light".
        severity: `FIX` (the far end or part of the court is lost without
            it), `IMPROVE` (better numbers) or `OK` (checked, fine).
        text: What to do, with the numbers.
    """

    kind: str
    severity: str
    text: str

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types."""
        return {"kind": self.kind, "severity": self.severity, "text": self.text}


@dataclass(frozen=True)
class Prediction:
    """A score expected if some advice is followed. Predicted, never measured.

    Attributes:
        label: What is changed, in words.
        record_size: (width, height) it assumes.
        height_m: Lens height it assumes.
        lateral_m: Sideways offset it assumes.
        tilt_down_deg: Tilt it re-aims to.
        far_depth_m_per_px: Predicted far-baseline depth resolution.
        far_visible: Whether the far baseline would clear the tape zone.
        lines_share: Share of template lines assumed found.
        setup_score: Predicted setup score.
    """

    label: str
    record_size: tuple[int, int]
    height_m: float
    lateral_m: float
    tilt_down_deg: float
    far_depth_m_per_px: float
    far_visible: bool
    lines_share: float
    setup_score: float

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types, marked as a prediction."""
        return {
            "label": self.label,
            "predicted": True,
            "record_size": list(self.record_size),
            "height_m": round(self.height_m, 2),
            "lateral_m": round(self.lateral_m, 2),
            "tilt_down_deg": round(self.tilt_down_deg, 1),
            "far_depth_m_per_px": round(self.far_depth_m_per_px, 3),
            "far_visible": self.far_visible,
            "lines_share": round(self.lines_share, 3),
            "setup_score": self.setup_score,
        }


@dataclass(frozen=True)
class Confirmation:
    """Whether the court was found in the same place when read more than one way.

    One reading of one picture can land on the wrong court: with a
    neighbouring court in view, which placement wins can flip with the
    exact frames blended (2026-08-18 part 2). So the picture is read
    several ways and the court is compared between readings with the rule
    the tracker uses to confirm its own calibration
    (`pipeline.same_placement`, `PipelineConfig.calibration_confirmations`).

    Attributes:
        method: "samplings" (a clip: all frames blended, then interleaved
            subsets) or "perturbations" (a photo, or a clip with too few
            frames: the picture as it is, scaled down, cropped).
        tried: Every reading, in order.
        agreeing: The readings that put the court where the reported one is.
        elsewhere: Readings that put it somewhere else, as (reading, pixels
            from the reported court).
        abstained: Readings that found no court (or one that failed the
            plausibility check), as (reading, reason).
        needed: Readings that must agree (`calibration_confirmations`).
        confirmed: True when at least `needed` agree and none disagree.
        note: One plain sentence for the person checking.
    """

    method: str
    tried: tuple[str, ...]
    agreeing: tuple[str, ...]
    elsewhere: tuple[tuple[str, float], ...]
    abstained: tuple[tuple[str, str], ...]
    needed: int
    confirmed: bool
    note: str

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types."""
        return {
            "method": self.method,
            "tried": list(self.tried),
            "agreeing": list(self.agreeing),
            "elsewhere": [{"reading": name, "px": round(px, 1)} for name, px in self.elsewhere],
            "abstained": [{"reading": name, "reason": why} for name, why in self.abstained],
            "needed": self.needed,
            "confirmed": self.confirmed,
            "note": self.note,
        }


@dataclass(frozen=True)
class SetupCheck:
    """The camera check's verdict - or why there is none.

    Attributes:
        reason: None when the court was found; otherwise why not, and every
            measured field below is empty.
        hints: For an abstention, what the picture itself suggests.
        source: What was analysed.
        score: The measured setup score (`CalibrationQuality.setup_score`).
        rating: "good", "fair" or "poor" (`calibrate.setup_advice`).
        headline: One sentence.
        ready: True when nothing is marked `FIX`.
        score_parts: The score's parts, each 0-1 (`setup_score_parts`).
        quality: The calibration's quality, as a dict.
        pose: The recovered camera.
        far_baseline: The far baseline against the tape.
        advice: Adjustments, most important first.
        predictions: Scores expected after following the advice,
            cumulative, each labelled as predicted.
        conditions: Lighting/colour remarks (`conditions.compare`).
        limits: What this check cannot know, one sentence each.
        confirmation: How the court was confirmed (or why it could not
            be); None when the picture was not read at all (upright).
        preview: Annotated RGB preview, or None.
    """

    reason: str | None
    hints: tuple[str, ...] = ()
    source: SourceInfo | None = None
    score: float | None = None
    rating: str | None = None
    headline: str | None = None
    ready: bool = False
    score_parts: dict | None = None
    quality: dict | None = None
    pose: CameraPose | None = None
    far_baseline: FarBaselineView | None = None
    advice: tuple[Advice, ...] = ()
    predictions: tuple[Prediction, ...] = ()
    conditions: tuple[str, ...] = ()
    limits: tuple[str, ...] = ()
    confirmation: Confirmation | None = None
    preview: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def ok(self) -> bool:
        """Whether the court was found and the camera measured."""
        return self.reason is None

    def to_dict(self) -> dict:
        """Serialises everything but the preview image.

        Returns:
            JSON-ready dict; "ok" says whether there is a verdict.
        """
        return {
            "ok": self.ok,
            "reason": self.reason,
            "hints": list(self.hints),
            "source": None if self.source is None else self.source.to_dict(),
            "score": self.score,
            "rating": self.rating,
            "headline": self.headline,
            "ready": self.ready,
            "score_parts": self.score_parts,
            "quality": self.quality,
            "pose": None if self.pose is None else self.pose.to_dict(),
            "far_baseline": None if self.far_baseline is None else self.far_baseline.to_dict(),
            "advice": [item.to_dict() for item in self.advice],
            "predictions": [item.to_dict() for item in self.predictions],
            "conditions": list(self.conditions),
            "limits": list(self.limits),
            "confirmation": None if self.confirmation is None else self.confirmation.to_dict(),
        }

    def preview_jpeg(self, quality: int = 85) -> bytes | None:
        """Encodes the preview as JPEG.

        Args:
            quality: JPEG quality, 0-100.

        Returns:
            The bytes, or None when there is no preview.
        """
        if self.preview is None:
            return None
        ok, encoded = cv2.imencode(
            ".jpg", self.preview[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
        )
        return encoded.tobytes() if ok else None


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------


def _project3(camera: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Maps (N, 3) court metres (z up) to (N, 2) pixels through a 3x4 camera."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    lifted = np.hstack([points, np.ones((len(points), 1))]) @ camera.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return lifted[:, :2] / lifted[:, 2:]


def tape_top_at(x: float) -> float:
    """The real net tape's top at a point along the net.

    Args:
        x: Court x, metres from the centre line.

    Returns:
        0.914 m at the centre rising to 1.07 m at the posts (a parabola,
        close to the real catenary).
    """
    share = min(1.0, (x / _HALF_SPAN_M) ** 2)
    return NET_HEIGHT_CENTRE_M + (NET_HEIGHT_POST_M - NET_HEIGHT_CENTRE_M) * share


def height_needed(setback_m: float, margin_m: float) -> float:
    """The lens height at which the far baseline clears the net tape.

    Args:
        setback_m: Distance behind the near baseline.
        margin_m: Clearance above the real centre tape (0.914 m) wanted at
            the net plane.

    Returns:
        ``(0.914 + margin) * (23.77 + setback) / 11.885``.
    """
    return (NET_HEIGHT_CENTRE_M + margin_m) * (COURT_LENGTH_M + setback_m) / _NET_TO_FAR_M


def recover_pose(
    homography: np.ndarray, image_size: tuple[int, int]
) -> tuple[CameraPose, np.ndarray] | None:
    """Recovers the camera's position and orientation from a court homography.

    Args:
        homography: 3x3 court-to-image matrix.
        image_size: (width, height) of the frame.

    Returns:
        (pose, 3x4 camera), or None when no real camera above the court
        fits.
    """
    width, height = image_size
    matrix = np.asarray(homography, dtype=float)
    if matrix[2] @ np.array([0.0, NET_Y_M, 1.0]) < 0:
        matrix = -matrix
    camera = court_module.camera_from_homography(matrix, image_size)
    if camera is None or not np.isfinite(camera).all():
        return None
    linear = camera[:, :3]
    depth_row = linear[2]
    focal = float(np.linalg.norm(linear[0] - (width / 2) * depth_row) / np.linalg.norm(depth_row))
    intrinsics = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]])
    rotation = np.linalg.solve(intrinsics, linear)
    left, _, right = np.linalg.svd(rotation)
    rotation = left @ right
    centre = -np.linalg.solve(linear, camera[:, 3])
    if np.linalg.det(rotation) <= 0 or centre[2] <= 0:
        return None
    forward, across = rotation[2], rotation[0]
    pose = CameraPose(
        height_m=float(centre[2]),
        setback_m=float(-centre[1]),
        lateral_m=float(centre[0]),
        tilt_down_deg=math.degrees(math.asin(max(-1.0, min(1.0, -forward[2])))),
        yaw_deg=math.degrees(math.atan2(forward[0], forward[1])),
        roll_deg=math.degrees(math.asin(max(-1.0, min(1.0, across[2])))),
        focal_px=focal,
        hfov_deg=math.degrees(2 * math.atan(width / 2 / focal)),
    )
    return pose, camera


def aimed_camera(
    centre: np.ndarray, focal_px: float, size: tuple[int, int], tilt_down_deg: float
) -> np.ndarray:
    """Builds a level camera pointing straight down the court.

    Args:
        centre: (x, y, z) lens position, court metres.
        focal_px: Focal length in pixels at `size`.
        size: (width, height).
        tilt_down_deg: Tilt below horizontal.

    Returns:
        The 3x4 projection.
    """
    width, height = size
    tilt = math.radians(tilt_down_deg)
    forward = np.array([0.0, math.cos(tilt), -math.sin(tilt)])
    across = np.array([1.0, 0.0, 0.0])
    down = np.cross(forward, across)
    rotation = np.stack([across, down, forward])
    intrinsics = np.array([[focal_px, 0, width / 2], [0, focal_px, height / 2], [0, 0, 1.0]])
    return intrinsics @ np.hstack([rotation, (-rotation @ centre)[:, None]])


def _rows(camera: np.ndarray, size: tuple[int, int]) -> tuple[float, float]:
    """(far baseline row, near baseline row) at the centre line, as frame fractions."""
    placed = _project3(camera, np.array([[0.0, COURT_LENGTH_M, 0.0], [0.0, 0.0, 0.0]]))
    return float(placed[0, 1] / size[1]), float(placed[1, 1] / size[1])


def best_tilt(
    centre: np.ndarray, focal_px: float, size: tuple[int, int], config: SetupCheckConfig
) -> float:
    """The tilt that puts the far baseline at the target row, keeping the near one in frame.

    Args:
        centre: Lens position.
        focal_px: Focal length at `size`.
        size: (width, height).
        config: Supplies the target row and the bottom margin.

    Returns:
        Tilt below horizontal, degrees.
    """
    low, high = -10.0, 70.0
    for _ in range(60):  # the far baseline rises in the frame as the tilt grows
        middle = (low + high) / 2
        far, _ = _rows(aimed_camera(centre, focal_px, size, middle), size)
        if far > config.target_far_row:
            low = middle
        else:
            high = middle
    tilt = (low + high) / 2
    _, near = _rows(aimed_camera(centre, focal_px, size, tilt), size)
    if near > config.near_row_max:
        # The court is taller than the frame from the target row down: tilt
        # further down until the near baseline is in, giving up headroom.
        low, high = tilt, 70.0
        for _ in range(60):
            middle = (low + high) / 2
            _, near = _rows(aimed_camera(centre, focal_px, size, middle), size)
            if near > config.near_row_max:
                low = middle
            else:
                high = middle
        tilt = high
    return tilt


def far_baseline_view(
    camera: np.ndarray,
    pose: CameraPose,
    size: tuple[int, int],
    found: bool | None,
    tracker: TrackerConfig,
    config: SetupCheckConfig,
) -> FarBaselineView:
    """Measures the far baseline against the net tape at the centre mark.

    Args:
        camera: 3x4 projection.
        pose: The camera's pose.
        size: (width, height) of the frame.
        found: Whether the detector located the far baseline.
        tracker: Supplies the tape zone's padding.
        config: Supplies the clearance wanted.

    Returns:
        The view.
    """
    lens = np.array([pose.lateral_m, -pose.setback_m, pose.height_m])
    share = (NET_Y_M - lens[1]) / (COURT_LENGTH_M - lens[1])
    sight = lens[2] * (1 - share)
    crossing = lens[0] * (1 - share)
    tape = tape_top_at(crossing)
    placed = _project3(
        camera,
        np.array(
            [
                [0.0, COURT_LENGTH_M, 0.0],
                [crossing, NET_Y_M, tape],
                [crossing, NET_Y_M, TAPE_ZONE_TOP_M],
            ]
        ),
    )
    pad = tracker.court.net_zone_pad * math.hypot(*size)
    distance = math.hypot(NET_Y_M - lens[1], lens[2] - TAPE_ZONE_TOP_M)
    margin = (TAPE_ZONE_TOP_M - NET_HEIGHT_CENTRE_M) + (
        pad + config.min_far_clear_px
    ) * distance / pose.focal_px
    return FarBaselineView(
        found=found,
        sight_height_at_net_m=float(sight),
        tape_top_m=float(tape),
        clearance_cm=float((sight - tape) * 100),
        clearance_px=float(placed[1, 1] - placed[0, 1]),
        zone_clear_px=float(placed[2, 1] - placed[0, 1] - pad),
        row_fraction=float(placed[0, 1] / size[1]),
        height_needed_m=height_needed(pose.setback_m, margin),
        margin_m=float(margin),
    )


def _lines_in_frame(
    homography: np.ndarray, kind: str, size: tuple[int, int], tracker: TrackerConfig
) -> set[str]:
    """Names the template lines with enough in-frame length to be found."""
    width, height = size
    template = court_template(kind)
    found = set()
    for line in template.lines:
        path = court_module.project(homography, np.linspace(line.start, line.end, 200))
        inside = (
            np.isfinite(path).all(axis=1)
            & (path[:, 0] >= 0)
            & (path[:, 0] < width)
            & (path[:, 1] >= 0)
            & (path[:, 1] < height)
        )
        steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
        length = float(np.where(inside[1:] & inside[:-1], steps, 0.0).sum())
        if length >= tracker.court.min_line_length * width:
            found.add(line.name)
    return found


def predict(
    label: str,
    centre: np.ndarray,
    focal_fraction: float,
    size: tuple[int, int],
    kind: str,
    fit_ratio: float,
    tracker: TrackerConfig,
    config: SetupCheckConfig,
) -> Prediction:
    """Predicts the setup score for a camera placed and aimed as advised.

    Args:
        label: What is changed, in words.
        centre: Lens position.
        focal_fraction: Focal length as a fraction of frame width (the same
            phone and zoom).
        size: (width, height) recorded.
        kind: Court template ("doubles" or "singles").
        fit_ratio: The measured residual as a fraction of its limit; kept,
            since it does not depend on where the camera is.
        tracker: Supplies the score's settings.
        config: Supplies the aim.

    Returns:
        The prediction. Assumes every line in frame is found - except the
        far baseline when it would not clear the tape zone.
    """
    focal = focal_fraction * size[0]
    tilt = best_tilt(centre, focal, size, config)
    camera = aimed_camera(centre, focal, size, tilt)
    homography = camera[:, [0, 1, 3]] / camera[2, 3]
    pose = CameraPose(
        height_m=float(centre[2]),
        setback_m=float(-centre[1]),
        lateral_m=float(centre[0]),
        tilt_down_deg=tilt,
        yaw_deg=0.0,
        roll_deg=0.0,
        focal_px=focal,
        hfov_deg=math.degrees(2 * math.atan(size[0] / 2 / focal)),
    )
    view = far_baseline_view(camera, pose, size, None, tracker, config)
    visible = view.zone_clear_px >= config.min_far_clear_px
    lines = _lines_in_frame(homography, kind, size, tracker)
    if not visible:
        lines.discard("far_baseline")
    share = len(lines) / len(court_template(kind).lines)
    far = calibrate._metres_per_pixel(homography, (0.0, COURT_LENGTH_M), (0.0, -0.5))
    limit = tracker.calibration.max_residual_px * math.hypot(*size)
    score = calibrate._setup_score(
        far, fit_ratio * limit, limit, share, tracker.calibration.max_far_depth_m_per_px
    )
    return Prediction(
        label=label,
        record_size=size,
        height_m=float(centre[2]),
        lateral_m=float(centre[0]),
        tilt_down_deg=tilt,
        far_depth_m_per_px=far,
        far_visible=visible,
        lines_share=share,
        setup_score=score,
    )


# --------------------------------------------------------------------------
# Reading the input
# --------------------------------------------------------------------------


def _fit_to(image: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, list[str]]:
    """Crops a photo to the recording's aspect (centre band) and scales it down to its size.

    Never scales up: stretching a small photo makes every line look thicker
    than paint, which the detector rightly refuses. A smaller photo is
    checked at its own size, and the note says so.
    """
    height, width = image.shape[:2]
    target_w, target_h = size
    aspect = target_w / target_h
    notes = []
    if width / height < aspect - 0.01:
        keep = round(width / aspect)
        top = (height - keep) // 2
        image = image[top : top + keep]
        notes.append(
            f"The photo was cropped to the {target_w}x{target_h} frame's shape (the middle "
            "band of the sensor, which is what video mode records). Phones that stabilise "
            "video crop further, so a few seconds of video in the recording mode is the "
            "more exact check."
        )
    elif width / height > aspect + 0.01:
        keep = round(height * aspect)
        left = (width - keep) // 2
        image = image[:, left : left + keep]
        notes.append(
            f"The photo was cropped at the sides to the {target_w}x{target_h} frame's shape."
        )
    if image.shape[1] > target_w:
        image = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)
    elif image.shape[1] < target_w:
        notes.append(
            f"The photo ({image.shape[1]}x{image.shape[0]}) is smaller than the recording "
            f"({target_w}x{target_h}), so it was checked at its own size: its score and "
            "metres per pixel are for that size. Predictions are for the recording."
        )
    return np.ascontiguousarray(image), notes


def load_input(
    path: Path | str, config: SetupCheckConfig, at: float = 0.0
) -> tuple[list[np.ndarray], SourceInfo]:
    """Reads a photo, or a few frames of a clip.

    Args:
        path: An image or a video.
        config: Supplies the assumed recording mode and the clip sampling.
        at: Where in a video sampling starts, seconds.

    Returns:
        (frames, source). A photo becomes one frame shaped like the
        recording; a clip gives up to `clip_frames` frames at its own size.

    Raises:
        SetupCheckError: If the file cannot be read as either.
    """
    path = Path(path)
    if not path.is_file():
        raise SetupCheckError(f"{path.name}: no such file.")
    suffix = path.suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raw = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if raw is not None:
            image = raw[:, :, ::-1]
            height, width = image.shape[:2]
            if height > width:
                return [np.ascontiguousarray(image)], SourceInfo(
                    "photo",
                    path.name,
                    (width, height),
                    (width, height),
                    config.record_size,
                    config.record_fps,
                    True,
                    1,
                )
            fitted, notes = _fit_to(image, config.record_size)
            return [fitted], SourceInfo(
                kind="photo",
                name=path.name,
                original_size=(width, height),
                analysed_size=(fitted.shape[1], fitted.shape[0]),
                record_size=config.record_size,
                record_fps=config.record_fps,
                assumed=True,
                frames=1,
                notes=tuple(notes),
            )
        if suffix in IMAGE_SUFFIXES:
            raise SetupCheckError(
                f"{path.name}: this image could not be read. Save it as JPEG or PNG "
                "(an iPhone's HEIC photo is not readable here) and try again."
            )
    try:
        info = video_stage.probe(path)
    except video_stage.VideoError as error:
        raise SetupCheckError(f"{path.name}: not a readable photo or video ({error}).") from error
    span = min(config.clip_seconds, max(0.0, info.duration - at - 0.1))
    count = max(1, config.clip_frames)
    times = [at + span * (k + 0.5) / count for k in range(count)]
    frames = []
    for moment in times:
        try:
            frames.append(np.asarray(video_stage.frame_at(path, moment).image))
        except video_stage.VideoError as error:
            logger.info("Setup check: no frame at %.2fs: %s", moment, error)
    if not frames:
        raise SetupCheckError(f"{path.name}: no frame could be decoded from this video.")
    notes = []
    if len(frames) < count:
        notes.append(f"{count - len(frames)} of {count} sampled frames could not be decoded.")
    return frames, SourceInfo(
        kind="clip",
        name=path.name,
        original_size=(info.width, info.height),
        analysed_size=(info.width, info.height),
        record_size=(info.width, info.height),
        record_fps=info.nominal_fps,
        assumed=False,
        frames=len(frames),
        notes=tuple(notes),
    )


# --------------------------------------------------------------------------
# The check
# --------------------------------------------------------------------------


def abstention_hints(
    frame: np.ndarray,
    tracker: TrackerConfig,
    config: SetupCheckConfig,
    misplaced: bool = False,
) -> tuple[str, ...]:
    """Says what the picture itself suggests went wrong.

    Each hint is a measurement with a threshold, not a diagnosis: the
    detector's own reason is the authority.

    Args:
        frame: The analysed RGB frame.
        tracker: Supplies the line-detection settings.
        config: Supplies the thresholds.
        misplaced: The detector found lines that fit a court only from a
            camera beside it or far behind it (`court.outside_camera_bounds`);
            the first hint then says where to stand.

    Returns:
        Hints, most likely first; always ends with the setup basics.
    """
    hints = []
    if misplaced:
        hints.append(
            "The phone looks to be beside the court or far behind it. Stand behind the middle "
            "of the near baseline - the end you will film from - and point the phone straight "
            "down the court."
        )
    height, width = frame.shape[:2]
    grey = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2GRAY)
    brightness = float(grey.mean())
    if height > width:
        hints.append(
            "The picture is upright. Hold the phone sideways (landscape) - the tracker "
            "needs the court's width across the frame."
        )
    dark = brightness < config.dark_brightness
    if dark:
        hints.append(
            f"Too dark: mean brightness {brightness:.0f} of 255. Court lines need light to "
            "stand out - check again with the floodlights on, or in daylight."
        )
    sharpness = float(cv2.Laplacian(grey, cv2.CV_64F).var())
    if sharpness < config.blur_variance and not dark:  # darkness alone flattens detail
        hints.append(
            f"The picture looks blurred (sharpness {sharpness:.0f}). Wipe the lens and let the "
            "phone focus on the court before taking it."
        )
    share = float((court_module.line_mask(frame, tracker.court) > 0).mean())
    if share < config.min_line_share:
        hints.append(
            "Hardly any court-line paint is in view - the court may be out of frame, too "
            "small, or seen from the side."
        )
    hints.append(
        "Stand behind the middle of a baseline, phone landscape, with both baselines and "
        "both sidelines in the frame."
    )
    return tuple(hints)


def _plain_preview(frame: np.ndarray, config: SetupCheckConfig) -> np.ndarray:
    """The analysed frame, scaled to the preview width."""
    height, width = frame.shape[:2]
    if width <= config.preview_width:
        return np.ascontiguousarray(frame).copy()
    scale = config.preview_width / width
    return cv2.resize(
        np.ascontiguousarray(frame),
        (config.preview_width, round(height * scale)),
        interpolation=cv2.INTER_AREA,
    )


def _dashed(canvas: np.ndarray, path: np.ndarray, colour, thickness: int) -> None:
    """Draws a dashed polyline."""
    for index in range(0, len(path) - 1, 2):
        start = tuple(int(v) for v in np.round(path[index]))
        end = tuple(int(v) for v in np.round(path[index + 1]))
        cv2.line(canvas, start, end, colour, thickness, cv2.LINE_AA)


def _label(canvas: np.ndarray, text: str, at: tuple[int, int], scale: float) -> None:
    """Writes text on a dark plate, so it reads on any background."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    weight = max(1, round(scale * 2))
    (w, h), base = cv2.getTextSize(text, font, scale, weight)
    x, y = at
    x = max(0, min(x, canvas.shape[1] - w - 8))
    y = max(h + 6, min(y, canvas.shape[0] - base - 4))
    cv2.rectangle(canvas, (x - 4, y - h - 6), (x + w + 4, y + base + 2), (11, 21, 21), -1)
    cv2.putText(canvas, text, (x, y), font, scale, (251, 248, 240), weight, cv2.LINE_AA)


FOUND_RGB = (40, 205, 140)
MISSING_RGB = (240, 110, 80)
TAPE_RGB = (255, 214, 0)


def annotate(
    frame: np.ndarray,
    calibration: Calibration,
    camera: np.ndarray,
    found_lines: set[str],
    view: FarBaselineView,
    score: float,
    config: SetupCheckConfig,
) -> np.ndarray:
    """Draws what was found over the analysed frame.

    Found court lines are green, lines the detector did not find (drawn
    where the calibration puts them) dashed orange, the real net tape's top
    yellow. A 3x inset shows the far baseline against the tape.

    Args:
        frame: The analysed RGB frame.
        calibration: Its calibration.
        camera: The recovered 3x4 camera.
        found_lines: Names of the lines the detector found.
        view: The far baseline against the tape.
        score: The setup score.
        config: Supplies the preview width.

    Returns:
        A new RGB image, `preview_width` wide at most.
    """
    canvas = np.ascontiguousarray(frame).copy()
    height, width = canvas.shape[:2]
    thick = max(1, round(width / 960))
    template = court_template(calibration.template_kind)
    for line in template.lines:
        path = calibration.to_image(np.linspace(line.start, line.end, 80))
        path = path[np.isfinite(path).all(axis=1)]
        if line.name in found_lines:
            cv2.polylines(
                canvas, [np.round(path).astype(np.int32)], False, FOUND_RGB, thick, cv2.LINE_AA
            )
        else:
            _dashed(canvas, path, MISSING_RGB, thick)
    net = np.array([[x, NET_Y_M, tape_top_at(x)] for x in np.linspace(-6.4, 6.4, 60)])
    tape = _project3(camera, net)
    cv2.polylines(canvas, [np.round(tape).astype(np.int32)], False, TAPE_RGB, thick, cv2.LINE_AA)

    centre = calibration.to_image([(0.0, COURT_LENGTH_M)])[0]
    zoom = 3
    half_w, half_h = max(60, width // 16), max(24, height // 24)
    cx = int(np.clip(round(centre[0]), half_w, width - half_w))
    cy = int(np.clip(round(centre[1]), half_h, height - half_h))
    crop = canvas[cy - half_h : cy + half_h, cx - half_w : cx + half_w]
    inset = cv2.resize(
        crop, (crop.shape[1] * zoom, crop.shape[0] * zoom), interpolation=cv2.INTER_NEAREST
    )
    margin = max(8, width // 120)
    ih, iw = inset.shape[:2]
    if iw + 2 * margin < width and ih + 2 * margin < height:
        canvas[margin : margin + ih, margin : margin + iw] = inset
        cv2.rectangle(canvas, (margin, margin), (margin + iw, margin + ih), (251, 248, 240), thick)
        _label(
            canvas,
            f"far baseline vs net tape, {zoom}x",
            (margin + 6, margin + ih + 28),
            0.5 * width / 960,
        )
    state = (
        "far baseline found"
        if view.found
        else f"far baseline NOT found ({view.clearance_px:+.0f} px vs tape top)"
    )
    _label(canvas, f"setup {score:.0f}/100 - {state}", (margin, height - margin), 0.6 * width / 960)
    return _plain_preview(canvas, config)


def _advise(
    source: SourceInfo,
    pose: CameraPose,
    view: FarBaselineView,
    camera: np.ndarray,
    size: tuple[int, int],
    near_corners_in: bool,
    far_m_per_px: float,
    config: SetupCheckConfig,
    far_reason: str | None = None,
) -> list[Advice]:
    """Turns the measured pose into adjustments.

    A far baseline the detector missed is blamed on height only when the
    geometry says the tape hides it; otherwise height is not the problem and
    the detector's own reason is passed on.
    """
    advice: list[Advice] = []
    per_metre_cm = 100 * (NET_HEIGHT_CENTRE_M + view.margin_m) / _NET_TO_FAR_M
    hidden = view.zone_clear_px < config.min_far_clear_px
    if not view.found and not hidden:
        advice.append(
            Advice(
                "far_line",
                FIX,
                f"The far baseline should show {view.clearance_px:.0f} px above the net tape "
                "from here, but the tracker did not find it"
                + (f" ({far_reason})" if far_reason else "")
                + ". Height is not the problem: check it is inside the frame, not hidden by a "
                "player, a bag or a shadow, and that the lens is clean and focused. Worn far-end "
                "paint has the same effect.",
            )
        )
    if not view.found and hidden:
        advice.append(
            Advice(
                "height",
                FIX,
                f"Raise the phone from {pose.height_m:.2f} m to at least "
                f"{view.height_needed_m:.2f} m. At your {pose.setback_m:.2f} m behind the "
                f"baseline the far baseline sits {view.clearance_px:+.0f} px from the net "
                "tape's top and the tracker cannot see it. Moving further back does not help: "
                f"each metre back needs about {per_metre_cm:.0f} cm more height.",
            )
        )
    else:
        advice.append(
            Advice(
                "height",
                OK,
                f"Height is enough: the far baseline sits {view.clearance_px:.0f} px above the "
                f"tape (it needs {view.height_needed_m:.2f} m here; the phone is at "
                f"{pose.height_m:.2f} m).",
            )
        )
    if abs(pose.lateral_m) > config.centre_tolerance_m:
        way = "left" if pose.lateral_m > 0 else "right"
        advice.append(
            Advice(
                "centre",
                IMPROVE,
                f"Move {abs(pose.lateral_m):.1f} m to your {way} so the phone is behind the "
                "centre mark - both sidelines then look alike and the far corners stay in frame.",
            )
        )
    if abs(pose.yaw_deg) > config.yaw_tolerance_deg:
        way = "left" if pose.yaw_deg > 0 else "right"
        advice.append(
            Advice(
                "aim",
                IMPROVE,
                f"Turn the phone about {abs(pose.yaw_deg):.0f} degrees to the {way} so it "
                "points straight down the court.",
            )
        )
    if abs(pose.roll_deg) > config.roll_tolerance_deg:
        end = "right" if pose.roll_deg > 0 else "left"
        advice.append(
            Advice(
                "level",
                IMPROVE,
                f"Level the phone: it is rolled {abs(pose.roll_deg):.1f} degrees "
                f"(its {end} end is high).",
            )
        )
    far_row, near_row = _rows(camera, size)
    lens = np.array([pose.lateral_m, -pose.setback_m, pose.height_m])
    wanted = best_tilt(lens, pose.focal_px, size, config)
    low, high = config.far_row_band
    if near_row > config.near_row_max:
        advice.append(
            Advice(
                "framing",
                FIX,
                "The near baseline is at or below the bottom edge. Tilt the phone down a "
                "little; if the far baseline then leaves the top, move back or use a wider "
                "lens.",
            )
        )
    elif not low <= far_row <= high and abs(wanted - pose.tilt_down_deg) >= (
        config.tilt_tolerance_deg
    ):
        way = "down" if wanted > pose.tilt_down_deg else "up"
        advice.append(
            Advice(
                "tilt",
                FIX if far_row < 0 else IMPROVE,  # above the top edge: the far end is lost
                f"Tilt the phone {way} about {abs(wanted - pose.tilt_down_deg):.0f} degrees "
                f"(to {wanted:.0f} below horizontal). The far baseline is "
                f"{far_row:.0%} of the way down the frame; about {config.target_far_row:.0%} "
                "leaves room for the far player and fills more of the frame with court, which "
                "sharpens the far end slightly. Re-aim after any height change.",
            )
        )
    if not near_corners_in:
        advice.append(
            Advice(
                "framing",
                FIX,
                "A near corner of the singles court is outside the frame. Move back, centre "
                "the phone, or use a wider lens.",
            )
        )
    record_w, record_h = source.record_size
    fps = source.record_fps
    known = "" if not source.assumed else " (assumed for a photo - a photo cannot tell)"
    if record_h < 2160:
        advice.append(
            Advice(
                "resolution",
                IMPROVE,
                f"Record in 4K (3840x2160) at 60 fps if the phone holds 60 fps at 4K for the "
                f"whole match: it halves the far end's {far_m_per_px:.2f} m per pixel. The "
                f"recording mode here is {record_w}x{record_h}{known}.",
            )
        )
    else:
        advice.append(Advice("resolution", OK, f"Recording at {record_w}x{record_h}."))
    if fps is None:
        advice.append(
            Advice(
                "frame_rate",
                IMPROVE,
                "Set the camera to 60 fps: the ball tracker was tuned on 60 fps footage. "
                "(A photo cannot say what the video will use.)",
            )
        )
    elif fps < config.min_fps:
        advice.append(
            Advice(
                "frame_rate",
                IMPROVE,
                f"This clip is {fps:.0f} fps. Use 60 fps: the ball tracker was tuned on 60 fps, "
                "and a fast ball moves too far between frames at 30.",
            )
        )
    else:
        advice.append(Advice("frame_rate", OK, f"{fps:.0f} fps."))
    order = {FIX: 0, IMPROVE: 1, OK: 2}
    return sorted(advice, key=lambda item: order[item.severity])


def _limits(source: SourceInfo) -> tuple[str, ...]:
    """What this check cannot know."""
    limits = [
        "The camera position is recovered from the court lines assuming a centred lens "
        "without distortion; a wide (0.5x) lens bends lines and makes it less exact.",
        "Predicted scores are geometry, not measurements: they keep this phone and zoom, "
        "re-aim the camera and assume every court line in frame is then found.",
        "The check sees the court once. A mount that sags or is bumped during the match "
        "is not something it can predict.",
    ]
    if source.kind == "photo":
        limits.append(
            "A photo's framing can differ from video mode (video crops the sensor, more with "
            "stabilisation on). Five seconds of video in the recording mode is more exact."
        )
        limits.append(
            "One photo cannot confirm the court: with a neighbouring court or other straight "
            "edges in view, one moment can fit the wrong place. Five seconds of video is read "
            "several ways and a court is reported only when the readings agree."
        )
    return tuple(limits)


def _placement_reason(reason: str) -> str:
    """Rewords a camera-position abstention for a camera still being placed.

    The detector's wording is written for the tracker, whose camera is
    already in place, so it blames another court's lines. Before a match the
    likelier cause is the phone itself standing beside the court or far
    behind it, so that is said instead; any camera position the detector
    measured is kept.

    Args:
        reason: A reason `court.outside_camera_bounds` accepts.

    Returns:
        The reason to show.
    """
    found = (
        ""
        if reason == court_module.BESIDE_OR_FAR_BEHIND
        else " " + reason.removesuffix(court_module.WRONG_COURT_TAIL)
    )
    return (
        "The court could not be measured from where the phone stands: the lines in view fit "
        "a court only as seen from beside it or far behind it, not from behind its near "
        "baseline." + found
    )


# --------------------------------------------------------------------------
# Confirming the court
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Reading:
    """One reading of the picture and the court it found.

    Attributes:
        label: What was read, for the person ("all 9 frames", "scaled to 80%").
        image: The analysed frame the reading stands for, full size.
        result: Its calibration, mapped to `image`'s pixels, or the
            abstention.
        rejected: Why a calibration that was found is not believed
            (`paint_in_front`); None when it is, or when there is none.
    """

    label: str
    image: np.ndarray = field(repr=False)
    result: CalibrationResult
    rejected: str | None = None

    @property
    def ok(self) -> bool:
        """Whether this reading found a court that is believed."""
        return self.result.ok and self.rejected is None

    @property
    def reason(self) -> str | None:
        """Why this reading has no court; None when it has one."""
        return None if self.ok else (self.rejected or self.result.reason)


def views(
    frames: list[np.ndarray], config: SetupCheckConfig
) -> tuple[str, list[tuple[str, np.ndarray, np.ndarray | None]]]:
    """The ways the picture is read.

    A clip with enough frames is read as all of them blended and as each
    interleaved subset blended on its own - the frame choice is exactly
    what flipped the fit between courts on 2026-08-18 part 2. A photo (or
    a clip with too few frames) is read as it is, scaled down and cropped:
    none of these changes what is in view, so a fit that moves with them
    was balanced between two placements.

    Args:
        frames: Same-sized RGB frames (one for a photo).
        config: Supplies the samplings and the perturbations.

    Returns:
        (method, [(label, image to fit, 3x3 map from its pixels to the
        full frame's, or None when they are the same)]). The first view is
        always the whole picture.
    """
    full = court_module.median_frame(frames)
    if len(frames) >= max(2, config.min_sampled_frames):
        found = [(f"all {len(frames)} frames", full, None)]
        step = max(1, config.clip_samplings)
        for first in range(min(step, len(frames))):
            subset = frames[first::step]
            numbers = ", ".join(str(first + 1 + step * k) for k in range(len(subset)))
            found.append((f"frames {numbers}", court_module.median_frame(subset), None))
        return "samplings", found
    height, width = full.shape[:2]
    found = [("the picture as it is", full, None)]
    if 0.0 < config.photo_scale < 1.0:
        size = (round(width * config.photo_scale), round(height * config.photo_scale))
        small = cv2.resize(full, size, interpolation=cv2.INTER_AREA)
        back = np.diag([width / size[0], height / size[1], 1.0])
        found.append((f"scaled to {config.photo_scale:.0%}", small, back))
    if 0.0 < config.photo_crop < 0.5:
        dx, dy = round(width * config.photo_crop), round(height * config.photo_crop)
        cut = np.ascontiguousarray(full[dy : height - dy, dx : width - dx])
        back = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])
        found.append((f"cropped by {config.photo_crop:.0%} at each edge", cut, back))
    return "perturbations", found


def _onto_frame(
    calibration: Calibration, back: np.ndarray, size: tuple[int, int], tracker: TrackerConfig
) -> Calibration:
    """Re-expresses a calibration of a scaled or cropped view in the full frame's pixels.

    The homography is mapped, and so is every figure of its quality that is
    counted in pixels: the metres one pixel covers are measured again on the
    mapped homography, the residuals and the line bow scaled, and the setup
    score recombined against the full frame's residual limit - otherwise a
    scaled reading reported as the tightest would show a far end coarser by
    the scale (0.35 against 0.28 m/px at 80%). Shares (support, lines found)
    and metres on the court do not depend on the pixel size and are kept.

    Args:
        calibration: The view's calibration, in the view's pixels.
        back: 3x3 map from the view's pixels to the full frame's.
        size: The full frame's (width, height).
        tracker: Supplies the residual limit and the far-depth scale of the score.

    Returns:
        The calibration in the full frame's pixels.
    """
    homography = back @ calibration.homography
    moved = replace(
        calibration, homography=homography, inverse=np.linalg.inv(homography), image_size=size
    )
    quality = calibration.quality
    scale = math.sqrt(abs(float(np.linalg.det(back[:2, :2]))))

    def metres_per_pixel(at: tuple[float, float], toward: tuple[float, float]) -> float:
        here, there = moved.to_image([at, (at[0] + toward[0], at[1] + toward[1])])
        return math.hypot(*toward) / float(np.linalg.norm(there - here))

    far = metres_per_pixel((0.0, COURT_LENGTH_M), (0.0, -0.5))
    residual = quality.residual_px_median * scale
    lines = quality.lines_found
    share = None if lines is None else len(lines) / len(court_template(moved.template_kind).lines)
    settings = tracker.calibration
    score = calibrate._setup_score(
        far,
        residual,
        settings.max_residual_px * math.hypot(*size),
        share,
        settings.max_far_depth_m_per_px,
    )
    bow = quality.line_bow_px
    return replace(
        moved,
        quality=replace(
            quality,
            residual_px_median=residual,
            residual_px_max=quality.residual_px_max * scale,
            near_depth_m_per_px=metres_per_pixel((0.0, 0.0), (0.0, 0.5)),
            far_depth_m_per_px=far,
            far_lateral_m_per_px=metres_per_pixel((0.0, COURT_LENGTH_M), (0.5, 0.0)),
            setup_score=score,
            line_bow_px=None if bow is None else bow * scale,
        ),
    )


def _ground_side(calibration: Calibration, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Court positions of image points, and whether each is on the court's side of the horizon."""
    lifted = np.hstack([points, np.ones((len(points), 1))]) @ calibration.inverse.T
    centre = calibration.to_image([(0.0, NET_Y_M)])[0]
    sign = np.sign((calibration.inverse @ np.append(centre, 1.0))[2])
    ground = np.sign(lifted[:, 2]) == sign
    with np.errstate(divide="ignore", invalid="ignore"):
        on_court = lifted[:, :2] / lifted[:, 2:3]
    return on_court, ground


def paint_in_front(
    calibration: Calibration,
    frame: np.ndarray,
    tracker: TrackerConfig,
    config: SetupCheckConfig,
) -> float:
    """The longest painted line a fit puts between the camera and its near baseline.

    The camera stands behind the near baseline, so in a right fit the
    picture below that line shows run-off ground and nothing painted. A
    court fitted to trees, sky, a fence or a building puts its near
    baseline high in the picture, leaving the real court's long lines
    "in front" of it - which no court can have. "In front" is judged on
    the court (`front_margin_m`) and in the picture (`front_margin_rows`
    below the near baseline), because a wildly magnified fit can put the
    real lines a picture's width away yet under a metre in front of it.
    Uses the detector's own line mask and segment finder, unchanged.

    Args:
        calibration: The fit, in `frame`'s pixels.
        frame: The analysed RGB frame.
        tracker: Supplies the line-detection settings.
        config: Supplies `front_margin_m` and `front_margin_rows`.

    Returns:
        The longest such segment as a share of the frame width; 0 when
        there is none.
    """
    segments = court_module.find_segments(
        court_module.line_mask(frame, tracker.court), tracker.court
    )
    if not len(segments):
        return 0.0
    points = segments.reshape(-1, 2)
    on_court, ground = _ground_side(calibration, points)
    front = (ground & (on_court[:, 1] < -config.front_margin_m)).reshape(-1, 2).all(axis=1)
    half = DOUBLES_WIDTH_M / 2
    left, right = calibration.to_image([(-half, 0.0), (half, 0.0)])
    net = calibration.to_image([(0.0, NET_Y_M)])[0]
    along = right - left
    normal = np.array([-along[1], along[0]]) / np.hypot(*along)
    towards_camera = normal * np.sign(np.dot(left - net, normal))
    below = ((points - left) @ towards_camera).reshape(-1, 2)
    front |= (below > config.front_margin_rows * frame.shape[0]).all(axis=1)
    if not front.any():
        return 0.0
    lengths = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])
    return float(lengths[front].max() / frame.shape[1])


def read_view(
    label: str,
    image: np.ndarray,
    back: np.ndarray | None,
    frame: np.ndarray,
    tracker: TrackerConfig,
    config: SetupCheckConfig,
) -> Reading:
    """Fits the court to one view and checks the fit is somewhere a court can be.

    Args:
        label: The view's name.
        image: What is fitted.
        back: Map from `image`'s pixels to `frame`'s, or None when `image`
            is a full frame itself.
        frame: The full frame the reading stands for.
        tracker: Court detection and calibration settings (unchanged).
        config: Supplies the plausibility limits.

    Returns:
        The reading.
    """
    result: CalibrationResult = calibrate.calibrate_frame(image, tracker)
    target = image if back is None else frame
    if not result.ok:
        return Reading(label, target, result)
    if back is not None:
        size = (frame.shape[1], frame.shape[0])
        calibration = _onto_frame(result.calibration, back, size, tracker)
        result = replace(result, calibration=calibration, quality=calibration.quality)
    share = paint_in_front(result.calibration, target, tracker, config)
    rejected = None
    if share > config.max_front_paint:
        rejected = (
            "The court that fitted best lies above painted lines nearer the camera than its "
            f"own near baseline (one {share:.0%} of the frame wide, where only run-off ground "
            "can be), so it was fitted to straight edges higher in the picture - trees, a "
            "fence, a building or another court - not to the court in front of the phone."
        )
        logger.info("Setup check: %s rejected: %s", label, rejected)
    return Reading(label, target, result, rejected)


def confirm(
    method: str, readings: list[Reading], tracker: TrackerConfig
) -> tuple[Confirmation, Reading | None]:
    """Groups the readings' courts by the tracker's own same-placement rule.

    The reading of the whole picture anchors the group when it found a
    court; otherwise the largest group does (the earliest on a tie). Of the
    readings in the group, the one whose court lies most on painted line
    (`CalibrationQuality.support`) is reported: readings inside the jump
    limit are the same court, but not equally tight on it.

    Args:
        method: "samplings" or "perturbations" (see `views`).
        readings: Every reading, the whole picture first.
        tracker: Supplies `PipelineConfig.max_recalibrate_jump` and
            `calibration_confirmations`.

    Returns:
        (the confirmation, the reading to report - None when no reading
        found a court).
    """
    fraction = tracker.pipeline.max_recalibrate_jump
    needed = max(1, tracker.pipeline.calibration_confirmations)
    found = [(index, reading.result) for index, reading in enumerate(readings) if reading.ok]
    abstained = tuple((r.label, str(r.reason)) for r in readings if not r.ok)
    tried = tuple(r.label for r in readings)
    if not found:
        note = (
            f"None of the {len(readings)} readings of the picture found a court that "
            "could be believed."
        )
        return Confirmation(method, tried, (), (), abstained, needed, False, note), None
    groups = [pipeline_stage.same_placement(found, item[1].calibration, fraction) for item in found]
    group = groups[0] if found[0][0] == 0 else max(groups, key=len)
    anchor = readings[group[0][0]]
    members = {index for index, _ in group}
    elsewhere = tuple(
        (readings[index].label, calibrate.drift_px(anchor.result.calibration, result.calibration))
        for index, result in found
        if index not in members
    )
    agreeing = tuple(readings[index].label for index in sorted(members))
    confirmed = len(agreeing) >= needed and not elsewhere
    limit = pipeline_stage.jump_limit_px(anchor.result.calibration, fraction)
    if elsewhere:
        far = max(elsewhere, key=lambda item: item[1])
        note = (
            f"Two courts may be in view, or straight edges elsewhere fit as well as the court: "
            f"reading {far[0]} put the court {far[1]:.0f} px from where {anchor.label} put it - "
            f"more than the {limit:.0f} px the tracker allows for the same court."
        )
    elif confirmed:
        note = (
            f"The same court was found in {len(agreeing)} of {len(readings)} readings "
            f"({'; '.join(agreeing)}), within the {limit:.0f} px the tracker allows."
        )
        if method == "perturbations":
            note += (
                " One picture is still one moment: five seconds of video can confirm the court "
                "across frames."
            )
    else:
        note = (
            f"Only {len(agreeing)} of {len(readings)} readings found a court "
            f"({'; '.join(agreeing)}) and the tracker wants {needed} to agree before it "
            "trusts one."
        )
    confirmation = Confirmation(
        method, tried, agreeing, elsewhere, abstained, needed, confirmed, note
    )
    best = max(group, key=lambda item: _support(item[1]))
    return confirmation, readings[best[0]]


def _support(result: CalibrationResult) -> float:
    """How much of a fit's in-frame court lies on painted line; 0 when unmeasured."""
    quality = result.quality
    return 0.0 if quality is None or quality.support is None else float(quality.support)


READING_RGB = ((40, 205, 140), (240, 110, 80), (80, 160, 255), (255, 214, 0))


def readings_preview(readings: list[Reading], config: SetupCheckConfig) -> np.ndarray:
    """Draws each reading's court in its own colour over the whole picture.

    Shown when the readings disagree or cannot confirm each other, so the
    person can see which lines were taken for the court.

    Args:
        readings: Every reading, the whole picture first.
        config: Supplies the preview width.

    Returns:
        A new RGB image, `preview_width` wide at most.
    """
    canvas = np.ascontiguousarray(readings[0].image).copy()
    height, width = canvas.shape[:2]
    thick = max(1, round(width / 640))
    scale = 0.6 * width / 960
    row = round(40 * width / 960)
    for index, reading in enumerate(readings):
        colour = READING_RGB[index % len(READING_RGB)]
        if reading.ok or reading.rejected is not None:
            calibration = reading.result.calibration
            for line in court_template(calibration.template_kind).lines:
                points = np.linspace(line.start, line.end, 80)
                path = calibration.to_image(points)
                _, ground = _ground_side(calibration, path)
                keep = ground & np.isfinite(path).all(axis=1) & (np.abs(path) < 1e5).all(axis=1)
                if keep.sum() >= 2:
                    cv2.polylines(
                        canvas, [np.round(path[keep]).astype(np.int32)], False, colour, thick
                    )
        state = (
            "abstained"
            if reading.result.calibration is None
            else ("rejected" if reading.rejected else "court")
        )
        y = row * (index + 1)
        cv2.rectangle(canvas, (8, y - row // 2), (8 + row // 2, y), colour, -1)
        _label(canvas, f"{reading.label}: {state}", (16 + row // 2, y), scale)
    return _plain_preview(canvas, config)


def _distinct(frames: list[np.ndarray]) -> list[np.ndarray]:
    """The frames with exact repeats left out, in order.

    A clip shorter than the span sampled (or sampled near its end) gives the
    same decoded frame more than once; blending subsets of repeats would
    read one picture several times and count it as agreement.

    Args:
        frames: Decoded frames.

    Returns:
        Each different frame once, first occurrence kept.
    """
    kept: list[np.ndarray] = []
    for frame in frames:
        if not any(np.array_equal(frame, seen) for seen in kept):
            kept.append(frame)
    return kept


AMBIGUOUS_FIT = "Two different court placements fit"
"""How the detector's abstention begins when two placements score almost alike
(`court.detect_court`) - the sign of a neighbouring court or other straight
edges in view, not of a phone that moved."""


def _ambiguous(abstained: tuple[tuple[str, str], ...]) -> bool:
    """Whether any reading abstained because two placements fit almost equally well."""
    return any(why.startswith(AMBIGUOUS_FIT) for _, why in abstained)


FRAME_ONLY_YOUR_COURT = (
    "Frame only the court you will play on: stand behind the middle of its near "
    "baseline and aim straight down it, so a neighbouring court's lines sit at the "
    "edge of the picture or out of it."
)


def _unconfirmed_hints(confirmation: Confirmation, method: str, noun: str) -> list[str]:
    """What to do when the readings disagree or too few found the court.

    Args:
        confirmation: The readings' confirmation.
        method: "samplings" or "perturbations".
        noun: "photo" or "clip" - what the person sent.

    Returns:
        Hints, most likely first.
    """
    hints = []
    if confirmation.elsewhere or _ambiguous(confirmation.abstained):
        hints.append(FRAME_ONLY_YOUR_COURT)
    if method == "samplings":
        hints.append(
            "Keep the phone mounted and still for the whole clip, with nobody standing on the "
            "lines, and try again."
        )
    elif noun == "photo":
        hints.append("Take five seconds of video from the same spot instead of a photo.")
    else:
        hints.append("Take five seconds of video from the same spot.")
    return hints


def check_frames(
    frames: list[np.ndarray],
    source: SourceInfo,
    config: SetupCheckConfig | None = None,
    tracker: TrackerConfig | None = None,
) -> SetupCheck:
    """Runs the camera check on frames already read.

    Args:
        frames: One or more same-sized RGB frames; blended by median.
        source: What they are.
        config: Check settings.
        tracker: Tracker settings (court detection and calibration).

    Returns:
        The check, or an abstention with the reason and hints.
    """
    config = config or SetupCheckConfig()
    tracker = tracker or TrackerConfig()
    distinct = _distinct(frames)
    if len(distinct) < len(frames):
        source = replace(
            source,
            frames=len(distinct),
            notes=(
                *source.notes,
                f"{len(frames) - len(distinct)} of the {len(frames)} sampled frames repeat "
                f"an earlier one exactly, so {len(distinct)} different frame(s) were read - "
                "a repeat is not a second look at the court.",
            ),
        )
    frames = distinct
    frame = court_module.median_frame(frames)
    height, width = frame.shape[:2]
    if height > width:
        return SetupCheck(
            reason="The picture is upright (portrait); the court check needs landscape.",
            hints=abstention_hints(frame, tracker, config),
            source=source,
            limits=_limits(source),
            preview=_plain_preview(frame, config),
        )
    noun = "photo" if source.kind == "photo" else "clip"
    method, ways = views(frames, config)
    readings = [
        read_view(label, image, back, frame, tracker, config) for label, image, back in ways
    ]
    confirmation, chosen = confirm(method, readings, tracker)
    if chosen is None:
        whole = readings[0]
        misplaced = whole.rejected is None and court_module.outside_camera_bounds(
            whole.result.reason
        )
        reason = f"The court could not be measured: {whole.reason}"
        set_aside = next((r for r in readings[1:] if r.rejected is not None), None)
        if whole.rejected is None and set_aside is not None:
            reason += (
                f" Reading {set_aside.label} found a court but it was set aside: "
                f"{set_aside.rejected}"
            )
        rejected = whole.rejected is not None or set_aside is not None
        return SetupCheck(
            reason=_placement_reason(whole.result.reason) if misplaced else reason,
            hints=(
                *([FRAME_ONLY_YOUR_COURT] if _ambiguous(confirmation.abstained) else []),
                *abstention_hints(frame, tracker, config, misplaced),
            ),
            source=source,
            limits=_limits(source),
            confirmation=confirmation,
            preview=(
                readings_preview(readings, config) if rejected else _plain_preview(frame, config)
            ),
        )
    if confirmation.elsewhere or (method == "samplings" and not confirmation.confirmed):
        return SetupCheck(
            reason=(
                f"The court could not be confirmed. {confirmation.note} Rather than guess, no "
                "court is reported; the preview draws each reading's court in its own colour."
            ),
            hints=(
                *_unconfirmed_hints(confirmation, method, noun),
                *abstention_hints(frame, tracker, config),
            ),
            source=source,
            limits=_limits(source),
            confirmation=confirmation,
            preview=readings_preview(readings, config),
        )
    frame, result = chosen.image, chosen.result
    height, width = frame.shape[:2]
    calibration = result.require()
    size = calibration.image_size
    recovered = recover_pose(calibration.homography, size)
    if recovered is None:
        return SetupCheck(
            reason=(
                "The court was found, but no real camera position fits it - often a wide lens "
                "bending the lines. Use the main (1x) lens and try again."
            ),
            hints=abstention_hints(frame, tracker, config),
            source=source,
            quality=calibration.quality.to_dict(),
            limits=_limits(source),
            preview=_plain_preview(frame, config),
        )
    pose, camera = recovered
    quality = calibration.quality
    template = court_template(calibration.template_kind)
    found_lines = set(quality.lines_found or ())
    view = far_baseline_view(camera, pose, size, quality.far_baseline_found, tracker, config)
    limit = tracker.calibration.max_residual_px * math.hypot(*size)
    lines_share = len(found_lines) / len(template.lines)
    parts = calibrate.setup_score_parts(
        quality.far_depth_m_per_px,
        quality.residual_px_median,
        limit,
        lines_share,
        tracker.calibration.max_far_depth_m_per_px,
    )
    corners = calibration.to_image([(-SINGLES_WIDTH_M / 2, 0.0), (SINGLES_WIDTH_M / 2, 0.0)])
    near_in = bool(
        ((corners[:, 0] >= 0) & (corners[:, 0] < width) & (corners[:, 1] < height)).all()
    )
    detection = result.detection
    advice = _advise(
        source,
        pose,
        view,
        camera,
        size,
        near_in,
        quality.far_depth_m_per_px,
        config,
        far_reason=None if detection is None else detection.rejected.get("far_baseline"),
    )

    scale = source.record_size[0] / width
    focal_fraction = pose.focal_px / width
    fit_ratio = min(1.0, quality.residual_px_median / limit)
    lens = np.array([pose.lateral_m, -pose.setback_m, pose.height_m])
    record = (round(width * scale), round(height * scale))
    steps = [("Re-aimed and levelled only", lens.copy())]
    moved = lens.copy()
    changes = []
    if not view.found and view.zone_clear_px < config.min_far_clear_px:
        moved[2] = max(moved[2], view.height_needed_m + 0.05)
        changes.append(f"raised to {moved[2]:.2f} m")
    if abs(pose.lateral_m) > config.centre_tolerance_m:
        moved[0] = 0.0
        changes.append("centred")
    if changes:
        steps.append((", ".join(changes).capitalize() + ", re-aimed", moved))
    predictions = [
        predict(
            label,
            centre,
            focal_fraction,
            record,
            calibration.template_kind,
            fit_ratio,
            tracker,
            config,
        )
        for label, centre in steps
    ]
    if record[1] < 2160:
        uhd = (3840, round(3840 * record[1] / record[0]))
        predictions.append(
            predict(
                f"{steps[-1][0]}, in 4K",
                steps[-1][1],
                focal_fraction,
                uhd,
                calibration.template_kind,
                fit_ratio,
                tracker,
                config,
            )
        )

    sampler = SceneSampler(calibration, 1)
    sampler.add(frame)
    remarks = conditions.compare(
        sampler.result(), conditions.load_reference(), tracker.retraining
    ).conditions
    for remark in remarks:
        advice.append(Advice("light", IMPROVE, remark[0].upper() + remark[1:] + "."))
    if not confirmation.confirmed:
        advice.insert(
            0,
            Advice(
                "confirm",
                FIX,
                f"{confirmation.note} "
                + ("One photo" if noun == "photo" else "A clip this short")
                + " cannot confirm the court: take five seconds of video from the same spot "
                "and check again before you trust this.",
            ),
        )
    summary = calibrate.setup_advice(quality, tracker.calibration)
    ready = not any(item.severity == FIX for item in advice)
    headline = summary.headline
    if not confirmation.confirmed:
        headline = (
            f"Court not confirmed: only {len(confirmation.agreeing)} of "
            f"{len(confirmation.tried)} readings of this {noun} found it. Take five seconds of "
            "video from the same spot before you trust this check."
        )
    elif ready and summary.reshoot:
        headline += " Nothing here must change, but see the suggestions."
    elif not ready:
        headline += " Adjust the camera before you record."
    return SetupCheck(
        reason=None,
        source=source,
        score=quality.setup_score,
        rating=summary.rating,
        headline=headline,
        ready=ready,
        score_parts={k: (None if v is None else round(v, 3)) for k, v in parts.items()},
        quality=quality.to_dict(),
        pose=pose,
        far_baseline=view,
        advice=tuple(advice),
        predictions=tuple(predictions),
        conditions=tuple(remarks),
        limits=_limits(source),
        confirmation=confirmation,
        preview=annotate(
            frame, calibration, camera, found_lines, view, quality.setup_score, config
        ),
    )


def check_setup(
    path: Path | str,
    config: SetupCheckConfig | None = None,
    tracker: TrackerConfig | None = None,
    at: float = 0.0,
) -> SetupCheck:
    """Runs the camera check on a photo or a short clip.

    Args:
        path: The photo or video.
        config: Check settings (the assumed recording mode for a photo).
        tracker: Tracker settings.
        at: For a video, where sampling starts (seconds).

    Returns:
        The check, or an abstention with its reason.

    Raises:
        SetupCheckError: If the file cannot be read as a photo or a video.
    """
    config = config or SetupCheckConfig()
    frames, source = load_input(path, config, at)
    return check_frames(frames, source, config, tracker)


def with_record_mode(config: SetupCheckConfig, mode: str | None) -> SetupCheckConfig:
    """Applies a named recording mode ("1080p60", "4k60", "1080p30", ...) for photos.

    Args:
        config: The settings to start from.
        mode: The mode, or None/"" to keep the settings.

    Returns:
        New settings.

    Raises:
        ValueError: If the mode is not one of the names understood.
    """
    if not mode:
        return config
    key = mode.strip().lower()
    if key not in RECORD_MODES:
        raise ValueError(
            f"Unknown recording mode {mode!r}; expected one of {', '.join(RECORD_MODES)}."
        )
    size, fps = RECORD_MODES[key]
    return replace(config, record_size=size, record_fps=fps)
