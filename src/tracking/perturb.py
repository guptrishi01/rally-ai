"""Degrading footage on purpose: the robustness bench's frame transforms.

The tracker's thresholds were tuned on one recording - one court, one
camera position, daylight. Until real footage in other conditions exists,
the cheapest way to learn how it degrades is to make that one recording
worse in controlled, named ways and run the tracker on the result
(`scripts/robustness_bench.py`). This module holds the transforms; it
never reads or writes a video itself, so every function here can be tested
on a synthetic frame.

Each transform models one thing that differs between recordings, in the
order a camera would apply it:

1. **Where the camera points** - `warp_affine` (a crooked or tighter
   framing, and with `camera_path` a mount that creeps or shakes over
   time) and `distort_lens` (a wide-angle lens bending straight lines).
2. **The exposure** - `temporal_blend` (a long shutter smearing whatever
   moves: the ball, the players - never the court).
3. **The sensor** - `adjust_exposure` (dusk or night: less light, a darker
   curve) and `add_noise` (the grain a phone adds when it is dark).
4. **The processing** - `shift_colour` (another court surface or another
   light's colour; chosen so white lines stay white) and
   `resize_to_height` (a lower recording resolution).

Frame-rate changes, dropped frames and compression are not per-frame
operations: they are applied by the encoder (`Perturbation.fps`,
`drop_runs`, `crf`) and described here only as data (`drop_plan`,
`select_expression`).

A `Perturbation` names a combination with the warnings it *should*
trigger (`expect`), so the bench can tell a tracker that degrades and
says so from one that degrades silently. `STANDARD_VARIANTS` is the set
the bench runs by default. Every transform takes and returns an (H, W, 3)
uint8 RGB frame.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Warning categories a variant can expect (see `tracking.robustness`).
EXPECT_DARK = "conditions_dark"
EXPECT_COLOUR = "conditions_colour"
EXPECT_WEAK_BALL = "weak_ball"
EXPECT_FRAME_DROPS = "frame_drops"
EXPECT_DRIFT = "drift"
EXPECT_LOOSE_FIT = "loose_fit"
EXPECT_ABSTAIN = "calibration_abstained"
EXPECT_NO_AUDIO = "no_audio"
EXPECT_LOW_RES = "conditions_resolution"
EXPECT_LOW_FPS = "conditions_frame_rate"
EXPECT_SMEAR = "conditions_smear"
EXPECTATIONS = (
    EXPECT_DARK,
    EXPECT_COLOUR,
    EXPECT_WEAK_BALL,
    EXPECT_FRAME_DROPS,
    EXPECT_DRIFT,
    EXPECT_LOOSE_FIT,
    EXPECT_ABSTAIN,
    EXPECT_NO_AUDIO,
    EXPECT_LOW_RES,
    EXPECT_LOW_FPS,
    EXPECT_SMEAR,
)


def _check(image: np.ndarray) -> None:
    """Refuses anything but an (H, W, 3) uint8 frame.

    Raises:
        ValueError: If `image` is not one.
    """
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) uint8 frame, got {image.dtype} {image.shape}")


def adjust_exposure(image: np.ndarray, gain: float = 1.0, gamma: float = 1.0) -> np.ndarray:
    """Less (or more) light: scales intensity, then bends the tone curve.

    `out = 255 * (gain * in / 255) ** gamma`. A gain below 1 is less light
    reaching the sensor; a gamma above 1 darkens the mid-tones further, as
    a phone's tone curve does at dusk.

    Args:
        image: The frame.
        gain: Linear intensity scale, above 0.
        gamma: Tone-curve exponent, above 0.

    Returns:
        The adjusted frame.

    Raises:
        ValueError: If gain or gamma is not positive, or the frame is not
            an (H, W, 3) uint8 frame.
    """
    _check(image)
    if gain <= 0 or gamma <= 0:
        raise ValueError("gain and gamma must be positive")
    if gain == 1.0 and gamma == 1.0:
        return image.copy()
    table = 255.0 * np.clip(gain * np.arange(256) / 255.0, 0.0, 1.0) ** gamma
    return cv2.LUT(image, np.clip(np.rint(table), 0, 255).astype(np.uint8))


def add_noise(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Sensor grain: zero-mean Gaussian noise, independent per pixel and channel.

    Args:
        image: The frame.
        sigma: Standard deviation in 0-255 units; 0 returns a copy.
        rng: The random source (seed it for a repeatable clip).

    Returns:
        The noisy frame, clipped to 0-255.

    Raises:
        ValueError: If sigma is negative or the frame is malformed.
    """
    _check(image)
    if sigma < 0:
        raise ValueError("sigma cannot be negative")
    if sigma == 0:
        return image.copy()
    noise = rng.standard_normal(image.shape, dtype=np.float32) * np.float32(sigma)
    # Rounded, not truncated: truncation would also darken by half a level.
    return np.clip(np.rint(image.astype(np.float32) + noise), 0, 255).astype(np.uint8)


def shift_colour(
    image: np.ndarray,
    hue_shift_deg: float = 0.0,
    saturation: float = 1.0,
    channel_gains: Sequence[float] = (1.0, 1.0, 1.0),
    hue_band: tuple[float, float] | None = None,
) -> np.ndarray:
    """Another surface colour, or another light's colour.

    The hue is rotated in HSV, so near-grey pixels (white lines, the net
    tape) keep their colour and only coloured areas change - a blue hard
    court becomes a green or clay-coloured one. With `hue_band` only
    pixels whose hue lies in that band rotate, so the court can change
    colour while the yellow ball does not (rotating every hue also turns
    the ball blue, which tests something else). Saturation is then
    scaled, and `channel_gains` multiply R, G and B last (a warm
    floodlight is roughly (1.1, 1.0, 0.8)).

    Args:
        image: The frame (RGB).
        hue_shift_deg: Hue rotation in degrees.
        saturation: Saturation scale, 0 or more.
        channel_gains: Per-channel (R, G, B) multipliers, 0 or more.
        hue_band: (centre, half-width) in degrees of the hues to rotate;
            None rotates every hue.

    Returns:
        The recoloured frame.

    Raises:
        ValueError: On a negative saturation or gain, three gains not
            given, or a malformed frame.
    """
    _check(image)
    gains = tuple(float(g) for g in channel_gains)
    if saturation < 0 or len(gains) != 3 or min(gains) < 0:
        raise ValueError("saturation and three channel gains must be 0 or more")
    out = image
    if hue_shift_deg or saturation != 1.0:
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.int32)
        # OpenCV keeps 8-bit hue in 0-179, two degrees per step.
        step = int(round(hue_shift_deg / 2.0))
        if hue_band is None:
            hsv[..., 0] = (hsv[..., 0] + step) % 180
        else:
            centre, half = hue_band
            apart = np.abs((hsv[..., 0] * 2 - centre + 180) % 360 - 180)
            hsv[..., 0] = np.where(apart <= half, (hsv[..., 0] + step) % 180, hsv[..., 0])
        hsv[..., 1] = np.clip(np.rint(hsv[..., 1] * saturation), 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    if gains != (1.0, 1.0, 1.0):
        out = np.clip(out.astype(np.float32) * np.array(gains, np.float32), 0, 255)
        out = out.astype(np.uint8)
    return out.copy() if out is image else out


def resize_to_height(image: np.ndarray, height: int) -> np.ndarray:
    """A lower recording resolution, keeping the aspect ratio.

    The width is rounded to an even number (video encoders need it).
    Downscaling uses area averaging, as a camera's scaler does.

    Args:
        image: The frame.
        height: Output height in pixels, at least 2.

    Returns:
        The resized frame (a copy when the height is unchanged).

    Raises:
        ValueError: If the height is under 2 or the frame is malformed.
    """
    _check(image)
    if height < 2:
        raise ValueError("height must be at least 2 pixels")
    tall, wide = image.shape[:2]
    if height == tall:
        return image.copy()
    width = max(2, int(round(wide * height / tall / 2.0)) * 2)
    method = cv2.INTER_AREA if height < tall else cv2.INTER_LINEAR
    return cv2.resize(image, (width, height), interpolation=method)


def warp_affine(
    image: np.ndarray,
    dx: float = 0.0,
    dy: float = 0.0,
    angle_deg: float = 0.0,
    zoom: float = 1.0,
) -> np.ndarray:
    """Moves the picture as a moved camera would: shift, roll and zoom.

    Rotation and zoom are about the frame's centre; the shift is applied
    after them, in pixels. Uncovered borders repeat the edge pixels
    rather than turning black, so no artificial straight edge is added
    for the court detector to find.

    Args:
        image: The frame.
        dx: Rightward shift, pixels.
        dy: Downward shift, pixels.
        angle_deg: Counter-clockwise roll, degrees.
        zoom: Scale about the centre; above 1 crops in (a tighter framing).

    Returns:
        The warped frame, the same size.

    Raises:
        ValueError: If zoom is not positive or the frame is malformed.
    """
    _check(image)
    if zoom <= 0:
        raise ValueError("zoom must be positive")
    if dx == 0 and dy == 0 and angle_deg == 0 and zoom == 1.0:
        return image.copy()
    tall, wide = image.shape[:2]
    matrix = cv2.getRotationMatrix2D(((wide - 1) / 2.0, (tall - 1) / 2.0), angle_deg, zoom)
    matrix[:, 2] += (dx, dy)
    return cv2.warpAffine(
        image, matrix, (wide, tall), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


@lru_cache(maxsize=8)
def _distortion_maps(width: int, height: int, k1: float, k2: float) -> tuple:
    """Remap tables for `distort_lens`, cached per frame size and strength."""
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    norm = math.hypot(cx, cy)
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    u, v = (xs - cx) / norm, (ys - cy) / norm
    r2 = u * u + v * v
    scale = 1.0 + k1 * r2 + k2 * r2 * r2
    return (cx + u * scale * norm).astype(np.float32), (cy + v * scale * norm).astype(np.float32)


def distort_lens(image: np.ndarray, k1: float, k2: float = 0.0) -> np.ndarray:
    """Radial lens distortion: straight court lines bow.

    Each output pixel at normalised radius r (1 at the frame's corner)
    samples the input at radius r * (1 + k1 r^2 + k2 r^4). A positive k1
    is barrel distortion - a wide-angle phone lens or action camera: lines
    near the edges bow outward and the frame shows more of the scene. A
    homography cannot model this, so it shows up as a looser court fit.

    Args:
        image: The frame.
        k1: Second-order coefficient; 0 changes nothing.
        k2: Fourth-order coefficient.

    Returns:
        The distorted frame, the same size.

    Raises:
        ValueError: If the frame is malformed.
    """
    _check(image)
    if k1 == 0 and k2 == 0:
        return image.copy()
    tall, wide = image.shape[:2]
    map_x, map_y = _distortion_maps(wide, tall, float(k1), float(k2))
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def temporal_blend(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Motion blur from a long exposure: the mean of consecutive frames.

    Only what moves is smeared - a ball becomes a fainter streak, a
    player's racket blurs - while the court, which does not move, stays
    sharp. That is what a slow shutter does, unlike a blur kernel over
    the whole picture.

    Args:
        frames: One or more same-sized consecutive frames, oldest first.

    Returns:
        Their per-pixel mean.

    Raises:
        ValueError: If no frame is given, sizes differ, or one is malformed.
    """
    if not frames:
        raise ValueError("temporal_blend needs at least one frame")
    for frame in frames:
        _check(frame)
    if any(frame.shape != frames[0].shape for frame in frames):
        raise ValueError("all frames must be the same size")
    if len(frames) == 1:
        return frames[0].copy()
    total = np.zeros(frames[0].shape, np.float32)
    for frame in frames:
        total += frame
    return np.clip(np.rint(total / len(frames)), 0, 255).astype(np.uint8)


def camera_path(
    t: float,
    duration: float,
    creep_px: tuple[float, float] = (0.0, 0.0),
    creep_deg: float = 0.0,
    shake_px: float = 0.0,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Where a slowly creeping, gently shaking camera points at time t.

    The creep is linear from nothing at t = 0 to `creep_px` / `creep_deg`
    at t = duration - a fence mount sagging or a tripod leg slipping. The
    shake is smooth (a few sine waves between 0.7 and 3.5 Hz with phases
    from `seed`), peaking near `shake_px` - wind on a fence, not a
    frame-to-frame jitter no real mount has.

    Args:
        t: Seconds since the clip's start.
        duration: The clip's length, above 0.
        creep_px: Total (dx, dy) drift over the clip, pixels.
        creep_deg: Total roll drift over the clip, degrees.
        shake_px: Shake amplitude, pixels; 0 for none.
        seed: Fixes the shake's phases.

    Returns:
        (dx, dy, angle_deg) for `warp_affine`.

    Raises:
        ValueError: If duration is not positive.
    """
    if duration <= 0:
        raise ValueError("duration must be positive")
    share = min(1.0, max(0.0, t / duration))
    dx, dy, angle = creep_px[0] * share, creep_px[1] * share, creep_deg * share
    if shake_px:
        rng = np.random.default_rng(seed)
        frequencies = (0.7, 1.6, 3.5)
        phases = rng.uniform(0, 2 * math.pi, size=(2, len(frequencies)))
        weights = (0.5, 0.3, 0.2)
        for axis in range(2):
            wobble = sum(
                w * math.sin(2 * math.pi * f * t + p)
                for w, f, p in zip(weights, frequencies, phases[axis])
            )
            if axis == 0:
                dx += shake_px * wobble
            else:
                dy += shake_px * wobble
    return dx, dy, angle


def drop_plan(
    frame_count: int,
    runs: int,
    max_frames: int,
    rng: np.random.Generator,
    min_frames: int = 1,
) -> list[tuple[int, int]]:
    """Which frames a phone that drops frames would have lost.

    Picks `runs` non-overlapping runs of `min_frames`..`max_frames`
    consecutive frames, never the first or last frame (so the clip keeps
    its length). Fewer runs come back when the clip is too short for all
    of them.

    Args:
        frame_count: Frames in the clip.
        runs: Runs to drop.
        max_frames: Longest run.
        rng: The random source.
        min_frames: Shortest run, at least 1.

    Returns:
        Sorted (first, last) frame indexes, inclusive.

    Raises:
        ValueError: If the run lengths make no sense.
    """
    if min_frames < 1 or max_frames < min_frames:
        raise ValueError("need 1 <= min_frames <= max_frames")
    taken = np.zeros(max(frame_count, 0), dtype=bool)
    plan = []
    for _ in range(runs * 20):
        if len(plan) == runs or frame_count < max_frames + 3:
            break
        length = int(rng.integers(min_frames, max_frames + 1))
        first = int(rng.integers(1, frame_count - length))
        # Keep a kept frame on each side, so two runs never join into one.
        if taken[max(0, first - 1) : first + length + 1].any():
            continue
        taken[first : first + length] = True
        plan.append((first, first + length - 1))
    return sorted(plan)


def select_expression(runs: Sequence[tuple[int, int]]) -> str:
    """An ffmpeg `select` filter expression keeping every frame not in `runs`.

    Args:
        runs: (first, last) frame indexes to drop, inclusive.

    Returns:
        The expression, e.g. "not(between(n,10,12)+between(n,40,40))";
        "1" (keep everything) for no runs.
    """
    if not runs:
        return "1"
    return "not(" + "+".join(f"between(n,{a},{b})" for a, b in runs) + ")"


@dataclass(frozen=True)
class Perturbation:
    """One named way of degrading a clip, and what the tracker should say about it.

    Attributes:
        name: Short identifier, used for file names.
        description: What it simulates, in plain words.
        gain: `adjust_exposure` gain.
        gamma: `adjust_exposure` gamma.
        noise_sigma: `add_noise` sigma.
        hue_shift_deg: `shift_colour` hue rotation.
        saturation: `shift_colour` saturation scale.
        channel_gains: `shift_colour` per-channel gains.
        hue_band: `shift_colour` hue band; None rotates every hue.
        height: Output height (`resize_to_height`); None keeps it.
        fps: Output frame rate, applied by the encoder; None keeps the
            source's timing (gaps and all).
        drop_runs: Runs of frames dropped (`drop_plan`); the survivors
            keep their real timestamps, so the result is variable frame
            rate, as a phone that drops frames records.
        drop_max_frames: Longest dropped run.
        drop_min_frames: Shortest dropped run.
        blur_frames: Consecutive frames blended (`temporal_blend`); 1 for
            none.
        crf: x264 constant rate factor; 18 is visually lossless, 35 and
            above shows blocking.
        creep_px: Total (dx, dy) camera drift over the clip.
        creep_deg: Total roll drift over the clip.
        shake_px: Camera shake amplitude.
        rotate_deg: Fixed roll (a crooked mount).
        zoom: Fixed zoom about the centre (a tighter framing).
        distortion_k1: `distort_lens` k1.
        audio: Keep the recording's sound.
        chunk_seconds: Tracker chunk length for this variant (shorter
            chunks re-calibrate more often); None for the tracker's own.
        expect: Warning categories (`EXPECTATIONS`) this variant should
            make the tracker raise.
        seed: Seeds noise, shake and the drop plan.
        clip_of: Track another variant's clip instead of making one (a
            second run of the same footage with other settings).
        marked: Give the tracker the court's keypoints, as a person
            marking them by hand would (`--keypoints`), placed where the
            unperturbed calibration says they are in this clip. For
            footage automatic calibration abstains on, so what follows
            calibration can still be measured.
    """

    name: str
    description: str
    gain: float = 1.0
    gamma: float = 1.0
    noise_sigma: float = 0.0
    hue_shift_deg: float = 0.0
    saturation: float = 1.0
    channel_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    hue_band: tuple[float, float] | None = None
    height: int | None = None
    fps: float | None = None
    drop_runs: int = 0
    drop_max_frames: int = 0
    drop_min_frames: int = 1
    blur_frames: int = 1
    crf: int = 18
    creep_px: tuple[float, float] = (0.0, 0.0)
    creep_deg: float = 0.0
    shake_px: float = 0.0
    rotate_deg: float = 0.0
    zoom: float = 1.0
    distortion_k1: float = 0.0
    audio: bool = True
    chunk_seconds: float | None = None
    expect: tuple[str, ...] = field(default_factory=tuple)
    seed: int = 0
    clip_of: str | None = None
    marked: bool = False

    def __post_init__(self) -> None:
        """Validates the fields that would otherwise fail deep in a run.

        Raises:
            ValueError: On an unknown expectation, a blur under one frame,
                or a name unusable as a file name.
        """
        unknown = sorted(set(self.expect) - set(EXPECTATIONS))
        if unknown:
            raise ValueError(f"unknown expectation(s) {unknown}; expected some of {EXPECTATIONS}")
        if self.blur_frames < 1:
            raise ValueError("blur_frames must be at least 1")
        if not self.name or not all(c.isalnum() or c in "-_" for c in self.name):
            raise ValueError(f"name must be letters, digits, '-' or '_': {self.name!r}")

    @property
    def moves_camera(self) -> bool:
        """Whether the camera's pointing changes over time."""
        return bool(self.creep_px != (0.0, 0.0) or self.creep_deg or self.shake_px)

    @property
    def needs_frames(self) -> bool:
        """Whether frames must pass through Python (else ffmpeg alone suffices)."""
        return bool(
            self.gain != 1.0
            or self.gamma != 1.0
            or self.noise_sigma
            or self.hue_shift_deg
            or self.saturation != 1.0
            or self.channel_gains != (1.0, 1.0, 1.0)
            or self.blur_frames > 1
            or self.moves_camera
            or self.rotate_deg
            or self.zoom != 1.0
            or self.distortion_k1
        )

    def apply(
        self,
        frames: Sequence[np.ndarray],
        t: float,
        duration: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Degrades the newest of `frames`, the camera's way round.

        Geometry first (where the camera points, its lens), then the
        exposure (blur over the frames given), then the sensor (light,
        noise), then processing (colour, resolution).

        Args:
            frames: The newest frame last, preceded by up to
                `blur_frames - 1` earlier source frames for motion blur.
            t: The newest frame's time since the clip's start, seconds.
            duration: The clip's length, seconds.
            rng: Noise source.

        Returns:
            The degraded frame.

        Raises:
            ValueError: If no frame is given.
        """
        if not frames:
            raise ValueError("apply needs at least one frame")
        dx, dy, angle = camera_path(
            t, duration, self.creep_px, self.creep_deg, self.shake_px, self.seed
        )
        shaped = []
        for frame in frames[-self.blur_frames :]:
            out = warp_affine(frame, dx, dy, angle + self.rotate_deg, self.zoom)
            shaped.append(distort_lens(out, self.distortion_k1))
        image = temporal_blend(shaped)
        image = adjust_exposure(image, self.gain, self.gamma)
        image = add_noise(image, self.noise_sigma, rng)
        image = shift_colour(
            image, self.hue_shift_deg, self.saturation, self.channel_gains, self.hue_band
        )
        if self.height is not None:
            image = resize_to_height(image, self.height)
        return image

    def at_severity(self, severity: float) -> Perturbation:
        """The same degradation scaled towards nothing (0) or beyond (above 1).

        Used by the calibration sweep to find where a transform starts to
        break calibration. Multiplicative fields scale in log space, so
        severity 0 is always the identity. Resolution, frame rate, drops
        and compression are not scaled.

        Args:
            severity: 0 for no change, 1 for this perturbation as defined.

        Returns:
            A new perturbation named `<name>@<severity>`.
        """

        def towards(value: float) -> float:
            """Scales a multiplicative parameter in log space."""
            return float(math.exp(math.log(value) * severity)) if value > 0 else value

        return replace(
            self,
            name=f"{self.name}-s{severity:g}".replace(".", "p"),
            gain=towards(self.gain),
            gamma=towards(self.gamma),
            noise_sigma=self.noise_sigma * severity,
            hue_shift_deg=self.hue_shift_deg * severity,
            saturation=towards(self.saturation),
            channel_gains=tuple(towards(g) for g in self.channel_gains),
            creep_px=(self.creep_px[0] * severity, self.creep_px[1] * severity),
            creep_deg=self.creep_deg * severity,
            shake_px=self.shake_px * severity,
            rotate_deg=self.rotate_deg * severity,
            zoom=towards(self.zoom),
            distortion_k1=self.distortion_k1 * severity,
        )


STANDARD_VARIANTS: dict[str, Perturbation] = {
    p.name: p
    for p in (
        Perturbation(
            "identity",
            "Re-encoded through the bench with no change: the bench's own noise floor.",
        ),
        Perturbation(
            "dusk",
            "Dusk: about half the light and a darker tone curve, a little grain.",
            gain=0.65,
            gamma=1.25,
            noise_sigma=3.0,
        ),
        Perturbation(
            "night",
            "Night under weak floodlights: a third of the light, warm cast, heavy grain.",
            gain=0.45,
            gamma=1.4,
            noise_sigma=8.0,
            channel_gains=(1.08, 1.0, 0.85),
            expect=(EXPECT_DARK,),
        ),
        Perturbation(
            "night-marked",
            "The night clip again, with the court's keypoints marked by hand (calibration "
            "abstains on it), so ball tracking in the dark can be measured.",
            clip_of="night",
            marked=True,
            expect=(EXPECT_DARK,),
        ),
        Perturbation(
            "clay",
            "A clay-coloured court: blue hues (the surface) rotated to orange-red; the yellow "
            "ball and the white lines are left alone.",
            hue_shift_deg=170.0,
            saturation=1.1,
            hue_band=(214.0, 40.0),
            expect=(EXPECT_COLOUR,),
        ),
        Perturbation(
            "clay-wholeframe",
            "Every hue rotated 180 degrees: the court turns clay-coloured but the yellow ball "
            "turns blue too - a test of how much the ball detector relies on the ball's colour.",
            hue_shift_deg=180.0,
            saturation=1.1,
            expect=(EXPECT_COLOUR,),
        ),
        Perturbation(
            "green",
            "A green hard court: blue hues (the surface) rotated to green, the ball left alone.",
            hue_shift_deg=-90.0,
            hue_band=(214.0, 40.0),
            expect=(EXPECT_COLOUR,),
        ),
        Perturbation("res720", "Recorded at 1280x720.", height=720, expect=(EXPECT_LOW_RES,)),
        Perturbation("res540", "Recorded at 960x540.", height=540, expect=(EXPECT_LOW_RES,)),
        Perturbation(
            "fps30", "Recorded at 30 frames per second.", fps=30.0, expect=(EXPECT_LOW_FPS,)
        ),
        Perturbation(
            "drops",
            "A phone dropping frames: 25 runs of 4-12 frames lost, timestamps kept (VFR).",
            drop_runs=25,
            drop_min_frames=4,
            drop_max_frames=12,
            expect=(EXPECT_FRAME_DROPS,),
        ),
        Perturbation(
            "blur",
            "A slow shutter: three consecutive frames blended (1/20 s exposure at 60 fps).",
            blur_frames=3,
            expect=(EXPECT_SMEAR,),
        ),
        Perturbation(
            "crf38",
            "Heavy compression: x264 CRF 38, blocking and smeared fine detail.",
            crf=38,
        ),
        Perturbation(
            "creep",
            "The mount creeping: 30 px right, 20 px down and 0.5 degrees of roll over the clip, "
            "plus a 2 px wind shake.",
            creep_px=(30.0, 20.0),
            creep_deg=0.5,
            shake_px=2.0,
            expect=(EXPECT_DRIFT,),
        ),
        Perturbation(
            "creep-chunked",
            "The same creep, tracked in 15 s chunks so the tracker re-calibrates mid-clip.",
            creep_px=(30.0, 20.0),
            creep_deg=0.5,
            shake_px=2.0,
            chunk_seconds=15.0,
            expect=(EXPECT_DRIFT,),
        ),
        Perturbation(
            "rotcrop",
            "A crooked, tighter framing: 2 degrees of roll and 8% zoom.",
            rotate_deg=2.0,
            zoom=1.08,
        ),
        Perturbation(
            "fisheye",
            "A wide-angle lens: barrel distortion k1 = 0.12.",
            distortion_k1=0.12,
            expect=(EXPECT_LOOSE_FIT,),
        ),
        Perturbation(
            "noaudio",
            "No sound track (a muted recording or a stripped export).",
            audio=False,
            expect=(EXPECT_NO_AUDIO,),
        ),
    )
}
