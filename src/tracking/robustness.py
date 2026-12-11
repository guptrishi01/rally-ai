"""Scoring the robustness bench: did the tracker degrade, and did it say so?

`scripts/robustness_bench.py` runs the tracker on degraded copies of a
clip (`tracking.perturb`). This module turns each run into numbers and a
verdict, with no video and no tracking of its own, so all of it is tested
on hand-made inputs:

* **Ground truth for the court.** Every geometric perturbation is a known
  transform of the picture, so the court's true position in a degraded
  clip is the unperturbed calibration carried through that transform
  (`true_image_points`). A degraded run's calibration is scored against
  it (`calibration_error`) in output pixels and in pixels of the 1080p
  source, so a 540p error and a 1080p one are comparable.
* **What the tracker said** (`read_warnings`): the staged match's notes,
  retraining advice and camera-setup advice, sorted into the categories a
  perturbation can expect (`tracking.perturb.EXPECTATIONS`).
* **The verdict** (`judge`): which measures degraded beyond the bench's
  thresholds, which warnings fired, which expected warnings did not, and
  - the point of the bench - which degradations happened **silently**,
  with no warning a reviewer could act on. A tracker that degrades and
  says so is behaving correctly; one that degrades silently has a bug.

Agreement with the unperturbed run of the same clip is not accuracy: the
unperturbed run has its own errors. It measures how much a perturbation
*changes* the output, which is what robustness means here.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

from .court import court_template, project
from .perturb import (
    EXPECT_ABSTAIN,
    EXPECT_COLOUR,
    EXPECT_DARK,
    EXPECT_DRIFT,
    EXPECT_FRAME_DROPS,
    EXPECT_LOOSE_FIT,
    EXPECT_LOW_FPS,
    EXPECT_LOW_RES,
    EXPECT_NO_AUDIO,
    EXPECT_SMEAR,
    EXPECT_WEAK_BALL,
    Perturbation,
    camera_path,
)

logger = logging.getLogger(__name__)

# Phrases the tracker's notes use (pipeline._notes, assemble's notes,
# calibrate.setup_advice). Kept here, next to the tests that pin them, so
# a reworded note fails a test instead of silently reading as "not said".
_DRIFT = "The court moved in the picture"
# Only the note about gaps inside points: "drops frames now and then" says
# the opposite (no gap long enough to matter fell inside a point).
_FRAME_DROPS = ("The recording drops frames",)
# The whole-run note, not "Ball tracking was weak on N of M points", which
# the unperturbed reference run makes too.
_WEAK_BALL = ("Ball tracking was weak here", "No point was found although")
_LOOSE_FIT = ("The court lines fit loosely", "The painted lines curve away")
_NO_AUDIO = "no sound"
_UNDETERMINED = "UNDETERMINED"
_UNCLEAR = re.compile(r"Low confidence: (\d+) of (\d+) strokes")
_ABSTAINED = "Court calibration abstained"

# The categories that count as the tracker saying "this run is weaker".
TELLING = (
    EXPECT_ABSTAIN,
    EXPECT_DARK,
    EXPECT_COLOUR,
    EXPECT_WEAK_BALL,
    EXPECT_FRAME_DROPS,
    EXPECT_DRIFT,
    EXPECT_LOOSE_FIT,
    EXPECT_NO_AUDIO,
    EXPECT_LOW_RES,
    EXPECT_LOW_FPS,
    EXPECT_SMEAR,
    "setup_poor",
)


@dataclass(frozen=True)
class BenchThresholds:
    """Where the bench calls a measure degraded. A judgement, stated.

    Attributes:
        min_shot_recall: Shot recall against the unperturbed run below
            this is degraded.
        min_shot_precision: Shot precision below this is degraded.
        min_end_recall: Recall at one end (near or far) below this is
            degraded, when that end had at least `min_end_shots`.
        min_end_shots: Fewest baseline shots at an end to judge it.
        min_point_match: Share of the unperturbed run's points found
            one-to-one below this is degraded.
        min_timed_recall: Share of the baseline's shots found within the
            tight timing tolerance (0.15 s, `eval_tracker`'s default) below
            this is degraded - a halving, which the bench reads as signal.
            Found recall (0.5 s) alone missed it: the blurred window-B
            copy found 14 of 17 shots but timed only 5 of them.
        min_points: Fewest baseline points for the point measure to be
            judged at all. One point is not a rate: with a single point
            (window A), one boundary moved turned "1 of 1" into "0 of 1"
            and called the roll-and-crop run silent although 12 of its 13
            shots matched.
        max_calibration_px: Court keypoint error, in 1080p-source pixels,
            above which the calibration is degraded - the tracker's own
            `PipelineConfig.drift_warn_px`.
        min_shots: Fewest baseline shots for shot measures to be judged
            at all.
    """

    min_shot_recall: float = 0.8
    min_shot_precision: float = 0.8
    min_end_recall: float = 0.67
    min_end_shots: int = 3
    min_point_match: float = 0.75
    max_calibration_px: float = 6.0
    min_shots: int = 5
    min_points: int = 2
    min_timed_recall: float = 0.5


# --------------------------------------------------------------------------
# Ground truth for the court
# --------------------------------------------------------------------------


def affine_matrix(
    size: tuple[int, int], dx: float, dy: float, angle_deg: float, zoom: float
) -> np.ndarray:
    """The 3x3 forward map `perturb.warp_affine` applies to pixel positions.

    Args:
        size: (width, height) of the frame it is applied to.
        dx: Rightward shift, pixels.
        dy: Downward shift, pixels.
        angle_deg: Counter-clockwise roll, degrees.
        zoom: Scale about the centre.

    Returns:
        The matrix taking a source pixel to where it is drawn.
    """
    width, height = size
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    theta = math.radians(angle_deg)
    a, b = zoom * math.cos(theta), zoom * math.sin(theta)
    # cv2.getRotationMatrix2D's convention (y down, counter-clockwise).
    return np.array(
        [
            [a, b, (1 - a) * cx - b * cy + dx],
            [-b, a, b * cx + (1 - a) * cy + dy],
            [0.0, 0.0, 1.0],
        ]
    )


def distort_points(points: np.ndarray, size: tuple[int, int], k1: float) -> np.ndarray:
    """Where `perturb.distort_lens` draws source pixel positions.

    The distortion samples the source at radius r_o (1 + k1 r_o^2) for an
    output pixel at radius r_o, so a source point at radius r_s is drawn
    where r_o (1 + k1 r_o^2) = r_s - solved here by Newton's method.

    Args:
        points: (N, 2) source pixel positions.
        size: (width, height) of the frame.
        k1: The distortion's k1.

    Returns:
        (N, 2) output pixel positions.
    """
    points = np.asarray(points, dtype=float)
    if k1 == 0:
        return points.copy()
    width, height = size
    centre = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
    norm = math.hypot(*centre)
    offset = (points - centre) / norm
    r_s = np.linalg.norm(offset, axis=1)
    r_o = r_s.copy()
    for _ in range(30):
        f = r_o * (1 + k1 * r_o**2) - r_s
        r_o = r_o - f / (1 + 3 * k1 * r_o**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(r_s > 0, r_o / r_s, 1.0)
    return centre + offset * ratio[:, None] * norm


def output_size(perturbation: Perturbation, size: tuple[int, int]) -> tuple[int, int]:
    """The frame size a perturbation produces from a source size.

    Args:
        perturbation: The perturbation.
        size: Source (width, height).

    Returns:
        Output (width, height), matching `perturb.resize_to_height`.
    """
    width, height = size
    if perturbation.height is None or perturbation.height == height:
        return size
    out_width = max(2, int(round(width * perturbation.height / height / 2.0)) * 2)
    return out_width, perturbation.height


def true_image_points(
    homography: np.ndarray,
    court_points: np.ndarray,
    perturbation: Perturbation,
    t: float,
    duration: float,
    size: tuple[int, int],
) -> np.ndarray:
    """Where court points truly are in a perturbed frame.

    Carries the unperturbed calibration's image positions through the
    perturbation's own geometry, in `Perturbation.apply`'s order: camera
    motion and fixed roll/zoom, then lens distortion, then resizing.

    Args:
        homography: The unperturbed calibration (court metres -> source
            pixels).
        court_points: (N, 2) court positions, metres.
        perturbation: The perturbation.
        t: Time in the clip, seconds (for a moving camera).
        duration: The clip's length.
        size: Source (width, height).

    Returns:
        (N, 2) pixel positions in the perturbed frame.
    """
    pixels = project(homography, np.asarray(court_points, dtype=float))
    dx, dy, angle = camera_path(
        t,
        duration,
        perturbation.creep_px,
        perturbation.creep_deg,
        perturbation.shake_px,
        perturbation.seed,
    )
    moved = project(
        affine_matrix(size, dx, dy, angle + perturbation.rotate_deg, perturbation.zoom), pixels
    )
    bent = distort_points(moved, size, perturbation.distortion_k1)
    out_w, out_h = output_size(perturbation, size)
    sx, sy = out_w / size[0], out_h / size[1]
    # Pixel centres: cv2.resize maps x to (x + 0.5) * s - 0.5.
    return np.column_stack([(bent[:, 0] + 0.5) * sx - 0.5, (bent[:, 1] + 0.5) * sy - 0.5])


@dataclass(frozen=True)
class CalibrationError:
    """How far a calibration's court lies from where the court truly is.

    Attributes:
        keypoints: Court keypoints compared (those truly inside the frame).
        median_px: Median keypoint error, output pixels.
        max_px: Largest keypoint error, output pixels.
        median_source_px: The median in pixels of the source frame.
        max_source_px: The largest, in source pixels.
    """

    keypoints: int
    median_px: float
    max_px: float
    median_source_px: float
    max_source_px: float

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field, rounded to 0.01 px.
        """
        return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def calibration_error(
    found: np.ndarray,
    truth_homography: np.ndarray,
    perturbation: Perturbation,
    t: float,
    duration: float,
    size: tuple[int, int],
    template_kind: str = "doubles",
) -> CalibrationError | None:
    """Scores a perturbed run's calibration against the court's true position.

    Args:
        found: The perturbed run's homography (court -> output pixels).
        truth_homography: The unperturbed calibration (court -> source).
        perturbation: The perturbation the run was made with.
        t: The moment to compare at, seconds into the clip.
        duration: The clip's length.
        size: Source (width, height).
        template_kind: Which court's keypoints to compare.

    Returns:
        The error, or None when fewer than four keypoints are truly in
        the frame.
    """
    marks = np.array(list(court_template(template_kind).keypoints.values()), dtype=float)
    truth = true_image_points(truth_homography, marks, perturbation, t, duration, size)
    out_w, out_h = output_size(perturbation, size)
    inside = (
        np.isfinite(truth).all(axis=1)
        & (truth[:, 0] >= 0)
        & (truth[:, 0] < out_w)
        & (truth[:, 1] >= 0)
        & (truth[:, 1] < out_h)
    )
    if inside.sum() < 4:
        return None
    error = np.linalg.norm(project(np.asarray(found, float), marks[inside]) - truth[inside], axis=1)
    scale = size[1] / out_h
    return CalibrationError(
        keypoints=int(inside.sum()),
        median_px=float(np.median(error)),
        max_px=float(error.max()),
        median_source_px=float(np.median(error) * scale),
        max_source_px=float(error.max() * scale),
    )


# --------------------------------------------------------------------------
# What the tracker said
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Warnings:
    """What a run told its reviewer, sorted into the bench's categories.

    Attributes:
        staged: Whether the run staged a match at all.
        calibration_abstained: Whether it stopped because the court could
            not be calibrated (and said so).
        error: The run's error message when it did not stage.
        setup_score: Camera setup score, 0-100.
        setup_rating: "good", "fair" or "poor".
        loose_fit: The setup advice said the court lines fit loosely.
        conditions_compared: Whether lighting and colour were compared
            with the reference at all.
        conditions_dark: The footage was flagged as much darker.
        conditions_bright: ...as much brighter.
        conditions_colour: ...as an unfamiliar court colour.
        conditions_resolution: ...as recorded at a much lower resolution.
        conditions_frame_rate: ...as recorded at a much lower frame rate.
        conditions_smear: ...as smeared from frame to frame (a slow shutter
            or motion blur, `conditions.crispness`).
        retraining_recommended: The retraining note was made.
        weak_ball: Ball tracking was reported weak.
        drift: The court-moved note was made.
        frame_drops: A dropped-frames note was made.
        no_audio: A note said the recording had no usable sound.
        undetermined: UNDETERMINED notes made.
        unclear_strokes: Strokes named "Unclear", when the note says.
        brightness: The run's measured court brightness.
        chroma_distance: Its court colour's distance from the reference.
        rally_coverage: Share of rally frames with a ball position.
        crispness: The run's median frame-to-frame crispness.
    """

    staged: bool
    calibration_abstained: bool = False
    error: str | None = None
    setup_score: float | None = None
    setup_rating: str | None = None
    loose_fit: bool = False
    conditions_compared: bool = False
    conditions_dark: bool = False
    conditions_bright: bool = False
    conditions_colour: bool = False
    conditions_resolution: bool = False
    conditions_frame_rate: bool = False
    conditions_smear: bool = False
    retraining_recommended: bool = False
    weak_ball: bool = False
    drift: bool = False
    frame_drops: bool = False
    no_audio: bool = False
    undetermined: int = 0
    unclear_strokes: int | None = None
    brightness: float | None = None
    chroma_distance: float | None = None
    rally_coverage: float | None = None
    crispness: float | None = None

    def fired(self) -> set[str]:
        """The categories (`TELLING`) this run raised.

        Returns:
            Category names.
        """
        found = {
            EXPECT_ABSTAIN: self.calibration_abstained,
            EXPECT_DARK: self.conditions_dark,
            EXPECT_COLOUR: self.conditions_colour,
            EXPECT_WEAK_BALL: self.weak_ball,
            EXPECT_FRAME_DROPS: self.frame_drops,
            EXPECT_DRIFT: self.drift,
            EXPECT_LOOSE_FIT: self.loose_fit,
            EXPECT_NO_AUDIO: self.no_audio,
            EXPECT_LOW_RES: self.conditions_resolution,
            EXPECT_LOW_FPS: self.conditions_frame_rate,
            EXPECT_SMEAR: self.conditions_smear,
            "setup_poor": self.setup_rating == "poor",
        }
        return {name for name, on in found.items() if on}

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field, plus "fired".
        """
        return {**asdict(self), "fired": sorted(self.fired())}


def read_warnings(record: Mapping | None, error: str | None = None) -> Warnings:
    """Sorts a staged match's notes and advice into the bench's categories.

    Args:
        record: The staged pending JSON (as a dict), or None when the run
            staged nothing.
        error: The run's error output when it staged nothing.

    Returns:
        The warnings.
    """
    if record is None:
        abstained = bool(error and _ABSTAINED in error)
        return Warnings(staged=False, calibration_abstained=abstained, error=error)
    notes = [str(n) for n in record.get("import_notes") or []]
    tracking = record.get("tracking") or {}
    setup = tracking.get("camera_setup") or {}
    retraining = tracking.get("retraining") or {}
    measures = retraining.get("measures") or {}
    found = " ".join(retraining.get("conditions") or [])
    unclear = None
    for note in notes:
        match = _UNCLEAR.search(note)
        if match:
            unclear = int(match.group(1))
    return Warnings(
        staged=True,
        setup_score=setup.get("score"),
        setup_rating=setup.get("rating"),
        loose_fit=any(c.startswith(_LOOSE_FIT) for c in setup.get("consequences") or []),
        conditions_compared=bool(retraining.get("compared", False)),
        conditions_dark="much darker" in found,
        conditions_bright="much brighter" in found,
        conditions_colour="court colour unlike" in found,
        conditions_resolution="the ball detector was tuned on - the ball covers fewer" in found,
        conditions_frame_rate="frames per second, fewer than" in found,
        conditions_smear="moving things smeared from frame to frame" in found,
        retraining_recommended=bool(retraining.get("recommended")),
        weak_ball=bool(retraining.get("weak_tracking"))
        or any(note.startswith(_WEAK_BALL) for note in notes),
        drift=any(note.startswith(_DRIFT) for note in notes),
        frame_drops=any(any(p in note for p in _FRAME_DROPS) for note in notes),
        no_audio=any(_NO_AUDIO in note.lower() for note in notes),
        undetermined=sum(note.startswith(_UNDETERMINED) for note in notes),
        unclear_strokes=unclear,
        brightness=measures.get("brightness"),
        chroma_distance=measures.get("chroma_distance"),
        rally_coverage=measures.get("rally_coverage"),
        crispness=measures.get("crispness"),
    )


# --------------------------------------------------------------------------
# The verdict
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Measures:
    """A degraded run's numbers against the unperturbed run of the same clip.

    Every ratio is (numerator, denominator); None when not measured.

    Attributes:
        shot_recall: Baseline shots the degraded run also found.
        shot_precision: Degraded-run shots the baseline also has.
        timed_recall: Baseline shots also found within the tight timing
            tolerance.
        recall_by_end: Shot recall split by the baseline's hitter end.
        precision_by_end: Precision split by the degraded run's hitter end.
        serve_recall: Baseline serves found as serves.
        points_one_to_one: Baseline points matched one-to-one.
        point_groups: Point alignment category -> (groups, baseline
            points, degraded-run points).
        calibration: Calibration error against the true court, when
            measured.
    """

    shot_recall: tuple[int, int] | None = None
    shot_precision: tuple[int, int] | None = None
    timed_recall: tuple[int, int] | None = None
    recall_by_end: dict[str, tuple[int, int]] = field(default_factory=dict)
    precision_by_end: dict[str, tuple[int, int]] = field(default_factory=dict)
    serve_recall: tuple[int, int] | None = None
    points_one_to_one: tuple[int, int] | None = None
    point_groups: dict[str, tuple[int, int, int]] = field(default_factory=dict)
    calibration: CalibrationError | None = None

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field.
        """
        out = asdict(self)
        out["calibration"] = None if self.calibration is None else self.calibration.to_dict()
        return out


def _share(ratio: tuple[int, int] | None) -> float | None:
    """A ratio as a share, None when it has no denominator."""
    if ratio is None or not ratio[1]:
        return None
    return ratio[0] / ratio[1]


@dataclass(frozen=True)
class Verdict:
    """Whether a degraded run held up, and whether it said what it lost.

    Attributes:
        degraded: Measures that crossed a threshold, one phrase each.
        fired: Warning categories the run raised.
        missing_expected: Categories the perturbation should have raised
            and did not.
        silent: The degradations nothing in `fired` speaks for - the
            bugs the bench exists to find.
        told: The warnings that counted as telling the reviewer.
    """

    degraded: tuple[str, ...]
    fired: tuple[str, ...]
    missing_expected: tuple[str, ...]
    silent: tuple[str, ...]
    told: tuple[str, ...] = ()

    @property
    def status(self) -> str:
        """One word: "held", "degraded-said", "silent" or "missing-warning"."""
        if self.silent:
            return "silent"
        if self.missing_expected:
            return "missing-warning"
        return "degraded-said" if self.degraded else "held"

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field, plus "status".
        """
        return {**{k: list(v) for k, v in asdict(self).items()}, "status": self.status}


def judge(
    perturbation: Perturbation,
    measures: Measures,
    warnings: Warnings,
    thresholds: BenchThresholds | None = None,
    baseline_shots: int = 0,
    baseline: Warnings | None = None,
    baseline_said: Iterable[str] = (),
) -> Verdict:
    """Decides what degraded, what was said, and what was not.

    A run that did not stage is degraded by definition; if it stopped
    because calibration abstained it said so (the error tells the user
    what to do). Any warning in `TELLING` counts as saying a run is
    weaker - the bench does not demand the *right* words, only that a
    reviewer is told not to trust the run as usual. A missing expected
    warning is listed separately: the run may have held up, but the
    tracker should still say the footage is unlike its tuning.

    Args:
        perturbation: What was done to the clip.
        measures: The run against the unperturbed run.
        warnings: What the run said.
        thresholds: Where degradation starts.
        baseline_shots: Shots in the unperturbed run's window; shot
            measures are only judged with at least
            `thresholds.min_shots`.
        baseline: What the unperturbed run said. A warning it raised too
            tells the reviewer nothing about *this* run's loss, so it does
            not count as saying so - unless it is in `baseline_said`.
        baseline_said: Warnings the baseline itself raised about a loss of
            its own (its verdict's `told`, when it was degraded). Every
            variant is made from the baseline's clip and inherits that
            loss, so the same warning on a further-degraded run is still
            true and still tells its reviewer not to trust it as usual. In
            window A the bench's own re-encode lost 5 of 17 shots and said
            "ball tracking was weak"; without this, the CRF 38, dropped-
            frame and blur runs that said the same were called silent.

    Returns:
        The verdict.
    """
    limits = thresholds or BenchThresholds()
    degraded = []
    if not warnings.staged:
        degraded.append("staged nothing")
    else:
        judged_shots = baseline_shots >= limits.min_shots
        recall, precision = _share(measures.shot_recall), _share(measures.shot_precision)
        if judged_shots and recall is not None and recall < limits.min_shot_recall:
            degraded.append(f"shot recall {recall:.0%}")
        if judged_shots and precision is not None and precision < limits.min_shot_precision:
            degraded.append(f"shot precision {precision:.0%}")
        timed = _share(measures.timed_recall)
        if judged_shots and timed is not None and timed < limits.min_timed_recall:
            degraded.append(f"timed recall {timed:.0%}")
        for end, ratio in sorted(measures.recall_by_end.items()):
            share = _share(ratio)
            if ratio[1] >= limits.min_end_shots and share is not None:
                if share < limits.min_end_recall:
                    degraded.append(f"{end}-end recall {share:.0%}")
        matched = _share(measures.points_one_to_one)
        points = measures.points_one_to_one[1] if measures.points_one_to_one else 0
        if points >= limits.min_points and matched is not None and matched < limits.min_point_match:
            degraded.append(f"points one-to-one {matched:.0%}")
        error = measures.calibration
        if error is not None and error.max_source_px > limits.max_calibration_px:
            degraded.append(f"court off by up to {error.max_source_px:.0f}px")
    fired = warnings.fired()
    inherited = (baseline.fired() if baseline is not None else set()) - set(baseline_said)
    told = (fired - inherited) & set(TELLING)
    missing = [
        name
        for name in perturbation.expect
        if name not in fired and not warnings.calibration_abstained
    ]
    silent = tuple(degraded) if degraded and not told else ()
    return Verdict(
        tuple(degraded), tuple(sorted(fired)), tuple(missing), silent, tuple(sorted(told))
    )


def ratio_pair(value: Mapping | None) -> tuple[int, int] | None:
    """Reads an `evaluate.Ratio.to_dict()` back as (numerator, denominator).

    Args:
        value: The dict, or None.

    Returns:
        The pair, or None.
    """
    if not value:
        return None
    return int(value["hits"]), int(value["total"])


def measures_from(
    shots: Mapping | None,
    groups: Mapping[str, Sequence[int]] | None,
    calibration: CalibrationError | None = None,
    timed: Mapping | None = None,
) -> Measures:
    """Builds `Measures` from `evaluate.ShotComparison.to_dict()` and point groups.

    Args:
        shots: The shot comparison's dict, or None when not compared.
        groups: Alignment category -> (groups, reference points, tracker
            points), from `evaluate.align_points` tallies.
        calibration: The calibration error, when measured.
        timed: The same comparison at the tight timing tolerance, when made.

    Returns:
        The measures.
    """
    shots = shots or {}
    groups = {k: tuple(int(x) for x in v) for k, v in (groups or {}).items()}
    total = sum(v[1] for v in groups.values())
    one = groups.get("one_to_one")
    return Measures(
        shot_recall=ratio_pair(shots.get("shot_recall")),
        shot_precision=ratio_pair(shots.get("shot_precision")),
        timed_recall=ratio_pair((timed or {}).get("shot_recall")),
        recall_by_end={
            k: ratio_pair(v) for k, v in (shots.get("recall_by_side") or {}).items() if v
        },
        precision_by_end={
            k: ratio_pair(v) for k, v in (shots.get("precision_by_side") or {}).items() if v
        },
        serve_recall=ratio_pair(shots.get("serve_recall")),
        points_one_to_one=None if not groups else ((one[1] if one else 0), total),
        point_groups=groups,
        calibration=calibration,
    )


def tally_groups(aligned: Iterable[tuple[str, list[int], list[int]]]) -> dict[str, list[int]]:
    """Counts `evaluate.align_points` output per category.

    Args:
        aligned: (category, reference indexes, tracker indexes) groups.

    Returns:
        Category -> [groups, reference points, tracker points].
    """
    counts: dict[str, list[int]] = {}
    for category, refs, ours in aligned:
        tally = counts.setdefault(category, [0, 0, 0])
        tally[0] += 1
        tally[1] += len(refs)
        tally[2] += len(ours)
    return counts
