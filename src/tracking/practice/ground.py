"""The floor as a measured plane - when there is enough of it to measure.

A practice session may or may not show court lines, so calibration is
**optional** here, unlike in a match. Three sources are tried, in this
order, and the first that works is used:

1. **Floor marks** (`--floor-marks`): four or more points on the floor
   whose positions in metres the player measured - the corners of a strip
   of tape, say - and clicked on a full-size frame. Their frame is the
   player's own; `docs/practice-sessions.md` suggests the wall's base as
   the x axis and distance from the wall as y.
2. **Court keypoints** (`--keypoints`): named court keypoints clicked by
   hand, fitted and checked by `calibrate.calibrate_from_points` exactly as
   for a match.
3. **Automatic court calibration** (`calibrate.calibrate_video`), which
   abstains unless enough of a court is in view - at a wall it usually is
   not.

When none works the session is tracked **in image space only** and the
staged file says what that costs: no positions in metres, no distances,
no speeds. Nothing is guessed in their place.

Only things on the floor can be placed: a player's feet and a ball at a
ground bounce. A ball in the air maps to where its line of sight meets the
floor, beyond the ball, so it is never given a position.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..calibrate import Calibration, CalibrationResult
from ..court import Point
from ..provenance import Provenance

logger = logging.getLogger(__name__)

MODE_FLOOR_MARKS = "floor_marks"
MODE_COURT_KEYPOINTS = "court_keypoints"
MODE_COURT_AUTO = "court_auto"
MODE_NONE = "none"


@dataclass(frozen=True)
class FloorMark:
    """One point on the floor, where it is in the picture and in metres.

    Attributes:
        image: (x, y) pixels on a full-size frame.
        metres: (x, y) metres in the player's own floor frame.
        name: An optional label ("tape left end").
    """

    image: Point
    metres: Point
    name: str = ""


def read_floor_marks(data: Mapping) -> tuple[tuple[FloorMark, ...], tuple[int, int] | None]:
    """Reads floor marks from a JSON-shaped mapping.

    The shape is ``{"image_size": [w, h], "marks": [{"image": [x, y],
    "metres": [x, y], "name": "..."}, ...]}``; `image_size` is optional.

    Args:
        data: The mapping.

    Returns:
        (the marks, the frame size they were clicked on or None).

    Raises:
        ValueError: If a mark lacks an [x, y] image or metres pair, or the
            size is not [width, height].
    """
    raw = data.get("marks")
    if not isinstance(raw, list):
        raise ValueError('Floor marks need a "marks" list of {"image": [x, y], "metres": [x, y]}.')
    marks = []
    for number, item in enumerate(raw, start=1):
        if not isinstance(item, Mapping):
            raise ValueError(f"Floor mark {number} is not an object.")
        pairs = []
        for key in ("image", "metres"):
            value = item.get(key)
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError(f"Floor mark {number} needs {key!r} as an [x, y] pair.")
            pairs.append((float(value[0]), float(value[1])))
        marks.append(FloorMark(pairs[0], pairs[1], str(item.get("name", ""))))
    size = data.get("image_size")
    if size is not None and (not isinstance(size, (list, tuple)) or len(size) != 2):
        raise ValueError(f"image_size must be [width, height], got {size!r}.")
    return tuple(marks), None if size is None else (int(size[0]), int(size[1]))


def load_floor_marks(path: Path | str) -> tuple[tuple[FloorMark, ...], tuple[int, int] | None]:
    """Reads floor marks from a JSON file.

    Args:
        path: The file.

    Returns:
        As `read_floor_marks`.

    Raises:
        ValueError: If the file is not valid JSON of that shape.
        OSError: If it cannot be read.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{Path(path).name}: not valid JSON ({error}).") from error
    if not isinstance(data, dict):
        raise ValueError(f"{Path(path).name}: expected a JSON object with a marks list.")
    return read_floor_marks(data)


def _project(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Applies a homography to (N, 2) points."""
    lifted = np.hstack([points, np.ones((len(points), 1))]) @ matrix.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return lifted[:, :2] / lifted[:, 2:]


@dataclass(frozen=True)
class GroundPlane:
    """A checked map from processed-frame pixels to floor metres.

    Attributes:
        to_floor: 3x3 homography taking processed-frame pixels to metres.
        mode: Which source made it (`MODE_FLOOR_MARKS`, ...).
        frame: What the metres mean, in words.
        provenance: `USER_ENTERED` for clicked points, `MEASURED` for an
            automatic court fit.
        residual_m: How far the source points reproject, metres (median),
            or None when not measured.
        reference: A processed-frame point known to be on the visible floor;
            a point whose projective depth has the other sign is beyond the
            horizon and is refused.
    """

    to_floor: np.ndarray
    mode: str
    frame: str
    provenance: Provenance
    residual_m: float | None
    reference: Point

    def place(self, image_xy: Point) -> Point | None:
        """Places a floor point seen in the processed frame.

        Args:
            image_xy: (x, y) processed-frame pixels of something on the
                floor.

        Returns:
            Its (x, y) metres, or None when the pixel is at or above the
            horizon (no floor point maps there).
        """
        here = self.to_floor @ np.array([image_xy[0], image_xy[1], 1.0])
        there = self.to_floor @ np.array([self.reference[0], self.reference[1], 1.0])
        if here[2] * there[2] <= 0:
            return None
        spot = here[:2] / here[2]
        return (round(float(spot[0]), 3), round(float(spot[1]), 3))

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Mode, frame, provenance, residual and the homography.
        """
        return {
            "mode": self.mode,
            "frame": self.frame,
            "provenance": self.provenance.value,
            "residual_m": self.residual_m,
            "to_floor": self.to_floor.tolist(),
        }


@dataclass(frozen=True)
class GroundResult:
    """A ground plane, or an explicit refusal and what it means.

    Attributes:
        plane: The plane, or None.
        attempts: One sentence per source tried, saying what happened.
    """

    plane: GroundPlane | None
    attempts: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            The plane (or None) under "plane", the mode, and the attempts.
        """
        return {
            "mode": MODE_NONE if self.plane is None else self.plane.mode,
            "plane": None if self.plane is None else self.plane.to_dict(),
            "attempts": list(self.attempts),
        }


def _scaler(scale: float) -> np.ndarray:
    """Matrix taking processed-frame pixels to full-size pixels."""
    return np.diag([1.0 / scale, 1.0 / scale, 1.0])


def plane_from_floor_marks(
    marks: Sequence[FloorMark],
    full_size: tuple[int, int],
    scale: float,
    marked_size: tuple[int, int] | None = None,
    min_marks: int = 4,
    max_residual_m: float = 0.15,
) -> tuple[GroundPlane | None, str]:
    """Fits the floor from marks the player measured and clicked.

    Args:
        marks: The marks, image positions on a full-size frame.
        full_size: (width, height) of the recording.
        scale: Processed width / full width.
        marked_size: The frame size the marks were clicked on, if stated.
        min_marks: Fewest marks accepted.
        max_residual_m: Largest median reprojection error accepted.

    Returns:
        (the plane or None, a sentence saying what happened).
    """
    if marked_size is not None and tuple(marked_size) != tuple(full_size):
        return None, (
            f"Floor marks were clicked on a {marked_size[0]}x{marked_size[1]} frame but the "
            f"video is {full_size[0]}x{full_size[1]}; click them on a full-size frame."
        )
    if len(marks) < min_marks:
        return None, f"Floor marks: {len(marks)} given, at least {min_marks} are needed."
    image = np.array([m.image for m in marks], dtype=float)
    floor = np.array([m.metres for m in marks], dtype=float)
    hull = cv2.convexHull(floor.astype(np.float32))
    if cv2.contourArea(hull) < 0.25:
        return None, (
            "Floor marks: the marks enclose less than 0.25 square metres (or lie on one line), "
            "so the floor cannot be fitted from them. Spread them out - the corners of a "
            "rectangle of tape at least a metre on each side."
        )
    matrix, _ = cv2.findHomography(image, floor, 0)
    if matrix is None:
        return None, "Floor marks: no plane fits these marks."
    error = np.linalg.norm(_project(matrix, image) - floor, axis=1)
    residual = float(np.median(error))
    if not np.isfinite(residual) or residual > max_residual_m:
        return None, (
            f"Floor marks: they disagree with each other by a median {residual:.2f} m (more than "
            f"{max_residual_m:.2f} m). Check each mark's metres against its click."
        )
    centre = image.mean(axis=0) * scale
    plane = GroundPlane(
        to_floor=matrix @ _scaler(scale),
        mode=MODE_FLOOR_MARKS,
        frame="the player's own floor frame, from the floor marks",
        provenance=Provenance.USER_ENTERED,
        residual_m=round(residual, 4),
        reference=(float(centre[0]), float(centre[1])),
    )
    return plane, f"Floor marks: fitted from {len(marks)} marks, median error {residual:.3f} m."


def plane_from_calibration(calibration: Calibration, scale: float, mode: str) -> GroundPlane:
    """Wraps a court calibration as a ground plane.

    Args:
        calibration: The court calibration, in full-size pixels.
        scale: Processed width / full width.
        mode: `MODE_COURT_KEYPOINTS` or `MODE_COURT_AUTO`.

    Returns:
        The plane, in the court frame (origin at the near baseline's centre
        mark, +x to the camera's right, +y away from the camera).
    """
    centre = calibration.to_image(np.array([0.0, 5.0])) * scale
    return GroundPlane(
        to_floor=calibration.inverse @ _scaler(scale),
        mode=mode,
        frame="the court frame: origin at the near baseline's centre mark, +y away from camera",
        provenance=calibration.provenance,
        residual_m=round(float(calibration.quality.residual_m_median), 4),
        reference=(float(centre[0]), float(centre[1])),
    )


def find_ground(
    full_size: tuple[int, int],
    scale: float,
    floor_marks: tuple[Sequence[FloorMark], tuple[int, int] | None] | None = None,
    keypoints: Callable[[], CalibrationResult] | None = None,
    automatic: Callable[[], CalibrationResult] | None = None,
    min_marks: int = 4,
    max_residual_m: float = 0.15,
) -> GroundResult:
    """Tries each source of a floor calibration in turn.

    Args:
        full_size: (width, height) of the recording.
        scale: Processed width / full width.
        floor_marks: (marks, the size they were clicked on), if given.
        keypoints: Fits clicked court keypoints, if given.
        automatic: Runs automatic court calibration, if it is to be tried.
        min_marks: Fewest floor marks accepted.
        max_residual_m: Largest floor-mark error accepted.

    Returns:
        The first plane that could be made, and what every attempt said.
    """
    attempts = []
    if floor_marks is not None:
        plane, said = plane_from_floor_marks(
            floor_marks[0], full_size, scale, floor_marks[1], min_marks, max_residual_m
        )
        attempts.append(said)
        if plane is not None:
            return GroundResult(plane, tuple(attempts))
    for mode, fit in ((MODE_COURT_KEYPOINTS, keypoints), (MODE_COURT_AUTO, automatic)):
        if fit is None:
            continue
        label = "Court keypoints" if mode == MODE_COURT_KEYPOINTS else "Automatic court calibration"
        try:
            result = fit()
        except Exception as error:  # noqa: BLE001 - any failure here means "no calibration"
            attempts.append(f"{label}: could not be run ({error}).")
            continue
        if not result.ok:
            attempts.append(f"{label}: abstained - {result.reason}")
            continue
        attempts.append(f"{label}: used.")
        plane = plane_from_calibration(result.calibration, scale, mode)
        return GroundResult(plane, tuple(attempts))
    return GroundResult(None, tuple(attempts))
