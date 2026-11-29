"""A learned stroke classifier: a calibrated logistic regression on hit features.

`strokes.RuleStrokeClassifier` names a stroke only when geometry decides
it. This module adds a second opinion that is *learned* - from the owner's
own matches - and a way to combine the two, all behind the existing
`strokes.StrokeClassifier` seam.

What it learns from
-------------------
Weak labels: the Stroke column of a SwingVision export of the same match,
paired with the tracker's hits by time (`pair_reference`). Those are
another product's output, not ground truth, so every figure this module
or its training script reports is **agreement with a weak reference**,
never accuracy. Only the exported rows are used; nothing about how that
product works is reproduced.

What it sees
------------
Only what a `strokes.HitContext` carries - the same things the rules see,
read as numbers instead of thresholds (`stroke_features`): where the
hitter stood, how long the other player had been quiet, whether the ball
bounced on the hitter's side, where the ball was against the hitter's box,
the pose keypoints around contact (wrist side before and after contact,
the two wrists' distance - a two-handed backhand brings them together -
shoulder turn, wrist height), the ball's image velocity into and out of
the hit, and the shot's own bounce, speed and direction. Every feature is
put in the hitter's own frame (near / far mirrored, and left-handers
mirrored again), so "positive" always means "towards the forehand side".
A missing measurement is a zero plus a flag saying it is missing - never
an invented value.

The model
---------
Multinomial logistic regression over three classes - Serve, Forehand and
Backhand - fitted by Newton's method with a ridge penalty, in numpy alone
(no new dependency, no torch). A few hundred examples do not support
anything bigger. Volleys and overheads are too rare in the reference to
learn (13 and 4 rows in the one export there is), so:

* a volley is named the way the rules name one - a forehand or backhand
  hit near the net with no bounce seen on the hitter's side - at a reduced
  confidence;
* an overhead is never named by the learned model.

Probabilities are calibrated by temperature scaling on blocked
cross-validation (folds are contiguous stretches of the match, never
shuffled neighbouring shots), and the model abstains - "unknown", shown
as "Unclear" - below a threshold chosen the same way
(`StrokeModelConfig.target_agreement`).

Provenance
----------
A learned stroke is tagged `inferred` (a conclusion from measured
features, not a sighting), with the calibrated probability as its
confidence and the model's name and file checksum as its source. The
hybrid keeps the source of whichever classifier named the stroke, so
every staged stroke says which classifier produced it.
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import models
from .config import ModelConfig, StrokeConfig, StrokeModelConfig
from .court import COURT_LENGTH_M, NET_Y_M, SERVICE_LINE_FROM_NET_M
from .players import NEAR
from .provenance import Provenance, Tagged
from .strokes import (
    _LEFT_HIP,
    _LEFT_SHOULDER,
    _LEFT_WRIST,
    _NOSE,
    _RIGHT_HIP,
    _RIGHT_SHOULDER,
    _RIGHT_WRIST,
    BACKHAND,
    BACKHAND_VOLLEY,
    FOREHAND,
    FOREHAND_VOLLEY,
    OVERHEAD,
    SERVE,
    UNKNOWN,
    HitContext,
    RuleStrokeClassifier,
    StrokeClassifier,
    StrokeLabel,
)

logger = logging.getLogger(__name__)

SOURCE = "stroke-learned-v1"
HYBRID_SOURCE = "stroke-hybrid-v1"
MODEL_FORMAT = 1
CLASSES = (SERVE, FOREHAND, BACKHAND)
CLASSIFIERS = ("rules", "learned", "hybrid")
HYBRID_POLICIES = ("groundstrokes", "rules_first", "learned_first")
_RULES_KEEP = (SERVE, OVERHEAD)  # what segmentation reads; the rules keep them
_VOLLEY_FACTOR = 0.85  # the rules' own discount for an unconfirmed volley
_QUIET_CAP = 60.0
_CONTACT_SLACK = 0.02

FEATURES = (
    "far_end",
    "position_known",
    "depth_behind_baseline",
    "lateral_forehand",
    "abs_lateral",
    "net_distance",
    "at_net",
    "rival_quiet_log",
    "rival_never_hit",
    "short_watch",
    "bounced_before",
    "hit_inferred",
    "hit_confidence",
    "audio_heard",
    "audio_strength",
    "box_known",
    "box_height_log",
    "box_aspect",
    "ball_known",
    "ball_dx_forehand",
    "ball_dy",
    "contact_seen",
    "contact_dx_forehand",
    "contact_dy",
    "pose_known",
    "pose_samples",
    "wrist_side_before",
    "wrist_side_first",
    "wrist_side_after",
    "off_wrist_side_before",
    "wrists_apart",
    "shoulder_turn",
    "wrist_height_max",
    "wrist_height_contact",
    "path_in_known",
    "path_in_dx",
    "path_in_dy",
    "path_in_speed",
    "path_out_known",
    "path_out_dx",
    "path_out_dy",
    "path_out_speed",
    "bounce_known",
    "bounce_lateral_forehand",
    "bounce_depth",
    "bounce_travel_forehand",
    "speed_known",
    "speed",
    "direction_known",
    "direction_cross",
)


class StrokeModelError(RuntimeError):
    """A stroke model file is missing, unpinned, or not a stroke model."""


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------


def _hand(context: HitContext) -> float:
    """+1 for a right-hander, -1 for a left-hander."""
    return 1.0 if context.handedness == "right" else -1.0


def _mirror(context: HitContext) -> float:
    """+1 when the picture's right is the hitter's own right (near end)."""
    return 1.0 if context.hit.side == NEAR else -1.0


def _slope(times: np.ndarray, values: np.ndarray) -> float:
    """Least-squares slope of values against times (two points or more)."""
    centred = times - times.mean()
    spread = float(np.dot(centred, centred))
    if spread <= 1e-12:
        return 0.0
    return float(np.dot(centred, values - values.mean()) / spread)


def _pose_features(context: HitContext, config: StrokeConfig, forehand: float) -> dict:
    """Pose readings around contact, in the hitter's own frame."""
    out: dict[str, float] = {}
    if context.box is None or not context.poses:
        return out
    tall = max(1.0, context.box[3] - context.box[1])
    floor = config.min_keypoint_confidence
    hitting = _RIGHT_WRIST if context.handedness == "right" else _LEFT_WRIST
    other = _LEFT_WRIST if hitting == _RIGHT_WRIST else _RIGHT_WRIST
    before, first, after, off, apart, turn, height, at_contact = [], [], [], [], [], [], [], []
    contact_gap = math.inf
    for sample in sorted(context.poses, key=lambda s: s.pts):
        pose = sample.pose
        wrist = pose.point(hitting, floor)
        left, right = pose.point(_LEFT_SHOULDER, floor), pose.point(_RIGHT_SHOULDER, floor)
        if wrist is None or left is None or right is None:
            continue
        shoulders = (left + right) / 2
        hips = [pose.point(index, floor) for index in (_LEFT_HIP, _RIGHT_HIP)]
        torso = 0.3 * tall
        if hips[0] is not None and hips[1] is not None:
            torso = max(1.0, float(np.hypot(*((hips[0] + hips[1]) / 2 - shoulders))))
        nose = pose.point(_NOSE, floor)
        head = nose[1] if nose is not None else shoulders[1] - 0.5 * torso
        side = float((wrist[0] - shoulders[0]) / tall * forehand)
        lift = float((head - wrist[1]) / torso)
        height.append(lift)
        gap = abs(sample.pts - context.hit.pts)
        if gap < contact_gap:
            contact_gap, at_contact = gap, [lift]
        if sample.pts <= context.hit.pts + _CONTACT_SLACK:
            before.append(side)
            if not first:
                first.append(side)
            turn.append(float((right[0] - left[0]) / tall * forehand))
            spare = pose.point(other, floor)
            if spare is not None:
                off.append(float((spare[0] - shoulders[0]) / tall * forehand))
                apart.append(float(np.hypot(*(spare - wrist)) / tall))
        else:
            after.append(side)
    if not height:
        return out
    out["pose_known"] = 1.0
    out["pose_samples"] = len(height) / max(1, config.pose_frames)
    for name, values in (
        ("wrist_side_before", before),
        ("wrist_side_first", first),
        ("wrist_side_after", after),
        ("off_wrist_side_before", off),
        ("wrists_apart", apart),
        ("shoulder_turn", turn),
    ):
        if values:
            out[name] = float(np.median(values))
    out["wrist_height_max"] = max(height)
    out["wrist_height_contact"] = at_contact[0]
    return out


def _path_features(context: HitContext, forehand: float, mirror: float) -> dict:
    """The ball's image velocity into and out of the hit, in box heights a second."""
    out: dict[str, float] = {}
    path = context.ball_path
    if path is None or not len(path.times):
        return out
    scale = 100.0
    if context.box is not None:
        scale = max(1.0, context.box[3] - context.box[1])
    times = np.asarray(path.times, dtype=float)
    xy = np.asarray(path.image_xy, dtype=float).reshape(-1, 2)
    for name, keep in (
        ("in", times < -_CONTACT_SLACK),
        ("out", times > _CONTACT_SLACK),
    ):
        if int(keep.sum()) < 2:
            continue
        vx = _slope(times[keep], xy[keep, 0]) / scale
        vy = _slope(times[keep], xy[keep, 1]) / scale
        out[f"path_{name}_known"] = 1.0
        out[f"path_{name}_dx"] = float(np.clip(vx * forehand, -50, 50))
        out[f"path_{name}_dy"] = float(np.clip(vy * mirror, -50, 50))
        out[f"path_{name}_speed"] = float(min(50.0, math.hypot(vx, vy)))
    return out


def stroke_features(context: HitContext, config: StrokeConfig | None = None) -> np.ndarray:
    """Turns one hit's context into the learned model's feature vector.

    Args:
        context: The hit and what is known around it.
        config: Supplies the keypoint floor and the volley line.

    Returns:
        A float vector in `FEATURES` order. A measurement that is missing
        is 0, with its "_known" flag 0.
    """
    config = config or StrokeConfig()
    hit = context.hit
    mirror = _mirror(context)
    forehand = mirror * _hand(context)
    values: dict[str, float] = {"far_end": float(hit.side != NEAR)}
    if hit.position is not None:
        x, y = float(hit.position[0]), float(hit.position[1])
        values["position_known"] = 1.0
        values["depth_behind_baseline"] = -y if hit.side == NEAR else y - COURT_LENGTH_M
        values["lateral_forehand"] = x * forehand
        values["abs_lateral"] = abs(x)
        values["net_distance"] = abs(y - NET_Y_M)
        values["at_net"] = float(
            abs(y - NET_Y_M) <= SERVICE_LINE_FROM_NET_M + config.volley_line_m
        )
    quiet = context.rival_quiet_before
    values["rival_never_hit"] = float(math.isinf(quiet))
    values["rival_quiet_log"] = math.log1p(min(quiet, _QUIET_CAP))
    values["short_watch"] = float(context.watched_before < config.serve_quiet_seconds)
    values["bounced_before"] = float(context.bounced_before)
    values["hit_inferred"] = float(hit.provenance is Provenance.INFERRED)
    values["hit_confidence"] = float(hit.confidence)
    if hit.audio_strength is not None:
        values["audio_heard"] = 1.0
        values["audio_strength"] = float(hit.audio_strength)
    box = context.box
    if box is not None:
        tall = max(1.0, box[3] - box[1])
        values["box_known"] = 1.0
        values["box_height_log"] = math.log(tall)
        values["box_aspect"] = (box[2] - box[0]) / tall
        if hit.image_xy is not None:
            dx = (hit.image_xy[0] - (box[0] + box[2]) / 2) / tall * forehand
            dy = (hit.image_xy[1] - box[1]) / tall
            values["ball_known"] = 1.0
            values["ball_dx_forehand"] = float(np.clip(dx, -5, 5))
            values["ball_dy"] = float(np.clip(dy, -5, 5))
            if hit.provenance is not Provenance.INFERRED:
                values["contact_seen"] = 1.0
                values["contact_dx_forehand"] = values["ball_dx_forehand"]
                values["contact_dy"] = values["ball_dy"]
    values.update(_pose_features(context, config, forehand))
    values.update(_path_features(context, forehand, mirror))
    shot = context.shot
    if shot is not None:
        if shot.bounce is not None:
            bx, by = (float(v) for v in shot.bounce.court_xy)
            values["bounce_known"] = 1.0
            values["bounce_lateral_forehand"] = bx * forehand
            values["bounce_depth"] = abs(by - NET_Y_M)
            if hit.position is not None:
                values["bounce_travel_forehand"] = (bx - float(hit.position[0])) * forehand
        if shot.speed_mph is not None and shot.speed_mph.value is not None:
            values["speed_known"] = 1.0
            values["speed"] = float(shot.speed_mph.value) / 100.0
        if shot.direction is not None and shot.direction.value:
            values["direction_known"] = 1.0
            values["direction_cross"] = float("cross" in str(shot.direction.value))
    return np.array([values.get(name, 0.0) for name in FEATURES], dtype=float)


def feature_matrix(
    contexts: Sequence[HitContext], config: StrokeConfig | None = None
) -> np.ndarray:
    """Stacks `stroke_features` for many hits.

    Args:
        contexts: The hits.
        config: As `stroke_features`.

    Returns:
        An (N, len(FEATURES)) array.
    """
    if not contexts:
        return np.zeros((0, len(FEATURES)))
    return np.vstack([stroke_features(context, config) for context in contexts])


# --------------------------------------------------------------------------
# Weak labels
# --------------------------------------------------------------------------


def training_class(stroke: str | None) -> str | None:
    """Maps a reference stroke onto the three classes the model learns.

    Volleys count for their side (a forehand volley is a forehand swing
    shape); overheads, feeds and anything else are left out - too rare to
    learn from.

    Args:
        stroke: The reference's stroke text, e.g. "Backhand Volley".

    Returns:
        "Serve", "Forehand", "Backhand", or None.
    """
    text = (stroke or "").strip().lower()
    if text == "serve":
        return SERVE
    if text.startswith("forehand"):
        return FOREHAND
    if text.startswith("backhand"):
        return BACKHAND
    return None


@dataclass(frozen=True)
class _Timed:
    """Anything with a time on the video clock, for `evaluate.match_shots`."""

    video_time: float


def pair_reference(
    contexts: Sequence[HitContext],
    rows: Sequence[Any],
    clock_offset: float,
    tolerance: float = 0.15,
    serve_tolerance: float = 0.3,
) -> list[tuple[int, Any]]:
    """Pairs tracker hits with reference rows by time, as the evaluation does.

    Closest-first, one-to-one, within `tolerance`; reference serves left
    unpaired get a second chance at `serve_tolerance` against hits still
    unpaired (a serve's contact is harder to time).

    Args:
        contexts: The tracker's hits.
        rows: Reference rows with `video_time` and `stroke` (e.g.
            `RawShotRow`s); rows without a time are ignored.
        clock_offset: Added to a reference time to put it on the video
            clock.
        tolerance: Pairing tolerance, seconds.
        serve_tolerance: The serves' second-chance tolerance.

    Returns:
        (position in `contexts`, row) pairs, in hit order.
    """
    from .evaluate import match_shots

    timed_rows = sorted(
        (row for row in rows if getattr(row, "video_time", None) is not None),
        key=lambda row: row.video_time,
    )
    order = sorted(range(len(contexts)), key=lambda k: contexts[k].hit.pts)
    hits = [_Timed(contexts[k].hit.pts) for k in order]
    pairs = match_shots(timed_rows, hits, clock_offset, tolerance)
    used_rows = {i for i, _ in pairs}
    used_hits = {j for _, j in pairs}
    serves = [i for i, row in enumerate(timed_rows) if i not in used_rows and _is_serve(row)]
    spare = [j for j in range(len(hits)) if j not in used_hits]
    if serves and spare:
        extra = match_shots(
            [timed_rows[i] for i in serves], [hits[j] for j in spare], clock_offset,
            serve_tolerance,
        )
        pairs += [(serves[a], spare[b]) for a, b in extra]
    found = [(order[j], timed_rows[i]) for i, j in pairs]
    return sorted(found, key=lambda pair: contexts[pair[0]].hit.pts)


def _is_serve(row: Any) -> bool:
    """Whether a reference row is a serve, by role or stroke."""
    role = str(getattr(row, "shot_type", "") or "")
    return role.endswith("serve") or training_class(getattr(row, "stroke", None)) == SERVE


# --------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------


def softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax, numerically stable."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=1, keepdims=True)


def line_search(
    loss: Any, params: np.ndarray, step: np.ndarray, current: float
) -> tuple[np.ndarray, float] | None:
    """Halves a Newton step until it does not increase the loss.

    Args:
        loss: Parameters -> loss.
        params: Where the step starts.
        step: The full step (subtracted).
        current: The loss at `params`.

    Returns:
        (new parameters, their loss), or None when no step down to 1e-4 of
        the full one helps - the fit has converged as far as it can.
    """
    size = 1.0
    while size > 1e-4:
        trial = params - size * step
        value = loss(trial)
        if value <= current:
            return trial, value
        size /= 2
    return None


def fit_logistic(
    features: np.ndarray, targets: np.ndarray, classes: int, l2: float, iterations: int = 50
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fits a ridge-penalised multinomial logistic regression by Newton's method.

    Features are standardised first (constant columns keep a scale of 1);
    the penalty applies to the weights, not the intercepts.

    Args:
        features: (N, D) training features.
        targets: (N,) class indexes in 0..classes-1.
        classes: How many classes.
        l2: Ridge penalty, on the summed (not averaged) log-loss.
        iterations: Most Newton steps.

    Returns:
        (mean, scale, weights (K, D), bias (K,)).

    Raises:
        ValueError: If there are no examples.
    """
    if not len(features):
        raise ValueError("No examples to fit.")
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-9] = 1.0
    x = np.hstack([(features - mean) / scale, np.ones((len(features), 1))])
    width = x.shape[1]
    onehot = np.eye(classes)[targets]
    params = np.zeros((classes, width))
    penalty = np.full(width, l2)
    penalty[-1] = 1e-6

    def loss(theta: np.ndarray) -> float:
        """Penalised negative log-likelihood."""
        logits = x @ theta.T
        logits -= logits.max(axis=1, keepdims=True)
        log_norm = np.log(np.exp(logits).sum(axis=1))
        nll = float(-(onehot * (logits - log_norm[:, None])).sum())
        return nll + 0.5 * float((penalty * theta**2).sum())

    current = loss(params)
    for _ in range(iterations):
        prob = softmax(x @ params.T)
        gradient = ((prob - onehot).T @ x) + penalty * params
        hessian = np.zeros((classes * width, classes * width))
        for a in range(classes):
            for b in range(classes):
                weight = prob[:, a] * ((a == b) - prob[:, b])
                hessian[a * width : (a + 1) * width, b * width : (b + 1) * width] = (
                    x.T * weight
                ) @ x
        hessian += np.diag(np.tile(penalty, classes))
        step = np.linalg.solve(hessian, gradient.reshape(-1)).reshape(classes, width)
        found = line_search(loss, params, step, current)
        if found is None:
            break
        trial, value = found
        improvement = current - value
        params, current = trial, value
        if improvement < 1e-8 * max(1.0, abs(current)):
            break
    return mean, scale, params[:, :-1], params[:, -1]


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    """Finds the temperature that best calibrates held-out logits.

    Args:
        logits: (N, K) logits the model gave examples it was not fitted on.
        targets: (N,) their class indexes.

    Returns:
        The temperature T minimising the log-loss of softmax(logits / T),
        searched over 0.1..10; 1.0 when there are no examples.
    """
    if not len(logits):
        return 1.0
    best, best_loss = 1.0, math.inf
    for temperature in np.exp(np.linspace(math.log(0.1), math.log(10.0), 161)):
        prob = softmax(logits / temperature)
        value = float(-np.log(np.clip(prob[np.arange(len(targets)), targets], 1e-12, 1)).mean())
        if value < best_loss:
            best, best_loss = float(temperature), value
    return best


def blocked_folds(count: int, folds: int) -> list[np.ndarray]:
    """Splits positions 0..count-1 (in time order) into contiguous blocks.

    Args:
        count: How many examples, already in time order.
        folds: How many blocks.

    Returns:
        One array of positions per block; never shuffled, so neighbouring
        shots of one rally land in the same block.
    """
    folds = max(1, min(folds, count))
    return [block for block in np.array_split(np.arange(count), folds) if len(block)]


@dataclass
class StrokeModel:
    """A fitted, calibrated stroke model, as stored in its JSON file.

    Attributes:
        classes: The class names, in output order.
        features: The feature names it was fitted on, in order.
        mean: (D,) feature means used for standardising.
        scale: (D,) feature scales.
        weights: (K, D) weights on standardised features.
        bias: (K,) intercepts.
        temperature: Calibration temperature applied to the logits.
        threshold: Least calibrated probability at which it names a
            stroke.
        name: The model's name, e.g. "stroke-logreg-v1".
        checksum: SHA-256 of the file it was loaded from, when loaded.
        meta: What it was trained on and how it measured - informational.
    """

    classes: tuple[str, ...]
    features: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    temperature: float = 1.0
    threshold: float = 0.5
    name: str = "stroke-logreg-v1"
    checksum: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def source(self) -> str:
        """The provenance source: name, plus the file's checksum prefix."""
        if self.checksum:
            return f"{SOURCE}:{self.name}@{self.checksum[:12]}"
        return f"{SOURCE}:{self.name}"

    def logits(self, features: np.ndarray) -> np.ndarray:
        """Raw (uncalibrated) logits.

        Args:
            features: (N, D) or (D,) features in `self.features` order.

        Returns:
            (N, K) logits.
        """
        x = np.atleast_2d(np.asarray(features, dtype=float))
        return ((x - self.mean) / self.scale) @ self.weights.T + self.bias

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        """Calibrated class probabilities.

        Args:
            features: (N, D) or (D,) features.

        Returns:
            (N, K) probabilities, each row summing to 1.
        """
        return softmax(self.logits(features) / self.temperature)

    def to_dict(self) -> dict:
        """Serialises to the JSON file's form (no checksum: that is the file's).

        Returns:
            Plain JSON-ready types.
        """
        return {
            "format": MODEL_FORMAT,
            "kind": "stroke-logistic-regression",
            "name": self.name,
            "classes": list(self.classes),
            "features": list(self.features),
            "mean": [round(float(v), 10) for v in self.mean],
            "scale": [round(float(v), 10) for v in self.scale],
            "weights": [[round(float(v), 10) for v in row] for row in self.weights],
            "bias": [round(float(v), 10) for v in self.bias],
            "temperature": round(float(self.temperature), 10),
            "threshold": round(float(self.threshold), 10),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: Mapping, checksum: str | None = None) -> StrokeModel:
        """Reads a model back from `to_dict`'s form.

        Args:
            data: The parsed JSON.
            checksum: The file's SHA-256, kept for provenance.

        Returns:
            The model.

        Raises:
            StrokeModelError: If it is not a stroke model of this format, or
                was fitted on features this code no longer computes.
        """
        if data.get("format") != MODEL_FORMAT or data.get("kind") != "stroke-logistic-regression":
            raise StrokeModelError("Not a stroke model file of a format this code reads.")
        features = tuple(data["features"])
        if features != FEATURES:
            raise StrokeModelError(
                "The stroke model was fitted on a different feature list than this code "
                "computes; retrain it with scripts/train_stroke_model.py."
            )
        weights = np.asarray(data["weights"], dtype=float)
        classes = tuple(data["classes"])
        if weights.shape != (len(classes), len(features)):
            raise StrokeModelError(f"Weights of shape {weights.shape} do not fit the model.")
        return cls(
            classes=classes,
            features=features,
            mean=np.asarray(data["mean"], dtype=float),
            scale=np.asarray(data["scale"], dtype=float),
            weights=weights,
            bias=np.asarray(data["bias"], dtype=float),
            temperature=float(data.get("temperature", 1.0)),
            threshold=float(data.get("threshold", 0.5)),
            name=str(data.get("name", "stroke-logreg-v1")),
            checksum=checksum,
            meta=dict(data.get("meta", {})),
        )

    def save(self, path: Path | str) -> str:
        """Writes the model as JSON.

        Args:
            path: The file.

        Returns:
            The written file's SHA-256 - what its registry entry pins.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1, sort_keys=True), encoding="utf-8")
        return models.weights_checksum(path)


def out_of_fold_logits(
    features: np.ndarray, targets: np.ndarray, folds: int, l2: float, classes: int
) -> np.ndarray:
    """Logits for every example from a model fitted without its time block.

    Args:
        features: (N, D), in time order.
        targets: (N,) class indexes.
        folds: How many contiguous blocks.
        l2: Ridge penalty.
        classes: How many classes.

    Returns:
        (N, K) held-out logits.
    """
    held = np.zeros((len(features), classes))
    for block in blocked_folds(len(features), folds):
        train = np.setdiff1d(np.arange(len(features)), block)
        mean, scale, weights, bias = fit_logistic(features[train], targets[train], classes, l2)
        held[block] = ((features[block] - mean) / scale) @ weights.T + bias
    return held


def choose_threshold(
    probabilities: np.ndarray, targets: np.ndarray, target_agreement: float, least: int = 20
) -> float:
    """The lowest probability floor at which named strokes agree often enough.

    Args:
        probabilities: (N, K) held-out calibrated probabilities.
        targets: (N,) class indexes (the weak reference).
        target_agreement: Agreement wanted over the strokes named.
        least: Fewest strokes a floor must still name to count.

    Returns:
        The floor; when none reaches the target, the one with the highest
        agreement.
    """
    best = probabilities.max(axis=1)
    right = probabilities.argmax(axis=1) == targets
    fallback, fallback_rate = 0.99, -1.0
    for floor in np.round(np.arange(0.34, 0.995, 0.01), 2):
        named = best >= floor
        if named.sum() < least:
            break
        rate = float(right[named].mean())
        if rate >= target_agreement:
            return float(floor)
        if rate > fallback_rate:
            fallback, fallback_rate = float(floor), rate
    return fallback


def train_stroke_model(
    features: np.ndarray,
    targets: np.ndarray,
    config: StrokeModelConfig | None = None,
    l2: float | None = None,
    meta: dict | None = None,
) -> StrokeModel:
    """Fits the final model, calibrated and thresholded by blocked CV.

    Args:
        features: (N, D) features in time order.
        targets: (N,) indexes into `CLASSES`.
        config: Folds and target agreement.
        l2: Ridge penalty; `config.l2` when None.
        meta: Stored in the model file as-is.

    Returns:
        The model, its weights fitted on every example.
    """
    config = config or StrokeModelConfig()
    l2 = config.l2 if l2 is None else l2
    held = out_of_fold_logits(features, targets, config.folds, l2, len(CLASSES))
    temperature = fit_temperature(held, targets)
    threshold = choose_threshold(softmax(held / temperature), targets, config.target_agreement)
    mean, scale, weights, bias = fit_logistic(features, targets, len(CLASSES), l2)
    return StrokeModel(
        classes=CLASSES,
        features=FEATURES,
        mean=mean,
        scale=scale,
        weights=weights,
        bias=bias,
        temperature=temperature,
        threshold=threshold,
        name=config.model,
        meta={**(meta or {}), "l2": l2, "folds": config.folds},
    )


def load_stroke_model(
    name: str = "stroke-logreg-v1", models_config: ModelConfig | None = None
) -> StrokeModel:
    """Loads the pinned stroke model from the per-user weights folder.

    Args:
        name: Its registry entry.
        models_config: Where weights are kept and whether checksums are
            enforced.

    Returns:
        The model, carrying its file's checksum.

    Raises:
        tracking.models.ModelError: If the entry is not a stroke model, the
            file is absent, or it is not the pinned file.
        StrokeModelError: If the file is not a readable stroke model.
    """
    path = models.stroke_model_path(name, models_config)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise StrokeModelError(f"{path.name}: not a readable stroke model ({error}).") from error
    return StrokeModel.from_dict(data, models.weights_checksum(path))


# --------------------------------------------------------------------------
# Classifiers
# --------------------------------------------------------------------------


def _at_net(context: HitContext, config: StrokeConfig) -> bool:
    """The rules' volley geometry: near the net, no bounce seen on this side."""
    if context.hit.position is None or context.bounced_before:
        return False
    distance = abs(float(context.hit.position[1]) - NET_Y_M)
    return distance <= SERVICE_LINE_FROM_NET_M + config.volley_line_m


class LearnedStrokeClassifier:
    """Names strokes with the calibrated model, abstaining when it is unsure.

    Attributes:
        name: The model's provenance source.
    """

    def __init__(
        self,
        model: StrokeModel,
        config: StrokeConfig | None = None,
        threshold: float | None = None,
    ) -> None:
        """Initializes the classifier.

        Args:
            model: The fitted model.
            config: Keypoint floor and volley line, as for the rules.
            threshold: Overrides the model's stored threshold.
        """
        self.model = model
        self._config = config or StrokeConfig()
        self.threshold = model.threshold if threshold is None else float(threshold)
        self.name = model.source

    def probabilities(self, context: HitContext) -> dict[str, float]:
        """The calibrated probability of each class for one hit.

        Args:
            context: The hit.

        Returns:
            Class name to probability.
        """
        prob = self.model.probabilities(stroke_features(context, self._config))[0]
        return {name: float(p) for name, p in zip(self.model.classes, prob)}

    def classify(self, context: HitContext) -> StrokeLabel:
        """Names one hit's stroke.

        Args:
            context: The hit and what is known around it.

        Returns:
            The label: "unknown" when the best class's calibrated
            probability is below the threshold; a forehand or backhand hit
            at the net with no bounce seen is named a volley, at the rules'
            reduced confidence.
        """
        prob = self.probabilities(context)
        ranked = sorted(prob.items(), key=lambda item: -item[1])
        (stroke, sure), (second, second_sure) = ranked[0], ranked[1]
        posed = bool(context.poses) and context.box is not None
        what = f"learned model: {stroke} at {sure:.2f}, then {second} at {second_sure:.2f}"
        if sure < self.threshold:
            return StrokeLabel(
                index=context.index,
                stroke=Tagged(UNKNOWN, Provenance.INFERRED, None, self.name),
                spin=None,
                reason=f"{what}; below its threshold of {self.threshold:.2f}",
                pose_used=posed,
            )
        reason = what
        if stroke in (FOREHAND, BACKHAND) and _at_net(context, self._config):
            stroke = FOREHAND_VOLLEY if stroke == FOREHAND else BACKHAND_VOLLEY
            sure *= _VOLLEY_FACTOR
            reason += "; at the net with no bounce seen on their side, so a volley"
        return StrokeLabel(
            index=context.index,
            stroke=Tagged(stroke, Provenance.INFERRED, float(min(1.0, sure)), self.name),
            spin=None,
            reason=reason,
            pose_used=posed,
        )


class HybridStrokeClassifier:
    """Combines the rules and the learned model, keeping who named each stroke.

    Policies:

    * "groundstrokes" (the default) - the rules keep every Serve and
      Overhead they name, because segmentation reads exactly those (with
      their `measured` provenance) to find serves; everywhere else the
      learned model names forehand / backhand / volley where it is
      confident, and the rules' own label stands where it is not (or where
      it says Serve on a hit the rules did not). Points are segmented
      exactly as with the rules alone; only forehand / backhand / volley /
      Unclear change. Measured, this is why it is the default: letting the
      learned model decide serves too ("learned_first") agreed with the
      reference more often per shot but lost 9 points of 127 at
      segmentation on the 2026-08-21 match.
    * "rules_first" - the rules name what they can; the learned model is
      asked only where they abstain.
    * "learned_first" - the reverse.

    When neither names a stroke it stays "unknown". The returned label's
    `stroke.source` is the classifier that named it.

    Attributes:
        name: "stroke-hybrid-v1(<policy>)".
    """

    def __init__(
        self,
        rules: StrokeClassifier,
        learned: StrokeClassifier,
        policy: str = "groundstrokes",
    ) -> None:
        """Initializes the classifier.

        Args:
            rules: The rule classifier.
            learned: The learned classifier.
            policy: One of `HYBRID_POLICIES`.

        Raises:
            ValueError: If the policy is not one of `HYBRID_POLICIES`.
        """
        if policy not in HYBRID_POLICIES:
            raise ValueError(f"hybrid policy must be one of {HYBRID_POLICIES}, got {policy!r}.")
        self.rules, self.learned, self.policy = rules, learned, policy
        self.name = f"{HYBRID_SOURCE}({policy}: {rules.name} + {learned.name})"

    def classify(self, context: HitContext) -> StrokeLabel:
        """Names one hit's stroke.

        Args:
            context: The hit and what is known around it.

        Returns:
            The first classifier's label when it names a stroke, else the
            second's; "unknown", with both reasons, when neither does.
        """
        if self.policy == "groundstrokes":
            return self._groundstrokes(context)
        order = (self.rules, self.learned)
        if self.policy == "learned_first":
            order = order[::-1]
        first = order[0].classify(context)
        if first.stroke.value != UNKNOWN:
            return _prefixed(first, f"hybrid, named by {order[0].name}")
        second = order[1].classify(context)
        if second.stroke.value != UNKNOWN:
            return _prefixed(
                second,
                f"hybrid, named by {order[1].name} because {order[0].name} abstained "
                f"({first.reason})",
            )
        return StrokeLabel(
            index=context.index,
            stroke=Tagged(UNKNOWN, Provenance.INFERRED, None, self.name),
            spin=None,
            reason=f"neither classifier was sure: {first.reason} | {second.reason}",
            pose_used=first.pose_used or second.pose_used,
        )

    def _groundstrokes(self, context: HitContext) -> StrokeLabel:
        """The "groundstrokes" policy (see the class docstring)."""
        ruled = self.rules.classify(context)
        if ruled.stroke.value in _RULES_KEEP:
            return _prefixed(ruled, f"hybrid, {ruled.stroke.value} kept from {self.rules.name}")
        learned = self.learned.classify(context)
        if learned.stroke.value not in (UNKNOWN, SERVE):
            return _prefixed(learned, f"hybrid, side named by {self.learned.name}")
        why = (
            "abstained"
            if learned.stroke.value == UNKNOWN
            else "said Serve where the rules did not"
        )
        if ruled.stroke.value == UNKNOWN:
            return StrokeLabel(
                index=context.index,
                stroke=Tagged(UNKNOWN, Provenance.INFERRED, None, self.name),
                spin=None,
                reason=f"neither classifier was sure: {ruled.reason} | {learned.reason}",
                pose_used=ruled.pose_used or learned.pose_used,
            )
        return _prefixed(
            ruled,
            f"hybrid, named by {self.rules.name} because {self.learned.name} {why} "
            f"({learned.reason})",
        )


def _prefixed(label: StrokeLabel, prefix: str) -> StrokeLabel:
    """The same label with its reason prefixed."""
    return StrokeLabel(
        index=label.index,
        stroke=label.stroke,
        spin=label.spin,
        reason=f"{prefix}: {label.reason}",
        pose_used=label.pose_used,
    )


def build_stroke_classifier(
    choice: StrokeModelConfig | None = None,
    strokes: StrokeConfig | None = None,
    models_config: ModelConfig | None = None,
    model: StrokeModel | None = None,
) -> StrokeClassifier | None:
    """Builds the classifier `StrokeModelConfig.classifier` asks for.

    Args:
        choice: Which classifier, which model, threshold and hybrid policy.
        strokes: Thresholds and handedness shared with the rules.
        models_config: Where the model file is kept.
        model: An already-loaded model (tests pass one); loaded from the
            registry when omitted and needed.

    Returns:
        None for "rules" (the pipeline's default classifier is the rules),
        otherwise the learned or hybrid classifier.

    Raises:
        ValueError: If the classifier name is unknown.
        tracking.models.ModelError: If the model file is missing or not the
            pinned one.
        StrokeModelError: If it cannot be read.
    """
    choice = choice or StrokeModelConfig()
    if choice.classifier not in CLASSIFIERS:
        raise ValueError(
            f"stroke classifier must be one of {CLASSIFIERS}, got {choice.classifier!r}."
        )
    if choice.classifier == "rules":
        return None
    model = model or load_stroke_model(choice.model, models_config)
    learned = LearnedStrokeClassifier(model, strokes, choice.threshold)
    if choice.classifier == "learned":
        return learned
    return HybridStrokeClassifier(RuleStrokeClassifier(strokes), learned, choice.hybrid_policy)


def classifier_for_run(
    choice: StrokeModelConfig,
    strokes: StrokeConfig | None = None,
    models_config: ModelConfig | None = None,
    explicit: bool = True,
) -> tuple[StrokeClassifier | None, str | None]:
    """Builds the classifier for a tracking run, falling back to the rules.

    Args:
        choice: Which classifier.
        strokes: Shared stroke settings.
        models_config: Where the model file is kept.
        explicit: Whether a person asked for this classifier by name. When
            they did, a missing or unpinned model is an error; when it is
            only the default, the run falls back to the rules and says so.

    Returns:
        (the classifier, or None for the rules; a sentence saying why the
        rules were used instead, or None).

    Raises:
        tracking.models.ModelError, StrokeModelError: When `explicit` and
            the model cannot be loaded.
    """
    try:
        return build_stroke_classifier(choice, strokes, models_config), None
    except (models.ModelError, StrokeModelError) as error:
        if explicit:
            raise
        logger.warning("Learned stroke model unavailable (%s); using the rules.", error)
        return None, (
            f"The {choice.classifier} stroke classifier was not used ({error}); strokes were "
            "named by the rules."
        )


# --------------------------------------------------------------------------
# Measuring (agreement with a weak reference, never accuracy)
# --------------------------------------------------------------------------


def family(stroke: str | None) -> str | None:
    """A stroke's family, as `evaluate.stroke_family`; None for unknown."""
    from .evaluate import stroke_family

    return stroke_family(stroke)


def agreement_report(
    reference: Sequence[str | None], named: Sequence[str | None]
) -> dict:
    """Scores named stroke families against the reference's.

    Args:
        reference: The reference family of each shot.
        named: The classifier's family of each shot, None where it
            abstained.

    Returns:
        Shots, abstentions, agreement over the named (count and rate), per
        reference family precision and recall (recall counts an abstention
        as a miss), and the confusion as "reference->named" counts.
    """
    shots = len(reference)
    abstained = sum(name is None for name in named)
    scored = [(r, n) for r, n in zip(reference, named) if n is not None and r is not None]
    agree = sum(r == n for r, n in scored)
    families = sorted({r for r in reference if r} | {n for n in named if n})
    per_class = {}
    for name in families:
        predicted = sum(n == name for _, n in scored)
        actual = sum(r == name for r in reference)
        hit = sum(r == n == name for r, n in scored)
        per_class[name] = {
            "reference": actual,
            "named": predicted,
            "agree": hit,
            "precision": round(hit / predicted, 3) if predicted else None,
            "recall": round(hit / actual, 3) if actual else None,
        }
    confusion = Counter(f"{r}->{n or 'unclear'}" for r, n in zip(reference, named) if r)
    return {
        "shots": shots,
        "abstained": abstained,
        "abstain_rate": round(abstained / shots, 3) if shots else None,
        "named": len(scored),
        "agree": agree,
        "agreement": round(agree / len(scored), 3) if scored else None,
        "agree_over_all_shots": round(agree / shots, 3) if shots else None,
        "per_family": per_class,
        "confusion": dict(sorted(confusion.items())),
    }


def calibration_report(confidence: Iterable[float], correct: Iterable[bool], bins: int = 5) -> dict:
    """Reliability of stated confidence against agreement with the reference.

    Args:
        confidence: The model's top calibrated probability per shot.
        correct: Whether its top class agreed with the reference.
        bins: Equal-width bins over 0..1.

    Returns:
        Per bin (count, mean confidence, agreement), the expected
        calibration error and the Brier score of the top class.
    """
    conf = np.asarray(list(confidence), dtype=float)
    right = np.asarray(list(correct), dtype=float)
    table = []
    ece = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (conf >= low) & ((conf < high) if high < 1.0 else (conf <= high))
        if not inside.any():
            continue
        mean_conf, rate = float(conf[inside].mean()), float(right[inside].mean())
        ece += inside.mean() * abs(mean_conf - rate)
        table.append(
            {
                "bin": [round(float(low), 2), round(float(high), 2)],
                "count": int(inside.sum()),
                "mean_confidence": round(mean_conf, 3),
                "agreement": round(rate, 3),
            }
        )
    brier = float(((conf - right) ** 2).mean()) if len(conf) else None
    return {
        "bins": table,
        "ece": round(float(ece), 4) if len(conf) else None,
        "brier_top_class": None if brier is None else round(brier, 4),
    }
