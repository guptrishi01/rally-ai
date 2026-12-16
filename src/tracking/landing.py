"""Landing: where an unseen bounce most likely was, how surely, and the call.

Why this exists
---------------
From a camera behind one baseline, the far end is the weak end: the far
baseline sits behind the net tape in the picture, so a ball landing deep at
the far end is often never seen to touch the ground. The events stage then
leaves the shot's result unknown (`events._judge`). The ball's *flight*
before that was usually tracked, though, and a ball in flight obeys
physics. This module fits a flight to that image track and follows it down
to the ground - and says how far that answer can be trusted.

What is fitted
--------------
The camera is recovered from the court calibration
(`court.camera_from_homography`: square pixels, principal point at the
centre), so every court point (x, y, z) has a pixel. The ball is a
projectile from the hit: a start position and velocity, gravity, quadratic
air drag, a constant vertical acceleration standing for spin (topspin dips
a ball), and - if the flight runs past the ground - one simple bounce
(vertical restitution, a share of horizontal speed kept), so the track
after an unseen bounce helps instead of spoiling the fit. Those parameters
are fitted by robust least squares to the tracked image positions.

One camera cannot see depth directly: a ball near and low and a ball far
and high can sit on the same pixel. What pins the depth down is what is
known in metres: gravity, the hitter's feet (the ball starts within about a
metre of them), how high a racket meets the ball (about 1m for a
groundstroke, 2.6m for a serve), the fastest a ball can be struck, and the
court plane itself. These enter as priors; nothing else is assumed.

How sure, and when a call is made
---------------------------------
The spread is measured, not asserted: the fit is repeated `samples` times,
each time with the track perturbed by its own pixel noise, every prior
drawn afresh within its width and the drag drawn within its range
(randomise-then-optimise). Each refit lands somewhere; their spread gives
the landing's covariance, and the share landing in, out or in the net.

That spread is not the whole uncertainty. Measured on four recordings by
hiding seen bounces from the fit (2026-12-10): the refits' own 95% ellipse
held the seen bounce only 0-44% of the time per hiding mode, and some real
estimates came out a centimetre or two wide in both directions - the
refits all settling on one answer, not the landing being known that well.
The region therefore adds `REGION_FLOOR_M` in every direction (in
quadrature): an estimate never claims to be more exact than a *seen*
bounce at the same place, which carries the same floor
(`EventConfig.bounce_floor_m`). It only ever widens the region, so it can
only turn a call into no call, or a wide call into a narrow one.

`call_landing` makes an in/out call only when the 95% ellipse of that
spread lies wholly on one side of the deciding line *and* at least 95% of
the refits agree. "Net" is not called by default (`LandingConfig.call_net`):
on hidden seen bounces, all of which had cleared the net, about one fit in
ten said the ball went into it.
Otherwise the answer is unclear, and nothing is called. How far beyond the
line the ellipse lies is kept (`LandingCall.clearance_m`): the tier rule in
`assemble` lets an estimated landing decide a point's winner on its own
only when that clearance is at least `LandingConfig.wide_margin_m`.

Light it has not been checked in
--------------------------------
Every check of the estimate so far was in daylight; at night it has had
no wide call to check (owner's decision, 2026-12-10: night estimates go to
review). `held_light` says when a recording's light is unlike the daylight
reference, from what the run already measures - the court surface's
brightness and colour against `conditions`' reference, judged with the
same limits as the retraining note (`conditions.limits`). `assemble` then
shows a landing called with room to spare as a suggestion, never a staged
winner, and says why in an import note.

What it never does
------------------
It is never used where a bounce past the net was seen - a seen bounce
always wins, even one too close to call. Its answers are tagged
`inferred`, source `physics-v1`, with the covariance kept. Lens distortion,
wind, the ball skidding, and a hit timed wrongly by the events stage are
not modelled; a fit that does not match the track abstains.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from . import conditions as conditions_stage
from .calibrate import Calibration
from .config import LandingConfig, RetrainingConfig
from .court import (
    DOUBLES_WIDTH_M,
    NET_HEIGHT_CENTRE_M,
    NET_HEIGHT_POST_M,
    NET_Y_M,
    camera_from_homography,
)
from .provenance import Provenance, Tagged

logger = logging.getLogger(__name__)

SOURCE = "physics-v1"
GRAVITY = 9.81
BALL_RADIUS_M = 0.0335
RESULT_IN = "In"
RESULT_OUT = "Out"
RESULT_NET = "Net"

#: Uncertainty every estimated landing carries however tightly the refits
#: agree, metres, added in quadrature in both directions - the floor a seen
#: bounce carries (`EventConfig.bounce_floor_m`), taken over unchanged, not
#: fitted to the hidden-bounce check. With it the 95% region held the seen
#: bounce 84-93% of the time on the three daylight recordings and 73% (16/22)
#: at night, against 6-28% without (no allowance for the seen bounce's own
#: error in either figure).
REGION_FLOOR_M = 0.3

_POST_X_M = DOUBLES_WIDTH_M / 2 + 0.914
_PARAMETERS = 10  # x, y, z, vx, vy, vz, spin, restitution, grip, contact-time offset
_STEPS = np.array([1e-3] * 6 + [1e-3, 1e-4, 1e-4, 1e-4])
_ROBUST = 3.0
_MEASURED, _BRIDGED = 1, 2


# --------------------------------------------------------------------------
# The camera
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Camera:
    """The full pinhole camera behind a court calibration.

    Attributes:
        matrix: 3x4 projection, court metres (x, y, z up) to pixels.
        centre: The camera's position on the court, metres.
    """

    matrix: np.ndarray
    centre: np.ndarray

    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> Camera | None:
        """Wraps a 3x4 projection, oriented so the court is in front.

        Args:
            matrix: Any 3x4 projection of the court frame.

        Returns:
            The camera, or None when it does not stand above the court.
        """
        camera = np.asarray(matrix, dtype=float)
        camera = camera / np.linalg.norm(camera[2, :3])
        if camera[2] @ np.array([0.0, NET_Y_M, 0.0, 1.0]) < 0:
            camera = -camera
        centre = -np.linalg.inv(camera[:, :3]) @ camera[:, 3]
        if centre[2] <= 0:
            # The recovered z axis points into the ground: turn it round.
            camera = camera.copy()
            camera[:, 2] = -camera[:, 2]
            centre = -np.linalg.inv(camera[:, :3]) @ camera[:, 3]
        if centre[2] <= 1e-6:
            return None
        return cls(camera, centre)

    @classmethod
    def from_calibration(cls, calibration: Calibration) -> Camera | None:
        """Recovers the camera from a court-plane calibration.

        Args:
            calibration: The court calibration.

        Returns:
            The camera, or None when no real camera fits the homography.
        """
        camera = camera_from_homography(calibration.homography, calibration.image_size)
        return None if camera is None else cls.from_matrix(camera)

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Maps court points into the picture.

        Args:
            points: (..., 3) court positions, metres.

        Returns:
            ((..., 2) pixels, (...,) depth in front of the camera).
        """
        mapped = points @ self.matrix[:, :3].T + self.matrix[:, 3]
        depth = mapped[..., 2]
        safe = np.where(depth > 1e-6, depth, 1e-6)
        return mapped[..., :2] / safe[..., None], depth

    def at_height(self, pixel: Sequence[float], height: float) -> np.ndarray | None:
        """Finds where a pixel's line of sight passes a given height.

        Args:
            pixel: (x, y) in the image.
            height: Metres above the court.

        Returns:
            The (x, y, z) court point, or None when the line of sight never
            reaches that height in front of the camera.
        """
        ray = np.linalg.inv(self.matrix[:, :3]) @ np.array([pixel[0], pixel[1], 1.0])
        if abs(ray[2]) < 1e-12:
            return None
        along = (height - self.centre[2]) / ray[2]
        return None if along <= 0 else self.centre + along * ray

    def at_depth(self, pixel: Sequence[float], depth: float) -> np.ndarray | None:
        """Finds where a pixel's line of sight crosses a given court y.

        Args:
            pixel: (x, y) in the image.
            depth: Court y, metres from the near baseline.

        Returns:
            The (x, y, z) court point, or None when the line of sight never
            reaches that y in front of the camera.
        """
        ray = np.linalg.inv(self.matrix[:, :3]) @ np.array([pixel[0], pixel[1], 1.0])
        if abs(ray[1]) < 1e-12:
            return None
        along = (depth - self.centre[1]) / ray[1]
        return None if along <= 0 else self.centre + along * ray


# --------------------------------------------------------------------------
# What is reported
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LandingEstimate:
    """Where an unseen bounce most likely was, with its spread.

    Attributes:
        ok: Whether a landing was estimated at all.
        reason: Why not, when `ok` is False; otherwise what it rests on.
        court_xy: Mean landing point of the refits that cleared the net,
            (x, y) court metres; None when not `ok` or none did.
        covariance: 2x2 covariance of the landing: the refits' spread
            plus `REGION_FLOOR_M` squared on the diagonal, metres^2. The
            calls are judged on this.
        refit_covariance: The refits' spread alone, metres^2.
        samples: (k, 2) every such refit's landing point (not
            serialised; `call_landing` counts them).
        refits: Refits made.
        net_share: Share of refits that did not clear the net (struck the
            tape, or came down on the hitter's own side).
        unlanded_share: Share that did not come down within
            `max_flight_seconds`.
        observations: Tracked positions the fit used.
        span_seconds: Time from the hit to the last of them.
        rms_px: Root-mean-square miss of the best fit, pixels.
        flight_seconds: Mean time from the hit to the landing.
        speed_mps: Speed off the racket in the best fit, m/s.
        contact_height_m: Contact height in the best fit, metres.
        spin_accel: The spin acceleration in the best fit, m/s^2.
        provenance: Always `INFERRED`.
        source: `SOURCE`.
    """

    ok: bool
    reason: str
    court_xy: tuple[float, float] | None = None
    covariance: tuple[tuple[float, float], tuple[float, float]] | None = None
    refit_covariance: tuple[tuple[float, float], tuple[float, float]] | None = None
    samples: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)), repr=False)
    refits: int = 0
    net_share: float = 0.0
    unlanded_share: float = 0.0
    observations: int = 0
    span_seconds: float = 0.0
    rms_px: float | None = None
    flight_seconds: float | None = None
    speed_mps: float | None = None
    contact_height_m: float | None = None
    spin_accel: float | None = None
    provenance: Provenance = Provenance.INFERRED
    source: str = SOURCE

    @property
    def sigma_m(self) -> tuple[float, float] | None:
        """One standard deviation across (x) and along (y) the court."""
        if self.covariance is None:
            return None
        return (math.sqrt(self.covariance[0][0]), math.sqrt(self.covariance[1][1]))

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types (samples left out).

        Returns:
            Every other field, numbers rounded.
        """

        def rounded(value: float | None, places: int = 3) -> float | None:
            return None if value is None else round(float(value), places)

        return {
            "ok": self.ok,
            "reason": self.reason,
            "court_xy": None if self.court_xy is None else [rounded(v) for v in self.court_xy],
            "covariance": None
            if self.covariance is None
            else [[rounded(v, 4) for v in row] for row in self.covariance],
            "refit_covariance": None
            if self.refit_covariance is None
            else [[rounded(v, 4) for v in row] for row in self.refit_covariance],
            "sigma_m": None if self.sigma_m is None else [rounded(v) for v in self.sigma_m],
            "refits": self.refits,
            "net_share": rounded(self.net_share),
            "unlanded_share": rounded(self.unlanded_share),
            "observations": self.observations,
            "span_seconds": rounded(self.span_seconds),
            "rms_px": rounded(self.rms_px, 2),
            "flight_seconds": rounded(self.flight_seconds),
            "speed_mps": rounded(self.speed_mps, 1),
            "contact_height_m": rounded(self.contact_height_m, 2),
            "spin_accel": rounded(self.spin_accel, 2),
            "provenance": self.provenance.value,
            "source": self.source,
        }


@dataclass(frozen=True)
class LandingCall:
    """An estimated landing judged against a target box.

    Attributes:
        value: "In", "Out", "Net", or None when unclear.
        line: The deciding line ("sideline", "baseline", "service line",
            "centre line", "net"), or "net" for a net call, or None.
        margin_m: Distance of the mean landing inside that line (negative
            beyond it); None for a net call or no landing.
        sigma_m: The landing's standard deviation toward that line.
        clearance_m: How far the 95% ellipse lies clear of the line on the
            called side (negative when it overlaps the line); None for a
            net call or no landing.
        wide: Whether `clearance_m` is at least the configured wide
            margin - the only case an estimate may decide a winner alone.
        in_share: Share of refits landing in the box.
        out_share: Share landing beyond its lines.
        net_share: Share not clearing the net.
        reason: The call, or why there is none, in words.
    """

    value: str | None
    line: str | None
    margin_m: float | None
    sigma_m: float | None
    clearance_m: float | None
    wide: bool
    in_share: float
    out_share: float
    net_share: float
    reason: str

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types, numbers rounded."""
        out = dict(self.__dict__)
        for key in ("margin_m", "sigma_m", "clearance_m", "in_share", "out_share", "net_share"):
            if out[key] is not None:
                out[key] = round(float(out[key]), 3)
        return out


# --------------------------------------------------------------------------
# The flight model
# --------------------------------------------------------------------------


def net_height(x: np.ndarray) -> np.ndarray:
    """Height of the net's top at a court x, metres (straight sag to the posts)."""
    share = np.clip(np.abs(x) / _POST_X_M, 0.0, 1.0)
    return NET_HEIGHT_CENTRE_M + (NET_HEIGHT_POST_M - NET_HEIGHT_CENTRE_M) * share


@dataclass(frozen=True)
class Flight:
    """What `simulate` reports for a batch of flights.

    Attributes:
        positions: (B, n, 3) court positions at the asked times.
        landing: (B, 3) x, y and time (after the reported hit) of the
            first contact with the ground; NaN where none in the horizon.
        net: (B,) True where the ball met the net, or came down without
            crossing it.
        clearance: (B,) height by which the ball cleared the net at the
            crossing, metres (negative: into it); NaN where it never
            crossed before landing.
        cross_time: (B,) when it crossed, seconds after the reported hit.
    """

    positions: np.ndarray
    landing: np.ndarray
    net: np.ndarray
    clearance: np.ndarray
    cross_time: np.ndarray


def simulate(
    theta: np.ndarray,
    drag: np.ndarray,
    times: np.ndarray,
    horizon: float,
    step: float,
) -> Flight:
    """Flies a batch of balls from the hit and records them.

    Args:
        theta: (B, 10) per ball: position (3) and velocity (3) at contact,
            spin acceleration, bounce restitution, horizontal grip, and
            when contact was relative to the reported hit, seconds.
        drag: (B,) quadratic drag constants, 1/m.
        times: (n,) seconds after the reported hit at which to report
            positions, ascending. A time before the contact reports the
            contact position.
        horizon: Follow each flight at least this long after contact,
            seconds, to find where it lands.
        step: Integration step, seconds.

    Returns:
        The positions at `times`, the first landing, and the net crossing.
    """
    count = len(theta)
    offset = theta[:, 9]
    pos = theta[:, 0:3].astype(float).copy()
    vel = theta[:, 3:6].astype(float).copy()
    spin, rest, grip = theta[:, 6], theta[:, 7], theta[:, 8]
    times = np.asarray(times, dtype=float)
    last = float(np.max(times[-1] - offset)) if len(times) else 0.0
    total = int(math.ceil(max(horizon, last) / step)) + 1
    track = np.empty((count, total + 1, 3))
    track[:, 0] = pos
    landing = np.full((count, 3), np.nan)
    net = np.zeros(count, dtype=bool)
    clearance = np.full(count, np.nan)
    cross_time = np.full(count, np.nan)
    drag = drag[:, None]
    lift = spin - GRAVITY

    def accel(v: np.ndarray) -> np.ndarray:
        speed = np.sqrt(v[:, 0] ** 2 + v[:, 1] ** 2 + v[:, 2] ** 2)[:, None]
        a = -drag * speed * v
        a[:, 2] += lift
        return a

    used = total
    with np.errstate(all="ignore"):
        for i in range(total):
            mid = vel + 0.5 * step * accel(vel)
            new_pos = pos + step * mid
            new_vel = vel + step * accel(mid)
            down = np.isnan(landing[:, 0])
            open_ = np.isnan(cross_time)
            cross = down & open_ & ((pos[:, 1] - NET_Y_M) * (new_pos[:, 1] - NET_Y_M) <= 0)
            cross &= new_pos[:, 1] != pos[:, 1]
            if cross.any():
                part = (NET_Y_M - pos[cross, 1]) / (new_pos[cross, 1] - pos[cross, 1])
                z = pos[cross, 2] + part * (new_pos[cross, 2] - pos[cross, 2])
                x = pos[cross, 0] + part * (new_pos[cross, 0] - pos[cross, 0])
                clearance[cross] = z - BALL_RADIUS_M - net_height(x)
                net[cross] |= clearance[cross] < 0
                cross_time[cross] = (i + part) * step + offset[cross]
            ground = (new_pos[:, 2] < BALL_RADIUS_M) & (new_vel[:, 2] < 0)
            if ground.any():
                drop = pos[ground, 2] - new_pos[ground, 2]
                part = np.clip((pos[ground, 2] - BALL_RADIUS_M) / np.maximum(drop, 1e-9), 0, 1)
                first = ground & down
                if first.any():
                    where = part[first[ground]]
                    landing[first, :2] = pos[first, :2] + where[:, None] * (
                        new_pos[first, :2] - pos[first, :2]
                    )
                    landing[first, 2] = (i + where) * step + offset[first]
                    # Down without having crossed: it did not clear the net.
                    net[first] |= np.isnan(cross_time[first])
                # The bounce itself: the state at contact, the velocity
                # turned (restitution up, grip along), then the rest of the
                # step flown from there.
                share = part[:, None]
                at = pos[ground] + share * (new_pos[ground] - pos[ground])
                hit = vel[ground] + share * (new_vel[ground] - vel[ground])
                hit[:, 2] = -rest[ground] * hit[:, 2]
                hit[:, :2] *= grip[ground, None]
                left = (1.0 - part)[:, None] * step
                pull = np.zeros_like(hit)
                pull[:, 2] = lift[ground]
                at[:, 2] = BALL_RADIUS_M
                new_pos[ground] = at + hit * left + 0.5 * pull * left**2
                new_vel[ground] = hit + pull * left
            pos, vel = new_pos, new_vel
            track[:, i + 1] = pos
            if (i + 1) * step > last + step and not np.isnan(landing[:, 0]).any():
                used = i + 1
                break
    track = track[:, : used + 1]
    where = np.clip((times[None, :] - offset[:, None]) / step, 0.0, used - 1e-9)
    low = np.floor(where).astype(int)
    frac = (where - low)[..., None]
    before = np.take_along_axis(track, low[..., None], axis=1)
    after = np.take_along_axis(track, np.minimum(low + 1, used)[..., None], axis=1)
    return Flight(before * (1 - frac) + after * frac, landing, net, clearance, cross_time)


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------

# Bounds a fit may not leave: position, velocity, spin, restitution, grip
# and the contact-time offset.
_LOWER = np.array([-15.0, -15.0, 0.0, -80.0, -80.0, -40.0, -15.0, 0.3, 0.2, -0.3])
_UPPER = np.array([15.0, 40.0, 4.0, 80.0, 80.0, 40.0, 10.0, 1.0, 1.0, 0.3])


@dataclass
class _Problem:
    """One shot's fit: the track, the priors and the per-refit draws."""

    camera: Camera
    times: np.ndarray  # (n,) seconds after the reported hit
    pixels: np.ndarray  # (R, n, 2) observed pixels per refit (row 0 unperturbed)
    sigma: np.ndarray  # (n,) pixel sd per position
    mask: np.ndarray  # (n,) 1 for positions taking part, else 0
    prior_mean: np.ndarray  # (R, 10)
    prior_sd: np.ndarray  # (10,)
    drag: np.ndarray  # (R,)
    config: LandingConfig
    horizon: float
    lower: np.ndarray = field(default_factory=lambda: _LOWER.copy())
    upper: np.ndarray = field(default_factory=lambda: _UPPER.copy())

    def residuals(self, theta: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Robust, scaled residuals of each parameter set against its refit's data.

        Besides the image misses and the priors: a speed above the fastest
        a ball is struck, a start below the ground, and - when positions
        after the net crossing are part of the fit - failing to clear the
        net, since a ball seen going on did not stop in it.
        """
        flight = simulate(
            theta, self.drag[rows], self.times, self.horizon, self.config.step_seconds
        )
        pixels, depth = self.camera.project(flight.positions)
        with np.errstate(all="ignore"):
            miss = (pixels - self.pixels[rows]) / self.sigma[None, :, None]
            miss = np.where((depth > 0.5)[..., None] & np.isfinite(miss), miss, 1e3)
            miss = np.sign(miss) * _ROBUST * np.sqrt(np.log1p((miss / _ROBUST) ** 2))
        miss = miss * self.mask[None, :, None]
        prior = (theta - self.prior_mean[rows]) / self.prior_sd
        speed = np.linalg.norm(theta[:, 3:6], axis=1)
        over = np.maximum(speed - self.config.max_speed_mps, 0.0)[:, None]
        under = np.maximum(BALL_RADIUS_M - theta[:, 2], 0.0)[:, None] / 0.05
        used = self.times[self.mask > 0]
        latest = float(used.max()) if len(used) else -np.inf
        went_on = np.isfinite(flight.cross_time) & (flight.cross_time < latest - 0.05)
        short = np.where(went_on, np.maximum(-flight.clearance, 0.0), 0.0)[:, None] / 0.03
        return np.concatenate([miss.reshape(len(theta), -1), prior, over, under, short], axis=1)


def _levenberg(
    problem: _Problem, theta: np.ndarray, rows: np.ndarray, iterations: int
) -> tuple[np.ndarray, np.ndarray]:
    """Batched Levenberg-Marquardt with forward-difference Jacobians, kept in bounds.

    Args:
        problem: The fit.
        theta: (B, 10) starting points.
        rows: (B,) which refit's data each row is fitted to.
        iterations: Most iterations.

    Returns:
        (fitted parameters (B, 10), final cost (B,)).
    """
    theta = np.clip(theta.astype(float), problem.lower, problem.upper)
    count = len(theta)
    eye = np.eye(_PARAMETERS) * _STEPS
    residual = problem.residuals(theta, rows)
    cost = np.sum(residual**2, axis=1)
    damping = np.full(count, 1e-2)
    for _ in range(iterations):
        shifted = (theta[:, None, :] + eye[None]).reshape(-1, _PARAMETERS)
        moved = problem.residuals(shifted, np.repeat(rows, _PARAMETERS))
        jac = (moved.reshape(count, _PARAMETERS, -1) - residual[:, None, :]) / _STEPS[None, :, None]
        normal = np.einsum("bpm,bqm->bpq", jac, jac)
        gradient = np.einsum("bpm,bm->bp", jac, residual)
        diagonal = np.einsum("bpp->bp", normal) + 1e-9
        system = normal + damping[:, None, None] * (diagonal[:, :, None] * np.eye(_PARAMETERS))
        try:
            delta = np.linalg.solve(system, -gradient[..., None])[..., 0]
        except np.linalg.LinAlgError:
            break
        trial = np.clip(theta + delta, problem.lower, problem.upper)
        trial_residual = problem.residuals(trial, rows)
        trial_cost = np.sum(trial_residual**2, axis=1)
        better = np.isfinite(trial_cost) & (trial_cost < cost)
        gain = np.where(better, (cost - trial_cost) / np.maximum(cost, 1e-12), 0.0)
        theta[better] = trial[better]
        residual[better] = trial_residual[better]
        cost[better] = trial_cost[better]
        damping = np.clip(np.where(better, damping / 3, damping * 4), 1e-7, 1e7)
        if np.all((gain < 1e-6) & (better | (damping > 1e6))):
            break
    return theta, cost


def _image_miss(problem: _Problem, theta: np.ndarray) -> np.ndarray:
    """Distance of each tracked position from the fitted flight, in its own sds."""
    flight = simulate(
        theta[None], problem.drag[:1], problem.times, problem.horizon, problem.config.step_seconds
    )
    pixels, _ = problem.camera.project(flight.positions[0])
    return np.linalg.norm(pixels - problem.pixels[0], axis=1) / problem.sigma


def _refit_error(
    problem: _Problem, sampled: np.ndarray, draws: np.ndarray
) -> tuple[Flight, np.ndarray]:
    """Flies each refit and measures how far it misses its own track (rms pixels)."""
    flight = simulate(
        sampled, problem.drag[draws], problem.times, problem.horizon, problem.config.step_seconds
    )
    shown, _ = problem.camera.project(flight.positions)
    error = np.linalg.norm(shown - problem.pixels[draws], axis=2)
    error = np.sqrt((error**2 * problem.mask).sum(axis=1) / problem.mask.sum())
    return flight, np.where(np.isfinite(error), error, np.inf)


def _flight_run(miss: np.ndarray, limit: float, run: int = 3) -> np.ndarray:
    """The positions belonging to the flight: one stretch of the track.

    A track often holds more than the flight from this hit: the ball
    before contact when the hit was timed late, and after the flight the
    ball struck again, rolling or picked up. The flight is taken to start
    at the first `run` consecutive positions on the fitted flight and to
    end at the next `run` consecutive positions off it; isolated misses in
    between are left out singly.
    """
    bad = miss > limit
    keep = np.zeros(len(bad), dtype=bool)
    begin = next((i for i in range(len(bad) - run + 1) if not bad[i : i + run].any()), None)
    if begin is None:
        return keep
    keep[begin:] = ~bad[begin:]
    for i in range(begin, len(bad) - run + 1):
        if bad[i : i + run].all():
            keep[i:] = False
            break
    return keep


def _starts(
    camera: Camera,
    times: np.ndarray,
    pixels: np.ndarray,
    prior: np.ndarray,
    contacts: Sequence[tuple[np.ndarray, float]],
) -> np.ndarray:
    """Starting points for the best fit.

    One camera leaves the depth open, and a fit started on the wrong side
    of it can settle on a flight that matches the first half of the track
    and explains the rest away - measured on the real recording, a slow
    lofted serve fitted as a fast floater landing behind the camera. So
    the starts spread over where and when the ball left the racket
    (`contacts`: position and time after the reported hit) and over how
    high it was at two later sightings; the batch is fitted together and
    the best kept.
    """
    span = float(times[-1] - times[0])
    picks = {
        min(int(np.searchsorted(times, times[0] + share * span)), len(times) - 1)
        for share in (0.3, 0.7)
    }
    guesses = []
    for start, offset in contacts:
        for later in sorted(picks):
            elapsed = max(float(times[later]) - offset, 0.05)
            for height in (0.3, 0.7, 1.2, 1.8, 2.6, 3.5):
                point = camera.at_height(pixels[later], height)
                if point is None:
                    continue
                velocity = (point - start) / elapsed
                velocity[2] += 0.5 * GRAVITY * elapsed
                theta = prior.copy()
                theta[0:3] = start
                theta[3:6] = velocity
                theta[9] = offset
                guesses.append(theta)
    if not guesses:
        guesses.append(prior.copy())
    return np.array(guesses)


def estimate_landing(
    camera: Camera,
    times: np.ndarray,
    pixels: np.ndarray,
    *,
    hit_pts: float,
    hitter_side: str,
    feet: Sequence[float] | None,
    contact_pixel: Sequence[float] | None = None,
    serve: bool = False,
    time_sd: float = 0.03,
    config: LandingConfig | None = None,
    seed: int | None = None,
) -> LandingEstimate:
    """Fits the flight after a hit and follows it to the ground.

    Args:
        camera: From `Camera.from_calibration`.
        times: (n,) video times of tracked ball positions after the hit,
            seconds, ascending. Only positions actually seen should be
            given; this function decides which belong to the flight.
        pixels: (n, 2) those positions in the image.
        hit_pts: When the ball was struck, seconds.
        hitter_side: "near" or "far": which way the ball is going.
        feet: The hitter's feet on the court, (x, y) metres, or None.
        contact_pixel: Where the ball was in the picture at the hit, if
            seen there.
        serve: Whether the shot is a serve (sets the contact height prior).
        time_sd: How far off the hit's time may be, seconds; the contact
            time is fitted within that.
        config: Settings.
        seed: Seed for the refits; `config.seed` when omitted.

    Returns:
        The estimate - or one with `ok` False and the reason it abstained.
    """
    config = config or LandingConfig()
    times = np.asarray(times, dtype=float) - hit_pts
    pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
    keep = (times > 0) & np.isfinite(pixels).all(axis=1)
    times, pixels = times[keep], pixels[keep]
    order = np.argsort(times)
    times, pixels = times[order], pixels[order]
    if len(times) < config.min_observations:
        return LandingEstimate(False, f"only {len(times)} tracked positions after the hit")
    if times[-1] - times[0] < config.min_span_seconds:
        return LandingEstimate(False, "the tracked flight is too short to fit")
    toward = 1.0 if hitter_side == "near" else -1.0
    height = config.serve_contact_m if serve else config.rally_contact_m
    start = None
    if contact_pixel is not None:
        start = camera.at_height(contact_pixel, height[0])
        if start is not None and feet is not None and np.hypot(*(start[:2] - feet)) > 3.0:
            start = None
    if start is None and feet is not None:
        start = np.array([feet[0], feet[1], height[0]])
    if start is None:
        return LandingEstimate(False, "where the ball was struck from is not known")
    centre = np.array(feet if feet is not None else start[:2], dtype=float)
    place = config.contact_place_m if feet is not None else 3.0 * config.contact_place_m
    time_sd = float(np.clip(time_sd, 0.02, 0.4))
    prior = np.array(
        [
            centre[0],
            centre[1],
            height[0],
            0.0,
            toward * 20.0,
            3.0,
            config.spin_accel[0],
            config.restitution[0],
            config.grip[0],
            0.0,
        ]
    )
    prior_sd = np.array(
        [
            place,
            place,
            height[1],
            15.0,
            20.0,
            10.0,
            config.spin_accel[1],
            config.restitution[1],
            config.grip[1],
            time_sd,
        ]
    )
    if contact_pixel is not None:
        times = np.concatenate([[0.0], times])
        pixels = np.vstack([np.asarray(contact_pixel, dtype=float)[None], pixels])
    sigma = np.full(len(times), config.pixel_sigma)
    if contact_pixel is not None:
        sigma[0] = config.contact_pixel_sigma
    refits = max(int(config.samples), 2)
    problem = _Problem(
        camera=camera,
        times=times,
        pixels=np.repeat(pixels[None], refits + 1, axis=0),
        sigma=sigma,
        mask=np.ones(len(times)),
        prior_mean=np.repeat(prior[None], refits + 1, axis=0),
        prior_sd=prior_sd,
        drag=np.full(refits + 1, config.drag),
        config=config,
        horizon=config.max_flight_seconds,
    )
    # Contact cannot come after the ball is first seen leaving it.
    first_seen = float(times[1] if contact_pixel is not None else times[0])
    problem.lower[9] = -min(3 * time_sd, 0.6)
    problem.upper[9] = max(min(3 * time_sd, first_seen - 0.01), 0.0)

    # The best fit: a few starting guesses, then the track trimmed to the
    # one flight and fitted again.
    contacts = [(start, 0.0)]
    if problem.upper[9] > 0.1:
        contacts.append((start, float(problem.upper[9]) - 0.04))
    # The ball at its first sighting, placed at the hitter's depth: where
    # it was, sideways and up, as the picture says.
    sighted = 1 if contact_pixel is not None else 0
    beside = camera.at_depth(pixels[sighted], float(centre[1]))
    if beside is not None and 0.2 <= beside[2] <= 4.0 and abs(beside[0] - centre[0]) < 3.0:
        offset = float(np.clip(times[sighted] - 0.01, problem.lower[9], problem.upper[9]))
        contacts.append((beside, offset))
    guesses = _starts(camera, times, pixels, prior, contacts)
    fitted, cost = _levenberg(
        problem, guesses, np.zeros(len(guesses), dtype=int), config.iterations
    )
    best = fitted[int(np.argmin(cost))]
    for _ in range(2):
        mask = _flight_run(_image_miss(problem, best), config.outlier_sigmas)
        if contact_pixel is not None:
            mask[0] = True
        problem.mask = mask.astype(float)
        fitted, _ = _levenberg(problem, best[None], np.zeros(1, dtype=int), config.iterations)
        best = fitted[0]
    miss = _image_miss(problem, best) * problem.sigma
    used = problem.mask > 0
    seen = used.copy()
    if contact_pixel is not None:
        seen[0] = False
    count = int(seen.sum())
    first = float(times[seen].min()) if count else 0.0
    span = float(times[seen].max()) if count else 0.0
    rms = float(np.sqrt(np.mean(miss[used] ** 2))) if used.any() else float("inf")
    base = {"observations": count, "span_seconds": span, "rms_px": rms}
    if count < config.min_observations:
        return LandingEstimate(
            False, f"only {count} tracked positions fit one flight from the hit", **base
        )
    if span - first < config.min_span_seconds:
        return LandingEstimate(
            False, "the part of the track that fits a flight is too short", **base
        )
    if rms > config.max_rms_px:
        return LandingEstimate(
            False, f"no flight from the hit fits the track (misses by {rms:.1f}px)", **base
        )
    mean_spin, sd_spin = config.spin_accel
    if abs(best[6] - mean_spin) > config.max_spin_sigmas * sd_spin:
        # Measured: a ball flying almost straight at the camera can be
        # matched by a fast floater held up by spin no stroke gives, landing
        # metres from where it really did. The track and the model disagree.
        return LandingEstimate(
            False,
            f"the track fits a flight only with an implausible spin ({best[6]:+.1f} m/s^2): "
            "the picture and the flight model disagree",
            spin_accel=float(best[6]),
            **base,
        )

    # The spread: refit with the track, priors and drag drawn afresh.
    rng = np.random.default_rng(config.seed if seed is None else seed)
    noise = np.maximum(sigma, max(config.pixel_sigma, rms))
    problem.pixels[1:] = (
        pixels[None] + rng.normal(0.0, 1.0, (refits, len(times), 2)) * (noise[None, :, None])
    )
    problem.prior_mean[1:] = prior[None] + rng.normal(0.0, 1.0, (refits, _PARAMETERS)) * prior_sd
    low, high = config.drag_range
    problem.drag[1:] = config.drag * rng.uniform(low, high, refits)
    draws = np.arange(1, refits + 1)
    # Each refit starts from the best fit with its own draw of the
    # quantities the picture says least about - contact height, spin and
    # contact time - so the refits explore the depth the one camera cannot
    # see, instead of all settling back where the best fit did.
    loose = [2, 6, 9]
    # A refit fitted to its own jittered track misses it by about the best
    # fit's miss and the jitter together; well beyond that it did not
    # converge.
    limit = min(config.max_rms_px, 1.5 * float(np.hypot(rms, noise.min())))
    begin = np.repeat(best[None], refits, axis=0)
    begin[:, loose] = np.clip(
        problem.prior_mean[1:, loose], problem.lower[loose], problem.upper[loose]
    )
    sampled, _ = _levenberg(problem, begin, draws, config.sample_iterations)
    flight, error = _refit_error(problem, sampled, draws)
    stuck = error > limit
    if stuck.any():
        # A refit sent too far to come back is started again from the best
        # fit, with the same draws.
        again, _ = _levenberg(
            problem,
            np.repeat(best[None], int(stuck.sum()), axis=0),
            draws[stuck],
            config.sample_iterations,
        )
        sampled[stuck] = again
        flight, error = _refit_error(problem, sampled, draws)
    # A refit that still does not match its own track did not converge: it
    # says nothing about where the ball landed and is left out.
    good = error <= limit
    if good.sum() < max(2, refits // 2):
        return LandingEstimate(
            False,
            f"only {int(good.sum())} of {refits} refits of the flight matched the track",
            **base,
        )
    refits = int(good.sum())
    landing, net = flight.landing[good], flight.net[good]
    landed = ~np.isnan(landing[:, 0]) & ~net
    unlanded = np.isnan(landing[:, 0]) & ~net
    points = landing[landed, :2]
    fields = dict(
        refits=refits,
        net_share=float(net.mean()),
        unlanded_share=float(unlanded.mean()),
        speed_mps=float(np.linalg.norm(best[3:6])),
        contact_height_m=float(best[2]),
        spin_accel=float(best[6]),
        **base,
    )
    if len(points) < 2:
        return LandingEstimate(
            True,
            "almost no refit of the flight cleared the net and came down",
            samples=points,
            **fields,
        )
    mean = points.mean(axis=0)
    spread = np.cov(points.T)
    covariance = spread + np.eye(2) * REGION_FLOOR_M**2
    reason = (
        f"fitted to {count} tracked positions over {span:.2f}s after the hit "
        f"(misses by {rms:.1f}px), {refits} refits"
    )
    return LandingEstimate(
        True,
        reason,
        court_xy=(float(mean[0]), float(mean[1])),
        covariance=(
            (float(covariance[0, 0]), float(covariance[0, 1])),
            (float(covariance[1, 0]), float(covariance[1, 1])),
        ),
        refit_covariance=(
            (float(spread[0, 0]), float(spread[0, 1])),
            (float(spread[1, 0]), float(spread[1, 1])),
        ),
        samples=points,
        flight_seconds=float(landing[landed, 2].mean()),
        **fields,
    )


# --------------------------------------------------------------------------
# The call
# --------------------------------------------------------------------------


def _target(hitter_side: str, court: str, serve_zone: str | None):
    """The box a shot must land in (`events.target_region`), imported late."""
    from .events import target_region

    return target_region(hitter_side, court, serve_zone)


def call_landing(
    estimate: LandingEstimate,
    hitter_side: str,
    court: str = "singles",
    serve_zone: str | None = None,
    config: LandingConfig | None = None,
) -> LandingCall:
    """Calls an estimated landing in, out or net - only when its spread allows.

    In (or out) needs the whole `level` ellipse of the landing's spread
    inside the box (or wholly beyond one of its lines) and at least
    `level` of the refits to agree. Net needs `level` of the refits to
    fail to clear *and* `LandingConfig.call_net`, which is off: on hidden
    seen bounces - every one of which had cleared the net - about one fit
    in ten said "into the net". Anything less is unclear.

    Args:
        estimate: From `estimate_landing`.
        hitter_side: The end the shot was hit from.
        court: "singles" or "doubles".
        serve_zone: The server's half for a serve, None for a rally shot.
        config: Supplies `level` and `wide_margin_m`.

    Returns:
        The call, its deciding line, margins and the shares behind it.
    """
    config = config or LandingConfig()
    level = config.level
    if not estimate.ok:
        return LandingCall(None, None, None, None, None, False, 0.0, 0.0, 0.0, estimate.reason)
    total = max(estimate.refits, 1)
    net_share = estimate.net_share
    if net_share >= level:
        said = f"{net_share:.0%} of the refitted flights did not clear the net"
        if not config.call_net:
            said += (
                ", but a net is not called from an estimate: on hidden seen bounces such fits "
                "were wrong about one time in ten"
            )
        return LandingCall(
            RESULT_NET if config.call_net else None,
            "net",
            None,
            None,
            None,
            False,
            0.0,
            0.0,
            net_share,
            said,
        )
    if estimate.court_xy is None or estimate.covariance is None:
        return LandingCall(
            None,
            None,
            None,
            None,
            None,
            False,
            0.0,
            0.0,
            net_share,
            "the refitted flights do not agree on where, or whether, the ball came down",
        )
    low, high, front, back = _target(hitter_side, court, serve_zone)
    serving = serve_zone is not None
    far_line = "service line" if serving else "baseline"
    near_name = far_line if hitter_side == "far" else "net"
    far_name = far_line if hitter_side == "near" else "net"
    # (inward normal, offset, name): margin = normal . p - offset, positive inside.
    lines = [
        (np.array([1.0, 0.0]), low, "centre line" if serving and low == 0.0 else "sideline"),
        (np.array([-1.0, 0.0]), -high, "centre line" if serving and high == 0.0 else "sideline"),
        (np.array([0.0, 1.0]), front, near_name),
        (np.array([0.0, -1.0]), -back, far_name),
    ]
    mean = np.asarray(estimate.court_xy)
    cov = np.asarray(estimate.covariance)
    k = math.sqrt(-2.0 * math.log(1.0 - level))  # radius of the 2-D `level` ellipse
    margins = [
        (float(n @ mean - off), float(math.sqrt(n @ cov @ n)), name) for n, off, name in lines
    ]
    pts = estimate.samples
    inside = np.ones(len(pts), dtype=bool)
    for n, off, _ in lines:
        inside &= pts @ n - off >= 0
    in_share = float(inside.sum()) / total
    out_share = float((~inside).sum()) / total
    margin, sigma, line = min(margins, key=lambda m: m[0] / max(m[1], 1e-6))
    in_clear = min(m - k * s for m, s, _ in margins)
    out_best = max(margins, key=lambda m: -m[0] - k * m[1])
    out_clear = -out_best[0] - k * out_best[1]
    if in_clear > 0 and in_share >= level:
        wide = in_clear >= config.wide_margin_m
        return LandingCall(
            RESULT_IN,
            line,
            margin,
            sigma,
            in_clear,
            wide,
            in_share,
            out_share,
            net_share,
            f"estimated landing {margin:.2f}m inside the {line} (sd {sigma:.2f}m); the 95% region "
            f"clears it by {in_clear:.2f}m",
        )
    if out_clear > 0 and out_share >= level:
        wide = out_clear >= config.wide_margin_m
        return LandingCall(
            RESULT_OUT,
            out_best[2],
            out_best[0],
            out_best[1],
            out_clear,
            wide,
            in_share,
            out_share,
            net_share,
            f"estimated landing {-out_best[0]:.2f}m beyond the {out_best[2]} (sd "
            f"{out_best[1]:.2f}m); the 95% region clears it by {out_clear:.2f}m",
        )
    return LandingCall(
        None,
        line,
        margin,
        sigma,
        max(in_clear, out_clear),
        False,
        in_share,
        out_share,
        net_share,
        f"estimated landing {margin:+.2f}m from the {line} with sd {sigma:.2f}m: the 95% region "
        "straddles the line, so it is unclear",
    )


# --------------------------------------------------------------------------
# A whole match
# --------------------------------------------------------------------------


def track_arrays(ball) -> tuple[np.ndarray, np.ndarray]:
    """The seen (measured) ball positions of a track, as arrays.

    Args:
        ball: A `ball.BallTrack` or a `stitch.CompactBallTrack`.

    Returns:
        ((N,) times, (N, 2) image positions) of measured frames only -
        bridged positions come from a constant-velocity filter, not the
        picture, and would bend a fitted flight toward that filter.
    """
    if hasattr(ball, "state"):
        seen = np.asarray(ball.state) == _MEASURED
        return np.asarray(ball.frame_pts, dtype=float)[seen], np.asarray(ball.image_xy)[seen]
    chosen = [o for o in ball.observations if o.provenance is Provenance.MEASURED]
    times = np.array([o.pts for o in chosen], dtype=float)
    pixels = np.array([o.image_xy for o in chosen], dtype=float).reshape(-1, 2)
    return times, pixels


def judge_shot(
    estimate: LandingEstimate,
    hitter_side: str,
    court: str = "singles",
    serve_zone: str | None = None,
    serve: bool = False,
    config: LandingConfig | None = None,
) -> tuple[Tagged | None, LandingCall, dict]:
    """Turns a shot's estimated landing into a result, when it is clear.

    Args:
        estimate: The shot's estimate.
        hitter_side: The end it was hit from.
        court: "singles" or "doubles".
        serve_zone: For a serve, the half the server stood in.
        serve: Whether the shot is a serve. A serve whose server's half
            is unknown cannot be judged against a box: no result.
        config: Settings.

    Returns:
        (the result tagged `inferred` by `SOURCE` - None when unclear -,
        the call, and a JSON-ready record of the estimate and the call for
        the shot's trace).
    """
    config = config or LandingConfig()
    if serve and serve_zone is None:
        call = LandingCall(
            None,
            None,
            None,
            None,
            None,
            False,
            0.0,
            0.0,
            estimate.net_share,
            "the server's half is not known, so the landing cannot be judged against a box",
        )
    else:
        call = call_landing(estimate, hitter_side, court, serve_zone, config)
    record = {
        "estimate": estimate.to_dict(),
        "call": call.to_dict(),
        "target": "service box" if serve else court,
        "wide_margin_m": config.wide_margin_m,
    }
    if call.value is None:
        return None, call, record
    share = {RESULT_IN: call.in_share, RESULT_OUT: call.out_share, RESULT_NET: call.net_share}
    tagged = Tagged(call.value, Provenance.INFERRED, round(share[call.value], 3), SOURCE)
    return tagged, call, record


def held_light(
    scene,
    reference: conditions_stage.ConditionsReference | None,
    retraining: RetrainingConfig | None = None,
    config: LandingConfig | None = None,
) -> str | None:
    """Why estimated landings are held back for review on this recording, if they are.

    The estimate has been checked only in daylight. A recording is held
    back when what the run measured of its court surface (`scene`) is
    outside the daylight reference by the retraining note's own limits
    (`conditions.limits`): darker than `dim_below` (night, dusk or heavy
    shade), or a court colour further from the reference's than
    `chroma_above` - on the floodlit 2026-12-01 recording a blue court
    read near grey (RGB 121, 121, 116), while its brightness (121) sat
    inside the daylight range, so brightness alone does not see floodlit
    night. A brighter court is not held back: the estimate was checked on
    such a daylight recording (2026-08-18 part 1). Nothing measured means
    nothing held back.

    Args:
        scene: The run's court summary (`ball.SceneStats`); None when
            none was measured.
        reference: The daylight reference; None when none is installed.
        retraining: Supplies the limits.
        config: Supplies `hold_unvalidated_light`.

    Returns:
        A plain sentence saying what was measured, or None when the
        estimates are not held back.
    """
    config = config or LandingConfig()
    if not config.hold_unvalidated_light or scene is None or reference is None:
        return None
    bounds = conditions_stage.limits(reference, retraining or RetrainingConfig())
    found = []
    if scene.brightness < bounds["dim_below"]:
        found.append(
            f"the court is darker than any daylight recording the estimate was checked on "
            f"(brightness {scene.brightness:.0f}, below {bounds['dim_below']:.0f})"
        )
    chroma = conditions_stage.chromaticity(scene.court_rgb)
    distance = float(np.linalg.norm(np.subtract(chroma, reference.chroma)))
    if distance > bounds["chroma_above"]:
        rgb = ", ".join(f"{v:.0f}" for v in scene.court_rgb)
        ref = ", ".join(f"{v:.0f}" for v in reference.court_rgb)
        found.append(
            f"the court's colour (RGB {rgb}) is unlike the daylight reference's ({ref}), as "
            "under floodlights or on another surface"
        )
    return "; ".join(found) or None


def hit_time_sd(hit) -> float:
    """How far off a hit's time may be, for the fit's contact-time prior.

    An inferred hit (the ball appearing at a player, or coming back) is
    timed by following the path back, which on the real recording was off
    by up to half a second - far more than its stated uncertainty - so it
    gets at least 0.3s.
    """
    spread = float(hit.time_uncertainty)
    return max(spread, 0.3) if hit.provenance is Provenance.INFERRED else spread


def key(pts: float) -> float:
    """The key a shot's estimate is filed under: its hit time to the millisecond."""
    return round(float(pts), 3)


def needs_estimate(shot) -> bool:
    """Whether a shot's landing is unseen and its result unknown.

    Never true where a bounce was seen - on either side - so an estimate
    can never stand in for a seen bounce.
    """
    return shot.bounce is None and shot.result.value is None and not shot.returned


def estimate_shots(
    events,
    calibration: Calibration | None,
    config: LandingConfig | None = None,
    cache: dict[float, LandingEstimate] | None = None,
) -> dict[float, LandingEstimate]:
    """Estimates the landing of every shot whose bounce was not seen.

    Args:
        events: An `events.EventTrack` (its `ball` may be compact).
        calibration: The court calibration; nothing is estimated without.
        config: Settings.
        cache: Estimates already made, by `key`; reused and added to.

    Returns:
        `key(hit pts)` -> estimate, for every shot `needs_estimate` picks.
    """
    config = config or LandingConfig()
    found: dict[float, LandingEstimate] = {} if cache is None else cache
    if not config.enabled or calibration is None:
        return {}
    camera = Camera.from_calibration(calibration)
    if camera is None:
        return {}
    times, pixels = track_arrays(events.ball)
    hits = np.array(sorted(h.pts for h in events.hits))
    wanted = {}
    for shot in events.shots:
        if not needs_estimate(shot):
            continue
        name = key(shot.hit.pts)
        if name in found:
            wanted[name] = found[name]
            continue
        start = shot.hit.pts
        after = hits[hits > start + 0.05]
        end = min(start + config.max_flight_seconds, after[0] - 0.03 if len(after) else np.inf)
        inside = (times > start + 0.01) & (times < end)
        estimate = estimate_landing(
            camera,
            times[inside],
            pixels[inside],
            hit_pts=start,
            hitter_side=shot.hit.side,
            feet=shot.hit.position,
            contact_pixel=shot.hit.image_xy
            if shot.hit.provenance in (Provenance.MEASURED, Provenance.INTERPOLATED)
            else None,
            serve=shot.serve,
            time_sd=hit_time_sd(shot.hit),
            config=config,
            seed=config.seed + int(round(start * 1000)) % 100_000,
        )
        found[name] = wanted[name] = estimate
    logger.info(
        "Estimated %d unseen landings (%d abstained)",
        sum(e.ok for e in wanted.values()),
        sum(not e.ok for e in wanted.values()),
    )
    return wanted
