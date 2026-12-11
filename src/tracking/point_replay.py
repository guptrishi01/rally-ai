"""One tracked point as a 3D replay payload, for the review modal only.

The reviewer deciding a point sees it laid out on a court in metres: where
each hitter stood, where each ball came down, and - only where the tracker
has one - the ball's flight. Everything here is read from what the tracker
already staged (`PointRecord.tracking`, the serve attempt's block, plus the
match's correction overlay and calibration). Nothing is refitted, nothing
is decoded from the video, and nothing is invented to fill a gap.

What is and is not in the staged data, and so in the replay:

* **Hit position** (`hit_xy`): the hitter's feet on the court, tagged with
  how it was found. It is the only player position staged - the other
  player's position at that moment is not kept, so it is not drawn.
* **Bounce** (`bounce_xy`): a bounce the ball tracker saw, tagged.
* **Estimated landing** (`ShotTrace.landing`, physics-v1): for a shot whose
  landing was not seen, the mean landing of the refits and its 2x2
  covariance, with the fit's contact height, flight time and speed. The
  fit's full launch state is not stored, so the true fitted arc cannot be
  redrawn. Where the contact height and flight time are known an
  *approximate* arc is drawn (gravity only, from the feet position at the
  fit's contact height to the mean landing in the fit's flight time) and
  is labelled approximate; drag and spin are not in it. Its ellipse is the
  fit's own spread across refits, not a calibrated 95% region: on the
  2026-08-21 match it held the export's bounce 1 time in 26, so every
  estimate carries `region_note` saying so (`LANDING_REGION_NOTE`).
* **Seen bounces have no stored flight**: no bounce time and no ball
  heights reach the staged JSON, so a seen shot is joined to its bounce by
  a line on the court surface - its direction, never a flight.

Provenance follows the highlight overlays' one visual rule (measured solid,
interpolated dashed / "~", inferred broken / "(inferred)", unknown grey
"?"); a person's correction is `user_entered`. A field the trace lists as a
guess is reported as a guess whatever its tag. The payload decides nothing
and never touches `needs_review`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from .assemble import AttemptBlock, ShotTrace
from .court import (
    COURT_LENGTH_M,
    DOUBLES_WIDTH_M,
    NET_HEIGHT_CENTRE_M,
    NET_HEIGHT_POST_M,
    NET_Y_M,
    SERVICE_LINE_FROM_NET_M,
    SINGLES_WIDTH_M,
)
from .provenance import Tagged

GRAVITY = 9.81
# Chi-square with two degrees of freedom at 95%: scales a covariance's
# one-sigma ellipse to the region holding 95% of the fit's own refits. It is
# not a calibrated region for where the ball really landed (see
# LANDING_REGION_NOTE).
CHI2_95_2DOF = 5.991
# Points along an approximate arc: enough for a smooth curve, small payload.
ARC_SAMPLES = 24
# Net posts sit 0.914 m outside the doubles sidelines (as `landing.py`).
NET_POST_X_M = DOUBLES_WIDTH_M / 2 + 0.914

# Weakest first: a line joining two values is no better than its weaker end.
_RANK = {"measured": 0, "user_entered": 0, "interpolated": 1, "inferred": 2}

APPROXIMATE_ARC_NOTE = (
    "approximate arc: gravity only, from where the hitter stood at the fit's contact height "
    "to the estimated landing in the fit's flight time; drag and spin are not drawn, and the "
    "fitted arc itself is not stored"
)
GROUND_LINE_NOTE = (
    "direction only: a line on the court from where the hitter stood to where the ball came "
    "down; the ball's height in flight was not stored"
)

# Shown beside every estimated landing's ellipse and +/- figure. Measured on
# 2026-08-21 (test plan M3, `measure-first` report): against the SwingVision
# export - a weak reference, not the truth - estimated positions were a
# median 2.24 m off (n=26), far estimates came down short in 17 of 21 by a
# median of about 2.2 m, and the ellipse held the export's bounce 1 of 26
# times. The note names no outcome; the calls themselves are unchanged.
LANDING_REGION_NOTE = (
    "Not a calibrated 95% region. The ellipse and the ± figure are the fit's own spread across "
    "its refits and have not been calibrated against real bounces. On the 2026-08-21 match, "
    "against the SwingVision export (a weak reference, not the truth), the export's bounce fell "
    "within this region 1 of 26 times, estimated positions were a median 2.24 m away (26 "
    "landings), and far-end estimates fell short for 17 of 21, by about 2 m. Read the position "
    "as rough."
)

LEGEND = (
    {"style": "measured", "text": "solid - measured from the video"},
    {"style": "interpolated", "text": "dashed, '~' - bridged between measurements"},
    {"style": "inferred", "text": "broken, '(inferred)' - estimated, not seen"},
    {"style": "user_entered", "text": "solid, 'yours' - corrected by a reviewer"},
    {"style": "unknown", "text": "grey '?' - not known"},
)


def court_geometry() -> dict:
    """The court the replay is drawn on, in the tracker's frame.

    Returns:
        Lengths in metres and the frame's definition: origin at the near
        baseline's centre mark, +x to the camera's right, +y away from it.
    """
    return {
        "length_m": COURT_LENGTH_M,
        "singles_width_m": SINGLES_WIDTH_M,
        "doubles_width_m": DOUBLES_WIDTH_M,
        "service_line_from_net_m": SERVICE_LINE_FROM_NET_M,
        "net_y_m": NET_Y_M,
        "net_height_centre_m": NET_HEIGHT_CENTRE_M,
        "net_height_post_m": NET_HEIGHT_POST_M,
        "net_post_x_m": NET_POST_X_M,
        "frame": "origin at the near baseline's centre mark (the camera's end), "
        "+x to the camera's right, +y away from the camera, metres",
    }


def ellipse_95(covariance: Sequence[Sequence[float]] | None) -> dict | None:
    """The region holding 95% of a landing's refits, as an ellipse.

    This is the fit's own spread, not a calibrated region for the real
    landing (`LANDING_REGION_NOTE`).

    Args:
        covariance: A 2x2 covariance, metres squared, or None.

    Returns:
        `{"semi_axes_m": [major, minor], "angle_rad": a}` - `a` the major
        axis's angle from +x - or None when there is no usable covariance.
    """
    if covariance is None:
        return None
    try:
        a, b = float(covariance[0][0]), float(covariance[0][1])
        c = float(covariance[1][1])
    except (TypeError, IndexError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (a, b, c)) or a < 0 or c < 0:
        return None
    mean, half = (a + c) / 2, math.hypot((a - c) / 2, b)
    major, minor = mean + half, max(mean - half, 0.0)
    return {
        "semi_axes_m": [
            round(math.sqrt(CHI2_95_2DOF * major), 3),
            round(math.sqrt(CHI2_95_2DOF * minor), 3),
        ],
        "angle_rad": round(0.5 * math.atan2(2 * b, a - c), 4),
    }


def approximate_arc(
    start_xy: Sequence[float],
    end_xy: Sequence[float],
    contact_height_m: float,
    flight_seconds: float,
    samples: int = ARC_SAMPLES,
) -> list[list[float]]:
    """A gravity-only arc from a contact point to a landing.

    Args:
        start_xy: Where it was hit from, court metres.
        end_xy: Where it landed, court metres.
        contact_height_m: Height at contact, metres.
        flight_seconds: Time from contact to landing, seconds (> 0).
        samples: Points along the arc, both ends included.

    Returns:
        `samples` points `[x, y, z]`, rounded to the centimetre.

    Raises:
        ValueError: If the flight time is not positive or samples < 2.
    """
    if not flight_seconds > 0:
        raise ValueError(f"flight time must be positive, got {flight_seconds}.")
    if samples < 2:
        raise ValueError("an arc needs at least two samples.")
    t_end = float(flight_seconds)
    h0 = float(contact_height_m)
    vz = (0.5 * GRAVITY * t_end**2 - h0) / t_end
    out = []
    for i in range(samples):
        share = i / (samples - 1)
        t = share * t_end
        z = max(h0 + vz * t - 0.5 * GRAVITY * t * t, 0.0)
        x = start_xy[0] + (end_xy[0] - start_xy[0]) * share
        y = start_xy[1] + (end_xy[1] - start_xy[1]) * share
        out.append([round(x, 2), round(y, 2), round(z, 2)])
    return out


def _weaker(*provenances: str) -> str:
    """The weaker of several provenances."""
    return max(provenances, key=lambda p: _RANK[p])


def _value(tagged: Tagged | None, guess: bool = False) -> dict | None:
    """One tagged value for the payload, or None when absent."""
    if tagged is None:
        return None
    return {
        "value": tagged.value,
        "provenance": tagged.provenance.value,
        "confidence": tagged.confidence,
        "source": tagged.source,
        "guess": guess,
    }


def _xy(tagged: Tagged | None) -> list[float] | None:
    """A tagged court position as [x, y], or None when it is not one."""
    if tagged is None or not isinstance(tagged.value, tuple | list) or len(tagged.value) != 2:
        return None
    try:
        x, y = float(tagged.value[0]), float(tagged.value[1])
    except (TypeError, ValueError):
        return None
    return [round(x, 3), round(y, 3)] if math.isfinite(x) and math.isfinite(y) else None


def _number(value) -> float | None:
    """A finite float, or None."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _landing(record: Mapping | None) -> dict | None:
    """An estimated landing (`ShotTrace.landing`) for the payload."""
    if not record:
        return None
    estimate = record.get("estimate") or {}
    call = record.get("call") or {}
    where = estimate.get("court_xy")
    xy = None
    if isinstance(where, list | tuple) and len(where) == 2:
        x, y = _number(where[0]), _number(where[1])
        xy = None if x is None or y is None else [round(x, 3), round(y, 3)]
    return {
        "xy": xy,
        "provenance": "inferred",
        "source": estimate.get("source"),
        "ok": bool(estimate.get("ok")),
        "reason": estimate.get("reason"),
        "sigma_m": estimate.get("sigma_m"),
        "ellipse_95": ellipse_95(estimate.get("covariance")) if xy is not None else None,
        "region_note": LANDING_REGION_NOTE if xy is not None else None,
        "contact_height_m": _number(estimate.get("contact_height_m")),
        "flight_seconds": _number(estimate.get("flight_seconds")),
        "speed_mps": _number(estimate.get("speed_mps")),
        "refits": estimate.get("refits"),
        "call": {
            "value": call.get("value"),
            "line": call.get("line"),
            "clearance_m": call.get("clearance_m"),
            "wide": bool(call.get("wide")),
            "reason": call.get("reason"),
        },
        "target": record.get("target"),
    }


def _flight(hit_xy, hit_prov, bounce: dict | None, landing: dict | None) -> dict | None:
    """The drawn path from the hit to where the ball came down, if any.

    A seen bounce wins over an estimate (an estimate is only made when no
    bounce was seen, but a reviewer's data is checked, not assumed).
    """
    if hit_xy is None:
        return None
    if bounce is not None:
        return {
            "kind": "ground_line",
            "points": [[hit_xy[0], hit_xy[1], 0.0], [bounce["xy"][0], bounce["xy"][1], 0.0]],
            "provenance": _weaker(hit_prov, bounce["provenance"]),
            "note": GROUND_LINE_NOTE,
        }
    if landing is None or landing["xy"] is None:
        return None
    height, seconds = landing["contact_height_m"], landing["flight_seconds"]
    if height is not None and seconds is not None and seconds > 0 and height >= 0:
        return {
            "kind": "approximate_arc",
            "points": approximate_arc(hit_xy, landing["xy"], height, seconds),
            "provenance": "inferred",
            "note": APPROXIMATE_ARC_NOTE,
        }
    return {
        "kind": "ground_line",
        "points": [
            [hit_xy[0], hit_xy[1], 0.0],
            [landing["xy"][0], landing["xy"][1], 0.0],
        ],
        "provenance": "inferred",
        "note": GROUND_LINE_NOTE,
    }


def _shot(
    trace: ShotTrace | None,
    part: str,
    shot_number: int,
    current: Mapping | None = None,
) -> dict:
    """One shot of the replay.

    Args:
        trace: The tracker's trace, or None for a shot a person added.
        part: "point" or "folded_fault".
        shot_number: Its number as the reviewer now sees it.
        current: The shot as corrected (`corrections.CurrentShot.to_dict()`),
            or None when it was never corrected or has no overlay entry.

    Returns:
        The shot's payload.
    """
    status = (current or {}).get("status", "tracker")
    row = dict((current or {}).get("row") or {})
    changed = set((current or {}).get("changed") or ())
    fields = {} if trace is None else trace.fields
    guesses = set(() if trace is None else trace.guesses)

    def attribute(name: str, row_key: str) -> dict | None:
        """A shot attribute: the person's value if they changed it."""
        if name in changed or row_key in changed:
            return {
                "value": row.get(row_key),
                "provenance": "user_entered",
                "confidence": None,
                "source": "reviewer-correction",
                "guess": False,
            }
        return _value(fields.get(name), guess=name in guesses)

    time = attribute("video_time", "video_time")
    if time is None and trace is not None:
        # The trace's own time: untagged in older or synthetic blocks.
        time = {
            "value": trace.pts,
            "provenance": None,
            "confidence": trace.confidence,
            "source": None,
            "guess": False,
        }
    hit_tag = fields.get("hit_xy")
    hit_xy = _xy(hit_tag)
    hit = (
        None
        if hit_xy is None
        else {
            "xy": hit_xy,
            "provenance": hit_tag.provenance.value,
            "confidence": hit_tag.confidence,
            "guess": "hit_xy" in guesses,
        }
    )
    bounce_tag = fields.get("bounce_xy")
    bounce_xy = _xy(bounce_tag)
    bounce = (
        None
        if bounce_xy is None
        else {
            "xy": bounce_xy,
            "provenance": bounce_tag.provenance.value,
            "confidence": bounce_tag.confidence,
            "source": bounce_tag.source,
        }
    )
    landing = None if trace is None or bounce is not None else _landing(trace.landing)
    contact = None
    if landing is not None and landing["contact_height_m"] is not None:
        contact = {
            "value": landing["contact_height_m"],
            "provenance": "inferred",
            "source": landing["source"],
        }
    return {
        "key": f"{part}-{shot_number}",
        "part": part,
        "shot_number": shot_number,
        "trace_shot_number": None if trace is None else trace.shot_number,
        "status": status,
        "corrected": sorted(changed),
        "time": time,
        "time_uncertainty": None if trace is None else trace.time_uncertainty,
        "player": attribute("player", "player"),
        "side": attribute("hit_side", "hit_side"),
        "shot_type": attribute("shot_type", "shot_type"),
        "stroke": attribute("stroke", "stroke"),
        "result": attribute("result", "result"),
        "hit": hit,
        "contact_height": contact,
        "bounce": bounce,
        "landing": landing,
        "flight": _flight(hit_xy, None if hit is None else hit["provenance"], bounce, landing),
        "notes": [] if trace is None else list(trace.notes),
    }


def _precision(match_tracking: Mapping | None) -> dict | None:
    """How coarse court positions are at each end, from the calibration."""
    calibration = (match_tracking or {}).get("calibration") or {}
    quality = calibration.get("quality") or {}
    near, far = quality.get("near_depth_m_per_px"), quality.get("far_depth_m_per_px")
    if near is None and far is None:
        return None
    return {
        "near_depth_m_per_px": near,
        "far_depth_m_per_px": far,
        "far_baseline_found": quality.get("far_baseline_found"),
    }


def point_replay(
    block: Mapping | None,
    corrected: Sequence[Mapping] = (),
    match_tracking: Mapping | None = None,
) -> dict | None:
    """Turns one point's staged tracking into a replay payload.

    Args:
        block: `PointRecord.tracking` - the serve attempt's block - or None
            for a point that did not come from the tracker.
        corrected: This point's shots as corrected
            (`corrections.current_shots(...)` as dicts, deleted ones
            included); empty when nothing is known about corrections, in
            which case the tracker's own shots are shown.
        match_tracking: `MatchRecord.tracking`, for the host's name and
            the calibration's precision; optional.

    Returns:
        None when there is no block (no replay is offered). Otherwise a
        JSON-ready dict: `court`, `legend`, the point's server and ending,
        `shots` in the order they happened (a folded first-serve fault's
        shots first), `removed` (shots a reviewer deleted), `precision`
        and `summary` - counts of what is measured and what is estimated,
        so the screen can say which is which.
    """
    if not block:
        return None
    attempt = AttemptBlock.from_dict(dict(block))
    shots: list[dict] = []
    if attempt.folded_fault is not None:
        shots += [
            _shot(trace, "folded_fault", trace.shot_number) for trace in attempt.folded_fault.shots
        ]
    traces = {trace.shot_number: trace for trace in attempt.shots}
    removed = []
    if corrected:
        for entry in corrected:
            original = entry.get("original") or {}
            trace = traces.get(original.get("shot_number")) if entry.get("original") else None
            if entry.get("status") == "deleted":
                removed.append(
                    {
                        "trace_shot_number": original.get("shot_number"),
                        "kind": entry.get("delete_kind"),
                    }
                )
                continue
            number = int((entry.get("row") or {}).get("shot_number", len(shots) + 1))
            shots.append(_shot(trace, "point", number, entry))
    else:
        shots += [_shot(trace, "point", trace.shot_number) for trace in attempt.shots]

    settings = (match_tracking or {}).get("settings") or {}
    live = [s for s in shots if s["part"] == "point"]
    bounces = sum(s["bounce"] is not None for s in shots)
    measured_bounces = sum(
        s["bounce"] is not None and s["bounce"]["provenance"] == "measured" for s in shots
    )
    estimates = [s for s in shots if s["landing"] is not None and s["landing"]["xy"] is not None]
    return {
        "point_number": attempt.number,
        "kind": attempt.kind,
        "server": attempt.server,
        "server_side": attempt.server_side,
        "serve_zone": attempt.serve_zone,
        "second_serve": attempt.second_serve,
        "folded_fault": attempt.folded_fault is not None,
        "ending": attempt.ending,
        "host_name": settings.get("host_name"),
        "court": court_geometry(),
        "legend": [dict(item) for item in LEGEND],
        "shots": shots,
        "removed": removed,
        "precision": _precision(match_tracking),
        "summary": {
            "shots": len(live),
            "folded_fault_shots": len(shots) - len(live),
            "hit_positions": sum(s["hit"] is not None for s in shots),
            "bounces_seen": bounces,
            "bounces_measured": measured_bounces,
            "landings_estimated": len(estimates),
            "approximate_arcs": sum(
                s["flight"] is not None and s["flight"]["kind"] == "approximate_arc" for s in shots
            ),
            "landings_unknown": sum(
                s["bounce"] is None and (s["landing"] is None or s["landing"]["xy"] is None)
                for s in shots
            ),
            "statement": _statement(shots),
        },
    }


def _statement(shots: Sequence[Mapping]) -> str:
    """One sentence saying what is measured and what is estimated."""
    seen = sum(s["bounce"] is not None for s in shots)
    estimated = sum(s["landing"] is not None and s["landing"]["xy"] is not None for s in shots)
    unknown = len(shots) - seen - estimated
    parts = [f"{seen} of {len(shots)} landings seen by the ball tracker"]
    if estimated:
        parts.append(
            f"{estimated} estimated from the ball's flight (inferred: drawn broken, with the "
            "fit's own region, not calibrated against real bounces)"
        )
    if unknown:
        parts.append(f"{unknown} not known")
    return (
        "; ".join(parts)
        + ". Hitter positions are where the hitter's feet were tracked; the ball's height in "
        "flight was never measured, so no path here is a measured flight."
    )
