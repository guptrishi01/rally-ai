"""Footage review for a tracked match (experimental): what the browser page reads.

The page plays a staged match's full recording and, on the video's own
clock (its PTS, the clock every tracker time is on), shows the match up to
the frame on screen - points started, shots, the current point's rally,
the tracked player's stroke mix, first serves in and out - and a court map
that fills in as the video plays, each landing in court metres shaped by the
stroke that produced it.

It is built on `raw_export.build_export`, not beside it, so a shot here is
the export's shot: reviewer corrections applied exactly as review sees them,
every value tagged with how it was obtained, and a point's winner given only
by `match_view`'s one rule. On top of that it holds to:

* **A physics estimate is never a seen bounce.** A seen bounce is `bounce`
  (with its own provenance); a landing estimated from the ball's flight
  (physics-v1, always inferred) is `landing`, a separate column, and only
  for a shot whose bounce was not seen.
* **No winner without review.** A point's `winner` is set only when a
  person or the footage check confirmed it; the tracker's own calls,
  suggestions and unknowns all show none, and the running figures count
  only confirmed winners, the rest as "awaiting review".
* **Only the app's own tracking.** A match imported from SwingVision is
  refused (`timeline.NotTrackedError`), as the highlight reels refuse it.
* **No speed.** The export's speeds are not carried: the page does not show
  them.

Times are the hit's own; a bounce is placed when the shot that produced it
is hit (the bounce itself follows within about a second), because a staged
match does not keep bounce times without the tracker's work folder.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from swingvision_import.records import MatchRecord

from . import match_view, raw_export
from .practice_review import _columns, records
from .timeline import NotTrackedError

__all__ = ["records"]

SCHEMA = "rally-ai/match-footage-review"
SCHEMA_VERSION = "1.0.0"

STROKE_GROUPS = ("serve", "forehand", "backhand", "volley", "overhead", "unknown")
"""The tracked player's stroke mix, in display order."""

CONFIRMED = (match_view.CONFIRMED_HUMAN, match_view.CONFIRMED_FOOTAGE)
"""Review states whose winner the page may show."""

LANDING_SOURCE = "physics-v1"

POINT_KEYS = (
    "id",
    "set",
    "game",
    "start",
    "end",
    "server",
    "first_serve_in",
    "second_serve_in",
    "rally_length",
    "winner",
    "status",
)
SHOT_KEYS = (
    "id",
    "t",
    "point",
    "role",
    "host",
    "shot_type",
    "stroke",
    "stroke_group",
    "stroke_provenance",
    "result",
    "result_provenance",
    "correction",
    "bounce",
    "bounce_provenance",
    "landing",
)

NOT_MEASURED = (
    "Ball speed: not shown on this page.",
    "Point winners the tracker called but nobody confirmed: shown as awaiting review, never "
    "as won or lost.",
    "When each bounce happened: a staged match keeps the hit's time, so a landing appears "
    "as its shot is hit.",
)


def stroke_group(stroke: str | None, shot_type: str | None) -> str:
    """The stroke-mix bucket a shot counts in.

    Args:
        stroke: The shot's stroke ("Forehand", "Forehand Volley", "Unclear", ...).
        shot_type: Its type ("first_serve", "rally", ...); any serve type
            makes it a serve whatever the stroke says.

    Returns:
        One of `STROKE_GROUPS`.
    """
    if (shot_type and "serve" in shot_type) or stroke == "Serve":
        return "serve"
    text = (stroke or "").lower()
    if "volley" in text:
        return "volley"
    if "overhead" in text or "smash" in text:
        return "overhead"
    if text in ("forehand", "backhand"):
        return text
    return "unknown"


def _value(cell: object) -> object:
    """An export cell's value (cells are tagged dicts)."""
    return cell.get("value") if isinstance(cell, Mapping) else cell


def _provenance(cell: object) -> str | None:
    """An export cell's provenance, None when it has no value."""
    if not isinstance(cell, Mapping) or cell.get("value") is None:
        return None
    return cell.get("provenance")


def _landing_estimates(record: MatchRecord) -> dict[tuple[int, int], list[float]]:
    """Physics landing estimates by (attempt, the tracker's own shot number)."""
    found: dict[tuple[int, int], list[float]] = {}
    for number, block in match_view.attempt_blocks(record).items():
        for trace in block.get("shots") or ():
            entry = (trace.get("fields") or {}).get("landing_xy") or {}
            where = entry.get("value")
            if where is not None and entry.get("source") == LANDING_SOURCE:
                found[(number, int(trace["shot_number"]))] = [float(where[0]), float(where[1])]
    return found


def _shot_rows(record: MatchRecord, export: Mapping, point_index: Mapping[str, int]) -> list[dict]:
    """The export's shots, reduced to what the page draws."""
    host = match_view.host_name(record)
    estimates = _landing_estimates(record)
    rows = []
    for shot in export["shots"]:
        player = _value(shot["player"])
        stroke = _value(shot["stroke"])
        shot_type = _value(shot["shot_type"])
        bx, by = _value(shot["bounce_x"]), _value(shot["bounce_y"])
        seen = bx is not None and by is not None
        landing = None
        ident = shot["shot_id"]
        if not seen and "s" in ident[1:]:
            attempt, own = ident[1:].split("s", 1)
            landing = estimates.get((int(attempt), int(own)))
        rows.append(
            {
                "id": ident,
                "t": _value(shot["video_time"]),
                "point": point_index.get(shot["point_id"], -1),
                "role": shot["role"],
                "host": None if player is None else player == host,
                "shot_type": shot_type,
                "stroke": stroke,
                "stroke_group": stroke_group(stroke, shot_type),
                "stroke_provenance": _provenance(shot["stroke"]),
                "result": _value(shot["result"]),
                "result_provenance": _provenance(shot["result"]),
                "correction": shot.get("correction"),
                "bounce": [bx, by] if seen else None,
                "bounce_provenance": _provenance(shot["bounce_x"]) if seen else None,
                "landing": landing,
            }
        )
    return rows


def _point_rows(export: Mapping) -> list[dict]:
    """The export's points, with a winner only where review confirmed it."""
    rows = []
    for point in export["points"]:
        status = point["winner_review_status"]
        rows.append(
            {
                "id": point["point_id"],
                "set": point["set_number"],
                "game": point["game_number"],
                "start": point["start_s"],
                "end": point["end_s"],
                "server": "host" if point["is_serving"] else "guest",
                "first_serve_in": point["first_serve_in"],
                "second_serve_in": point["second_serve_in"],
                "rally_length": point["rally_length"],
                "winner": point["tracked_player_won"] if status in CONFIRMED else None,
                "status": status,
            }
        )
    return rows


def review_document(record: MatchRecord, *, video_url: str) -> dict:
    """The footage-review document for a staged, tracked match.

    Args:
        record: The staged match.
        video_url: Where the page plays the recording from.

    Returns:
        The JSON-ready document: video, players, calibration, columnar
        `points` and `shots`, `counts`, `summary` (the running figures at
        the end) and what is not measured.

    Raises:
        NotTrackedError: If the match has no tracking of the app's own
            (imported from SwingVision).
    """
    tracking = record.tracking
    if not tracking:
        raise NotTrackedError(
            "Footage review draws only Rally AI's own tracking; this match was imported from "
            "an export, not tracked from video."
        )
    export = raw_export.build_export(record, generated_at="")
    points = _point_rows(export)
    point_index = {point["id"]: index for index, point in enumerate(points)}
    shots = _shot_rows(record, export, point_index)
    video = tracking.get("video") or {}
    calibration = tracking.get("calibration") or {}
    homography = calibration.get("homography")
    court = {
        key: value
        for key, value in raw_export.coordinate_frame(tracking).items()
        if key not in ("homography_court_to_image", "image")
    }
    not_measured = list(NOT_MEASURED)
    if homography is None:
        not_measured.append(
            "Where shots landed in the picture: the court was not calibrated, so landings are "
            "drawn on the court map only."
        )
    doc = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "experimental": True,
        "video": {
            "url": video_url,
            "name": video.get("name"),
            "duration": video.get("duration"),
            "start_time": video.get("start_time"),
            "fps": video.get("nominal_fps"),
            "width": video.get("width"),
            "height": video.get("height"),
        },
        "clock": export["clock"],
        "players": {"host": match_view.host_name(record), "guest": match_view.guest_name(record)},
        "calibration": (
            {"homography": homography, "image_size": calibration.get("image_size")}
            if homography is not None
            else None
        ),
        "court": court,
        "points": _columns(points, POINT_KEYS),
        "shots": _columns(shots, SHOT_KEYS),
        "review_summary": export["review_summary"],
        "counts": {
            "points": len(points),
            "shots": sum(1 for s in shots if s["point"] >= 0),
            "between_points": sum(1 for s in shots if s["point"] < 0),
            "seen_bounces": sum(1 for s in shots if s["bounce"] is not None),
            "estimated_landings": sum(1 for s in shots if s["landing"] is not None),
            "corrected_shots": sum(1 for s in shots if s["correction"] in ("edited", "added")),
        },
        "notes": list(export["notes"]),
        "not_measured": not_measured,
    }
    doc["summary"] = stats_at(doc, math.inf)
    return doc


def stats_at(doc: Mapping, t: float) -> dict:
    """The running figures at a moment - what the browser shows then.

    Args:
        doc: A `review_document`.
        t: The moment, video PTS seconds.

    Returns:
        points_started, points_no_time (points with no start time recorded:
        they cannot be placed on the recording, so they are in no running
        figure and are counted here instead of from 0:00),
        current_point (its id, None between points),
        shots (in points), rally_shots (the current point's rally so far: its
        last serve attempt and what followed, a fault before it not counted),
        strokes (the tracked player's, by group), serve (first
        serves of the tracked player's service points: in / out / unknown),
        confirmed (finished points: won / lost by a confirmed winner, and
        awaiting review), bounces (seen / estimated so far).
    """
    points = records(doc["points"])
    shots = records(doc["shots"])
    timed = [(i, p) for i, p in enumerate(points) if p["start"] is not None]
    started = [p for _, p in timed if p["start"] <= t]
    current = next(
        (i for i, p in timed if p["start"] <= t <= (p["end"] or p["start"])), None
    )
    so_far = [s for s in shots if s["point"] >= 0 and s["t"] is not None and s["t"] <= t]
    strokes = {group: 0 for group in STROKE_GROUPS}
    for shot in so_far:
        if shot["host"]:
            strokes[shot["stroke_group"]] += 1
    serve = {"first_in": 0, "first_out": 0, "first_unknown": 0}
    for point in started:
        if point["server"] != "host":
            continue
        key = {True: "first_in", False: "first_out"}.get(point["first_serve_in"], "first_unknown")
        serve[key] += 1
    confirmed = {"won": 0, "lost": 0, "awaiting": 0}
    for _, point in timed:
        if point["end"] is None or point["end"] > t:
            continue  # not finished yet
        key = {True: "won", False: "lost"}.get(point["winner"], "awaiting")
        confirmed[key] += 1
    return {
        "points_started": len(started),
        "points_no_time": len(points) - len(timed),
        "current_point": None if current is None else points[current]["id"],
        "shots": len(so_far),
        "rally_shots": (
            0
            if current is None
            else sum(1 for s in so_far if s["point"] == current and s["role"] == "rally")
        ),
        "strokes": strokes,
        "serve": serve,
        "confirmed": confirmed,
        "bounces": {
            "seen": sum(1 for s in so_far if s["bounce"] is not None),
            "estimated": sum(1 for s in so_far if s["landing"] is not None),
        },
    }
