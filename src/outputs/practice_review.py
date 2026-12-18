"""Footage review for a wall-practice session (experimental).

The review view plays the **original recording** in the browser and draws
over it, live, on a `<canvas>`: the player's skeleton, the ball, the hits,
running statistics and where each shot struck the wall. Nothing is
re-encoded, so it works the moment tracking has finished and scrubbing is
instant. This module turns a staged session into what that view reads:

* `review_document` - one small JSON document: the hits in time order,
  the running statistics after each hit, the wall impacts, the rallies,
  and what is and is not measured. Ball and skeleton are **not** in it;
* `track_window` - the ball and the skeleton for a stretch of time, so an
  hour-long session is fetched a window at a time;
* `build_pose_track` / `save_pose_track` / `load_pose_track` - the
  skeleton: the pinned pose model run once on the player's crop at
  `pose_hz`, kept as compact arrays next to the session (the one heavy
  step, `scripts/practice_skeleton.py`).

**Running statistics are the session summary, up to now.** They are counted
by the definitions `tracking.practice.session.session_stats` uses (the
same tempo rule, the same `_spread`, the same stroke and side names), and
the tests hold every value at every hit to `session_stats` over the hits up
to that moment, and the values at the end to the staged summary itself.
`stats_at` is the lookup the browser mirrors.

**Wall impacts are what the tracker staged, nothing more.** A wall impact
is a staged wall rebound that has a position: the ball where the tracker
placed the rebound (most are `inferred`, at the ball's slowest point in the
picture). Without wall marks that position is in **image pixels**; with
wall marks (four corners of a measured rectangle on the wall) it is mapped
to metres along the wall and height above the ground. A rebound without a
position is counted, never drawn, and no position is interpolated into
existence. The stroke an impact is shown with is the stroke the session
recorded for the hit before it (the same hit-to-wall rule as the summary's
hit-to-wall time); "unknown" is a category of its own.

**No ball speed**, anywhere: practice mode measures none.
"""

from __future__ import annotations

import bisect
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tracking.practice.events import BOUNCE, HIT, WALL, PracticeEvent, Rally, SessionEvents
from tracking.practice.ground import GroundPlane, plane_from_floor_marks, read_floor_marks
from tracking.practice.session import KIND, _spread
from tracking.practice.strokes import BACKHAND_SIDE, FOREHAND_SIDE, PracticeStroke
from tracking.provenance import Provenance, Tagged
from tracking.strokes import (
    BACKHAND,
    BACKHAND_VOLLEY,
    FOREHAND,
    FOREHAND_VOLLEY,
    OVERHEAD,
    UNKNOWN,
    StrokeLabel,
)

from .practice_overlay import LIMBS

SCHEMA = "rally-ai/practice-review"
SCHEMA_VERSION = "1.0.0"
POSE_FORMAT = 1

STROKE_NAMES = (FOREHAND, BACKHAND, FOREHAND_VOLLEY, BACKHAND_VOLLEY, OVERHEAD, UNKNOWN)
SIDE_NAMES = (FOREHAND_SIDE, BACKHAND_SIDE, "not told")
PROVENANCES = tuple(member.value for member in Provenance)
_GROUPS = {
    FOREHAND: "forehand",
    BACKHAND: "backhand",
    FOREHAND_VOLLEY: "volley",
    BACKHAND_VOLLEY: "volley",
    OVERHEAD: "overhead",
}
NO_HIT = "no hit"
_TEMPO_KEYS = ("n", "median", "mean", "iqr", "cv")
HIT_KEYS = ("t", "xy", "provenance", "stroke", "stroke_name", "stroke_provenance", "side", "rally")
IMPACT_KEYS = (
    "t", "xy", "provenance", "uncertainty", "hit", "stroke", "stroke_name", "side", "wall_m",
)  # fmt: skip
SCOPES = ("rallies", "all")


class PracticeReviewError(ValueError):
    """A review cannot be built as asked; the message says why."""


@dataclass(frozen=True)
class ReviewConfig:
    """How the review is built.

    Attributes:
        max_hit_gap: Longest hit-to-rebound time linked (the tracker's
            `PracticeConfig.max_hit_gap`, which the summary used).
        min_keypoint_confidence: Joints below this are not drawn.
        max_pose_gap_seconds: Joints are never interpolated between two
            pose frames further apart than this (as the burned-in overlay).
        max_window_seconds: Longest stretch one `track_window` serves.
        window_margin_seconds: Extra kept either side of a window, so
            interpolation at its edges has both neighbours.
    """

    max_hit_gap: float = 4.0
    min_keypoint_confidence: float = 0.3
    max_pose_gap_seconds: float = 0.25
    max_window_seconds: float = 120.0
    window_margin_seconds: float = 0.25


def stroke_group(name: str | None) -> str:
    """The category an impact is drawn as.

    Args:
        name: The stroke the session recorded.

    Returns:
        "forehand", "backhand", "volley", "overhead" or "unknown".
    """
    return _GROUPS.get(name or "", "unknown")


# --------------------------------------------------------------------------
# Reading a staged session back as the tracker's own objects
# --------------------------------------------------------------------------


def _event(kind: str, entry: Mapping) -> PracticeEvent:
    xy = entry.get("image_xy")
    return PracticeEvent(
        kind=kind,
        pts=float(entry["pts"]),
        time_uncertainty=float(entry.get("time_uncertainty") or 0.0),
        image_xy=None if xy is None else (float(xy[0]), float(xy[1])),
        provenance=Provenance.parse(entry.get("provenance") or "inferred"),
        confidence=float(entry.get("confidence") or 0.0),
        cues=tuple(entry.get("cues") or ()),
        reason=str(entry.get("reason") or ""),
        audio_strength=entry.get("audio_strength"),
    )


def _tagged(entry: Mapping) -> Tagged:
    return Tagged(
        entry.get("value"),
        Provenance.parse(entry.get("provenance") or "inferred"),
        entry.get("confidence"),
        entry.get("source"),
    )


def events_from_session(session: Mapping) -> tuple[SessionEvents, dict[int, PracticeStroke]]:
    """Reads a staged session's events and strokes back as the tracker's objects.

    So the tracker's own `session_stats` can be run on them (and on any
    part of them) - the summary's definitions, not a copy of them.

    Args:
        session: The staged session.

    Returns:
        (the events, hit index to its stroke); a hit staged with no stroke
        entry has none.
    """
    hits = tuple(_event(HIT, h) for h in session.get("hits") or [])
    walls = tuple(_event(WALL, w) for w in session.get("walls") or [])
    bounces = tuple(_event(BOUNCE, b) for b in session.get("bounces") or [])
    rallies = tuple(
        Rally(
            int(r["index"]),
            tuple(int(i) for i in r.get("hit_indexes") or ()),
            float(r["start"]),
            float(r["end"]),
            str(r.get("ended") or ""),
        )
        for r in session.get("rallies") or []
    )
    strokes = {}
    for index, hit in enumerate(session.get("hits") or []):
        entry = hit.get("stroke")
        if not entry:
            continue
        label = StrokeLabel(
            index=index,
            stroke=_tagged(entry["stroke"]),
            spin=None,
            reason=str(entry.get("reason") or ""),
            pose_used=bool(entry.get("pose_used")),
        )
        side = entry.get("side")
        strokes[index] = PracticeStroke(label, None if not side else _tagged(side))
    return SessionEvents(hits, walls, bounces, (), rallies), strokes


def link_walls(events: SessionEvents, max_hit_gap: float) -> dict[int, int]:
    """Which hit each wall rebound followed.

    The summary's hit-to-wall rule (`session.hit_to_wall`): a hit's rebound
    is the first one after it, before the next hit and within
    `max_hit_gap`.

    Args:
        events: The session's events.
        max_hit_gap: Longest hit-to-rebound time linked.

    Returns:
        Wall index to hit index, for every linked rebound.
    """
    walls = [w.pts for w in events.walls]
    hits = [h.pts for h in events.hits]
    links = {}
    for number, pts in enumerate(hits):
        stop = hits[number + 1] if number + 1 < len(hits) else pts + max_hit_gap
        stop = min(stop, pts + max_hit_gap)
        first = bisect.bisect_right(walls, pts)
        if first < len(walls) and walls[first] < stop:
            links[first] = number
    return links


# --------------------------------------------------------------------------
# Running statistics
# --------------------------------------------------------------------------


def _running(events: SessionEvents, strokes: Mapping[int, PracticeStroke]) -> dict:
    """The running values after each hit, as columns (one row per hit).

    Counts are kept up as hits arrive. Tempo is `_spread` over the
    in-rally intervals so far: rallies never interleave, so the intervals
    in arrival order are the summary's own `tempo_intervals` list taken up
    to that hit.
    """
    rally_of = {i: r.index for r in events.rallies for i in r.hits}
    extra = sorted({s.label.stroke.value for s in strokes.values()} - set(STROKE_NAMES))
    provenance = dict.fromkeys(PROVENANCES, 0)
    names = dict.fromkeys((*STROKE_NAMES, *extra), 0)
    sides = dict.fromkeys(SIDE_NAMES, 0)
    columns: dict = {
        "rallies": [], "rally": [], "rally_hits": [], "longest": [],
        "provenance": {name: [] for name in provenance},
        "strokes": {name: [] for name in names},
        "sides": {name: [] for name in sides},
        "tempo": {key: [] for key in _TEMPO_KEYS},
    }  # fmt: skip
    rally_count: dict[int, int] = {}
    last_in_rally: dict[int, float] = {}
    intervals: list[float] = []
    longest = 0
    for index, hit in enumerate(events.hits):
        provenance[hit.provenance.value] += 1
        stroke = strokes.get(index)
        if stroke is not None:
            names[stroke.label.stroke.value] += 1
            sides[stroke.side.value if stroke.side is not None else "not told"] += 1
        rally = rally_of.get(index)
        if rally is not None:
            if rally in last_in_rally:
                intervals.append(float(hit.pts - last_in_rally[rally]))
            last_in_rally[rally] = hit.pts
            rally_count[rally] = rally_count.get(rally, 0) + 1
            longest = max(longest, rally_count[rally])
        columns["rallies"].append(len(rally_count))
        columns["rally"].append(rally)
        columns["rally_hits"].append(0 if rally is None else rally_count[rally])
        columns["longest"].append(longest)
        for block, counts in (("provenance", provenance), ("strokes", names), ("sides", sides)):
            for key, value in counts.items():
                columns[block][key].append(value)
        tempo = _spread(intervals) or {"n": 0}
        for key in _TEMPO_KEYS:
            columns["tempo"][key].append(tempo.get(key))
    return columns


def records(block: Mapping) -> list[dict]:
    """A columnar block (`hits`, `impacts`) as one dict per row.

    Args:
        block: Equal-length lists by key.

    Returns:
        The rows.
    """
    keys = list(block)
    return [dict(zip(keys, row)) for row in zip(*(block[k] for k in keys))]


def _columns(rows: Sequence[Mapping], keys: Sequence[str]) -> dict:
    """Rows as equal-length lists by key (no key repeated per row)."""
    return {key: [row[key] for row in rows] for key in keys}


def stats_at(doc: Mapping, t: float) -> dict:
    """The running statistics at a moment - what the browser shows then.

    Args:
        doc: A `review_document`.
        t: The moment, video PTS seconds.

    Returns:
        Hits (and by provenance), rallies, the longest rally, the current
        rally and its hits so far (None and 0 between rallies), stroke and
        side counts, tempo (`_spread` of the in-rally intervals, or None),
        active seconds (time inside rallies so far), wall rebounds and wall
        impacts so far.
    """
    running = doc["running"]
    row = bisect.bisect_right(doc["hits"]["t"], t) - 1
    rallies = doc["rallies"]
    active = sum(min(max(t - r["start"], 0.0), r["end"] - r["start"]) for r in rallies)
    walls = bisect.bisect_right(doc["wall_times"], t)
    impacts = bisect.bisect_right(doc["impacts"]["t"], t)
    if row < 0:
        return {
            "hits": 0,
            "hits_by_provenance": dict.fromkeys(PROVENANCES, 0),
            "rallies": 0,
            "longest": 0,
            "current_rally": None,
            "current_rally_hits": 0,
            "strokes": {name: 0 for name in running["strokes"]},
            "sides": dict.fromkeys(SIDE_NAMES, 0),
            "tempo_seconds": None,
            "active_seconds": round(active, 3),
            "wall_rebounds": walls,
            "impacts": impacts,
        }
    rally = running["rally"][row]
    inside = rally is not None and t <= rallies[rally]["end"]
    tempo = {key: running["tempo"][key][row] for key in _TEMPO_KEYS}
    return {
        "hits": row + 1,
        "hits_by_provenance": {k: v[row] for k, v in running["provenance"].items()},
        "rallies": running["rallies"][row],
        "longest": running["longest"][row],
        "current_rally": rally if inside else None,
        "current_rally_hits": running["rally_hits"][row] if inside else 0,
        "strokes": {k: v[row] for k, v in running["strokes"].items()},
        "sides": {k: v[row] for k, v in running["sides"].items()},
        "tempo_seconds": tempo if tempo["n"] else None,
        "active_seconds": round(active, 3),
        "wall_rebounds": walls,
        "impacts": impacts,
    }


# --------------------------------------------------------------------------
# Wall marks
# --------------------------------------------------------------------------


def _as_wall(sentence: str) -> str:
    """A floor-marks sentence reworded for the wall."""
    return sentence.replace("Floor marks", "Wall marks").replace("floor", "wall")


def _corner_marks(data: Mapping) -> dict:
    """Four clicked corners of a measured rectangle, as marks with metres."""
    corners = data.get("corners")
    if not isinstance(corners, list) or len(corners) != 4:
        raise PracticeReviewError(
            "Wall marks need four corners (bottom-left, bottom-right, top-right, top-left)."
        )
    for corner in corners:
        if not isinstance(corner, (list, tuple)) or len(corner) != 2:
            raise PracticeReviewError("Wall marks: every corner must be an [x, y] pair of pixels.")
    sizes = []
    for key in ("width_m", "height_m"):
        try:
            value = float(data.get(key))
        except (TypeError, ValueError):
            value = float("nan")
        if not math.isfinite(value) or value <= 0:
            raise PracticeReviewError(f"Wall marks: {key} must be a positive number of metres.")
        sizes.append(value)
    try:
        bottom = float(data.get("bottom_m", 0.0))
    except (TypeError, ValueError):
        bottom = float("nan")
    if not math.isfinite(bottom) or bottom < 0:
        raise PracticeReviewError(
            "Wall marks: bottom_m (the rectangle's bottom edge above the ground) must be 0 or more."
        )
    width, height = sizes
    metres = [[0.0, bottom], [width, bottom], [width, bottom + height], [0.0, bottom + height]]
    marks = [{"image": list(c), "metres": m} for c, m in zip(corners, metres)]
    out = {"marks": marks}
    if "image_size" in data:
        out["image_size"] = data["image_size"]
    return out


def wall_plane(marks: object, session: Mapping) -> tuple[GroundPlane | None, str]:
    """Fits the wall from marks, as `ground` fits the floor from floor marks.

    Two shapes are accepted, both clicked on a full-size frame:
    ``{"corners": [[x, y] x 4], "width_m": w, "height_m": h, "bottom_m": b}``
    (a measured rectangle: bottom-left, bottom-right, top-right, top-left;
    `bottom_m` is its bottom edge's height above the ground, default 0) or
    ``{"marks": [{"image": [x, y], "metres": [along, height]}, ...]}``.
    Either may carry ``"image_size": [w, h]``.

    Args:
        marks: The parsed JSON.
        session: The staged session (for the frame sizes).

    Returns:
        (the plane taking processed-frame pixels to (metres along the wall,
        metres above the ground), or None; a sentence saying what happened).

    Raises:
        PracticeReviewError: If the marks are not of either shape.
    """
    if not isinstance(marks, Mapping):
        raise PracticeReviewError("Wall marks must be a JSON object.")
    if "corners" in marks:
        marks = _corner_marks(marks)
    elif "marks" not in marks:
        raise PracticeReviewError(
            'Wall marks need four "corners" with width_m and height_m, or a "marks" list.'
        )
    try:
        parsed, size = read_floor_marks(marks)
    except ValueError as error:
        raise PracticeReviewError(_as_wall(str(error))) from error
    video = session.get("video") or {}
    full = (int(video.get("width") or 0), int(video.get("height") or 0))
    processed = (session.get("tracks") or {}).get("frame_size") or video.get("processed_size")
    scale = float(processed[0]) / full[0] if processed and full[0] else 1.0
    plane, sentence = plane_from_floor_marks(parsed, full, scale, size)
    return plane, _as_wall(sentence)


# --------------------------------------------------------------------------
# The document
# --------------------------------------------------------------------------


def _impacts(events: SessionEvents, strokes, links, plane: GroundPlane | None) -> list[dict]:
    out = []
    for number, wall in enumerate(events.walls):
        if wall.image_xy is None:
            continue
        hit = links.get(number)
        stroke = strokes.get(hit) if hit is not None else None
        name = None if stroke is None else stroke.label.stroke.value
        side = None if stroke is None or stroke.side is None else stroke.side.value
        metres = None if plane is None else plane.place(wall.image_xy)
        out.append(
            {
                "t": round(wall.pts, 4),
                "xy": [round(v) for v in wall.image_xy],
                "provenance": wall.provenance.value,
                "uncertainty": round(wall.time_uncertainty, 3),
                "hit": hit,
                "stroke": NO_HIT if hit is None else stroke_group(name),
                "stroke_name": name,
                "side": side,
                "wall_m": None if metres is None else [round(metres[0], 2), round(metres[1], 2)],
            }
        )
    return out


def _wall_block(plane: GroundPlane | None, sentence: str | None, problem: str | None) -> dict:
    if plane is None:
        return {
            "space": "image",
            "calibrated": False,
            "note": (
                "Impacts are in image pixels of the processed frame: where the tracker placed "
                "each wall rebound in the picture. Without wall marks there is no wall geometry, "
                "so no metres and no height above the ground."
            ),
            "marks_problem": problem,
        }
    return {
        "space": "metres",
        "calibrated": True,
        "note": (
            "Impacts mapped onto the wall from the wall marks: metres along the wall and height "
            "above the ground. Valid only for points on the wall's plane; the rebound itself is "
            "still the tracker's estimate."
        ),
        "fit": sentence,
        "residual_m": plane.residual_m,
        "rectangle_m": None,
        "marks_problem": None,
    }


def _hits(session: Mapping) -> list[dict]:
    out = []
    for hit in session.get("hits") or []:
        stroke = hit.get("stroke") or {}
        name = (stroke.get("stroke") or {}).get("value")
        side = (stroke.get("side") or {}).get("value")
        xy = hit.get("image_xy")
        out.append(
            {
                "t": round(float(hit["pts"]), 4),
                "xy": None if xy is None else [round(v) for v in xy],
                "provenance": hit.get("provenance"),
                "stroke": stroke_group(name),
                "stroke_name": name,
                "stroke_provenance": (stroke.get("stroke") or {}).get("provenance"),
                "side": side,
                "rally": hit.get("rally"),
            }
        )
    return out


def review_document(
    session: Mapping,
    *,
    video_url: str,
    pose: PoseTrack | None = None,
    wall_marks: object = None,
    config: ReviewConfig | None = None,
) -> dict:
    """Builds the review document the browser reads.

    Args:
        session: The staged practice session.
        video_url: Where the browser loads the original recording from.
        pose: The skeleton's pose track, when computed.
        wall_marks: Parsed wall-marks JSON, when given (see `wall_plane`).
        config: Settings.

    Returns:
        The document: frame size, range, rallies, hits, running statistics
        (columns, one row per hit), wall rebound times, wall impacts and
        their counts, the wall's space (image or metres), the skeleton's
        availability, the summary the running values end on, and notes.

    Raises:
        PracticeReviewError: If `session` is not a staged practice session.
    """
    if not isinstance(session, Mapping) or session.get("kind") != KIND:
        raise PracticeReviewError("This is not a staged practice session.")
    config = config or ReviewConfig()
    events, strokes = events_from_session(session)
    links = link_walls(events, config.max_hit_gap)
    plane, sentence, problem = None, None, None
    if wall_marks is not None:
        try:
            plane, sentence = wall_plane(wall_marks, session)
        except PracticeReviewError as error:
            problem = str(error)
        else:
            problem = None if plane is not None else sentence
    video = session.get("video") or {}
    tracks = session.get("tracks") or {}
    frame = tracks.get("frame_size") or video.get("processed_size")
    rallies = [
        {"index": r.index, "start": r.start, "end": r.end, "hits": len(r.hits)}
        for r in events.rallies
    ]
    running = _running(events, strokes)
    doc = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "experimental": True,
        "video_url": video_url,
        "video_name": video.get("name"),
        "frame_size": [int(frame[0]), int(frame[1])] if frame else None,
        "fps": video.get("nominal_fps"),
        "range": [float(v) for v in video.get("range") or (0.0, 0.0)],
        "clock": "the video's own presentation timestamps, seconds",
        "tracks": bool(tracks),
        "rallies": rallies,
        "active_seconds_total": round(sum(r.end - r.start for r in events.rallies), 3),
        "hits": _hits(session),
        "running": running,
        "wall_times": [round(w.pts, 4) for w in events.walls],
        "impacts": _impacts(events, strokes, links, plane),
        "wall": _wall_block(plane, sentence, problem),
        "skeleton": {"available": False} if pose is None else _skeleton_block(pose, config),
        "payload_note": (
            "Hits, impacts and running statistics only; the ball and the skeleton are "
            "fetched a time window at a time."
        ),
        "not_measured": [
            "Ball speed: not measured in practice mode, so none is shown anywhere here.",
            "Where the ball struck the wall: only where the tracker placed a wall rebound "
            "(mostly inferred, at the ball's slowest point in the picture); rebounds without a "
            "position are counted, not drawn.",
        ],
    }
    if plane is not None and "corners" in wall_marks:
        doc["wall"]["rectangle_m"] = [m["metres"] for m in _corner_marks(wall_marks)["marks"]]
    impacts = doc["impacts"]
    doc["hits"] = _columns(doc["hits"], HIT_KEYS)
    doc["impacts"] = _columns(impacts, IMPACT_KEYS)
    doc["impact_counts"] = {
        "hits": len(events.hits),
        "wall_rebounds": len(events.walls),
        "with_position": len(impacts),
        "linked_to_a_hit": sum(1 for i in impacts if i["hit"] is not None),
        "hits_with_an_impact": len({i["hit"] for i in impacts} - {None}),
        "by_provenance": {
            name: sum(1 for i in impacts if i["provenance"] == name) for name in PROVENANCES
        },
    }
    end = stats_at(doc, math.inf)
    doc["summary"] = {
        "hits": end["hits"],
        "hits_by_provenance": end["hits_by_provenance"],
        "rallies": end["rallies"],
        "longest": end["longest"],
        "strokes": end["strokes"],
        "sides": end["sides"],
        "tempo_seconds": end["tempo_seconds"],
    }
    share = dict.fromkeys(("forehand", "backhand", "volley", "overhead", "unknown"), 0)
    for group in doc["hits"]["stroke"]:
        share[group] += 1
    doc["stroke_share"] = {"total": len(events.hits), **share}
    return doc


# --------------------------------------------------------------------------
# The skeleton
# --------------------------------------------------------------------------


@dataclass
class PoseTrack:
    """The pose model's answers over a session, compactly.

    Every frame the model was run on (or would have been, had the player
    been tracked there) is kept, so the browser never bridges across one
    where nobody was found: such a frame has every confidence 0.

    Attributes:
        pts: (N,) the frames' timestamps.
        keypoints: (N, 17, 2) int16, processed-frame pixels.
        confidence: (N, 17) uint8, percent.
        model: The pose model's name.
        every_frames: Pose ran on about every n-th source frame.
        pose_hz: Pose frames per second asked for.
        scope: "rallies" (each padded) or "all" (the tracked range).
        spans: The stretches posed.
        runs: Frames the model was run on.
        found: Of those, frames where it found the player.
        no_box: Pose frames skipped: no tracked player box (or too small).
        seconds: Time spent in the model.
    """

    pts: np.ndarray
    keypoints: np.ndarray
    confidence: np.ndarray
    model: str
    every_frames: int
    pose_hz: float
    scope: str
    spans: list = field(default_factory=list)
    runs: int = 0
    found: int = 0
    no_box: int = 0
    seconds: float = 0.0


def _skeleton_block(pose: PoseTrack, config: ReviewConfig) -> dict:
    return {
        "available": True,
        "model": pose.model,
        "keyframes": int(len(pose.pts)),
        "pose_hz": pose.pose_hz,
        "scope": pose.scope,
        "spans": [[round(a, 3), round(b, 3)] for a, b in pose.spans],
        "runs": pose.runs,
        "found": pose.found,
        "no_player_box": pose.no_box,
        "min_keypoint_confidence": config.min_keypoint_confidence,
        "max_gap_seconds": config.max_pose_gap_seconds,
        "limbs": [list(limb) for limb in LIMBS],
    }


def pose_spans(session: Mapping, scope: str, pad_seconds: float = 1.0) -> list[tuple]:
    """The stretches the skeleton is computed for.

    Args:
        session: The staged session.
        scope: "rallies" (each rally padded by `pad_seconds`) or "all".
        pad_seconds: Footage kept either side of a rally.

    Returns:
        (start, end) pairs in time order, inside the tracked range.

    Raises:
        PracticeReviewError: On an unknown scope.
    """
    if scope not in SCOPES:
        raise PracticeReviewError(f"scope must be one of {', '.join(SCOPES)}, not {scope!r}.")
    low, high = (float(v) for v in (session.get("video") or {}).get("range") or (0.0, 0.0))
    low = max(0.0, low)
    if scope == "all":
        return [(low, high)]
    spans = []
    for rally in session.get("rallies") or []:
        start = max(low, float(rally["start"]) - pad_seconds)
        end = min(high, float(rally["end"]) + pad_seconds)
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], end))
        elif end > start:
            spans.append((start, end))
    return spans


def build_pose_track(
    session: Mapping,
    frame_source: Callable[[object, float, float, int], Iterable],
    estimator,
    video: object,
    *,
    pose_hz: float = 15.0,
    scope: str = "rallies",
    pad_seconds: float = 1.0,
    min_box_height_px: float = 40.0,
    progress: Callable[[str], None] | None = None,
    progress_every: int = 150,
) -> PoseTrack:
    """Runs the pose model on the player's crop, about `pose_hz` times a second.

    Frames are decoded at the processed width, so keypoints share the
    session's pixel frame with the ball and the impacts. A frame is posed
    when it is the first at or after the next due time (whatever stride the
    frame source already applied).

    Args:
        session: The staged session, with its `tracks`.
        frame_source: (video, start, end, width) -> frames with `.pts` and
            `.image`.
        estimator: Anything with `estimate(image, box) -> Pose | None` and
            a `name`.
        video: The recording, passed to `frame_source`.
        pose_hz: Pose frames per second.
        scope: "rallies" or "all" (`pose_spans`).
        pad_seconds: Footage either side of a rally.
        min_box_height_px: A player box shorter than this is not posed.
        progress: Called with "[pose NN%] message" lines.
        progress_every: Pose frames between progress lines.

    Returns:
        The pose track.

    Raises:
        PracticeReviewError: Without per-frame tracks, or on a bad setting.
    """
    from tracking.practice.session import player_from_tracks

    if not pose_hz or pose_hz <= 0:
        raise PracticeReviewError("pose_hz must be positive.")
    spans = pose_spans(session, scope, pad_seconds)
    tracks = session.get("tracks")
    if not tracks:
        raise PracticeReviewError(
            "This session was staged without per-frame tracks; track it again to draw a skeleton."
        )
    player = player_from_tracks(tracks)
    width = int(tracks["frame_size"][0])
    fps = float((session.get("video") or {}).get("nominal_fps") or 30.0)
    half = 0.5 / fps
    step = 1.0 / pose_hz
    total = max(1, round(sum(b - a for a, b in spans) * pose_hz))
    pts, keypoints, confidence = [], [], []
    track = PoseTrack(
        np.zeros(0), np.zeros((0, 17, 2), np.int16), np.zeros((0, 17), np.uint8),
        str(getattr(estimator, "name", "")), max(1, round(fps / pose_hz)), pose_hz, scope,
        list(spans),
    )  # fmt: skip
    say = progress or (lambda _line: None)
    for start, end in spans:
        due = 0
        frames = frame_source(video, start, end, width)
        try:
            for frame in frames:
                when = float(frame.pts)
                if when < start + due * step - half:
                    continue
                while start + (due + 1) * step - half <= when:
                    due += 1
                due += 1
                pts.append(round(when, 4))
                box = player.at(when)
                if box is None or box.height < min_box_height_px:
                    track.no_box += 1
                    keypoints.append(np.zeros((17, 2), np.int16))
                    confidence.append(np.zeros(17, np.uint8))
                else:
                    began = time.perf_counter()
                    found = estimator.estimate(frame.image, box.box)
                    track.seconds += time.perf_counter() - began
                    track.runs += 1
                    if found is None:
                        keypoints.append(np.zeros((17, 2), np.int16))
                        confidence.append(np.zeros(17, np.uint8))
                    else:
                        track.found += 1
                        keypoints.append(np.rint(np.asarray(found.keypoints)).astype(np.int16))
                        sure = np.clip(np.rint(np.asarray(found.confidence) * 100), 0, 100)
                        confidence.append(sure.astype(np.uint8))
                if len(pts) % progress_every == 0:
                    share = min(100, int(100 * len(pts) / total))
                    say(f"[pose {share}%] {len(pts)} of about {total} pose frames, at {when:.1f}s")
        finally:
            close = getattr(frames, "close", None)
            if close is not None:
                close()
    if pts:
        track.pts = np.asarray(pts, dtype=float)
        track.keypoints = np.stack(keypoints)
        track.confidence = np.stack(confidence)
    return track


def save_pose_track(path: Path | str, track: PoseTrack) -> Path:
    """Writes a pose track as a compressed NumPy archive, atomically.

    Args:
        path: Where (`.npz`).
        track: The track.

    Returns:
        The path.
    """
    import json
    import os

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "format": POSE_FORMAT,
        "model": track.model,
        "every_frames": track.every_frames,
        "pose_hz": track.pose_hz,
        "scope": track.scope,
        "spans": [list(s) for s in track.spans],
        "runs": track.runs,
        "found": track.found,
        "no_box": track.no_box,
        "seconds": round(track.seconds, 3),
    }
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(
        temporary,
        pts=track.pts,
        keypoints=track.keypoints,
        confidence=track.confidence,
        meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
    )
    os.replace(temporary, path)
    return path


def load_pose_track(path: Path | str) -> PoseTrack:
    """Reads a pose track written by `save_pose_track`.

    Args:
        path: The archive.

    Returns:
        The track.

    Raises:
        PracticeReviewError: If the file is not one.
    """
    import json

    try:
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(bytes(data["meta"]).decode("utf-8"))
            return PoseTrack(
                pts=np.asarray(data["pts"], dtype=float),
                keypoints=np.asarray(data["keypoints"], dtype=np.int16),
                confidence=np.asarray(data["confidence"], dtype=np.uint8),
                model=str(meta["model"]),
                every_frames=int(meta["every_frames"]),
                pose_hz=float(meta["pose_hz"]),
                scope=str(meta["scope"]),
                spans=[tuple(s) for s in meta["spans"]],
                runs=int(meta["runs"]),
                found=int(meta["found"]),
                no_box=int(meta["no_box"]),
                seconds=float(meta["seconds"]),
            )
    except (OSError, ValueError, KeyError) as error:
        raise PracticeReviewError(f"{Path(path).name}: not a skeleton file ({error}).") from error


def track_window(
    session: Mapping,
    pose: PoseTrack | None,
    start: float,
    end: float,
    config: ReviewConfig | None = None,
) -> dict:
    """The ball and the skeleton for one stretch, for drawing.

    Args:
        session: The staged session.
        pose: Its pose track, or None.
        start: First moment, PTS seconds.
        end: Last moment.
        config: Supplies the longest window and its margin.

    Returns:
        {"start", "end", "ball": {"t", "xy" (int pixels), "seen"},
        "pose": {"t", "kp" (34 ints per frame: x0, y0, x1, ...), "c" (17
        percents)}}; each holds what falls in the window widened by the
        margin.

    Raises:
        PracticeReviewError: On a window that is empty, reversed, not a
            number or longer than `max_window_seconds`.
    """
    config = config or ReviewConfig()
    if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
        raise PracticeReviewError("A window needs a start before its end.")
    if end - start > config.max_window_seconds:
        raise PracticeReviewError(
            f"A window may span at most {config.max_window_seconds:.0f} seconds."
        )
    low, high = start - config.window_margin_seconds, end + config.window_margin_seconds
    ball_out = {"t": [], "xy": [], "seen": []}
    ball = (session.get("tracks") or {}).get("ball")
    if ball:
        times = ball["pts"]
        first = bisect.bisect_left(times, low)
        last = bisect.bisect_right(times, high)
        ball_out = {
            "t": [round(float(t), 4) for t in times[first:last]],
            "xy": [[round(v) for v in xy] for xy in ball["xy"][first:last]],
            "seen": [bool(m) for m in ball["measured"][first:last]],
        }
    pose_out = {"t": [], "kp": [], "c": []}
    if pose is not None and len(pose.pts):
        first = int(np.searchsorted(pose.pts, low, side="left"))
        last = int(np.searchsorted(pose.pts, high, side="right"))
        pose_out = {
            "t": [round(float(t), 4) for t in pose.pts[first:last]],
            "kp": pose.keypoints[first:last].reshape(-1, 34).tolist(),
            "c": pose.confidence[first:last].tolist(),
        }
    return {"start": start, "end": end, "ball": ball_out, "pose": pose_out}


__all__ = [
    "PoseTrack",
    "PracticeReviewError",
    "ReviewConfig",
    "build_pose_track",
    "events_from_session",
    "link_walls",
    "load_pose_track",
    "pose_spans",
    "review_document",
    "save_pose_track",
    "stats_at",
    "stroke_group",
    "track_window",
    "wall_plane",
]
