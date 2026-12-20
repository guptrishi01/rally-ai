"""The versioned raw data export: one match as JSON and as CSV tables.

What a reader of the export must never have to guess, it states:

* **schema** - `SCHEMA_NAME` / `SCHEMA_VERSION`, with a JSON Schema file
  (`raw_export.schema.json`, generated from the table specs below by
  `json_schema()`, so the file and the code cannot drift).
* **units** - metres, seconds, mph with a km/h column alongside.
* **coordinate frame** - the tracker's court plane: origin at the near
  baseline's centre mark, +x to the camera's right, +y away from it.
* **clock** - which clock every time is on (the video's own presentation
  timestamps for a tracked match; SwingVision's Video Time for an import)
  and the offset to the video file where one is known.
* **provenance per value** - every shot field carries `value`,
  `provenance` (measured / interpolated / inferred / user_entered),
  `confidence` and `source`. A field nobody measured has provenance None,
  never a made-up tag.
* **reviewer corrections per shot** - a tracked match exports its shots
  as review and reconstruction see them, with every correction applied
  (`swingvision_import.corrections`): a value a person changed is tagged
  `user_entered`, the tracker's own value travels beside it in
  `original`, and `correction` says tracker / edited / added. A deleted
  shot is left out, as it is everywhere else.
* **review status per point** - confirmed by a person, by footage,
  finalized, auto-accepted, unconfirmed, suggestion or unknown. A point with
  no staged winner exports `tracked_player_won = null`; a tracker suggestion
  travels in its own `suggested_tracked_player_won` column, never as the
  value.
* **speed definition** - an average over the flight from contact to first
  bounce across the court plane, not a radar speed.

Five tables - shots, points, games, sets, events - appear as lists in the
JSON document and as one CSV file each, plus `metadata.json` holding
everything else. `read_csv_bundle` rebuilds the JSON document from the CSV
files exactly (`tests/outputs/test_raw_export.py` round-trips it).

Nothing here writes to SQL or to the staged JSON.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import sqlite3
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from swingvision_import import corrections
from swingvision_import.records import MatchRecord, PointRecord, SetRecord
from swingvision_import.review import load_pending, pending_path_for_match

from . import match_view
from .artifacts import TrackerArtifacts, load_artifacts, match_bounce, work_folder_of

logger = logging.getLogger(__name__)

SCHEMA_NAME = "rally-ai/raw-export"
# 1.1.0: a tracked match's shots are the reviewer-corrected shots, each
# with a `correction` status and the tracker's `original` values beside any
# value a person changed (tagged user_entered).
# 1.2.0: a game's winner follows one rule everywhere - what its points give
# when they finish it by the rules, otherwise the reviewer's decision
# (games' winner_basis "points" / "decision" / "unfinished"; a game neither
# settles has no winner, where 1.1.0 took its last point's).
SCHEMA_VERSION = "1.2.0"
MPH_TO_KMH = 1.609344
SCHEMA_PATH = Path(__file__).with_name("raw_export.schema.json")
TABLES = ("shots", "points", "games", "sets", "events")

PROVENANCES = ("measured", "interpolated", "inferred", "user_entered")


# --------------------------------------------------------------------------
# Table specs: one source of truth for the JSON rows, the CSV columns and
# the JSON Schema.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Column:
    """One column of an exported table.

    Attributes:
        name: The column's name.
        kind: "str", "int", "float", "bool" or "json" (a list or object,
            JSON-encoded in a CSV cell).
        tagged: Whether the value carries provenance - in JSON an object
            {value, provenance, confidence, source}; in CSV four columns
            `name`, `name_provenance`, `name_confidence`, `name_source`.
        description: What it holds, for the schema.
    """

    name: str
    kind: str
    tagged: bool = False
    description: str = ""


def _c(name: str, kind: str, description: str = "", tagged: bool = False) -> Column:
    """Shorthand for a column."""
    return Column(name, kind, tagged, description)


SPECS: dict[str, tuple[Column, ...]] = {
    "shots": (
        _c(
            "shot_id",
            "str",
            "a<attempt>s<shot>: the serve attempt and the tracker's own shot number; "
            "a<attempt>u<n> for a shot a reviewer added",
        ),
        _c("point_id", "str", "The staged point this shot belongs to; null between points"),
        _c("role", "str", "rally / fault (a folded first-serve fault) / between_points"),
        _c("attempt", "int", "Serve-attempt number (SwingVision's Point counter)"),
        _c("attempt_kind", "str", "served / serve_unseen / excluded, for tracked matches"),
        _c("shot_number", "int", "1-based shot number within the attempt, after corrections"),
        _c("correction", "str", "tracker / edited / added (a reviewer's change); null if none"),
        _c(
            "original",
            "json",
            "For an edited shot, the tracker's own values of the fields a person changed",
        ),
        _c("player", "str", "Hitter's display name", tagged=True),
        _c("shot_type", "str", "first_serve / second_serve / first_return / ...", tagged=True),
        _c("stroke", "str", "Serve / Forehand / Backhand / Volley / Overhead / Unclear", True),
        _c("result", "str", "In / Out / Net; null when the landing was not seen", tagged=True),
        _c("video_time", "float", "Hit time, seconds on the export's clock", tagged=True),
        _c("hit_side", "str", "Hitter's end: near / far", tagged=True),
        _c("hit_zone", "str", "deuce / ad / deuce_alley / ad_alley / center_line", tagged=True),
        _c("hit_x", "float", "Hitter's feet, metres (court frame)", tagged=True),
        _c("hit_y", "float", "Hitter's feet, metres (court frame)", tagged=True),
        _c("bounce_x", "float", "First bounce, metres (court frame)", tagged=True),
        _c("bounce_y", "float", "First bounce, metres (court frame)", tagged=True),
        _c("speed_mph", "float", "Average trajectory speed (see speed_definition)", True),
        _c("speed_kmh", "float", "speed_mph * 1.609344, same provenance", tagged=True),
        _c("direction", "str", "cross court / down the line / ...", tagged=True),
        _c("spin", "str", "Not attempted by the tracker: always null", tagged=True),
        _c("time_uncertainty_s", "float", "How far off the hit time may be, seconds"),
        _c("confidence", "float", "The hit's own confidence, 0 to 1"),
        _c("tracked", "bool", "Hit seen or bridged with confidence (not inferred)"),
        _c("guesses", "json", "Fields whose value is a guess from context"),
        _c("notes", "json", "Why each guess was made"),
    ),
    "points": (
        _c("point_id", "str", "s<set>g<game>p<point>"),
        _c("set_number", "int"),
        _c("game_number", "int"),
        _c("point_number", "int", "1-based within the game"),
        _c("source_point_number", "int", "The deciding serve attempt's number"),
        _c("is_tiebreak_game", "bool"),
        _c("start_s", "float", "First hit (the folded fault's, if any), export clock"),
        _c("rally_start_s", "float", "The deciding attempt's first hit"),
        _c("end_s", "float", "Last hit"),
        _c("rally_length", "int", "Shots in the deciding attempt"),
        _c("server", "str", "tracked_player / opponent"),
        _c("is_serving", "bool", "Whether the tracked player served"),
        _c("tracked_player_won", "bool", "Null when no winner is staged - never a guess"),
        _c("winner_review_status", "str", "See review_status_vocabulary"),
        _c("winner_basis", "str", "How the tracker came by it: seen / rules / ..."),
        _c("suggested_tracked_player_won", "bool", "A suggestion only, never the value"),
        _c("suggestion_reason", "str"),
        _c("point_end_type", "str", "Null exactly when tracked_player_won is null"),
        _c("ai_suggested_point_end_type", "str", "Claude's opt-in suggestion; not the value"),
        _c("first_serve_in", "bool"),
        _c("second_serve_in", "bool"),
        _c("net_approach", "bool", "Unreviewed unless winner_review_status is confirmed_*"),
        _c("needs_review", "bool"),
        _c("confirmed_by", "str", "human / footage / null"),
        _c("footage_verdict", "str", "agrees / disagrees / inconclusive / null"),
        _c("games_tracked_player_before", "int", "Games won earlier in the set"),
        _c("games_opponent_before", "int"),
        _c("games_unknown_before", "int", "Earlier games in the set with no known winner"),
        _c("points_tracked_player_before", "int", "Points won earlier in the game"),
        _c("points_opponent_before", "int"),
        _c("points_unknown_before", "int", "Earlier points in the game with no winner"),
        _c("game_score_before", "str", "e.g. 30-15, tracked player first; null if unknown"),
        _c("break_point", "bool", "Receiver one point from the game; null if unknown"),
        _c("notes", "str"),
    ),
    "games": (
        _c("set_number", "int"),
        _c("game_number", "int"),
        _c("is_tiebreak", "bool"),
        _c("server", "str", "tracked_player / opponent"),
        _c("points", "int", "Points staged in the game"),
        _c("points_without_winner", "int"),
        _c("winner", "str", "tracked_player / opponent / null"),
        _c("winner_basis", "str", "points (they finish it by the rules) / decision / unfinished"),
        _c(
            "winner_review_status",
            "str",
            "The last point's status; confirmed_human for a reviewer's decision; or unknown",
        ),
    ),
    "sets": (
        _c("set_number", "int"),
        _c("games_won", "int", "By the tracked player"),
        _c("games_lost", "int"),
        _c("is_tiebreak_set", "bool"),
        _c("score_source", "str", "entered / tally / database / export"),
        _c("complete", "bool"),
        _c("unknown_games", "int", "Games whose winner is not known"),
    ),
    "events": (
        _c("event_id", "str"),
        _c("kind", "str", "hit / bounce / net / point_start / point_end"),
        _c("t", "float", "When, export clock; null when not kept", tagged=True),
        _c("x_m", "float", "Court frame, metres", tagged=True),
        _c("y_m", "float", "Court frame, metres", tagged=True),
        _c("image_x", "float", "Pixels, from the tracker's checkpoints"),
        _c("image_y", "float", "Pixels"),
        _c("shot_id", "str"),
        _c("point_id", "str"),
        _c("confidence", "float"),
        _c("note", "str"),
    ),
}


def csv_columns(table: str) -> list[str]:
    """A table's CSV header.

    Args:
        table: One of `TABLES`.

    Returns:
        Column names, a tagged column expanded to its four.
    """
    names = []
    for column in SPECS[table]:
        names.append(column.name)
        if column.tagged:
            names += [f"{column.name}_{part}" for part in ("provenance", "confidence", "source")]
    return names


def tagged(
    value: object,
    provenance: str | None = None,
    confidence: float | None = None,
    source: str | None = None,
) -> dict:
    """A value with how it was obtained.

    Args:
        value: The value, or None.
        provenance: One of `PROVENANCES`, or None when not stated.
        confidence: 0 to 1, or None.
        source: What produced it, or None.

    Returns:
        {"value", "provenance", "confidence", "source"}.
    """
    return {"value": value, "provenance": provenance, "confidence": confidence, "source": source}


# --------------------------------------------------------------------------
# Header blocks
# --------------------------------------------------------------------------


def coordinate_frame(tracking: Mapping | None) -> dict:
    """The court frame every x / y is in.

    Args:
        tracking: The match-level tracking block, for the image size and
            homography; None for a non-tracked match.

    Returns:
        The frame's description.
    """
    calibration = (tracking or {}).get("calibration") or {}
    size = calibration.get("image_size")
    return {
        "name": "court-plane",
        "origin": "the centre mark of the near baseline (the baseline nearest the camera)",
        "x_axis": "+x along the baseline, toward the camera's right",
        "y_axis": "+y along the court, away from the camera (far baseline at y = 23.77)",
        "z_axis": None,
        "height": "not estimated: every position is on the court plane",
        "court_length_m": 23.77,
        "singles_width_m": 8.23,
        "doubles_width_m": 10.97,
        "net_y_m": 23.77 / 2,
        "matches": "SwingVision's Bounce/Hit frame, compared on one real export",
        "image": {
            "origin": "top-left pixel",
            "units": "px",
            "width": size[0] if size else None,
            "height": size[1] if size else None,
        },
        "homography_court_to_image": calibration.get("homography"),
    }


SPEED_DEFINITION_TRACKER = {
    "method": "average_trajectory_speed",
    "is_radar_speed": False,
    "interval": "from the contact (the hitter's feet at the hit) to the shot's first bounce",
    "distance": "straight line across the court plane between those two points; height ignored",
    "formula": "speed_mph = distance_m / (t_bounce - t_hit) * 2.236936",
    "units": "mph; speed_kmh = speed_mph * 1.609344",
    "not_reported_when": (
        "no bounce was seen, the interval is under 0.1 s, or the result is above 160 mph"
    ),
    "comparison": (
        "Lower than a radar gun's figure, which is the peak speed just off the racket. Compare "
        "it only with other average-trajectory speeds."
    ),
}

SPEED_DEFINITION_SWINGVISION = {
    "method": "swingvision_estimate",
    "is_radar_speed": False,
    "interval": "not published by SwingVision",
    "distance": "not published",
    "formula": None,
    "units": "mph; speed_kmh = speed_mph * 1.609344",
    "not_reported_when": "not published",
    "comparison": "SwingVision's own estimator; do not mix with the tracker's average speeds.",
}


def clock_block(record: MatchRecord) -> dict:
    """Which clock every time in the export is on.

    Args:
        record: The match.

    Returns:
        The clock's description.
    """
    tracking = record.tracking or {}
    if tracking:
        video = tracking.get("video") or {}
        clock = tracking.get("clock") or {}
        return {
            "kind": "video_pts",
            "description": (
                "Seconds on the recording's own presentation timestamps (PTS), as ffmpeg reports "
                "them with -copyts - not seconds since the first frame, and not a wall clock."
            ),
            "offset_seconds": float(clock.get("offset_seconds", 0.0)),
            "offset_meaning": "add to a time here to get the same moment on the video's PTS",
            "video": {
                key: video.get(key)
                for key in (
                    "name",
                    "checksum",
                    "width",
                    "height",
                    "nominal_fps",
                    "duration",
                    "start_time",
                    "frame_count",
                    "is_vfr",
                )
            },
            "note": clock.get("note"),
        }
    if record.sets and any(p.source_point_number for s in record.sets for p in s.points):
        return {
            "kind": "swingvision_video_time",
            "description": (
                "SwingVision's Video Time: seconds into the full recording as SwingVision "
                "indexes it (Settings start plus this equals the shot's wall clock)."
            ),
            "offset_seconds": None,
            "offset_meaning": "unknown: measure it per recording before cutting video",
            "video": None,
            "note": (
                "On one real recording the video file ran 1.99 s behind this clock; it is not "
                "safe to assume zero."
            ),
        }
    return {
        "kind": "none",
        "description": "No per-shot times are available for this match.",
        "offset_seconds": None,
        "offset_meaning": None,
        "video": None,
        "note": None,
    }


# --------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------

_TRACE_FIELDS = {
    "player": "player",
    "shot_type": "shot_type",
    "stroke": "stroke",
    "result": "result",
    "video_time": "video_time",
    "hit_side": "hit_side",
    "hit_zone": "hit_zone",
    "speed_mph": "speed_mph",
    "direction": "direction",
}


def _from_trace(fields: Mapping, name: str, value: object) -> dict:
    """A row's value tagged with the trace's provenance for that field."""
    entry = fields.get(name) or {}
    if value is None:
        return tagged(None)
    return tagged(value, entry.get("provenance"), entry.get("confidence"), entry.get("source"))


def _xy(fields: Mapping, name: str, x: object, y: object) -> tuple[dict, dict]:
    """A position's two coordinates, both tagged as the trace's pair."""
    return _from_trace(fields, name, x), _from_trace(fields, name, y)


REVIEWER_SOURCE = "reviewer-correction"


def _current_shots(tracking: Mapping) -> list[corrections.CurrentShot]:
    """The tracker's shots as review sees them, every correction applied.

    With no correction the tracker's rows come back untouched, in their
    own order and numbering.
    """
    if not (tracking.get("corrections") or {}).get("shots"):
        return [
            corrections.CurrentShot(
                corrections.shot_id(row["point_number"], row["shot_number"]),
                dict(row),
                "tracker",
                dict(row),
            )
            for row in tracking.get("shots") or ()
        ]
    return corrections.current_shots(tracking)


def _shot_rows_tracker(record: MatchRecord, views: Sequence[match_view.PointView]) -> list[dict]:
    """One row per tracker shot as corrected, provenance from its trace or the reviewer.

    A value a person changed (or every value of a shot a person added) is
    tagged `user_entered` with source `reviewer-correction`; the tracker's
    own value for each changed field is kept in `original`. Shots a person
    deleted are left out, exactly as review and reconstruction leave them
    out.
    """
    tracking = record.tracking or {}
    blocks = match_view.attempt_blocks(record)
    traces: dict[tuple[int, int], Mapping] = {}
    for number, block in blocks.items():
        for trace in block.get("shots") or ():
            traces[(number, int(trace["shot_number"]))] = trace
    owner = match_view.attempt_owner(views)
    rows = []
    for shot in _current_shots(tracking):
        raw = shot.row
        attempt = int(raw["point_number"])
        shot_number = int(raw["shot_number"])
        if shot.original is not None:
            own_number = int(shot.original["shot_number"])
            ident = f"a{attempt}s{own_number}"
            trace = traces.get((attempt, own_number)) or {}
        else:
            ident = f"a{attempt}u{shot.id.rsplit('a', 1)[-1]}"
            trace = {}
        fields = trace.get("fields") or {}
        changed = set(shot.changed) if shot.status == "edited" else set()

        def value_of(column: str, name: str, value: object) -> dict:
            """A field tagged by the reviewer when they set it, else by the trace."""
            if shot.status == "added" or column in changed:
                if value is None:
                    return tagged(None)
                return tagged(value, "user_entered", None, REVIEWER_SOURCE)
            return _from_trace(fields, name, value)

        point, role = owner.get(attempt, (None, "between_points"))
        row: dict = {
            "shot_id": ident,
            "point_id": point,
            "role": role,
            "attempt": attempt,
            "attempt_kind": (blocks.get(attempt) or {}).get("kind"),
            "shot_number": shot_number,
            "correction": shot.status,
            "original": (
                {name: shot.original.get(name) for name in shot.changed}
                if changed and shot.original is not None
                else None
            ),
        }
        for column, name in _TRACE_FIELDS.items():
            row[column] = value_of(column, name, raw.get(column))
        row["hit_x"], row["hit_y"] = _xy(fields, "hit_xy", raw.get("hit_x"), raw.get("hit_y"))
        row["bounce_x"], row["bounce_y"] = _xy(
            fields, "bounce_xy", raw.get("bounce_x"), raw.get("bounce_y")
        )
        speed = row["speed_mph"]
        row["speed_kmh"] = (
            dict(speed, value=speed["value"] * MPH_TO_KMH)
            if speed["value"] is not None
            else tagged(None)
        )
        row["spin"] = tagged(None, source="not attempted")
        row["time_uncertainty_s"] = trace.get("time_uncertainty")
        row["confidence"] = trace.get("confidence")
        row["tracked"] = trace.get("tracked")
        row["guesses"] = list(trace.get("guesses") or [])
        row["notes"] = list(trace.get("notes") or [])
        rows.append(row)
    return rows


def _shot_rows_swingvision(
    shots_by_point: Mapping[int, Sequence], views: Sequence[match_view.PointView]
) -> list[dict]:
    """One row per SwingVision shot; the export states no provenance."""
    owner = {
        view.point.source_point_number: view.point_id
        for view in views
        if view.point.source_point_number is not None
    }
    rows = []
    source = "swingvision-export"
    for attempt in sorted(shots_by_point):
        for shot in shots_by_point[attempt]:
            speed = shot.speed_mph

            def plain(value: object) -> dict:
                """A SwingVision value: its source named, provenance unstated."""
                return tagged(value, None, None, source if value is not None else None)

            point = owner.get(attempt)
            rows.append(
                {
                    "shot_id": f"a{attempt}s{shot.shot_number}",
                    "point_id": point,
                    "role": "rally" if point else "between_points",
                    "attempt": int(attempt),
                    "attempt_kind": None,
                    "shot_number": int(shot.shot_number),
                    "correction": None,
                    "original": None,
                    "player": plain(shot.player),
                    "shot_type": plain(shot.shot_type),
                    "stroke": plain(shot.stroke),
                    "result": plain(shot.result),
                    "video_time": plain(shot.video_time),
                    "hit_side": plain(shot.hit_side),
                    "hit_zone": plain(shot.hit_zone),
                    "hit_x": plain(shot.hit_x),
                    "hit_y": plain(shot.hit_y),
                    "bounce_x": plain(shot.bounce_x),
                    "bounce_y": plain(shot.bounce_y),
                    "speed_mph": plain(speed),
                    "speed_kmh": plain(None if speed is None else speed * MPH_TO_KMH),
                    "direction": plain(shot.direction),
                    "spin": plain(shot.spin),
                    "time_uncertainty_s": None,
                    "confidence": None,
                    "tracked": None,
                    "guesses": [],
                    "notes": [],
                }
            )
    return rows


def _point_row(view: match_view.PointView) -> dict:
    """One staged point as an export row."""
    point = view.point
    hint = match_view.suggestion(point)
    score = view.score
    game_score = score.game_score_text()
    footage = point.footage_check or {}
    return {
        "point_id": view.point_id,
        "set_number": view.set_number,
        "game_number": point.game_number,
        "point_number": point.point_number,
        "source_point_number": point.source_point_number,
        "is_tiebreak_game": point.is_tiebreak_game,
        "start_s": view.start,
        "rally_start_s": view.rally_start,
        "end_s": view.end,
        "rally_length": view.rally_length,
        "server": match_view.HOST if point.is_serving else match_view.GUEST,
        "is_serving": point.is_serving,
        "tracked_player_won": point.point_won,
        "winner_review_status": view.status,
        "winner_basis": match_view.winner_basis(point),
        "suggested_tracked_player_won": hint["tracked_player_won"] if hint else None,
        "suggestion_reason": (hint["reason"] or None) if hint else None,
        "point_end_type": point.point_end_type,
        "ai_suggested_point_end_type": point.ai_suggested_point_end_type,
        "first_serve_in": point.first_serve_in,
        "second_serve_in": point.second_serve_in,
        "net_approach": point.net_approach,
        "needs_review": point.needs_review,
        "confirmed_by": point.confirmed_by,
        "footage_verdict": footage.get("verdict"),
        "games_tracked_player_before": score.games_host,
        "games_opponent_before": score.games_guest,
        "games_unknown_before": score.games_unknown,
        "points_tracked_player_before": score.points_host,
        "points_opponent_before": score.points_guest,
        "points_unknown_before": score.points_unknown,
        "game_score_before": f"{game_score[0]}-{game_score[1]}" if game_score else None,
        "break_point": score.break_point(),
        "notes": point.notes or None,
    }


def _game_rows(record: MatchRecord, views: Sequence[match_view.PointView]) -> list[dict]:
    """One row per game, its winner by the one rule and how it is known.

    See `match_view.game_winners`: the points when they finish the game by
    the rules, else the reviewer's decision, else no winner.
    """
    winners = match_view.game_winners(record)
    games: dict[tuple[int, int], list[match_view.PointView]] = {}
    for view in views:
        games.setdefault((view.set_number, view.point.game_number), []).append(view)
    rows = []
    for (set_number, game), members in games.items():
        winner, basis = winners.get((set_number, game), (None, "unfinished"))
        if winner is None:
            status = match_view.UNKNOWN
        elif basis == "decision" and members[-1].status != match_view.FINALIZED:
            status = match_view.CONFIRMED_HUMAN
        else:
            status = members[-1].status
        rows.append(
            {
                "set_number": set_number,
                "game_number": game,
                "is_tiebreak": members[0].point.is_tiebreak_game,
                "server": match_view.HOST if members[0].point.is_serving else match_view.GUEST,
                "points": len(members),
                "points_without_winner": sum(1 for m in members if m.point.point_won is None),
                "winner": None
                if winner is None
                else (match_view.HOST if winner else match_view.GUEST),
                "winner_basis": basis,
                "winner_review_status": status,
            }
        )
    return rows


def _set_rows(record: MatchRecord, finalized: bool, games: Sequence[dict]) -> list[dict]:
    """One row per set, with where its score came from.

    Staged, a tracked set's source, completeness and unknown games are the
    tracker's score block's. Finalized, the tally is the database's: a set
    whose score the user entered is labelled "entered" (the Games & sets
    gate held its games to that score unless the reviewer kept the set as
    counted), any other was recounted at finalize ("database"). Its
    unknown games are then counted again from this
    export's own games rows, since review has settled points the staging
    block could not; `complete` (whether the set's end is known) is about
    where the set's games stop, which review does not change, so it is kept.

    Args:
        record: The match.
        finalized: Whether `record` came from the finalized database.
        games: This export's games rows (`_game_rows`).

    Returns:
        The rows.
    """
    score = {
        entry.get("set_number"): entry
        for entry in ((record.tracking or {}).get("score") or {}).get("sets") or ()
    }
    rows = []
    for set_record in record.sets:
        entry = score.get(set_record.set_number) or {}
        unknown = entry.get("unknown_games")
        if finalized:
            source = "entered" if entry.get("source") == "entered" else "database"
            unknown = sum(
                1
                for game in games
                if game["set_number"] == set_record.set_number and game["winner"] is None
            )
        elif entry:
            source = entry.get("source") or "tally"
        else:
            source = "export"
        rows.append(
            {
                "set_number": set_record.set_number,
                "games_won": set_record.games_won,
                "games_lost": set_record.games_lost,
                "is_tiebreak_set": set_record.is_tiebreak_set,
                "score_source": source,
                "complete": entry.get("complete"),
                "unknown_games": unknown,
            }
        )
    return rows


def _event_rows(
    shots: Sequence[dict],
    views: Sequence[match_view.PointView],
    artifacts: TrackerArtifacts | None,
) -> list[dict]:
    """Hits, bounces, nets and point boundaries, in time order where known."""
    events = []
    by_attempt: dict[int, list[dict]] = {}
    for shot in shots:
        by_attempt.setdefault(shot["attempt"], []).append(shot)
    bounces = artifacts.bounces if artifacts else ()
    for attempt, members in by_attempt.items():
        for index, shot in enumerate(members):
            time = shot["video_time"]
            events.append(
                {
                    "event_id": f"hit-{shot['shot_id']}",
                    "kind": "hit",
                    "t": time,
                    "x_m": shot["hit_x"],
                    "y_m": shot["hit_y"],
                    "image_x": None,
                    "image_y": None,
                    "shot_id": shot["shot_id"],
                    "point_id": shot["point_id"],
                    "confidence": shot["confidence"],
                    "note": None,
                }
            )
            if shot["bounce_x"]["value"] is None:
                continue
            following = (
                members[index + 1]["video_time"]["value"] if index + 1 < len(members) else None
            )
            mark = (
                match_bounce(
                    time["value"],
                    following,
                    (shot["bounce_x"]["value"], shot["bounce_y"]["value"]),
                    bounces,
                )
                if time["value"] is not None
                else None
            )
            if mark is not None:
                when = tagged(mark.pts, mark.provenance, mark.confidence, "tracker-checkpoint")
                note = None
            else:
                when = tagged(None)
                note = (
                    "bounce time not kept in the staged match"
                    if artifacts is None
                    else "no tracker bounce event matched this position"
                )
            events.append(
                {
                    "event_id": f"bounce-{shot['shot_id']}",
                    "kind": "bounce",
                    "t": when,
                    "x_m": shot["bounce_x"],
                    "y_m": shot["bounce_y"],
                    "image_x": mark.image_xy[0] if mark and mark.image_xy else None,
                    "image_y": mark.image_xy[1] if mark and mark.image_xy else None,
                    "shot_id": shot["shot_id"],
                    "point_id": shot["point_id"],
                    "confidence": mark.confidence if mark else None,
                    "note": note,
                }
            )
    for view in views:
        for kind, moment in (("point_start", view.start), ("point_end", view.end)):
            if moment is None:
                continue
            events.append(
                {
                    "event_id": f"{kind}-{view.point_id}",
                    "kind": kind,
                    "t": tagged(moment, "inferred", None, "first/last hit of the point"),
                    "x_m": tagged(None),
                    "y_m": tagged(None),
                    "image_x": None,
                    "image_y": None,
                    "shot_id": None,
                    "point_id": view.point_id,
                    "confidence": None,
                    "note": None,
                }
            )
    if artifacts is not None:
        spans = [(v.start, v.end, v.point_id) for v in views if v.start is not None]
        for net in artifacts.nets:
            owner = next((p for s, e, p in spans if s <= net.pts <= e + 3.0), None)
            events.append(
                {
                    "event_id": f"net-{net.pts:.3f}",
                    "kind": "net",
                    "t": tagged(net.pts, net.provenance, net.confidence, "tracker-checkpoint"),
                    "x_m": tagged(None),
                    "y_m": tagged(None),
                    "image_x": net.image_xy[0] if net.image_xy else None,
                    "image_y": net.image_xy[1] if net.image_xy else None,
                    "shot_id": None,
                    "point_id": owner,
                    "confidence": net.confidence,
                    "note": None,
                }
            )

    def order(event: dict) -> tuple:
        """Time order, events with no time last."""
        moment = event["t"]["value"]
        return (moment is None, moment if moment is not None else 0.0, event["event_id"])

    events.sort(key=order)
    return events


# --------------------------------------------------------------------------
# The document
# --------------------------------------------------------------------------


def build_export(
    record: MatchRecord,
    *,
    finalized: bool = False,
    match_id: int | None = None,
    artifacts: TrackerArtifacts | None = None,
    swingvision_shots: Mapping[int, Sequence] | None = None,
    generated_at: str | None = None,
    extra_notes: Sequence[str] = (),
) -> dict:
    """Builds the export document for one match.

    Args:
        record: The match - staged, or read back from the database (see
            `record_from_database`).
        finalized: Whether `record` came from the finalized database.
        match_id: Its database id, when finalized.
        artifacts: Tracker checkpoint events for the whole match, when the
            work folder is available - they supply bounce and net times.
        swingvision_shots: For a match imported from a SwingVision export,
            its shots by attempt number (`pipeline.shots_by_point`).
        generated_at: ISO timestamp to stamp; now when omitted.
        extra_notes: More notes to carry (e.g. how a staged match was
            joined to a finalized one).

    Returns:
        The JSON-ready document.
    """
    views = match_view.build_views(record, finalized=finalized)
    tracking = record.tracking or {}
    if tracking:
        shots = _shot_rows_tracker(record, views)
        producer = tracking.get("producer") or "independent-tracker"
        speed = SPEED_DEFINITION_TRACKER
    elif swingvision_shots:
        shots = _shot_rows_swingvision(swingvision_shots, views)
        producer = "swingvision-export"
        speed = SPEED_DEFINITION_SWINGVISION
    else:
        shots = []
        producer = "database" if finalized else "swingvision-export"
        speed = SPEED_DEFINITION_SWINGVISION
    statuses = {key: 0 for key in match_view.REVIEW_STATUSES}
    for view in views:
        statuses[view.status] += 1
    notes = list(extra_notes)
    no_winner = statuses[match_view.SUGGESTION] + statuses[match_view.UNKNOWN]
    if no_winner:
        notes.append(
            f"{no_winner} of {len(views)} points have no staged winner "
            f"({statuses[match_view.SUGGESTION]} with a suggestion, "
            f"{statuses[match_view.UNKNOWN]} unknown): tracked_player_won is null for them."
        )
    if tracking and artifacts is None:
        notes.append(
            "Bounce and net times were not recovered (the tracker's work folder was not "
            "available); bounce events have t = null."
        )
    if not shots:
        notes.append("No shot-level data is available for this match.")
    games = _game_rows(record, views)
    document = {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "kind": "finalized" if finalized else "staged",
            "producer": producer,
            "match_id": match_id,
            "pending_name": record.pending_name,
            "models": (tracking.get("summary") or {}).get("models"),
            "events_from_checkpoints": artifacts is not None,
        },
        "units": {
            "distance": "m",
            "speed": "mph",
            "speed_alternative": {"column": "speed_kmh", "unit": "km/h", "factor": MPH_TO_KMH},
            "time": "s",
            "confidence": "0 to 1",
        },
        "coordinate_frame": coordinate_frame(tracking or None),
        "clock": clock_block(record),
        "speed_definition": speed,
        "provenance_vocabulary": {
            "measured": "Read off the pixels by a detector that was confident.",
            "interpolated": "Bridged across a short gap between measured values.",
            "inferred": "Concluded from rules or context, not observed.",
            "user_entered": "Typed or clicked by a person during review.",
            "null": "Not stated by the producer (e.g. a SwingVision export), or no value.",
        },
        "review_status_vocabulary": dict(match_view.REVIEW_STATUSES),
        "review_summary": statuses,
        "match": {
            "date": record.date,
            "opponent": record.opponent,
            "result": record.result,
            "match_type": record.match_type,
            "location": record.location,
            "tracked_player": match_view.host_name(record),
            "opponent_name": match_view.guest_name(record),
        },
        "notes": notes,
        "import_notes": list(record.import_notes or []),
        "shots": shots,
        "points": [_point_row(view) for view in views],
        "games": games,
        "sets": _set_rows(record, finalized, games),
        "events": _event_rows(shots, views, artifacts),
    }
    return json.loads(json.dumps(document))


# --------------------------------------------------------------------------
# The database path
# --------------------------------------------------------------------------


def record_from_database(connection: sqlite3.Connection, match_id: int) -> MatchRecord:
    """Reads a finalized match back into the staged-record shape.

    Args:
        connection: An open connection to the app's database.
        match_id: The match.

    Returns:
        A `MatchRecord` with its sets and points, in play order.

    Raises:
        ValueError: If there is no such match.
    """
    row = connection.execute(
        "SELECT date, opponent, result, match_type, location, energy_rating, mental_rating, "
        "pros, cons, notes, ad_scoring FROM match WHERE match_id = ?",
        (match_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"No match with id {match_id}.")
    record = MatchRecord(
        date=row[0],
        opponent=row[1],
        result=row[2],
        match_type=row[3],
        location=row[4],
        energy_rating=row[5],
        mental_rating=row[6],
        pros=row[7],
        cons=row[8],
        notes=row[9],
        ad_scoring=bool(row[10]),
    )
    sets = connection.execute(
        'SELECT set_id, set_number, games_won, games_lost, is_tiebreak_set FROM "set" '
        "WHERE match_id = ? ORDER BY set_number",
        (match_id,),
    ).fetchall()
    for set_id, number, won, lost, tiebreak in sets:
        points = connection.execute(
            "SELECT game_number, point_number, is_serving, point_won, point_end_type, "
            "first_serve_in, second_serve_in, net_approach, is_tiebreak_game, notes "
            "FROM point WHERE set_id = ? ORDER BY game_number, point_number, point_id",
            (set_id,),
        ).fetchall()
        record.sets.append(
            SetRecord(
                set_number=number,
                games_won=won,
                games_lost=lost,
                is_tiebreak_set=bool(tiebreak),
                points=[
                    PointRecord(
                        game_number=p[0],
                        point_number=p[1],
                        is_serving=bool(p[2]),
                        point_won=bool(p[3]),
                        point_end_type=p[4],
                        first_serve_in=None if p[5] is None else bool(p[5]),
                        second_serve_in=None if p[6] is None else bool(p[6]),
                        net_approach=bool(p[7]),
                        is_tiebreak_game=bool(p[8]),
                        notes=p[9],
                    )
                    for p in points
                ],
            )
        )
    return record


def merge_staged(database: MatchRecord, staged: MatchRecord | None) -> tuple[MatchRecord, str]:
    """Adds the staged match's shot data to a finalized match, when they agree.

    The database is the truth for every point; the staged JSON contributes
    only what SQL never stored - the tracking blocks, how each point was
    confirmed, its source attempt. They are joined point by point, and only
    when both list the same points in the same order with the same outcome.

    Args:
        database: The finalized match.
        staged: Its staged JSON, if one was found.

    Returns:
        (record, note): the database record, enriched where the two agree,
        and one sentence on what was joined.
    """
    if staged is None:
        return database, "No staged JSON was found for this match: points only, no shots."
    db_points = [(s.set_number, p) for s in database.sets for p in s.points]
    staged_points = [(s.set_number, p) for s in staged.sets for p in s.points]
    same = len(db_points) == len(staged_points) and all(
        (a[0], a[1].game_number, a[1].point_number, a[1].point_won, a[1].point_end_type)
        == (b[0], b[1].game_number, b[1].point_number, b[1].point_won, b[1].point_end_type)
        for a, b in zip(db_points, staged_points)
    )
    if not same:
        return database, (
            "A staged JSON was found but its points differ from the finalized ones; it was not "
            "used, so no shots are included."
        )
    for (_, db_point), (_, staged_point) in zip(db_points, staged_points):
        db_point.tracking = staged_point.tracking
        db_point.confirmed_by = staged_point.confirmed_by
        db_point.footage_check = staged_point.footage_check
        db_point.source_point_number = staged_point.source_point_number
        db_point.ai_suggested_point_end_type = staged_point.ai_suggested_point_end_type
    database.tracking = staged.tracking
    database.pending_name = staged.pending_name
    database.import_notes = list(staged.import_notes or [])
    database.source_file = staged.source_file
    database.source_files = staged.source_files
    database.source_archive = staged.source_archive
    return database, f"Shots joined from the staged match {staged.pending_name}."


def checkpoint_events(record: MatchRecord) -> TrackerArtifacts | None:
    """The tracker's bounce and net events for a whole match, if kept.

    Args:
        record: The match.

    Returns:
        Events only (no per-frame ball path), or None for a match with no
        tracker work folder on disk.
    """
    folder = work_folder_of(record.tracking)
    if folder is None:
        return None
    chunks = ((record.tracking or {}).get("run") or {}).get("chunks")
    return load_artifacts(folder, 0.0, float("inf"), chunks=chunks, include_ball=False)


def _swingvision_shots(record: MatchRecord, pipeline: object | None) -> Mapping | None:
    """A SwingVision import's shots, re-read from its export, if possible."""
    if record.tracking or pipeline is None:
        return None
    try:
        return pipeline.shots_by_point(record)
    except Exception as error:  # noqa: BLE001 - a missing export only loses shots
        logger.warning("Could not re-read the export's shots: %s", error)
        return None


def export_staged(
    json_path: Path, pipeline: object | None = None, use_checkpoints: bool = True
) -> dict:
    """Exports a staged match.

    Args:
        json_path: Its pending JSON.
        pipeline: A `SwingVisionImportPipeline`, to re-read a SwingVision
            import's shots; shots are left out without one.
        use_checkpoints: Recover bounce/net times from the tracker's work
            folder when it exists.

    Returns:
        The export document.
    """
    record = load_pending(json_path)
    events = checkpoint_events(record) if use_checkpoints else None
    return build_export(
        record, artifacts=events, swingvision_shots=_swingvision_shots(record, pipeline)
    )


def export_finalized(
    connection: sqlite3.Connection,
    match_id: int,
    pending_dir: Path | None = None,
    pipeline: object | None = None,
    use_checkpoints: bool = True,
) -> dict:
    """Exports a finalized match, joined to its staged JSON where they agree.

    Args:
        connection: An open connection to the app's database.
        match_id: The match.
        pending_dir: Where staged JSON lives, to find its shots.
        pipeline: As `export_staged`.
        use_checkpoints: As `export_staged`.

    Returns:
        The export document.

    Raises:
        ValueError: If there is no such match.
    """
    database = record_from_database(connection, match_id)
    staged = None
    if pending_dir is not None:
        path = pending_path_for_match(match_id, database.date, database.opponent, pending_dir)
        if path is not None:
            try:
                staged = load_pending(path)
            except (OSError, ValueError) as error:
                logger.warning("Staged JSON %s unreadable: %s", path, error)
    record, note = merge_staged(database, staged)
    events = checkpoint_events(record) if use_checkpoints else None
    return build_export(
        record,
        finalized=True,
        match_id=match_id,
        artifacts=events,
        swingvision_shots=_swingvision_shots(record, pipeline),
        extra_notes=[note],
    )


# --------------------------------------------------------------------------
# CSV
# --------------------------------------------------------------------------


def _cell(value: object, kind: str) -> str:
    """One value as CSV text; None is the empty cell."""
    if value is None:
        return ""
    if kind == "bool":
        return "true" if value else "false"
    if kind == "float":
        return repr(float(value))
    if kind == "json":
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _parse(text: str, kind: str) -> object:
    """One CSV cell back to its value."""
    if text == "":
        return None
    if kind == "bool":
        return text == "true"
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(text)
    if kind == "json":
        return json.loads(text)
    return text


def table_to_csv(table: str, rows: Sequence[Mapping]) -> str:
    """One table as CSV text.

    Args:
        table: One of `TABLES`.
        rows: Its rows, as the JSON document holds them.

    Returns:
        The CSV, header first.
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(csv_columns(table))
    for row in rows:
        cells = []
        for column in SPECS[table]:
            value = row.get(column.name)
            if column.tagged:
                value = value or tagged(None)
                cells += [
                    _cell(value.get("value"), column.kind),
                    _cell(value.get("provenance"), "str"),
                    _cell(value.get("confidence"), "float"),
                    _cell(value.get("source"), "str"),
                ]
            else:
                cells.append(_cell(value, column.kind))
        writer.writerow(cells)
    return buffer.getvalue()


def table_from_csv(table: str, text: str) -> list[dict]:
    """Reads one table back from its CSV text.

    Args:
        table: One of `TABLES`.
        text: The CSV.

    Returns:
        Its rows, shaped as in the JSON document.

    Raises:
        ValueError: If the header is not the table's.
    """
    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if header != csv_columns(table):
        raise ValueError(f"{table}.csv does not have this schema version's columns.")
    rows = []
    for cells in reader:
        values = dict(zip(header, cells))
        row = {}
        for column in SPECS[table]:
            if column.tagged:
                row[column.name] = tagged(
                    _parse(values[column.name], column.kind),
                    _parse(values[f"{column.name}_provenance"], "str"),
                    _parse(values[f"{column.name}_confidence"], "float"),
                    _parse(values[f"{column.name}_source"], "str"),
                )
            else:
                row[column.name] = _parse(values[column.name], column.kind)
        rows.append(row)
    return rows


def metadata(document: Mapping) -> dict:
    """Everything in the document except the tables.

    Args:
        document: The export document.

    Returns:
        The header part, with `tables` naming the CSV files.
    """
    head = {key: value for key, value in document.items() if key not in TABLES}
    head["tables"] = {table: f"{table}.csv" for table in TABLES}
    return head


def csv_bundle(document: Mapping) -> dict[str, str]:
    """The CSV form of a document: five tables plus metadata.json.

    Args:
        document: The export document.

    Returns:
        File name -> text.
    """
    files = {f"{table}.csv": table_to_csv(table, document[table]) for table in TABLES}
    files["metadata.json"] = json.dumps(metadata(document), indent=2, ensure_ascii=False)
    return files


def read_csv_bundle(files: Mapping[str, str]) -> dict:
    """Rebuilds the export document from its CSV form.

    Args:
        files: File name -> text, as `csv_bundle` gives them.

    Returns:
        The document, equal to the one the bundle was made from.

    Raises:
        ValueError: If metadata.json names another schema or version.
    """
    head = json.loads(files["metadata.json"])
    if head.get("schema") != SCHEMA_NAME or head.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("This bundle is not a rally-ai raw export of this schema version.")
    head.pop("tables", None)
    document = dict(head)
    for table in TABLES:
        document[table] = table_from_csv(table, files[f"{table}.csv"])
    order = list(head) + list(TABLES)
    return {key: document[key] for key in order}


def zip_bytes(files: Mapping[str, str]) -> bytes:
    """Packs a bundle into a zip in memory.

    Args:
        files: File name -> text.

    Returns:
        The zip's bytes.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def write_export(document: Mapping, folder: Path, stem: str) -> dict[str, Path]:
    """Writes a document as JSON, CSV files and a CSV zip into a folder.

    Args:
        document: The export document.
        folder: Where to write (created if missing).
        stem: Base name, e.g. "2026-08-21_Opponent".

    Returns:
        "json" / "csv_dir" / "csv_zip" -> the paths written.
    """
    folder.mkdir(parents=True, exist_ok=True)
    json_path = folder / f"{stem}.export.json"
    json_path.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_dir = folder / f"{stem}.export_csv"
    csv_dir.mkdir(exist_ok=True)
    files = csv_bundle(document)
    for name, text in files.items():
        (csv_dir / name).write_text(text, encoding="utf-8", newline="")
    zip_path = folder / f"{stem}.export_csv.zip"
    zip_path.write_bytes(zip_bytes(files))
    return {"json": json_path, "csv_dir": csv_dir, "csv_zip": zip_path}


# --------------------------------------------------------------------------
# JSON Schema
# --------------------------------------------------------------------------

_JSON_TYPES = {
    "str": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
}


def _value_schema(column: Column) -> dict:
    """The schema for one column's value (nullable)."""
    if column.kind == "json":
        return {"type": ["array", "object", "null"]}
    return {"type": [_JSON_TYPES[column.kind], "null"]}


def json_schema() -> dict:
    """The export's JSON Schema (draft 2020-12), from the table specs.

    Returns:
        The schema; `raw_export.schema.json` is this, written out.
    """
    tagged_def = {
        "type": "object",
        "required": ["value", "provenance", "confidence", "source"],
        "additionalProperties": False,
        "properties": {
            "value": {},
            "provenance": {"enum": list(PROVENANCES) + [None]},
            "confidence": {"type": ["number", "null"]},
            "source": {"type": ["string", "null"]},
        },
    }
    defs: dict = {"tagged": tagged_def}
    for table, columns in SPECS.items():
        properties = {}
        for column in columns:
            if column.tagged:
                properties[column.name] = {
                    "allOf": [
                        {"$ref": "#/$defs/tagged"},
                        {"properties": {"value": _value_schema(column)}},
                    ],
                    "description": column.description,
                }
            else:
                properties[column.name] = dict(_value_schema(column))
                if column.description:
                    properties[column.name]["description"] = column.description
        defs[f"{table}_row"] = {
            "type": "object",
            "required": [column.name for column in columns],
            "additionalProperties": False,
            "properties": properties,
        }
    statuses = list(match_view.REVIEW_STATUSES)
    defs["points_row"]["properties"]["winner_review_status"] = {"enum": statuses}
    defs["games_row"]["properties"]["winner_review_status"] = {"enum": statuses}
    head_required = [
        "schema",
        "schema_version",
        "generated_at",
        "source",
        "units",
        "coordinate_frame",
        "clock",
        "speed_definition",
        "provenance_vocabulary",
        "review_status_vocabulary",
        "review_summary",
        "match",
        "notes",
        "import_notes",
    ]
    properties: dict = {
        "schema": {"const": SCHEMA_NAME},
        "schema_version": {"const": SCHEMA_VERSION},
        "generated_at": {"type": "string"},
        "source": {
            "type": "object",
            "required": ["kind", "producer"],
            "properties": {"kind": {"enum": ["staged", "finalized"]}},
        },
        "units": {
            "type": "object",
            "required": ["distance", "speed", "time"],
            "properties": {
                "distance": {"const": "m"},
                "speed": {"const": "mph"},
                "time": {"const": "s"},
            },
        },
        "coordinate_frame": {
            "type": "object",
            "required": ["name", "origin", "x_axis", "y_axis"],
            "properties": {"name": {"const": "court-plane"}},
        },
        "clock": {
            "type": "object",
            "required": ["kind", "offset_seconds"],
            "properties": {
                "kind": {"enum": ["video_pts", "swingvision_video_time", "none"]},
                "offset_seconds": {"type": ["number", "null"]},
            },
        },
        "speed_definition": {
            "type": "object",
            "required": ["method", "is_radar_speed", "interval"],
            "properties": {"is_radar_speed": {"const": False}},
        },
        "provenance_vocabulary": {"type": "object"},
        "review_status_vocabulary": {"type": "object"},
        "review_summary": {"type": "object"},
        "match": {"type": "object", "required": ["date", "opponent", "result"]},
        "notes": {"type": "array", "items": {"type": "string"}},
        "import_notes": {"type": "array", "items": {"type": "string"}},
    }
    for table in TABLES:
        properties[table] = {"type": "array", "items": {"$ref": f"#/$defs/{table}_row"}}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"https://rally-ai.local/schemas/raw-export-{SCHEMA_VERSION}.json",
        "title": "Rally AI raw match export",
        "description": (
            "One match's shots, points, games, sets and events with units, coordinate frame, "
            "clock, per-value provenance and per-point review status. CSV form: one file per "
            "table, tagged columns expanded to <name>, <name>_provenance, <name>_confidence, "
            "<name>_source, plus metadata.json."
        ),
        "type": "object",
        "required": head_required + list(TABLES),
        "properties": properties,
        "$defs": defs,
    }


def load_schema() -> dict:
    """Reads the committed schema file.

    Returns:
        The schema.
    """
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
