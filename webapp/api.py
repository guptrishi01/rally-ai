"""JSON API for the Rally AI dashboard (frontend/): Overview, Journal,
Statistics, and Film Review.

Every route here is a thin wrapper over an existing pipeline/query
function — no parallel business logic. This is what closes the gap
CLAUDE.md flags as TBD ("a full in-browser review/editing UI for
resolving needs_review flags"): the /pending/... routes let the frontend
walk a staged match's flagged points and confirm each one directly,
instead of hand-editing the pending JSON or going through the CLI. The
safety gate itself is unchanged — finalize() still refuses a match with
any needs_review=True point, exactly as before.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import sqlite3
import threading
from dataclasses import asdict
from datetime import date as dates
from pathlib import Path
from urllib.parse import quote

from flask import Blueprint, Flask, jsonify, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

from ai.journal import JournalFeedbackError, generate_journal_feedback
from scripts.client import footage_backend, get_anthropic_client, get_footage_client
from shot_map.embeddings import build_shot_embeddings
from shot_map.landscape import (
    SIDES,
    LandscapeConfig,
    build_landscape,
    collect,
    source_fingerprint,
)
from shot_map.placement import match_placement
from stats.queries import (
    ScopeError,
    all_match_ids,
    all_match_stats,
    career_stats_from_matches,
    match_scopes,
    match_stats,
    resolve_scope,
    update_journal_fields,
)
from swingvision_import import corrections, footage, games_review
from swingvision_import.config import ImportConfig
from swingvision_import.db import get_connection
from swingvision_import.load import EmptyReconstructionError, is_loaded
from swingvision_import.parse import SwingVisionParser, UnreadableExportError
from swingvision_import.pipeline import SwingVisionImportPipeline
from swingvision_import.records import MatchRecord, parse_footage_rally_count
from swingvision_import.review import (
    ReviewClosedError,
    ReviewInProgressError,
    ensure_open,
    find_loaded_pending,
    load_pending,
    pending_lock,
    save_pending,
    slugify_filename,
    unresolved_flags,
)
from swingvision_import.sources import source_names

from . import awake
from .companion import is_loopback, laptop_only, register_companion_routes
from .config import WebAppConfig
from .integrity import (
    CHUNK_SHA256_HEADER,
    MANIFEST_FORMAT,
    MANIFEST_VERSION,
    UploadIntegrityError,
    VerifiedUpload,
    now,
    sha256_file,
    verify_zip_member,
    write_manifest,
)
from .jobs import JobRegistry
from .match_review import register_match_review_routes
from .match_video import NO_VIDEO_UPLOADED, VIDEO_TYPES, tracked_video
from .match_video import media_folder as _media_folder
from .output_routes import register_output_routes
from .pairing import PairingLocked, PairingStore
from .practice import (
    PracticeJobs,
    ScriptLauncher,
    is_practice_metadata,
    validate_practice_metadata,
)
from .practice_api import PracticeRoutes, media_root
from .practice_notes import register_practice_note_routes
from .practice_review import register_practice_review_routes
from .submissions import (
    InsufficientSpace,
    IntegrityMismatch,
    Submission,
    SubmissionConflict,
    SubmissionError,
    SubmissionStore,
    assembled_uploads,
    check_final_score,
    consent_given,
    consent_refusal,
    parse_content_range,
    validate_metadata,
)
from .tracking_jobs import (
    JOURNAL_FIELDS,
    BodyError,
    Launcher,
    TrackingJobConflict,
    TrackingJobError,
    TrackingJobs,
    clean_journal,
    json_object_body,
)
from .uploads import (
    match_slug,
    pair_uploads,
    save_paired_videos,
    save_uploaded_videos,
    save_uploaded_xlsx,
    upload_filename,
)

logger = logging.getLogger(__name__)

_SET_NUMBERS = (1, 2, 3)
_OVERRIDE_TEXT_FIELDS = (
    "pros",
    "cons",
    "notes",
    "location",
    "reviewer_note",
    "player_appearance",
)
_OVERRIDE_RATING_FIELDS = ("energy_rating", "mental_rating")

# Footage-check settings a caller may override; anything else stays at
# the module default so a request can't, say, aim it at another model
# by accident. `source` is on the list because selecting
# "condensed_rallies" changes the pipeline path entirely (retrieval
# instead of seek-by-time), and the user may know their export is
# condensed before the alignment check would see it.
_FOOTAGE_OVERRIDES = frozenset(
    {"model", "workers", "frame_width", "end_frames", "source"}
)



def _parse_first_server_by_set(form) -> dict[int, str] | None:
    """Builds the set_number -> "me"/"opponent" map from the intake form.

    Args:
        form: The submitted form (request.form).

    Returns:
        The map, or None if no set's question was answered.
    """
    first_server_by_set = {}
    for set_number in _SET_NUMBERS:
        value = form.get(f"first_server_set{set_number}")
        if value:
            first_server_by_set[set_number] = value
    return first_server_by_set or None


def _parse_match_overrides(form) -> dict[str, object]:
    """Builds the ingest() match_overrides kwargs from the intake form.

    Args:
        form: The submitted form (request.form).

    Returns:
        Only the fields the user actually filled in - ingest() defaults
        handle the rest.

    Raises:
        ValueError: If the rally count or a rating is not a usable number.
    """
    overrides: dict[str, object] = {}
    rally_count = parse_footage_rally_count(form.get("footage_rally_count"))
    if rally_count is not None:
        overrides["footage_rally_count"] = rally_count
    for field in _OVERRIDE_RATING_FIELDS:
        value = form.get(field)
        if value in (None, ""):
            continue
        # Range-checked here because data/schema.sql's own CHECK would
        # otherwise reject it at finalize() - after every point had been
        # reviewed - as an IntegrityError rather than a form error.
        try:
            rating = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} must be a whole number from 1 to 5.") from exc
        if isinstance(value, bool) or not 1 <= rating <= 5:
            raise ValueError(f"{field} must be a whole number from 1 to 5.")
        overrides[field] = rating
    for field in _OVERRIDE_TEXT_FIELDS:
        value = form.get(field)
        if value:
            overrides[field] = value
    if str(form.get("no_ad") or "").lower() in ("on", "true", "1"):
        # No-ad changes which points are break points; it has to be stated.
        overrides["ad_scoring"] = False
    return overrides


def _validate_match_fields(fields) -> tuple[str, str, str]:
    """Checks the three fields every staged match needs, before any write.

    The one rule for both upload front doors (the phone path's
    validate_metadata applies the same one): a date that is a real ISO
    date, a non-empty opponent, and a result of W or L. Anything else
    used to stage - writing files under a path built from the date - and
    then fail at finalize, after every point had been reviewed.

    Args:
        fields: Anything with .get() carrying the intake fields.

    Returns:
        (date, opponent, result), stripped.

    Raises:
        ValueError: With a sentence for the user, on any bad answer.
    """
    date = str(fields.get("date") or "").strip()
    try:
        dates.fromisoformat(date)
    except ValueError as exc:
        raise ValueError("Give the match date as a date (YYYY-MM-DD).") from exc
    opponent = str(fields.get("opponent") or "").strip()
    if not opponent:
        raise ValueError("Give your opponent's name.")
    result = str(fields.get("result") or "").strip().upper()
    if result not in ("W", "L"):
        raise ValueError("Say whether you won or lost the match (W or L).")
    return date, opponent, result


STAGING_OS_ERROR = (
    "The laptop could not read or write one of this match's files - another upload of "
    "the same match may have been using them. Nothing was staged; try again in a minute."
)


def _json_object() -> dict | None:
    """The request's JSON body when it is an object, else None.

    `request.get_json(...) or {}` lets a list, string, number or true
    through (each is truthy), and the route's `.get` then raised - a 500
    with no words. A route calls this and answers `_not_a_json_object()`.

    Returns:
        The body as a dict ({} when there is no body at all, as before),
        or None when it is unreadable or any other JSON value.
    """
    if not request.get_data(cache=True):
        return {}
    body = request.get_json(force=True, silent=True)
    return body if isinstance(body, dict) else None


def _not_a_json_object():
    """The 400 for a body that is not a JSON object."""
    return jsonify({"error": "The request body must be a JSON object."}), 400


def _staging_failure_reason(exc: BaseException) -> str:
    """The sentence a failed staging shows the uploader and stores.

    An operating-system error's own text ("[Errno 13] Permission denied:
    'C:\\Users\\...'") names a laptop path and means nothing on a phone,
    so it is replaced by a plain sentence; the full error is still
    logged. Any other error's message is already written for a person.

    Args:
        exc: The exception staging raised.

    Returns:
        A plain-English reason that names no path for an OSError, else the
        exception's own message (or its class name when it has none).
    """
    if isinstance(exc, OSError):
        return STAGING_OS_ERROR
    return str(exc) or exc.__class__.__name__


def _remove_new_files(
    new_exports: list[Path], match_media: Path, media_before: set[Path], *, remove_dir: bool
) -> None:
    """Removes what a failed staging wrote, and nothing else.

    Best effort: a file that cannot be removed is logged, never raised, so
    the caller's own error (the one the uploader needs to see) still wins.

    Args:
        new_exports: Export copies this staging saved that did not exist
            before it.
        match_media: The match's media folder.
        media_before: The files that folder held before this staging.
        remove_dir: True if this staging created the folder, so it goes
            too once empty.
    """
    leftovers = list(new_exports)
    if match_media.is_dir():
        leftovers += [path for path in match_media.iterdir() if path not in media_before]
    for path in leftovers:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Could not remove %s after a failed import: %s", path, exc)
    if remove_dir:
        try:
            match_media.rmdir()
        except OSError:
            # Absent, or something else is in it: leave it be either way.
            pass


def _strict_int(body: dict, field: str) -> int:
    """Reads a whole number from a JSON body, refusing anything else.

    Args:
        body: The request's JSON object.
        field: The key to read.

    Returns:
        The integer.

    Raises:
        ValueError: If the field is missing or not an integer.
    """
    value = body.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be a whole number.")
    return value


def _strict_bool(body: dict, field: str) -> bool:
    """Reads a true/false from a JSON body; the text "false" is not True.

    Args:
        body: The request's JSON object.
        field: The key to read.

    Returns:
        The boolean.

    Raises:
        ValueError: If the field is missing or not a JSON boolean.
    """
    value = body.get(field)
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be true or false.")
    return value


def _footage_overrides(body: dict) -> dict:
    """Validates the footage-check settings a request may override.

    Args:
        body: The request's JSON object.

    Returns:
        Only the allowed keys, each checked.

    Raises:
        ValueError: If a value has the wrong type or range.
    """
    overrides = {k: v for k, v in body.items() if k in _FOOTAGE_OVERRIDES}
    for field in ("workers", "frame_width", "end_frames"):
        if field in overrides:
            value = overrides[field]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field} must be a whole number of at least 1.")
    if overrides.get("workers", 1) > 16:
        raise ValueError("workers must be at most 16.")
    if "model" in overrides and not (
        isinstance(overrides["model"], str) and overrides["model"].strip()
    ):
        raise ValueError("model must be a model name.")
    if "source" in overrides and overrides["source"] not in ("full", "condensed_rallies"):
        raise ValueError("source must be full or condensed_rallies.")
    return overrides


# Measured per point (CLAUDE.md, 5.10.0): ~2 minutes through the Claude Code
# CLI, seconds through the API (spread over its concurrent workers).
_CLI_MINUTES_PER_POINT = 2.0
_API_MINUTES_PER_POINT = 0.1


def _backend_or_none() -> str | None:
    """The footage backend the next run will use; None if misconfigured.

    Returns:
        "api", "claude-code", or None when RALLY_AI_FOOTAGE_BACKEND names
        neither (the run itself would then say why).
    """
    try:
        return footage_backend()
    except ValueError:
        return None


# Requests from the laptop itself; everything else is the LAN (--lan).
_LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost", None})

_ENDS = ("near", "far")
_HANDS = ("right", "left")
_TRACK_EXTRA_FIELDS = (
    "player_appearance",
    "energy_rating",
    "mental_rating",
    "location",
    "reviewer_note",
)


# The ball detectors the tracking form and the laptop's Start button may ask
# for, and the track_match.py arguments each one means. Anything else is
# refused: the value becomes a command-line argument. "default" passes
# nothing, so it is always whatever scripts/track_match.py's own default is
# (6.4.0 on: ball-heatmap-v2 with classic).
TRACK_DETECTORS: dict[str, tuple[str, ...]] = {
    "default": (),
    "classic": ("--ball-detector=classic",),
}


def _detector_args(value: object) -> list[str]:
    """The track_match.py arguments for a ball-detector choice.

    Args:
        value: The submitted choice; missing or blank means the default.

    Returns:
        The arguments to append.

    Raises:
        ValueError: With a sentence for the user, for anything not in
            TRACK_DETECTORS.
    """
    if value in (None, ""):
        return []
    if not isinstance(value, str) or value not in TRACK_DETECTORS:
        raise ValueError(
            "Unknown ball detector - choose one of: " + ", ".join(TRACK_DETECTORS) + "."
        )
    return list(TRACK_DETECTORS[value])


def _wants_tracking(metadata: dict) -> bool:
    """Whether a phone's metadata carries the tracker's answers.

    The phone sends them only for a video with no export, so their
    presence means "track this" and they are checked at once.

    Args:
        metadata: validate_metadata's result.

    Returns:
        True when the player's name or starting end was given.
    """
    return bool(metadata.get("host_name") or metadata.get("host_starts"))


def _parse_track_fields(form) -> dict:
    """Validates the "no export - track the video" intake answers.

    Everything is checked before a byte of footage is written: a form
    error must not leave a multi-gigabyte upload behind, nor start an
    hours-long run that would fail at the end.

    Args:
        form: The submitted form (request.form).

    Returns:
        date, opponent, result, host, guest, host_starts, host_hand,
        guest_hand, first_server_by_set (or None), score (the final
        score as typed, "" when not given), no_ad, `extra`: the
        optional intake fields the tracker CLI accepts,
        `detector_args`: the ball-detector choice as CLI arguments
        (TRACK_DETECTORS; none for the default), and `journal`: pros, cons
        and notes with text - never passed to the tracker (it has no
        options for them), kept with the job and written onto the staged
        match instead.

    Raises:
        ValueError: With a sentence for the user, on any bad answer.
    """
    date = (form.get("date") or "").strip()
    try:
        dates.fromisoformat(date)
    except ValueError as exc:
        raise ValueError("Give the match date as a date (YYYY-MM-DD).") from exc
    opponent = (form.get("opponent") or "").strip()
    host = (form.get("host_name") or "").strip()
    guest = (form.get("guest_name") or "").strip() or opponent
    if not opponent:
        raise ValueError("Give your opponent's name.")
    if not host:
        raise ValueError("Give your own name - it is how the tracker labels your shots.")
    if host.casefold() == guest.casefold():
        raise ValueError("Your name and your opponent's name must differ.")
    result = form.get("result")
    if result not in ("W", "L"):
        raise ValueError("Say whether you won or lost the match.")
    host_starts = form.get("host_starts")
    if host_starts not in _ENDS:
        raise ValueError("Say which end you started at: near (the camera's end) or far.")
    hands = {}
    for field in ("host_hand", "guest_hand"):
        value = form.get(field) or "right"
        if value not in _HANDS:
            raise ValueError(f"{field.replace('_', ' ')} must be right or left.")
        hands[field] = value
    first_server_by_set = _parse_first_server_by_set(form)
    if any(who not in ("me", "opponent") for who in (first_server_by_set or {}).values()):
        raise ValueError("Who served first must be me or opponent.")
    score = (form.get("final_score") or "").strip()
    try:
        check_final_score(score, result)
    except ValueError as exc:
        raise ValueError(f"Final score: {exc}") from exc
    overrides = _parse_match_overrides(form)
    return {
        "date": date,
        "opponent": opponent,
        "result": result,
        "host": host,
        "guest": guest,
        "host_starts": host_starts,
        **hands,
        "first_server_by_set": first_server_by_set,
        "score": score,
        # A phone's metadata carries the box as a JSON true; the form as "on".
        "no_ad": str(form.get("no_ad") or "").lower() in ("on", "true", "1"),
        "extra": {k: overrides[k] for k in _TRACK_EXTRA_FIELDS if k in overrides},
        "detector_args": _detector_args(form.get("ball_detector")),
        "journal": clean_journal({k: overrides.get(k) for k in JOURNAL_FIELDS}),
    }


def _track_argv(video: Path, fields: dict, pending_dir: Path) -> list[str]:
    """Builds scripts/track_match.py's arguments for a tracking job.

    Args:
        video: The saved footage.
        fields: `_parse_track_fields`'s result.
        pending_dir: Where the run must stage the match - the directory
            this server reads, which the CLI's own default may not be.

    Returns:
        The argument list, after the script's path.
    """
    # Every value as --flag=value: a name or note starting with "-" must
    # stay a value, not be read by argparse as another option.
    argv = [str(video)]
    for flag, key in (
        ("--host", "host"),
        ("--guest", "guest"),
        ("--host-starts", "host_starts"),
        ("--host-hand", "host_hand"),
        ("--guest-hand", "guest_hand"),
        ("--result", "result"),
        ("--date", "date"),
        ("--opponent", "opponent"),
    ):
        argv.append(f"{flag}={fields[key]}")
    argv.append(f"--pending-dir={pending_dir}")
    for field, value in fields["extra"].items():
        argv.append(f"--{field.replace('_', '-')}={value}")
    for set_number, who in sorted((fields["first_server_by_set"] or {}).items()):
        argv.append(f"--first-server={set_number}={who}")
    if fields.get("score"):
        argv.append(f"--score={fields['score']}")
    if fields.get("no_ad"):
        argv.append("--no-ad")
    argv.extend(fields.get("detector_args") or [])
    return argv


class _LazyClient:
    """An Anthropic client built on first use, so a cached answer needs none."""

    def __getattr__(self, name: str):
        return getattr(get_anthropic_client(), name)


def create_api_blueprint(
    pipeline: SwingVisionImportPipeline,
    import_config: ImportConfig,
    webapp_config: WebAppConfig,
    tracking_launcher: Launcher | None = None,
    practice_launcher=None,
) -> Blueprint:
    """Builds the /api Blueprint.

    Args:
        pipeline: The shared SwingVision import pipeline instance (same
            one app.py constructs from import_config).
        import_config: SwingVision import pipeline settings.
        webapp_config: Upload/media directory settings.
        tracking_launcher: Starts tracking processes; the real subprocess
            launcher when omitted. Tests inject a fake, so no test ever
            starts a real tracking run.
        practice_launcher: Starts wall-practice tracking and rendering
            processes (webapp/practice.py); the real detached launcher when
            omitted. Tests inject a fake.

    Returns:
        The configured Blueprint, ready for app.register_blueprint.
    """
    api = Blueprint("api", __name__)
    submissions = SubmissionStore(
        webapp_config.submissions_dir,
        max_submission_bytes=webapp_config.max_submission_bytes,
        max_chunk_bytes=webapp_config.max_chunk_bytes,
    )
    pairings = PairingStore(
        webapp_config.pairing_path, code_ttl_seconds=webapp_config.pairing_code_ttl_seconds
    )
    # Footage checks run for minutes, so they run on a thread and the UI
    # polls. One registry per app - see webapp/jobs.py.
    _footage_jobs = JobRegistry()
    tracking_jobs = (
        TrackingJobs(import_config.pending_dir, tracking_launcher)
        if tracking_launcher is not None
        else TrackingJobs(import_config.pending_dir)
    )
    # Wall practice: its own sessions and processes, never a match. One heavy
    # job at a time across both kinds of work (webapp/practice.py).
    practice_jobs = PracticeJobs(
        media_root(webapp_config.media_dir),
        practice_launcher if practice_launcher is not None else ScriptLauncher(),
        other_work=lambda: (
            "A match is being tracked right now. One heavy job runs on the laptop at a "
            "time - start this one when that finishes."
            if tracking_jobs.running()
            else None
        ),
    )
    tracking_jobs.other_work = practice_jobs.busy
    # One lock for both stores: each asks the other whether it is busy, and a
    # launch is only recorded once its process has started, so two stores
    # with locks of their own could each see the other idle and both start.
    practice_jobs._changing = tracking_jobs._changing
    practice_routes = PracticeRoutes(practice_jobs, submissions)
    practice_routes.register(api)
    register_practice_review_routes(api, practice_jobs, tracking_jobs)

    def _connection():
        return get_connection(import_config.db_path, import_config.schema_path)

    def _resolve_pending_path(json_filename: str) -> Path | None:
        """Resolves a pending-JSON filename to a real path inside pending_dir.

        Mirrors the path-traversal guard app.py's do_suggest route already
        used, now shared by every /api/pending/... route.

        Returns:
            The resolved path, or None if it doesn't exist or would
            escape pending_dir.
        """
        pending_dir = import_config.pending_dir.resolve()
        json_path = (pending_dir / json_filename).resolve()
        # Direct children only: pending_dir also holds the tracker's work
        # folders, whose JSON files are not staged matches.
        if json_path.parent != pending_dir or json_path.suffix != ".json":
            return None
        if not json_path.is_file():
            return None
        return json_path

    def _load(json_path: Path):
        """Loads a staged record for a route, or says why it can't.

        Args:
            json_path: A path from _resolve_pending_path.

        Returns:
            (record, None), or (None, an error response for the route).
        """
        try:
            return load_pending(json_path), None
        except (OSError, ValueError) as exc:
            logger.warning("Unreadable staged match %s: %s", json_path.name, exc)
            return None, (
                jsonify({"error": f"{json_path.name} could not be read as a staged match."}),
                422,
            )

    @api.get("/overview")
    def overview():
        connection = _connection()
        try:
            match_ids = all_match_ids(connection)
        finally:
            connection.close()
        stats = all_match_stats(import_config.db_path, match_ids)
        return jsonify(asdict(career_stats_from_matches(stats)))

    @api.get("/matches")
    def matches():
        connection = _connection()
        try:
            match_ids = all_match_ids(connection)
        finally:
            connection.close()
        stats = all_match_stats(import_config.db_path, match_ids)
        return jsonify([asdict(m) for m in stats])

    @api.get("/matches/<int:match_id>")
    def match_detail(match_id: int):
        """One match's stats: the whole match, one set (`?set=N`) or one game
        of a set (`?set=N&game=M`). A scope the match does not have is 400."""
        scope_args = {}
        for name in ("set", "game"):
            raw = request.args.get(name)
            if raw is None or raw == "":
                scope_args[name] = None
                continue
            if not (raw.isascii() and raw.isdigit()) or int(raw) < 1:
                return jsonify({"error": f"{name} must be a positive whole number."}), 400
            scope_args[name] = int(raw)
        connection = _connection()
        try:
            try:
                set_id = resolve_scope(
                    connection, match_id, scope_args["set"], scope_args["game"]
                )
                stats = match_stats(connection, match_id, set_id, scope_args["game"])
            except ScopeError as exc:
                if connection.execute(
                    "SELECT 1 FROM match WHERE match_id = ?", (match_id,)
                ).fetchone() is None:
                    return jsonify({"error": "Match not found."}), 404
                return jsonify({"error": str(exc)}), 400
            except ValueError:
                return jsonify({"error": "Match not found."}), 404
        finally:
            connection.close()
        body = asdict(stats)
        body["scope"] = {"set_number": scope_args["set"], "game_number": scope_args["game"]}
        return jsonify(body)

    @api.get("/matches/<int:match_id>/scopes")
    def match_detail_scopes(match_id: int):
        """The sets and games a match's stats can be narrowed to."""
        connection = _connection()
        try:
            if connection.execute(
                "SELECT 1 FROM match WHERE match_id = ?", (match_id,)
            ).fetchone() is None:
                return jsonify({"error": "Match not found."}), 404
            scopes = match_scopes(connection, match_id)
        finally:
            connection.close()
        return jsonify([asdict(scope) for scope in scopes])

    @api.put("/matches/<int:match_id>/journal")
    def update_journal(match_id: int):
        """Replaces the journal fields it is sent (text or null); others are kept."""
        body = request.get_json(force=True, silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "Send the journal as a JSON object."}), 400
        for name in ("pros", "cons", "notes"):
            if name in body and body[name] is not None and not isinstance(body[name], str):
                return jsonify({"error": f"{name} must be text."}), 400
        connection = _connection()
        try:
            try:
                current = match_stats(connection, match_id).self_assessment
                update_journal_fields(
                    connection,
                    match_id,
                    pros=body["pros"] if "pros" in body else current.pros,
                    cons=body["cons"] if "cons" in body else current.cons,
                    notes=body["notes"] if "notes" in body else current.notes,
                )
            except ValueError:
                return jsonify({"error": "Match not found."}), 404
            stats = match_stats(connection, match_id)
        finally:
            connection.close()
        return jsonify(asdict(stats))

    @api.post("/matches/<int:match_id>/coach")
    def coach(match_id: int):
        body = request.get_json(force=True, silent=True)
        if body is None:
            body = {}
        if not isinstance(body, dict):
            return jsonify({"error": "The request body must be a JSON object."}), 400
        journal_text = body.get("journal_text", "")
        if journal_text is None:
            journal_text = ""
        if not isinstance(journal_text, str):
            return jsonify({"error": "journal_text must be text."}), 400
        force = body.get("force", False) is True

        connection = _connection()
        try:
            try:
                stats = match_stats(connection, match_id)
            except ValueError:
                return jsonify({"error": "Match not found."}), 404
        finally:
            connection.close()

        try:
            # The client is built only if the reflection is not cached: a
            # cached reply is shown without a key and without spending.
            feedback = generate_journal_feedback(
                stats,
                _LazyClient(),
                journal_text,
                config=webapp_config.coach,
                force=force,
            )
        except JournalFeedbackError as exc:
            logger.warning("Journal reflection for match %d failed: %s", match_id, exc)
            return jsonify({"error": "The reflection could not be made; try again."}), 502
        except RuntimeError as exc:
            # scripts.client: no ANTHROPIC_API_KEY. Said, not a 500.
            return jsonify({"error": str(exc)}), 503
        return jsonify(feedback.to_dict())

    def _match_footage(match_id: int):
        """Film Review's footage for one finalized match, or why there is none.

        A tracked match plays exactly the recording its staged record names
        (`match_video.tracked_video`): (a) a phone upload and (b) the track
        form save it in a media folder every same-day match against that
        opponent shares, and (c) `track_match.py` leaves it where it was, so
        listing the folder would show another match's video in the first
        cases and nothing in the last. Any other match lists its own media
        folder, as before.

        Args:
            match_id: The match row's id.

        Returns:
            None for an unknown match, else (videos, reason, tracked file):
            the URLs to play, a sentence when there are none, and the
            tracked recording's path when it is one.
        """
        connection = _connection()
        try:
            try:
                stats = match_stats(connection, match_id)
            except ValueError:
                return None
        finally:
            connection.close()

        staged = find_loaded_pending(match_id, import_config.pending_dir)
        if staged is not None and staged.tracking:
            path, reason = tracked_video(staged, webapp_config.media_dir)
            if path is None:
                return [], reason, None
            media_root = webapp_config.media_dir.resolve()
            resolved = path.resolve()
            if media_root in resolved.parents:
                url = "/media/" + quote(resolved.relative_to(media_root).as_posix())
            else:
                url = f"/api/matches/{match_id}/video"
            return [url], None, path
        folder = (
            _media_folder(staged) if staged is not None else match_slug(stats.date, stats.opponent)
        )
        match_dir = webapp_config.media_dir / folder
        videos = (
            sorted(
                f"/media/{match_dir.name}/{path.name}"
                for path in match_dir.iterdir()
                if path.is_file()
            )
            if match_dir.is_dir()
            else []
        )
        return videos, (None if videos else NO_VIDEO_UPLOADED), None

    @api.get("/matches/<int:match_id>/media")
    def media(match_id: int):
        """The match's footage URLs, with a reason when there are none."""
        found = _match_footage(match_id)
        if found is None:
            return jsonify({"error": "Match not found."}), 404
        videos, reason, _ = found
        return jsonify({"videos": videos, "reason": reason})

    @api.get("/matches/<int:match_id>/video")
    def tracked_match_video(match_id: int):
        """Streams a tracked match's own recording, wherever it was tracked from.

        The file is the one the match's staged record names, never a path
        from the request, and only a video file (`match_video.VIDEO_TYPES`).
        Range requests are honoured so the player can seek a multi-GB file
        without the server reading it whole.
        """
        found = _match_footage(match_id)
        if found is None:
            return jsonify({"error": "Match not found."}), 404
        _, reason, path = found
        if path is None:
            return jsonify({"error": reason or "This match has no tracked recording."}), 404
        return send_file(
            path,
            mimetype=VIDEO_TYPES[path.suffix.lower()],
            conditional=True,
            max_age=0,
        )

    @api.get("/shots/embeddings")
    def shot_embeddings():
        raw_ids = request.args.get("match_ids")
        connection = _connection()
        try:
            try:
                match_ids = (
                    [int(x) for x in raw_ids.split(",") if x]
                    if raw_ids
                    else all_match_ids(connection)
                )
            except ValueError:
                return jsonify({"error": "match_ids must be whole numbers, comma-separated."}), 400
        finally:
            connection.close()

        points = build_shot_embeddings(
            import_config.db_path, import_config.pending_dir, match_ids
        )
        return jsonify([asdict(p) for p in points])

    landscape_cache: dict[tuple, dict] = {}

    @api.get("/landscape")
    def landscape():
        """The point landscape (shot_map.landscape), cached per data version.

        Query: side=all|serve|return, match=<staged file stem>,
        provisional=1 to also count staged, unconfirmed winners. The cache
        key includes every staged file's and the database's mtime and size,
        so new or edited data is never served stale.
        """
        side = request.args.get("side", "all")
        if side not in SIDES:
            return jsonify({"error": f"side must be one of {', '.join(SIDES)}."}), 400
        match = request.args.get("match") or None
        provisional = request.args.get("provisional") in ("1", "true", "yes")
        key = (
            source_fingerprint(import_config.pending_dir, import_config.db_path),
            side,
            match,
            provisional,
        )
        # Read once into a local: another request may clear the cache
        # between a membership check and a second lookup (a KeyError, a 500).
        cached = landscape_cache.get(key)
        if cached is None:
            config = LandscapeConfig()
            found = collect(
                import_config.pending_dir,
                import_config.db_path,
                SwingVisionParser(import_config),
                config,
            )
            if match is not None and match not in {m.key for m in found.matches}:
                return jsonify({"error": "No staged match with that key."}), 404
            cached = build_landscape(
                found, config, side=side, match=match, include_unconfirmed=provisional
            ).to_dict()
            if len(landscape_cache) >= 16:
                landscape_cache.clear()
            landscape_cache[key] = cached
        return jsonify(cached)

    @api.get("/matches/<int:match_id>/placement")
    def placement(match_id: int):
        found = match_placement(
            import_config.db_path,
            import_config.pending_dir,
            match_id,
            import_config=import_config,
        )
        if found is None:
            return jsonify({"error": "Match not found."}), 404
        return jsonify(found.to_dict())

    def _review_summary(record) -> dict[str, object]:
        """What a staged match still needs, read from its pending record.

        Shared by staging and by a repeated /complete, so both answer with
        the same flags and import notes. Read from the record as it is now,
        so a retry after some review shows what is still open.

        Args:
            record: The staged MatchRecord.

        Returns:
            date, opponent, flags, games_remaining and import_notes.
        """
        return {
            "date": record.date,
            "opponent": record.opponent,
            "flags": unresolved_flags(record),
            "games_remaining": len(games_review.unresolved(record)),
            "import_notes": record.import_notes,
        }

    def _save_and_ingest(pairing, date, opponent, folder, fields, ingest_kwargs) -> Path:
        """Saves one pairing's exports and footage, then stages the match.

        _stage_match's writing half, kept apart so it can undo exactly
        this when staging fails.

        Args:
            pairing: The result of pair_uploads.
            date: The validated match date.
            opponent: The validated opponent.
            folder: The match's media folder (the staged file's stem).
            fields: The intake fields, for the optional per-set first server
                and tracked identity.
            ingest_kwargs: The rest of ingest()'s keyword arguments.

        Returns:
            The staged JSON's path.
        """
        # Exports named only in another script ("セット一.xlsx") all sanitize
        # to "export.xlsx": numbered by part then, or each would overwrite
        # the one before it.
        names = [upload_filename(part.xlsx.filename, fallback="export") for part in pairing.parts]
        numbered = len(set(names)) < len(names)
        xlsx_paths = [
            save_uploaded_xlsx(
                part.xlsx,
                date=date,
                opponent=opponent,
                uploads_dir=webapp_config.uploads_dir,
                prefix=f"part{part.index:02d}__" if numbered else "",
            )
            for part in pairing.parts
        ]
        save_paired_videos(
            pairing,
            date=date,
            opponent=opponent,
            media_dir=webapp_config.media_dir,
            folder=folder,
        )
        ingest_kwargs = dict(
            ingest_kwargs,
            first_server_by_set=_parse_first_server_by_set(fields),
            tracked_identity=fields.get("tracked_identity") or None,
        )
        # Two or more exports are one interrupted recording, not two
        # matches: merged into a single continuous reconstruction so a
        # set spanning the file boundary gets one correct score.
        return (
            pipeline.ingest_multi_part(xlsx_paths, **ingest_kwargs)
            if pairing.is_multi_part
            else pipeline.ingest(xlsx_paths[0], **ingest_kwargs)
        )

    def _stage_match(xlsx_files, video_files, fields) -> tuple[Path, dict]:
        """Saves uploaded files, stages the match, and archives the exports.

        The one path from uploaded bytes to a pending JSON. Both front
        doors go through it - the browser's intake form (/import) and the
        phone companion's /submissions/<id>/complete - so there is exactly
        one place that decides single-vs-multi-part, builds ingest()'s
        kwargs, and packs the exports afterwards.

        Args:
            xlsx_files: The SwingVision exports as FileStorage objects (at
                least one; order doesn't matter, pair_uploads sorts them).
            video_files: The footage, possibly empty.
            fields: Anything with .get() carrying the intake fields - a
                request.form, or a submission's metadata dict.

        Returns:
            (json_path, payload) where payload is the JSON body both
            routes return.

        Raises:
            ReviewInProgressError: If this would overwrite a match that is
                under review or already loaded - checked before any write.
            UnreadableExportError: (a ValueError) If an export is not a
                SwingVision .xlsx at all; its message names the file as the
                uploader named it, not the saved copy.
            ValueError: If a field is invalid or the export can't be parsed
                or reconstructed; each caller decides what to answer.

        Nothing is left behind by a refusal: the export copies and footage
        this call saved are removed again if staging fails, so a wrong file
        picked at the court leaves no orphans in uploads or media.
        """
        # Parsed before anything is written: a bad answer is a form error,
        # and rejecting it after the uploads were saved would leave files
        # on disk belonging to a match that was never staged.
        date, opponent, result = _validate_match_fields(fields)
        overrides = _parse_match_overrides(fields)
        replace_reviewed = str(fields.get("replace_reviewed") or "").lower() in ("1", "true", "on")
        final_score = (fields.get("final_score") or "").strip() or None
        if final_score is not None:
            try:
                check_final_score(final_score, result)
            except ValueError as exc:
                raise ValueError(f"Final score: {exc}") from exc

        pairing = pair_uploads(xlsx_files, video_files)
        # Where this match will be staged, decided before any byte is
        # written: re-uploading a match under review lands on its own file,
        # and that must be refused rather than reset every confirmation.
        slug = match_slug(date, opponent)
        upload_names = [
            f"{slug}_{upload_filename(part.xlsx.filename, fallback='export') or 'match.xlsx'}"
            for part in pairing.parts
        ]
        probe = MatchRecord(
            date=date,
            opponent=opponent,
            result=result,
            source_file=upload_names[0] if len(upload_names) == 1 else None,
            source_files=upload_names if len(upload_names) > 1 else None,
        )
        pending_name = pipeline.staged_name(probe)
        probe.pending_name = pending_name
        pipeline.guard_overwrite(probe, replace_reviewed)
        folder = Path(pending_name).stem

        # What existed before this call, so a refusal removes only what it
        # wrote itself - never footage or an export someone saved earlier.
        planned_xlsx = [webapp_config.uploads_dir / name for name in upload_names]
        xlsx_existed = {path for path in planned_xlsx if path.exists()}
        match_media = webapp_config.media_dir / slugify_filename(folder)
        media_existed = match_media.is_dir()
        media_before = set(match_media.iterdir()) if media_existed else set()
        # The saved copy's name -> the name the uploader picked, so an
        # unreadable export is named the way they will recognise it.
        original_names = {
            path.name: part.xlsx.filename or path.name
            for path, part in zip(planned_xlsx, pairing.parts)
        }
        try:
            json_path = _save_and_ingest(
                pairing,
                date,
                opponent,
                folder,
                fields,
                {
                    "date": date,
                    "opponent": opponent,
                    "result": result,
                    "pending_name": pending_name,
                    "replace_reviewed": replace_reviewed,
                    "final_score": final_score,
                    **overrides,
                },
            )
        except BaseException as exc:
            _remove_new_files(
                [path for path in planned_xlsx if path not in xlsx_existed],
                match_media,
                media_before,
                remove_dir=not media_existed,
            )
            if isinstance(exc, UnreadableExportError):
                raise UnreadableExportError(
                    original_names.get(exc.source, exc.source), exc.reason
                ) from exc
            raise


        # Staging succeeded, so the loose .xlsx copies in data/uploads/ have
        # done their job: pack them into one zip (measured ~40% smaller) and
        # re-point the record at it. Footage is left alone on purpose - it's
        # already entropy-coded, and Film Review streams it from disk.
        pipeline.archive_sources(json_path)

        record = load_pending(json_path)
        connection = _connection()
        try:
            staged_label = len(all_match_ids(connection)) + 1
        finally:
            connection.close()

        return json_path, {
            "json_filename": json_path.name,
            "staged_label": staged_label,
            **_review_summary(record),
            "parts": [
                {
                    "index": part.index,
                    "export": part.xlsx.filename,
                    "videos": [video.filename for video in part.videos],
                }
                for part in pairing.parts
            ],
            "upload_notes": pairing.notes,
        }

    @api.post("/import")
    def do_import():
        # "xlsx_files" is the current field (one or many, a multi-part
        # recording's exports); "xlsx_file" stays accepted so anything
        # posting the older single-file field keeps working.
        xlsx_files = [
            f
            for f in (*request.files.getlist("xlsx_files"), *request.files.getlist("xlsx_file"))
            if f and f.filename
        ]
        if not xlsx_files:
            return jsonify({"error": "Please choose at least one SwingVision .xlsx export."}), 400

        video_files = [f for f in request.files.getlist("video_files") if f and f.filename]
        # The same per-match rule as the phone's /complete: a phone upload
        # of this match staging now writes the same files.
        target = _staging_target(request.form)
        if not _claim_target(target):
            return _staging_in_progress_response(same_submission=False)
        try:
            _, payload = _stage_match(xlsx_files, video_files, request.form)
        except ReviewInProgressError as exc:
            return jsonify({"error": str(exc), "review_in_progress": True}), 409
        except UnreadableExportError as exc:
            # "export": "unreadable" tells a client that sending the same
            # file again cannot help - another export has to be picked.
            return jsonify({"error": str(exc), "export": "unreadable"}), 400
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        finally:
            _release_target(target)
        return jsonify(payload)

    # --- No export: track the video -------------------------------------

    class _TrackRefused(Exception):
        """A tracking registration refused before or while saving footage.

        Attributes:
            status: The HTTP status to answer with.
            body: The JSON body (always has "error").
        """

        def __init__(self, status: int, message: str, **extra):
            super().__init__(message)
            self.status = status
            self.body = {"error": message, **extra}

    def _register_tracking(videos, fields: dict, *, start_now: bool,
                           prepared_by: str | None = None) -> tuple[dict, list[Path]]:
        """Saves one video and registers it with the tracking job store.

        The one path from footage to a tracking job, shared by the
        dashboard's "No export - track the video" form (which starts at
        once) and a phone submission with a video and no export (which is
        only prepared, and waits for Start on the laptop).

        Args:
            videos: Exactly one uploaded video (FileStorage, or the phone's
                VerifiedUpload, whose save() checks the copy's SHA-256).
            fields: `_parse_track_fields`'s result, already validated.
            start_now: Launch the tracker now (the dashboard) or only
                prepare the job (the phone).
            prepared_by: Recorded on a prepared job ("phone").

        Returns:
            (the job's status, the saved footage paths).

        Raises:
            _TrackRefused: When the video is already staged or registered
                (waiting from the phone, or being tracked), or another
                match is being tracked - before anything is written,
                except for a launch race, whose copy is removed. A
                different video against the same opponent that day is not
                refused: it is a distinct match under the next suffixed
                staged name.
        """
        filename = upload_filename(videos[0].filename, fallback="video")
        if not filename:
            raise _TrackRefused(400, "That video's filename has nothing usable in it.")

        destination = (
            webapp_config.media_dir / match_slug(fields["date"], fields["opponent"]) / filename
        )
        # Imported here rather than at the top: it brings in OpenCV, which
        # the server otherwise never loads.
        from tracking.pipeline import TrackerPipeline

        staged = TrackerPipeline(import_config=import_config).staged_path(
            destination, date=fields["date"], opponent=fields["opponent"], result=fields["result"]
        )
        if staged.exists():
            raise _TrackRefused(
                409,
                f"This video is already staged as {staged.name}. Open it from "
                "'Staged, not yet loaded' to review it.",
                json_filename=staged.name,
            )
        # Checked before the upload is written, so a refusal costs nothing.
        # Another video against this opponent that day never lands here: a
        # registered job reserves its staged name until it stages
        # (review.reserved_by_tracking_job), so staged_path gave this one the
        # next suffix - a distinct match with its own media folder. A job
        # found here is this very video's (same file name).
        current = tracking_jobs.status(staged.name)
        if not start_now and current is not None:
            raise _TrackRefused(
                409,
                "This video is already waiting to be tracked, or has been tracked, on the "
                "laptop - see Tracking on the Overview.",
                json_filename=staged.name,
            )
        if start_now and current is not None and current["state"] == "ready":
            # Sent from the phone and waiting: its copy is verified against
            # the phone's SHA-256 and its journal is kept with the job.
            # Saving this upload over it (same folder and name) and starting
            # afresh would replace both.
            raise _TrackRefused(
                409,
                "This video is already waiting to be tracked on the laptop - press Start tracking "
                "on its card under Tracking on the Overview.",
                json_filename=staged.name,
            )
        if start_now and practice_jobs.busy():
            raise _TrackRefused(409, str(practice_jobs.busy()))
        if start_now and tracking_jobs.running():
            message = (
                "This match is already being tracked."
                if current is not None and current["alive"]
                else "Another match is being tracked right now. Tracking holds about 730 MB "
                "of memory and every core it can get for hours, so one runs at a time - "
                "start this one when that finishes."
            )
            raise _TrackRefused(409, message)

        # The staged file's own folder, as an import's footage is saved: a
        # second match against that opponent that day ("..._2.json") then
        # keeps its video and manifest apart from the first match's.
        saved = save_uploaded_videos(
            videos,
            date=fields["date"],
            opponent=fields["opponent"],
            media_dir=webapp_config.media_dir,
            folder=staged.stem,
        )
        try:
            if start_now:
                status = tracking_jobs.start(
                    staged.name,
                    _track_argv(saved[0], fields, import_config.pending_dir),
                    date=fields["date"],
                    opponent=fields["opponent"],
                    video=saved[0].name,
                    journal=fields.get("journal"),
                )
            else:
                # The detector is chosen when the laptop presses Start.
                status = tracking_jobs.prepare(
                    staged.name,
                    _track_argv(
                        saved[0], {**fields, "detector_args": []}, import_config.pending_dir
                    ),
                    date=fields["date"],
                    opponent=fields["opponent"],
                    video=saved[0].name,
                    prepared_by=prepared_by,
                    journal=fields.get("journal"),
                )
        except TrackingJobConflict as exc:  # another request got there meanwhile
            # Not left behind: nothing will ever track this copy.
            for path in saved:
                path.unlink(missing_ok=True)
            raise _TrackRefused(409, str(exc)) from exc
        return status, saved

    def _carry_journal(json_filename: str, staged_as: str | None = None) -> None:
        """Writes a tracking job's pros, cons and notes onto its staged match.

        Typed with the video (on the phone or the dashboard's track form),
        they are kept with the job because the tracker's command line has
        no options for them. Once the tracker has staged the match they are
        written into the staged JSON, and finalize puts them on the match
        row as it does for an imported match. Only a field the staged match
        leaves empty is filled - text typed there since is never replaced -
        and a match already loaded is left alone (its Journal is the place
        then). Run whenever the web app looks at a staged job and before
        finalize, so a re-stage (`--restage` writes the file afresh) gets
        them back. Under the file's pending lock and saved atomically, like
        every other write to a staged match.

        Args:
            json_filename: The job's staged JSON filename.
            staged_as: The file the tracker actually staged the match as,
                when that is not the job's own name.
        """
        journal = tracking_jobs.journal(json_filename)
        if not journal:
            return
        target = staged_as or json_filename
        json_path = _resolve_pending_path(target)
        if json_path is None:
            return
        # Checked once per version of the staged file: it is megabytes for a
        # whole match, and this runs on every poll of the job list.
        checked = _journal_checked.get(target)
        if checked is not None and checked == _carry_key(json_path, journal):
            return
        with pending_lock(json_path):
            try:
                record = load_pending(json_path)
            except (OSError, ValueError):
                return  # not a staged match (yet); the next look tries again
            if record.loaded_match_id is not None or not record.tracking:
                # Not the tracker's staging: another match against that
                # opponent that day, imported from an export before the
                # tracker finished, took the name the job was keyed on.
                _journal_checked[target] = _carry_key(json_path, journal)
                return
            missing = {key: text for key, text in journal.items() if not getattr(record, key)}
            if not missing:
                _journal_checked[target] = _carry_key(json_path, journal)
                return
            for key, text in missing.items():
                setattr(record, key, text)
            record.pending_name = json_path.name
            save_pending(record, json_path.parent)
            _journal_checked[target] = _carry_key(json_path, journal)
        logger.info("Carried %s into %s", ", ".join(missing), json_path.name)

    _journal_checked: dict[str, tuple] = {}

    def _carry_key(json_path: Path, journal: dict) -> tuple | None:
        """The staged file's version and the journal a carry was checked against."""
        try:
            stat = json_path.stat()
        except OSError:
            return None
        return (stat.st_mtime_ns, stat.st_size, tuple(sorted(journal.items())))

    def _job_status(status: dict | None) -> dict | None:
        """A job's status, its journal carried first when it is staged."""
        if status is not None and status["state"] in ("staged", "staged_elsewhere"):
            _carry_journal(status["json_filename"], status.get("staged_as"))
        return status

    @api.post("/track")
    @laptop_only
    def start_tracking():
        """Saves footage and starts tracking it as its own OS process.

        Answers 202 with the job's status as soon as the process starts;
        the match is staged hours later, when the tracker finishes. Laptop
        only, like Start: it commits hours of CPU, which is never done from
        a phone (a phone sends its video through /api/submissions, where
        it waits for Start).
        """
        videos = [f for f in request.files.getlist("video_file") if f and f.filename]
        if len(videos) != 1:
            return jsonify({"error": "Choose exactly one match video to track."}), 400
        try:
            fields = _parse_track_fields(request.form)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        # Claimed like a staging, before anything is written: two
        # registrations of one match save to the same path, and the one that
        # lost the job store's race used to unlink that path - the winner's
        # copy. A phone's video-only /complete claims the same target.
        target = match_slug(fields["date"], fields["opponent"])
        if not _claim_target(target):
            return _staging_in_progress_response(same_submission=False)
        try:
            status, _ = _register_tracking(videos, fields, start_now=True)
        except _TrackRefused as exc:
            return jsonify(exc.body), exc.status
        finally:
            _release_target(target)
        return jsonify(status), 202

    @api.post("/tracking/<path:json_filename>/start")
    @laptop_only
    def tracking_start(json_filename: str):
        """Starts a job prepared from the phone, with the detector chosen here.

        Laptop only: hours of CPU are committed by someone at the laptop,
        never from a phone. Body: {"ball_detector": one of TRACK_DETECTORS}
        (optional; the default otherwise).
        """
        try:
            body = json_object_body(request)
        except BodyError as exc:
            return jsonify({"error": str(exc)}), 400
        try:
            extra = _detector_args(body.get("ball_detector"))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        try:
            status = tracking_jobs.launch_ready(Path(json_filename).name, extra)
        except TrackingJobConflict as exc:
            return jsonify({"error": str(exc)}), 409
        except TrackingJobError as exc:
            return jsonify({"error": str(exc)}), 404
        return jsonify(status), 202

    @api.get("/tracking")
    def tracking_list():
        return jsonify([_job_status(status) for status in tracking_jobs.list()])

    @api.get("/tracking/<path:json_filename>")
    def tracking_status(json_filename: str):
        status = _job_status(tracking_jobs.status(Path(json_filename).name))
        if status is None:
            return jsonify({"error": "No tracking job for that match."}), 404
        return jsonify(status)

    @api.post("/tracking/<path:json_filename>/resume")
    @laptop_only
    def tracking_resume(json_filename: str):
        """Relaunches a stopped job. Laptop only, like Start (hours of CPU)."""
        try:
            status = tracking_jobs.resume(Path(json_filename).name)
        except TrackingJobConflict as exc:
            return jsonify({"error": str(exc)}), 409
        except TrackingJobError as exc:
            return jsonify({"error": str(exc)}), 404
        return jsonify(status), 202

    @api.delete("/tracking/<path:json_filename>")
    @laptop_only
    def tracking_dismiss(json_filename: str):
        """Forgets a stopped job. Laptop only: it releases the job's staged name."""
        try:
            found = tracking_jobs.dismiss(Path(json_filename).name)
        except TrackingJobConflict as exc:
            return jsonify({"error": str(exc)}), 409
        if not found:
            return jsonify({"error": "No tracking job for that match."}), 404
        return jsonify({"dismissed": Path(json_filename).name})

    # --- Phone companion: pairing and submissions ----------------------

    def _bearer_token() -> str:
        """Reads the device token off the Authorization header.

        Returns:
            The token, or "" if the header is missing or not a Bearer one.
        """
        header = request.headers.get("Authorization", "")
        scheme, _, token = header.partition(" ")
        return token.strip() if scheme.lower() == "bearer" else ""

    def _unknown_submission():
        return jsonify({"error": "Unknown submission."}), 404

    def _sees_submission(submission_id: str) -> bool:
        """Whether this request may see and act on one submission.

        The laptop (loopback) sees every submission; a phone sees only
        the ones its device created (PairingStore.submission_owner). A
        submission with no recorded owner - made before ownership was kept
        - is the laptop's alone until its phone claims it back by its
        idempotency key (create_submission).
        """
        if is_loopback(request.remote_addr):
            return True
        owner = pairings.submission_owner(submission_id)
        return owner is not None and owner == pairings.owner_of(_bearer_token())

    def _phone_sending() -> bool:
        """A paired phone sending something (never a refused stranger)."""
        return (
            request.path.startswith("/api/submissions")
            and request.method != "GET"
            and pairings.is_paired(_bearer_token())
        )

    @api.before_request
    def keep_awake_while_a_phone_sends():
        """Resets the laptop's idle-sleep timer as each phone request arrives.

        Network traffic does not count as use, so a laptop left alone
        while a phone sends an hour-long video would sleep part-way
        through (webapp/awake.py). Reset again when the request ends, so a
        long whole-file check or staging is covered at both ends.
        """
        if _phone_sending():
            awake.stay_awake()

    @api.after_request
    def keep_awake_after_a_phone_request(response):
        """The second half of keep_awake_while_a_phone_sends."""
        if _phone_sending():
            awake.stay_awake()
        return response

    @api.before_request
    def require_paired_device():
        """Rejects any /submissions call that isn't from a paired device.

        Enforced on localhost too, not just over --lan: the phone's own
        requests arrive the same way tests' do, and a gate that switches
        itself off depending on the interface is a gate nobody can reason
        about. /pair itself is how a device gets a token, so it is exempt;
        every other route here predates the LAN flag and is unaffected.

        Every route under /submissions/<submission_id> - present and
        future - is also held to ownership here, in one place: another
        phone's submission answers exactly as an unknown id does (404), so
        a phone cannot even learn that it exists. And while a submission
        is being staged, nothing but /complete (which answers "already
        being staged") may change or remove it: staging reads its files
        for minutes, and a delete or reset under it used to leave a
        half-removed folder and a staged match with no submission.
        """
        if not request.path.startswith("/api/submissions"):
            return None
        if not pairings.is_paired(_bearer_token()):
            return (
                jsonify({"error": "This device isn't paired. Pair it with a code first."}),
                401,
            )
        submission_id = (request.view_args or {}).get("submission_id")
        if submission_id is not None and not _sees_submission(str(submission_id)):
            return _unknown_submission()
        if (
            submission_id is not None
            and request.method != "GET"
            and request.endpoint != f"{api.name}.complete_submission"
            and _is_staging(str(submission_id))
        ):
            return _changing_while_staging_response()
        return None

    def _minutes(seconds: int) -> str:
        """Seconds as plain words, rounded up to whole minutes ("1 minute")."""
        minutes = max(1, -(-int(seconds) // 60))
        return f"{minutes} minute" if minutes == 1 else f"{minutes} minutes"

    @api.post("/pair")
    def pair():
        """Redeems a pairing code for a device token.

        A phone pairing again sends the token it already holds - as a
        Bearer header, or as a "replaces" field - and that token is revoked
        once the code is accepted, so one phone is one entry on the laptop.
        The store revokes only a token that is actually paired and only
        when the code is valid, so this route cannot be used to revoke
        anything without both.
        """
        body = _json_object()
        if body is None:
            # Not a guess at a code: refused before the guess limits count it.
            return _not_a_json_object()
        replaces = body.get("replaces")
        replaced = (_bearer_token(), replaces.strip() if isinstance(replaces, str) else "")
        # Wrong guesses are limited per address and in total
        # (pairing.PairingLimits); the laptop itself is never limited.
        address = None if is_loopback(request.remote_addr) else str(request.remote_addr or "")
        try:
            device = pairings.redeem(
                str(body.get("code", "")).strip(),
                str(body.get("device_name", "") or "phone"),
                replaces=replaced,
                address=address,
            )
        except PairingLocked as locked:
            wait = _minutes(locked.retry_after_seconds)
            error = (
                "Too many wrong pairing codes have been tried on this network. Make a new "
                f"code on the laptop and use it, or wait {wait}."
                if locked.everyone
                else f"Too many wrong codes from this phone. Wait {wait}, then try again "
                "with the code on the laptop."
            )
            response = jsonify(
                {
                    "error": error,
                    "pairing": "locked",
                    "retry_after_seconds": locked.retry_after_seconds,
                }
            )
            response.headers["Retry-After"] = str(locked.retry_after_seconds)
            return response, 429
        if device is None:
            # Mistyped, used and expired codes answer alike on purpose; the
            # lifetime is the configured one, not a hardcoded "five minutes".
            lifetime = _minutes(pairings.code_ttl_seconds)
            return (
                jsonify(
                    {
                        "error": (
                            "That code didn't work - check the 8 digits, or make a new one "
                            f"on the laptop (a code works once, for {lifetime})."
                        ),
                        "code_ttl_seconds": pairings.code_ttl_seconds,
                    }
                ),
                401,
            )
        return jsonify(
            {"token": device.token, "device_name": device.name, "paired_at": device.paired_at}
        )

    @api.delete("/pair")
    def unpair():
        """Revokes a paired device's token.

        A device may revoke its own token (the one it sends) - a fresh
        start: nothing is kept for a later `replaces` to claim its uploads
        with. From the laptop itself (loopback), any device's token may be
        revoked by giving it in the body - the way to cut off a lost phone;
        that phone's owner id is kept, as for the laptop page's revoke, so
        the same phone can pair again and carry on (pairing.PairingStore
        .revoke).
        """
        body = request.get_json(force=True, silent=True)
        body = body if isinstance(body, dict) else {}
        token = _bearer_token()
        by_the_laptop = bool(body.get("token")) and request.remote_addr in _LOOPBACK
        if by_the_laptop:
            token = str(body["token"])
        if not token or not pairings.revoke(token, remember_owner=by_the_laptop):
            return jsonify({"error": "No paired device has that token."}), 404
        return jsonify({"revoked": True})

    staging_guard = threading.Lock()
    staging_now: set[str] = set()
    # Staging targets in use: two different submissions (or a phone
    # submission and the web form) for the same date and opponent write the
    # same data/uploads/ and data/media/ files, so only one may stage at a
    # time. Keyed on match_slug, the prefix every one of those names shares.
    targets_now: set[str] = set()

    def _staging_target(fields) -> str | None:
        """The match a staging call would write to, or None if it can't say.

        Args:
            fields: Anything with .get() carrying the intake fields.

        Returns:
            match_slug(date, opponent), or None when the fields don't
            validate - staging then refuses before writing anything, so
            there is nothing to serialise.
        """
        try:
            date, opponent, _ = _validate_match_fields(fields)
        except ValueError:
            return None
        return match_slug(date, opponent)

    def _claim_target(target: str | None) -> bool:
        """Marks a staging target as in use; False if it already was."""
        if target is None:
            return True
        with staging_guard:
            if target in targets_now:
                return False
            targets_now.add(target)
            return True

    def _release_target(target: str | None) -> None:
        """Frees a staging target claimed by _claim_target."""
        if target is not None:
            with staging_guard:
                targets_now.discard(target)

    def _is_staging(submission_id: str) -> bool:
        """Whether /complete is staging this submission right now."""
        with staging_guard:
            return submission_id in staging_now

    def _changing_while_staging_response():
        """The 409 for changing or removing a submission while it stages.

        Marked like /complete's own "already being staged" answer, so the
        phone reads it the same way: wait, then look again.
        """
        return (
            jsonify(
                {
                    "error": (
                        "This upload is being staged on the laptop right now, so it can't be "
                        "changed or removed until that finishes. Try again in a few minutes."
                    ),
                    "staging": "in_progress",
                }
            ),
            409,
        )

    def _staging_in_progress_response(same_submission: bool):
        """The 409 a /complete or /import gets while the same match stages.

        "staging" lets the phone tell this 409 apart from the disk-space
        and missing-bytes ones without matching words.
        """
        error = (
            "This is already being staged on the laptop. Try again in a few minutes."
            if same_submission
            else "Another upload of this match is being staged on the laptop right now. "
            "Try again in a few minutes."
        )
        return jsonify({"error": error, "staging": "in_progress"}), 409

    @api.get("/submissions")
    def list_submissions():
        # The phone-facing list: no laptop paths (Submission.phone_view),
        # and only this phone's own submissions (the laptop sees all).
        return jsonify(
            [
                submission.phone_view()
                for submission in submissions.list()
                if _sees_submission(submission.submission_id)
            ]
        )

    @api.post("/submissions")
    def create_submission():
        """Records a submission, owned by the device that sent it.

        A retry with the same idempotency key answers with the original -
        but only to the device that owns it. The key is the phone's own
        random UUID, so a submission with no recorded owner (made before
        ownership was kept) is claimed by the first device to send its key;
        another device sending a key already owned gets 409 and nothing.
        """
        body = _json_object()
        if body is None:
            return _not_a_json_object()
        try:
            if is_practice_metadata(body.get("metadata")):
                # A wall-practice video: a date and a note, never a match.
                metadata = validate_practice_metadata(body.get("metadata"))
            else:
                metadata = validate_metadata(body.get("metadata", {}))
            if not is_practice_metadata(metadata) and _wants_tracking(metadata):
                # A video with no export: the tracker's answers are checked
                # now, while the phone still holds the form, by the same
                # validator as the dashboard's tracking form.
                _parse_track_fields(metadata)
            submission, created = submissions.create(metadata, body.get("idempotency_key", ""))
        except ValueError as exc:  # SubmissionError is one
            return jsonify({"error": str(exc)}), 400
        caller = pairings.owner_of(_bearer_token())
        owner = (
            pairings.claim_submission(submission.submission_id, caller)
            if caller is not None
            else None
        )
        if owner != caller:
            return (
                jsonify({"error": "That idempotency key belongs to another device's upload."}),
                409,
            )
        return jsonify(submission.phone_view()), 201 if created else 200

    @api.put("/submissions/<submission_id>/files/<slot>")
    def upload_chunk(submission_id: str, slot: str):
        if submissions.get(submission_id) is None:
            return jsonify({"error": "Unknown submission."}), 404
        try:
            start, end, total = parse_content_range(request.headers.get("Content-Range"))
            if (request.content_length or 0) > webapp_config.max_chunk_bytes:
                raise SubmissionError(
                    f"A chunk may carry at most {webapp_config.max_chunk_bytes} bytes."
                )
            # Spooled and hashed as it arrives, never read into memory
            # whole; written to the slot only if X-Chunk-SHA256 matches.
            result = submissions.write_chunk(
                submission_id,
                slot,
                start,
                end,
                total,
                request.stream,
                chunk_sha256=request.headers.get(CHUNK_SHA256_HEADER),
            )
        except IntegrityMismatch as exc:
            # Nothing was recorded: the phone resends this chunk.
            return jsonify({"error": str(exc), "integrity": "chunk_mismatch"}), 422
        except InsufficientSpace as exc:
            # Refused before a byte was written. 409, not 507: the phone
            # retries every 5xx silently as a network wait, so a 507 would
            # never show these words; a 409 is shown to the person.
            return jsonify({"error": str(exc), "disk": "insufficient"}), 409
        except SubmissionConflict as exc:
            return jsonify({"error": str(exc)}), 409
        except SubmissionError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(result.to_dict())

    @api.post("/submissions/<submission_id>/files/<slot>/sha256")
    def declare_file_sha256(submission_id: str, slot: str):
        """Takes the phone's whole-file SHA-256 and checks the stored file.

        200 when the file on disk hashes to it (verified), 202 when it is
        recorded but bytes are still missing, 422 on a mismatch - the
        verdict is kept on the slot and /complete refuses until the phone
        re-declares or resends the file.
        """
        if submissions.get(submission_id) is None:
            return jsonify({"error": "Unknown submission."}), 404
        body = request.get_json(force=True, silent=True)
        body = body if isinstance(body, dict) else {}
        try:
            state = submissions.declare_sha256(submission_id, slot, str(body.get("sha256", "")))
        except IntegrityMismatch as exc:
            current = submissions.get(submission_id)
            held = current.slots.get(slot) if current is not None else None
            return (
                jsonify(
                    {
                        "error": str(exc),
                        "integrity": "file_mismatch",
                        **(held.to_dict() if held is not None else {}),
                    }
                ),
                422,
            )
        except SubmissionConflict as exc:
            return jsonify({"error": str(exc)}), 409
        except SubmissionError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(state.to_dict()), 200 if state.verified else 202

    @api.delete("/submissions/<submission_id>/files/<slot>")
    def reset_file(submission_id: str, slot: str):
        """Drops one file's bytes so the phone can send it again from zero."""
        try:
            dropped = submissions.reset_slot(submission_id, slot)
        except SubmissionConflict as exc:
            return jsonify({"error": str(exc)}), 409
        except SubmissionError as exc:
            return jsonify({"error": str(exc)}), 404
        if not dropped:
            return jsonify({"error": "No such file in this submission."}), 404
        return jsonify({"reset": slot})

    def _upload_manifest(
        submission: Submission, uploads: list[VerifiedUpload], json_path: Path
    ) -> tuple[Path, dict]:
        """Writes the audit record of what was verified and where it went.

        Every staged copy was already re-read and matched by
        VerifiedUpload.save(). An export has since been packed into the
        match's zip by archive_sources, so its member is read back out and
        hashed once more here.

        Args:
            submission: The submission as verified.
            uploads: The VerifiedUpload objects staging saved.
            json_path: The staged pending JSON.

        Returns:
            (manifest path, manifest dict).

        Raises:
            UploadIntegrityError: If a file was not staged, or a staged
                copy no longer matches.
        """
        record = load_pending(json_path)
        return _write_upload_manifest(
            submission,
            uploads,
            json_filename=json_path.name,
            media_folder=_media_folder(record),
            archive=Path(record.source_archive) if record.source_archive else None,
        )

    def _write_upload_manifest(
        submission: Submission,
        uploads: list[VerifiedUpload],
        *,
        json_filename: str,
        media_folder: str,
        archive: Path | None,
    ) -> tuple[Path, dict]:
        """_upload_manifest's body, for a match that may not be staged yet.

        A video sent for tracking has no pending JSON until the tracker
        finishes, so its caller names the staged file and folder itself.

        Args:
            submission: The submission as verified.
            uploads: The VerifiedUpload objects staging saved.
            json_filename: The staged JSON's filename (now or to come).
            media_folder: The match's media folder; the manifest is
                written beside it as <folder>.upload-manifest.json.
            archive: The exports' zip, when there is one.

        Returns:
            (manifest path, manifest dict).

        Raises:
            UploadIntegrityError: If a file was not staged, or a staged
                copy no longer matches.
        """
        files = []
        for upload in uploads:
            state = submission.slots[str(upload.filename)]
            if upload.saved_to is None:
                raise UploadIntegrityError(f"{upload.filename} was never staged.")
            # The full staged location goes in the manifest on disk (and the
            # loopback-only inbox); phone-facing replies use phone_view().
            entry = {
                "slot": state.slot,
                "kind": "export" if state.slot.lower().endswith(".xlsx") else "video",
                "bytes": state.total_bytes,
                "phone_sha256": state.client_sha256,
                "server_sha256": state.server_sha256,
                "server_verified_at": state.verified_at,
                "chunks_hashed": state.chunks_hashed,
                "chunks_rejected": state.chunks_rejected,
                "staged_sha256": upload.staged_sha256,
                "staged_verified_at": upload.staged_verified_at,
            }
            if upload.saved_to.exists():
                entry["staged_as"] = str(upload.saved_to)
            elif archive is not None and archive.exists():
                entry["archived_sha256"] = verify_zip_member(
                    archive, upload.saved_to.name, str(state.client_sha256)
                )
                entry["archived_verified_at"] = now()
                entry["staged_as"] = f"{archive}::{upload.saved_to.name}"
            else:
                # The error text reaches the phone and is stored as the
                # submission's reason, so it names no laptop folder; the
                # full location is logged here on the laptop.
                logger.error(
                    "Staged copy of %s missing from %s", upload.filename, upload.saved_to
                )
                raise UploadIntegrityError(
                    f"{upload.filename}'s staged copy is missing from the laptop's "
                    "staging folders."
                )
            files.append(entry)
        manifest = {
            "format": MANIFEST_FORMAT,
            "version": MANIFEST_VERSION,
            "submission_id": submission.submission_id,
            "idempotency_key": submission.idempotency_key,
            "json_filename": json_filename,
            "staged_at": now(),
            "hash": "sha256",
            "all_verified": True,
            "note": (
                "Every file is the original bytes the phone sent - no compression or "
                "transcoding. phone_sha256 is the phone's digest, server_sha256 the "
                "submission copy's, staged_sha256 the staged copy's (and archived_sha256 "
                "an export's zip member's); all are equal."
            ),
            "files": files,
        }
        path = webapp_config.media_dir / f"{media_folder}.upload-manifest.json"
        write_manifest(path, manifest)
        return path, manifest

    def _same_export_notes(manifest: dict, json_path: Path) -> list[str]:
        """Notes naming earlier phone uploads whose export bytes are identical.

        A typo in the date or opponent on the phone stages the same export
        again under another name, silently. Every phone upload's manifest
        already records each export's phone_sha256, so a repeat is found by
        comparing digests. Informational only, like every other upload note:
        it never blocks staging. Only matches still staged are named; a
        manifest that can't be read is skipped.

        Args:
            manifest: This upload's manifest, as _upload_manifest wrote it.
            json_path: This upload's staged pending JSON.

        Returns:
            At most one note. It names every earlier staged match with the
            same export, in name order, and gives the advice once - the
            same export uploaded eight times must not become seven notes
            repeating each other and hiding every other note.
        """
        exports = {
            str(entry.get("phone_sha256")): str(entry.get("slot"))
            for entry in manifest.get("files", [])
            if entry.get("kind") == "export" and entry.get("phone_sha256")
        }
        if not exports:
            return []
        repeats: dict[str, str] = {}
        for path in sorted(webapp_config.media_dir.glob("*.upload-manifest.json")):
            try:
                earlier = json.loads(path.read_text(encoding="utf-8"))
                earlier_name = str(earlier["json_filename"])
                earlier_files = list(earlier.get("files", []))
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                logger.warning("Skipping unreadable upload manifest %s: %s", path.name, exc)
                continue
            if earlier_name == json_path.name or _resolve_pending_path(earlier_name) is None:
                continue
            for entry in earlier_files:
                if not isinstance(entry, dict) or entry.get("kind") != "export":
                    continue
                slot = exports.get(str(entry.get("phone_sha256")))
                if slot is not None:
                    repeats.setdefault(earlier_name, slot)
        if not repeats:
            return []
        if len(repeats) == 1:
            ((name, slot),) = repeats.items()
            return [
                f"{slot} is the same export, byte for byte, as the one already staged as "
                f"{name}. If both are meant to be the same match, the date or opponent may "
                "have been mistyped on the phone - check before finalizing either one."
            ]
        by_slot: dict[str, list[str]] = {}
        for name, slot in sorted(repeats.items()):
            by_slot.setdefault(slot, []).append(name)
        clauses = [
            f"{slot} is the same export, byte for byte, as the "
            + (
                f"one already staged as {names[0]}"
                if len(names) == 1
                else f"{len(names)} already staged as {_join_names(names)}"
            )
            for slot, names in sorted(by_slot.items())
        ]
        return [
            "; ".join(clauses)
            + f". That is {len(repeats)} earlier matches. If they are all meant to be the "
            "same match, the date or opponent may have been mistyped on the phone - check "
            "before finalizing any of them."
        ]

    def _join_names(names: list[str]) -> str:
        """Joins two or more file names as plain English: "a and b", "a, b and c".

        Args:
            names: The names, at least two, in the order to list them.

        Returns:
            The names joined with commas and a final "and".
        """
        return f"{', '.join(names[:-1])} and {names[-1]}"

    @api.post("/submissions/<submission_id>/consent")
    def confirm_consent(submission_id: str):
        """Records the uploader's recording-consent tick on their upload.

        For an upload already on the laptop that was sent without it (an
        older phone page): /complete refuses it with ``consent: "missing"``
        and the phone confirms here, then completes - nothing is sent
        again. Ownership and the staging lock are enforced by
        require_paired_device, as for every route under a submission.
        """
        body = _json_object()
        if body is None:
            return _not_a_json_object()
        if not consent_given(body.get("recording_consent")):
            return jsonify(
                {"error": "Tick the box to confirm everyone filmed agreed to being recorded."}
            ), 400
        try:
            confirmed = submissions.record_consent(submission_id)
        except SubmissionConflict as exc:
            return jsonify({"error": str(exc)}), 409
        if confirmed is None:
            return _unknown_submission()
        return jsonify(confirmed.phone_view())

    @api.post("/submissions/<submission_id>/complete")
    def complete_submission(submission_id: str):
        submission = submissions.get(submission_id)
        if submission is None:
            return jsonify({"error": "Unknown submission."}), 404
        if submission.json_filename:
            # Already staged. A retry must not re-run ingest() and
            # overwrite the pending JSON someone may be reviewing - but it
            # must still answer like the first call did (the phone retries
            # when iOS suspended the page mid-staging, and would otherwise
            # report no flags).
            return jsonify(_already_staged(submission))
        refusal = consent_refusal(submission.metadata)
        if refusal is not None:
            # Checked by the laptop, not only by the phone's form. Nothing is
            # changed: the phone confirms (POST .../consent) and asks again.
            return jsonify({"error": refusal, "consent": "missing"}), 409
        # Staging a 10 GB recording takes minutes (hash, copy, re-read). A
        # phone that timed out and retried, or the laptop's "Stage now"
        # pressed meanwhile, must not start a second copy over the first.
        with staging_guard:
            if submission_id in staging_now:
                return _staging_in_progress_response(same_submission=True)
            staging_now.add(submission_id)
        try:
            # Another submission for the same match writes the same files:
            # refused while one stages, instead of both failing part-way on
            # files the other holds open. Nothing is marked failed - the
            # phone simply sends /complete again.
            target = _staging_target(submission.metadata)
            if not _claim_target(target):
                return _staging_in_progress_response(same_submission=False)
            try:
                return _complete_submission(submission_id, submission)
            finally:
                _release_target(target)
        finally:
            with staging_guard:
                staging_now.discard(submission_id)

    def _already_staged(submission: Submission) -> dict[str, object]:
        """A repeated /complete's answer for a submission already staged.

        The pairing details come from what the first call stored on the
        submission; flags and import notes are re-read from the pending
        JSON. If that file can no longer be read, they are left out rather
        than reported as none.

        Args:
            submission: A submission with json_filename set.

        Returns:
            The submission, its stored staging summary and its review summary.
        """
        payload = submission.phone_view() | (submission.staged_summary or {})
        if "tracking" in payload:
            # Registered for tracking: say where the job is now, not where
            # it was when the phone first asked.
            live = _job_status(tracking_jobs.status(str(submission.json_filename)))
            if live is not None:
                payload["tracking"] = _tracking_summary(live)
        json_path = _resolve_pending_path(str(submission.json_filename))
        if json_path is None and "tracking" in payload:
            # Waiting for (or in) tracking: the tracker writes the staged
            # file, so there is none yet - nothing is missing.
            return payload
        if json_path is None:
            logger.warning(
                "Submission %s: staged file %s is gone", submission.submission_id,
                submission.json_filename,
            )
            return payload
        try:
            record = load_pending(json_path)
        except (OSError, ValueError) as exc:
            logger.warning("Unreadable staged match %s: %s", json_path.name, exc)
            return payload
        return payload | _review_summary(record)

    def _complete_submission(submission_id: str, submission: Submission):
        """complete_submission's body, run with that submission marked as staging."""
        if is_practice_metadata(submission.metadata):
            # Kept as a practice session for the laptop; no match is staged.
            return practice_routes.complete(submission_id, submission)
        if submission.incomplete_slots:
            waiting = ", ".join(submission.incomplete_slots)
            return jsonify(
                {
                    "error": (
                        f"The laptop is still missing part of {waiting}. Press Try again on "
                        "the phone: only the missing part is sent."
                    )
                }
            ), 409
        track_fields = None
        if not submission.export_slots:
            # No export: a single video is tracked on the laptop instead.
            if len(submission.video_slots) != 1:
                return (
                    jsonify(
                        {
                            "error": (
                                "Send a SwingVision .xlsx export, or exactly one video to "
                                "track on the laptop - the tracker reads one video at a time."
                            )
                        }
                    ),
                    409,
                )
            try:
                track_fields = _parse_track_fields(submission.metadata)
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400
        # "Not one byte lost or altered" is the requirement, so a file whose
        # whole-file SHA-256 the phone never declared (an older phone page)
        # is not staged at all - there would be nothing to check it against.
        if submission.undeclared_slots:
            missing = ", ".join(submission.undeclared_slots)
            return (
                jsonify(
                    {
                        "error": (
                            f"No SHA-256 was declared for: {missing}, so it can't be verified "
                            "and nothing was staged. Reload the phone page (an older page "
                            "doesn't send one) and send again - bytes already here are kept."
                        ),
                        "integrity": "undeclared",
                    }
                ),
                409,
            )
        for name in submission.unverified_slots:
            try:
                submissions.verify_slot(submission_id, name)
            except IntegrityMismatch as exc:
                return jsonify({"error": str(exc), "integrity": "file_mismatch"}), 422
        submission = submissions.get(submission_id)
        if submission is None:
            return jsonify({"error": "Unknown submission."}), 404
        if submission.unverified_slots:
            waiting = ", ".join(submission.unverified_slots)
            return jsonify(
                {
                    "error": (
                        f"{waiting} not checked yet. Press Try again on the phone: only what "
                        "is missing is sent."
                    )
                }
            ), 409
        # Staging copies every file while the submission's copy still
        # exists. Refused here, the submission stays as it is (not failed):
        # once space is freed, /complete is simply sent again.
        try:
            submissions.check_free_space(submission)
        except InsufficientSpace as exc:
            # 409 so the phone shows the words (it retries any 5xx silently).
            return jsonify({"error": str(exc), "disk": "insufficient"}), 409

        if track_fields is not None:
            return _register_submission_for_tracking(submission_id, submission, track_fields)

        try:
            with assembled_uploads(submissions, submission) as (xlsx_files, video_files):
                json_path, payload = _stage_match(xlsx_files, video_files, submission.metadata)
                uploads = [*xlsx_files, *video_files]
            manifest_path, manifest = _upload_manifest(submission, uploads, json_path)
        except UploadIntegrityError as exc:
            logger.error("Submission %s: a staged copy did not verify: %s", submission_id, exc)
            submissions.mark_failed(submission_id, str(exc))
            return jsonify({"error": str(exc), "integrity": "staged_copy_mismatch"}), 422
        except Exception as exc:  # noqa: BLE001 - recorded on the submission, not swallowed
            # Deliberately broad: a truncated or non-SwingVision upload
            # surfaces as anything from ValueError to BadZipFile, and the
            # phone's only useful outcome either way is a `failed`
            # submission carrying the reason, which it can retry. Letting
            # it 500 would leave the submission stuck in `uploading`
            # with nothing to show the user.
            logger.exception("Staging submission %s failed", submission_id)
            reason = _staging_failure_reason(exc)
            submissions.mark_failed(submission_id, reason)
            body: dict[str, object] = {"error": reason}
            if isinstance(exc, UnreadableExportError):
                # Staging the same bytes again would fail the same way: the
                # phone offers to start over with another export instead.
                body["export"] = "unreadable"
            return jsonify(body), 400

        payload["upload_notes"] = [
            *payload["upload_notes"],
            *_same_export_notes(manifest, json_path),
        ]
        manifest = {**manifest, "path": str(manifest_path)}
        staged_summary = {
            key: payload[key] for key in ("staged_label", "parts", "upload_notes")
        }
        staged = submissions.mark_staged(
            submission_id, payload["json_filename"], manifest, staged_summary
        )
        # The files now live in data/uploads/ (archived) and data/media/,
        # where the existing rules own them, so the staging copies go - only
        # once the submission says staged: if the laptop stops before that,
        # a repeat /complete needs them to stage it again (the phone skips
        # files the laptop has verified, so it would never resend them).
        submissions.clear_files(submission_id)
        return jsonify(staged.phone_view() | payload)

    def _tracking_summary(status: dict) -> dict[str, object]:
        """The part of a tracking job's status a phone is shown."""
        return {
            key: status.get(key)
            for key in ("json_filename", "state", "video", "loaded_match_id")
        }

    def _undo_tracking_registration(registered: tuple[str, list[Path]] | None) -> None:
        """Removes a job this /complete prepared, and the copy it saved.

        Only what this call wrote: `_register_tracking` refuses before
        writing when a job for the match exists, and /complete holds the
        match's staging claim, so no other request saved these paths. A job
        already started meanwhile (Start pressed on the laptop in that
        moment) is left alone with its video - the server never pulls the
        footage from under a run.

        Args:
            registered: (the job's staged JSON filename, the saved paths),
                or None when the job was never prepared.
        """
        if registered is None:
            return
        json_filename, saved = registered
        try:
            tracking_jobs.dismiss(json_filename)
        except TrackingJobConflict:
            logger.error(
                "Tracking of %s started while its registration failed; left as it is",
                json_filename,
            )
            return
        for path in saved:
            path.unlink(missing_ok=True)

    def _interrupted_registration(
        submission: Submission, upload: VerifiedUpload, refused: "_TrackRefused"
    ) -> tuple[dict, list[Path]] | None:
        """A tracking registration this submission made before the laptop stopped.

        /complete prepares the job and saves the video, then marks the
        submission staged. If the web app died in between (Ctrl+C, a crash,
        the laptop shut down), the job waits as "ready" while the
        submission still says uploading, and every repeat /complete was
        refused as "already waiting" - the phone could never finish. It is
        taken as this submission's own only when the job has never been
        started, names this video, no other submission is staged as it, and
        the saved copy hashes to this submission's SHA-256 (re-read from
        disk now).

        Args:
            submission: The submission being completed.
            upload: Its video, as assembled_uploads opened it.
            refused: The refusal _register_tracking gave.

        Returns:
            (the job's status, [the saved video]) - with ``upload`` marked
            as saved there, verified - or None when it is not this
            submission's (the refusal then stands).
        """
        json_filename = refused.body.get("json_filename")
        if refused.status != 409 or not json_filename:
            return None
        status = tracking_jobs.status(str(json_filename))
        if status is None or status.get("state") != "ready":
            return None
        name = secure_filename(str(upload.filename))
        video = webapp_config.media_dir / Path(str(json_filename)).stem / name
        if status.get("video") != name or not video.is_file():
            return None
        if any(
            other.json_filename == json_filename
            and other.submission_id != submission.submission_id
            for other in submissions.list()
        ):
            return None
        digest, size = sha256_file(video)
        if digest != upload.expected_sha256 or size != upload.expected_bytes:
            return None
        upload.saved_to = video
        upload.staged_sha256 = digest
        upload.staged_verified_at = now()
        logger.info(
            "Submission %s: finishing a tracking registration cut off before it was staged (%s)",
            submission.submission_id,
            json_filename,
        )
        return status, [video]

    def _register_submission_for_tracking(
        submission_id: str, submission: Submission, fields: dict
    ):
        """A verified video-only submission, registered for tracking.

        Saved and registered through `_register_tracking` - the dashboard
        form's own path - but only prepared: it waits on the laptop's
        Overview for someone to press Start. The submission is marked
        staged (its files have moved to the media folder), naming the
        staged file the tracker will write.

        All or nothing: if anything fails once the job is prepared (the
        manifest write on a full disk, a staged copy that no longer
        verifies), the job and the copy this call saved are removed again
        before the submission is marked failed. Otherwise the job waited
        while the submission said failed, and every repeat /complete was
        refused as "already waiting"; now a repeat simply runs again.
        """
        registered: tuple[str, list[Path]] | None = None
        try:
            with assembled_uploads(submissions, submission) as (_, video_files):
                try:
                    status, saved = _register_tracking(
                        video_files, fields, start_now=False, prepared_by="phone"
                    )
                    registered = (status["json_filename"], saved)
                except _TrackRefused as refused:
                    resumed = _interrupted_registration(submission, video_files[0], refused)
                    if resumed is None:
                        raise
                    # This very submission's registration, cut off before it
                    # was marked staged (the laptop stopped): finish it. Not
                    # undone on a later failure - it was not made by this call.
                    status, saved = resumed
                uploads = list(video_files)
            manifest_path, manifest = _write_upload_manifest(
                submission,
                uploads,
                json_filename=status["json_filename"],
                media_folder=saved[0].parent.name,
                archive=None,
            )
        except _TrackRefused as exc:
            # Nothing was written; the submission stays as it is.
            return jsonify(exc.body), exc.status
        except UploadIntegrityError as exc:
            logger.error("Submission %s: a staged copy did not verify: %s", submission_id, exc)
            _undo_tracking_registration(registered)
            submissions.mark_failed(submission_id, str(exc))
            return jsonify({"error": str(exc), "integrity": "staged_copy_mismatch"}), 422
        except Exception as exc:  # noqa: BLE001 - recorded on the submission, as for an export
            logger.exception("Registering submission %s for tracking failed", submission_id)
            _undo_tracking_registration(registered)
            reason = _staging_failure_reason(exc)
            submissions.mark_failed(submission_id, reason)
            return jsonify({"error": reason}), 400

        notes = [
            "No export was sent, so this match is tracked from the video on the laptop. "
            "It waits there: press Start under Tracking on the laptop's Overview. Tracking "
            "takes hours (most of a night for a whole match), and the match is ready to "
            "review when it finishes."
        ]
        if fields.get("journal"):
            notes.append(
                "Your pros, cons and notes are kept with the video and added to the match "
                "when tracking stages it."
            )
        summary = {
            "staged_label": None,
            "parts": [{"index": 1, "export": None, "videos": [status["video"]]}],
            "upload_notes": notes,
            "tracking": _tracking_summary(status),
        }
        manifest = {**manifest, "path": str(manifest_path)}
        try:
            staged = submissions.mark_staged(
                submission_id, status["json_filename"], manifest, summary
            )
        except Exception:
            # Undone like a failed manifest write: the submission still
            # holds its verified files (they are cleared only below), so a
            # repeat /complete registers it again from the start.
            _undo_tracking_registration(registered)
            manifest_path.unlink(missing_ok=True)
            raise
        # Only once the submission says staged: until then a repeat
        # /complete needs these copies to register it again.
        submissions.clear_files(submission_id)
        return jsonify(staged.phone_view() | summary | {"json_filename": status["json_filename"]})

    @api.delete("/submissions/<submission_id>")
    def delete_submission(submission_id: str):
        if not submissions.delete(submission_id):
            return _unknown_submission()
        pairings.forget_submission(submission_id)
        return jsonify({"deleted": submission_id})

    # The laptop's side of the same stores: pairing QR, inbox, stage.
    register_companion_routes(
        api,
        pairings=pairings,
        submissions=submissions,
        complete=complete_submission,
        webapp_config=webapp_config,
        is_staging=_is_staging,
        refuse_while_staging=_changing_while_staging_response,
    )

    @api.get("/pending")
    def pending_matches():
        """Lists staged matches still waiting on review.

        Without this the review modal is only reachable in the same browser
        session as the upload that staged it - a staged match whose tab was
        closed could only be revisited by re-uploading the whole thing,
        footage included.
        """
        pending_dir = import_config.pending_dir
        if not pending_dir.is_dir():
            return jsonify([])
        records = []
        for json_path in sorted(pending_dir.glob("*.json")):
            try:
                records.append((json_path, load_pending(json_path)))
            except (OSError, ValueError):
                continue  # a half-written or hand-edited file isn't fatal here
        claimed = frozenset(
            r.loaded_match_id for _, r in records if r.loaded_match_id is not None
        )
        connection = _connection() if import_config.db_path.exists() else None
        staged = []
        try:
            for json_path, record in records:
                if record.loaded_match_id is not None:
                    continue  # finalized: it is in the stats now, not waiting on review
                # Finalized before loaded_match_id was recorded: finalize would
                # refuse it, so it is listed as loaded, with why, not as waiting.
                legacy = connection is not None and is_loaded(connection, record, claimed)
                staged.append(_pending_entry(json_path, record, legacy))
        finally:
            if connection is not None:
                connection.close()
        return jsonify(staged)

    def _pending_entry(json_path: Path, record, legacy: bool) -> dict:
        """One staged match as GET /api/pending lists it."""
        points = [p for set_record in record.sets for p in set_record.points]
        entry = {
            "json_filename": json_path.name,
            "date": record.date,
            "opponent": record.opponent,
            "total_points": len(points),
            # The same count finalize() gates on, so "0 left" really
            # means it can be finalized.
            "flags_remaining": len(unresolved_flags(record)),
            # Open "Games & sets" discrepancies: finalize gates on these too.
            "games_remaining": len(games_review.unresolved(record)),
            "loaded": legacy,
            "confirmed_by_footage": sum(1 for p in points if p.confirmed_by == "footage"),
            # Tracked from video rather than imported from an export.
            "source": "tracker" if record.tracking else "export",
        }
        if legacy:
            entry["note"] = (
                f"A match on {record.date} against {record.opponent} is already in your "
                "stats, and this file was staged before Rally AI recorded which match it "
                "became - so it cannot be loaded again. If it is a different match, stage "
                "it again with its own date or opponent."
            )
        return entry

    @api.get("/pending/<path:json_filename>")
    def pending_detail(json_filename: str):
        json_path = _resolve_pending_path(json_filename)
        if json_path is None:
            return jsonify({"error": "Pending match not found."}), 404

        record, failure = _load(json_path)
        if failure:
            return failure
        shots_by_point = pipeline.shots_by_point(record) or {}
        match_tracking = None
        point_view = None
        if record.tracking:
            # Imported only for a tracked match: it brings in the tracker.
            from tracking.review_view import match_provenance, point_provenance

            match_tracking = match_provenance(record.tracking)
            point_view = point_provenance
        points = []
        set_aside = games_review.not_played_points(record)
        for set_record in record.sets:
            for point in set_record.points:
                # A point with no winner is shown whatever its flag says:
                # it cannot be finalized until a person has chosen.
                if not point.needs_review and point.point_won is not None:
                    continue
                # Marked as not played in Games & sets: left out of the
                # match, so there is nothing to confirm.
                if point.source_point_number in set_aside:
                    continue
                shots = (
                    shots_by_point.get(point.source_point_number, [])
                    if point.source_point_number is not None
                    else []
                )
                # A tracked point's shots carry their correction state, so
                # the review modal can show and fix events (benchmark_api).
                edits = (
                    {
                        s.row["shot_number"]: s
                        for s in corrections.current_shots(
                            record.tracking, point.source_point_number
                        )
                        if s.status != "deleted"
                    }
                    if record.tracking and point.source_point_number is not None
                    else {}
                )
                points.append(
                    {
                        "set_number": set_record.set_number,
                        "game_number": point.game_number,
                        "point_number": point.point_number,
                        "point_end_type": point.point_end_type,
                        "point_won": point.point_won,
                        "net_approach": point.net_approach,
                        # Serve facts, shown read-only: they reach SQL with
                        # the point, so the reviewer sees what they say.
                        "is_serving": point.is_serving,
                        "first_serve_in": point.first_serve_in,
                        "second_serve_in": point.second_serve_in,
                        "ai_suggested_point_end_type": point.ai_suggested_point_end_type,
                        "ai_suggestion_reasoning": point.ai_suggestion_reasoning,
                        "footage_check": point.footage_check,
                        # How each tracked value was obtained. Informational
                        # only: it never clears the flag.
                        "tracking": point_view(point.tracking) if point_view else None,
                        "source_point_number": point.source_point_number,
                        "corrections": len(
                            corrections.history(record.tracking, point.source_point_number)
                        )
                        if record.tracking and point.source_point_number is not None
                        else 0,
                        "shots": [
                            {
                                "shot_number": s.shot_number,
                                "player": s.player,
                                "type": s.shot_type,
                                "stroke": s.stroke,
                                "result": s.result,
                                "video_time": s.video_time,
                                **(
                                    {
                                        "id": edits[s.shot_number].id,
                                        "status": edits[s.shot_number].status,
                                        "changed": list(edits[s.shot_number].changed),
                                        # The tracker's own number, which its
                                        # provenance traces are keyed by.
                                        "trace_shot_number": (
                                            edits[s.shot_number].original or {}
                                        ).get("shot_number"),
                                    }
                                    if s.shot_number in edits
                                    else {}
                                ),
                            }
                            for s in shots
                        ],
                    }
                )

        return jsonify(
            {
                "json_filename": json_path.name,
                "date": record.date,
                "opponent": record.opponent,
                "import_notes": record.import_notes,
                # Read back to the reviewer while they confirm points: it's
                # the note they wrote about this very import.
                "reviewer_note": record.reviewer_note,
                "player_appearance": record.player_appearance,
                "footage_rally_count": record.footage_rally_count,
                "source": "tracker" if record.tracking else "export",
                "tracking": match_tracking,
                "loaded_match_id": record.loaded_match_id,
                "points": points,
                "games_remaining": len(games_review.unresolved(record)),
                "games_review_applies": games_review.applies(record),
            }
        )

    def _match_videos(record) -> tuple[list[Path], str | None]:
        """Finds one video per part for a staged match, in part order.

        save_paired_videos names a multi-part match's clips `partNN__...`,
        which is exactly the order footage checks need. A part with no clip -
        or more than one, where a timestamp would be ambiguous - is reported
        rather than guessed at.

        Args:
            record: The staged match record.

        Returns:
            (videos, reason). `videos` is empty when a check isn't possible,
            and `reason` then says why in one sentence.
        """
        if record.tracking:
            # Exactly the recording the tracker read, as Film Review plays
            # it - never another same-day match's video sharing a folder.
            video, reason = tracked_video(record, webapp_config.media_dir)
            return ([video], None) if video is not None else ([], reason)
        match_dir = webapp_config.media_dir / _media_folder(record)
        if not match_dir.is_dir():
            return [], "No footage has been uploaded for this match."
        clips = sorted(p for p in match_dir.iterdir() if p.is_file())
        parts = len(record.source_files or [record.source_file or ""])
        if parts <= 1:
            usable = [p for p in clips if not p.name.startswith("unpaired__")]
            if len(usable) != 1:
                return [], (
                    f"Expected one video for this match, found {len(usable)} - a footage "
                    "check needs to know which recording the timestamps belong to."
                )
            return usable, None

        videos: list[Path] = []
        for index in range(parts):
            matching = [p for p in clips if p.name.startswith(f"part{index + 1:02d}__")]
            if len(matching) != 1:
                return [], (
                    f"Part {index + 1} has {len(matching)} videos - a footage check needs "
                    "exactly one recording per export to place its timestamps."
                )
            videos.append(matching[0])
        return videos, None

    # Whether a staged match's footage lines up with its export, per
    # (purpose, what it depends on). The review modal polls the footage
    # status every 2 s while a check runs; each poll used to re-parse the
    # export and probe every video. Process-local on purpose: a lost cache
    # costs one re-parse, never a wrong answer, because the key holds
    # everything the answer is computed from.
    alignment_cache: dict[tuple, object] = {}
    alignment_guard = threading.Lock()
    alignment_cache_limit = 64

    def _file_stamp(path) -> tuple:
        """(path, mtime in ns, size, file id) - or (path, None, None, None).

        The file id changes when a file is replaced (an atomic save writes
        a new file and renames it over the old), so a replacement is seen
        even within one mtime tick.
        """
        try:
            info = Path(path).stat()
        except OSError:
            return (str(path), None, None, None)
        return (str(path), info.st_mtime_ns, info.st_size, info.st_ino)

    def _alignment_key(purpose: str, record, videos: list[Path], exe: str) -> tuple:
        """Everything an alignment answer depends on, as a hashable key.

        The shots come from the export(s) (loose files, or members of the
        exports' zip) or, for a tracked match, from the record's own
        `tracking` block - hashed, since it lives in the pending JSON,
        which a footage run rewrites after every verdict. The durations
        come from the videos. A change to any of them changes the key.

        Args:
            purpose: Which caller ("points" or "games"): they read
                different times off the same shots.
            record: The staged match record.
            videos: The match's videos, in part order.
            exe: The ffmpeg used to probe them.

        Returns:
            The cache key.
        """
        block = record.tracking
        if block and block.get("shots") is not None:
            text = json.dumps(block, sort_keys=True, default=str)
            shots = ("tracker", hashlib.sha256(text.encode("utf-8")).hexdigest())
        elif record.source_archive:
            shots = ("archive", _file_stamp(record.source_archive), tuple(source_names(record)))
        else:
            shots = ("files", tuple(_file_stamp(name) for name in source_names(record)))
        return (purpose, exe, shots, tuple(_file_stamp(video) for video in videos))

    def _cached_alignment(purpose: str, record, videos: list[Path], compute):
        """An alignment answer, computed once per unchanged inputs.

        Args:
            purpose: See `_alignment_key`.
            record: The staged match record.
            videos: Its videos, in part order.
            compute: `compute(exe) -> answer`, run on a miss. The games step
                answers with a reason or None; the points check with
                `(reason, rallies_only)`.

        Returns:
            Whatever `compute` answered for these inputs.

        Raises:
            footage.FootageError: When no ffmpeg is found (not cached: one
                may be installed meanwhile).
        """
        exe = footage.ffmpeg_exe()
        key = _alignment_key(purpose, record, videos, exe)
        with alignment_guard:
            if key in alignment_cache:
                return alignment_cache[key]
        reason = compute(exe)
        with alignment_guard:
            if len(alignment_cache) >= alignment_cache_limit:
                alignment_cache.clear()
            alignment_cache[key] = reason
        return reason

    def _estimate(status: dict, remaining: int, config) -> dict:
        """The cost and time of checking `remaining` points under `config`.

        Args:
            status: The status so far (for its backend).
            remaining: Points the run would check.
            config: The run's footage settings.

        Returns:
            `{"estimate_usd", "list_price_usd", "estimate_minutes"}`.
        """
        list_price = footage.estimate_cost(remaining, config).usd
        # A rallies-only check makes two calls a point (find, then judge).
        calls = 2 if config.source == "condensed_rallies" else 1
        if status["backend"] == "claude-code":
            # Drawn from the signed-in subscription: no per-token bill, and
            # measured at about two minutes a reading.
            return {
                "estimate_usd": 0.0,
                "list_price_usd": list_price,
                "estimate_minutes": round(remaining * calls * _CLI_MINUTES_PER_POINT),
            }
        return {
            "estimate_usd": list_price,
            "list_price_usd": list_price,
            "estimate_minutes": round(remaining * calls * _API_MINUTES_PER_POINT, 1),
        }

    def _footage_readiness(record, json_path: Path) -> tuple[dict, list[tuple] | None]:
        """Describes whether this match can be checked against footage.

        Everything here is read-only and cheap (a duration probe per file),
        so the review UI can show the true state - including *why* it can't
        run - before anyone spends anything.

        When the video is too short to hold the export's shot times - the
        rallies-only (condensed) export - the full-length check is refused
        as before, and `condensed` offers the other path: finding each
        rally by its shots first, never seeking by the sheet's times. That
        is offered, never chosen: the reviewer starts it by name.

        Args:
            record: The staged match record.
            json_path: Its pending JSON path.

        Returns:
            (the status for the review UI, the stamps of every file besides
            the staged JSON that it was worked out from - or None when it
            must not be cached: no video yet, or no ffmpeg).
        """
        set_aside = games_review.not_played_points(record)
        points = [point for set_record in record.sets for point in set_record.points]
        flagged = [
            point
            for point in points
            if point.needs_review
            and point.source_point_number is not None
            and point.source_point_number not in set_aside
        ]
        eligible = len(flagged)
        # Of the flagged points, those a full-length check would not read
        # again (a point footage cleared is not flagged, so in neither
        # count); a rallies-only search also skips one it could not find.
        already = sum(
            1 for point in flagged if not footage.awaits_check(point.footage_check, "full")
        )
        already_condensed = sum(
            1
            for point in flagged
            if not footage.awaits_check(point.footage_check, "condensed_rallies")
        )
        # The denominator the review UI banner shows alongside every other
        # number. Counted off the record so the caller never has to re-derive
        # it and risk disagreeing with what the pipeline reports.
        points_played = sum(1 for point in points if point.source_point_number is not None)
        not_in_footage = sum(
            1
            for point in points
            if point.footage_check is not None
            and point.footage_check.get("verdict") == "not_in_footage"
        )
        status = {
            "available": False,
            "reason": None,
            "eligible_points": eligible,
            "already_checked": already,
            "points_played": points_played,
            # The uploader's own count of rallies in the footage, when they
            # gave one: the ceiling on what any check can reach.
            "footage_rally_count": record.footage_rally_count,
            "not_in_footage": not_in_footage,
            "estimate_usd": None,
            # The API's price for the same work, for reference only on the
            # subscription backend, where nothing is billed per token.
            "list_price_usd": None,
            "estimate_minutes": None,
            "backend": _backend_or_none(),
            "model": footage.FootageConfig().model,
            # Set only when the video is a rallies-only one: the other path,
            # offered for the reviewer to start by name.
            "condensed": None,
        }
        videos, reason = _match_videos(record)
        if reason:
            status["reason"] = reason
            return status, None
        # Stamped before anything is read, so a change made while this runs
        # is seen by the next poll rather than hidden under this answer.
        stamps = [_file_stamp(video) for video in videos]
        stamps.append(_file_stamp(webapp_config.media_dir / _media_folder(record)))
        if not (record.tracking and record.tracking.get("shots") is not None):
            if record.source_archive:
                stamps.append(_file_stamp(record.source_archive))
            else:
                stamps.extend(_file_stamp(name) for name in source_names(record))

        def points_alignment(exe: str) -> tuple[str | None, bool]:
            try:
                durations = [footage.probe_duration(video, exe) for video in videos]
                shots_by_point = pipeline.shots_by_point(record) or {}
                host_name = pipeline._host_name(record)
                latest: dict[int, float] = {}
                for shots in shots_by_point.values():
                    window = footage.plan_point(shots, host_name)
                    if window is not None:
                        latest[window.part] = max(
                            latest.get(window.part, 0.0), window.last_shot
                        )
                if not latest:
                    return (
                        "This export has no per-shot video timestamps, so points can't be "
                        "located in the footage."
                    ), False
                footage.check_alignment(latest, durations)
            except footage.FootageAlignmentError as exc:
                # Every part has its video, which is only too short for the
                # sheet's times: a rallies-only video, which can still be
                # searched rally by rally.
                return str(exc), all(part < len(durations) for part in latest)
            except footage.FootageError as exc:
                return str(exc), False
            return None, False

        try:
            reason, rallies_only = _cached_alignment("points", record, videos, points_alignment)
        except footage.FootageError as exc:
            status["reason"] = str(exc)
            return status, None  # no ffmpeg: may be installed meanwhile
        remaining = max(0, eligible - already)
        if reason is not None:
            status["reason"] = reason
            # A tracked match's times are the video's own: a refusal there
            # is never a rallies-only cut, so nothing else is offered.
            if rallies_only and not record.tracking:
                # The full-length path is refused, so the counts shown are
                # the rallies-only search's.
                status["already_checked"] = already_condensed
                left = max(0, eligible - already_condensed)
                status["condensed"] = {
                    "available": left > 0,
                    **_estimate(
                        status, left, footage.FootageConfig(source="condensed_rallies")
                    ),
                }
            return status, stamps

        status["available"] = remaining > 0
        status.update(_estimate(status, remaining, footage.FootageConfig()))
        if remaining == 0:
            status["reason"] = "Every eligible point has already been checked against footage."
        return status, stamps

    def _footage_status(record, json_path: Path) -> dict:
        """The footage status for a staged match, uncached.

        Args:
            record: The staged match record.
            json_path: Its pending JSON path.

        Returns:
            A dict for the review UI (see `_footage_readiness`).
        """
        return _footage_readiness(record, json_path)[0]

    # The footage status per staged file. The review modal polls it every
    # 2 s while a check runs; a poll whose staged JSON, videos, media folder
    # and exports are all unchanged reads none of them - not even the JSON -
    # and only the job's progress is fresh. Any review write rewrites the
    # JSON (an atomic replace: new mtime and file id), so it is never
    # served stale. Process-local and small, like the alignment cache.
    status_cache: dict[str, tuple] = {}
    status_guard = threading.Lock()
    status_cache_limit = 32

    def _cached_footage_status(json_path: Path, backend: str | None) -> dict | None:
        """The cached status for a staged file, if nothing it rests on changed.

        Args:
            json_path: The staged JSON.
            backend: The footage backend now in force (its estimates differ).

        Returns:
            A copy of the cached status, or None on a miss.
        """
        with status_guard:
            entry = status_cache.get(str(json_path))
        if entry is None:
            return None
        cached_backend, stamps, status = entry
        if cached_backend != backend:
            return None
        if any(_file_stamp(stamp[0]) != stamp for stamp in stamps):
            return None
        return copy.deepcopy(status)

    def _remember_footage_status(
        json_path: Path, backend: str | None, stamps: list[tuple], status: dict
    ) -> None:
        """Caches a computed status under the stamps it was worked out from.

        Args:
            json_path: The staged JSON.
            backend: The footage backend it was estimated for.
            stamps: `_file_stamp`s of the JSON and every other input.
            status: The status, without its job.
        """
        with status_guard:
            if len(status_cache) >= status_cache_limit:
                status_cache.clear()
            status_cache[str(json_path)] = (backend, stamps, copy.deepcopy(status))

    @api.get("/pending/<path:json_filename>/footage")
    def footage_status(json_filename: str):
        json_path = _resolve_pending_path(json_filename)
        if json_path is None:
            return jsonify({"error": "Pending match not found."}), 404
        backend = _backend_or_none()
        status = _cached_footage_status(json_path, backend)
        if status is None:
            json_stamp = _file_stamp(json_path)
            record, failure = _load(json_path)
            if failure:
                return failure
            status, stamps = _footage_readiness(record, json_path)
            if stamps is not None:
                _remember_footage_status(json_path, backend, [json_stamp, *stamps], status)
        status["job"] = _footage_jobs.snapshot(json_path.name)
        return jsonify(status)

    @api.post("/pending/<path:json_filename>/footage")
    def start_footage_check(json_filename: str):
        json_path = _resolve_pending_path(json_filename)
        if json_path is None:
            return jsonify({"error": "Pending match not found."}), 404
        record, failure = _load(json_path)
        if failure:
            return failure
        try:
            ensure_open(record)
        except ReviewClosedError as exc:
            return jsonify({"error": str(exc)}), 409
        videos, reason = _match_videos(record)
        if reason:
            return jsonify({"error": reason}), 400

        body = request.get_json(force=True, silent=True)
        if body is None:
            body = {}
        if not isinstance(body, dict):
            return jsonify({"error": "The request body must be a JSON object."}), 400
        try:
            config = footage.FootageConfig(**_footage_overrides(body))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        if config.source == "condensed_rallies" and _footage_status(record, json_path)[
            "condensed"
        ] is None:
            # Searching rally by rally only makes sense in a rallies-only
            # video. A full recording is checked by its times; anything
            # else (no ffmpeg, no timestamps, a tracked match) says why
            # through the status, not by running the wrong check.
            return jsonify(
                {
                    "error": "This video is not a rallies-only cut of the recording, so it "
                    "is not searched rally by rally. Start the check without choosing "
                    "the rallies-only path."
                }
            ), 400
        # The signed-in Claude Code subscription by default, so no API
        # credit is spent; RALLY_AI_FOOTAGE_BACKEND=api opts back into the
        # per-token API path.
        client = get_footage_client()
        clock_offset = None
        if record.tracking:
            # A tracked match's shot times are the video's own clock: there
            # is no offset to measure from the audio (and measuring one
            # could only add an error). Imported here: it brings in the
            # tracker, which the server otherwise never loads.
            from tracking.assemble import video_clock_offset

            clock_offset = video_clock_offset

        def run():
            return pipeline.verify_footage(
                client,
                json_path,
                videos,
                footage_config=config,
                progress=lambda s: _footage_jobs.update(json_path.name, s),
                clock_offset=clock_offset,
            )

        if not _footage_jobs.start(json_path.name, run):
            return jsonify({"error": "A footage check is already running for this match."}), 409
        return jsonify(_footage_jobs.snapshot(json_path.name)), 202

    @api.post("/pending/<path:json_filename>/suggest")
    def suggest(json_filename: str):
        json_path = _resolve_pending_path(json_filename)
        if json_path is None:
            return jsonify({"error": "Pending match not found."}), 404

        record, failure = _load(json_path)
        if failure:
            return failure
        try:
            # Refused before a client is built: a closed review spends nothing.
            ensure_open(record)
            pipeline.suggest(get_anthropic_client(), json_path)
        except ReviewClosedError as exc:
            return jsonify({"error": str(exc)}), 409
        except RuntimeError as exc:
            # scripts.client: no ANTHROPIC_API_KEY. Said, not a 500.
            return jsonify({"error": str(exc)}), 503
        return pending_detail(json_filename)

    @api.post("/pending/<path:json_filename>/confirm-point")
    def confirm_point(json_filename: str):
        json_path = _resolve_pending_path(json_filename)
        if json_path is None:
            return jsonify({"error": "Pending match not found."}), 404

        body = request.get_json(force=True, silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "The request body must be a JSON object."}), 400
        # An unreadable file is the file's fault, not the request's.
        _, failure = _load(json_path)
        if failure:
            return failure
        try:
            point_end_type = body.get("point_end_type")
            if not isinstance(point_end_type, str):
                raise ValueError("point_end_type must be text.")
            record = pipeline.confirm_point(
                json_path,
                set_number=_strict_int(body, "set_number"),
                game_number=_strict_int(body, "game_number"),
                point_number=_strict_int(body, "point_number"),
                point_end_type=point_end_type,
                point_won=_strict_bool(body, "point_won"),
                net_approach=_strict_bool(body, "net_approach"),
            )
        except ReviewClosedError as exc:
            return jsonify({"error": str(exc)}), 409
        except ValueError as exc:
            # ConfirmationError or a bad field (the file was readable above).
            return jsonify({"error": str(exc)}), 400

        return jsonify(
            {
                "flags_remaining": len(unresolved_flags(record)),
                "games_remaining": len(games_review.unresolved(record)),
            }
        )

    def _game_footage(record) -> dict:
        """Where the review step can show each game: one video per part.

        Full-length recordings only. `Video Time` indexes the whole
        recording, so a rallies-only (condensed) export cannot be seeked
        by it - `footage.check_alignment` refuses a video too short to
        hold the recorded times, and that refusal is passed on as the
        reason, never papered over.

        Args:
            record: The staged match.

        Returns:
            `{"available", "reason", "videos"}` - `videos` the media URLs
            in part order when available.
        """
        videos, reason = _match_videos(record)
        if reason:
            return {"available": False, "reason": reason, "videos": []}
        def games_alignment(exe: str) -> str | None:
            try:
                durations = [footage.probe_duration(video, exe) for video in videos]
                latest: dict[int, float] = {}
                for shots in (pipeline.shots_by_point(record) or {}).values():
                    for shot in shots:
                        if shot.video_time is not None:
                            latest[shot.source_part] = max(
                                latest.get(shot.source_part, 0.0), shot.video_time
                            )
                if not latest:
                    return (
                        "This export has no per-shot video times, so games cannot be "
                        "found in the footage."
                    )
                footage.check_alignment(latest, durations)
            except footage.FootageError as exc:
                return str(exc)
            return None

        try:
            reason = _cached_alignment("games", record, videos, games_alignment)
        except footage.FootageError as exc:
            reason = str(exc)
        if reason is not None:
            return {"available": False, "reason": reason, "videos": []}
        folder = _media_folder(record)
        return {
            "available": True,
            "reason": None,
            "videos": [f"/media/{folder}/{video.name}" for video in videos],
        }

    def _games_response(record) -> dict:
        """The "Games & sets" payload for a staged match, with its footage."""
        body = games_review.payload(record, pipeline.shots_by_point(record) or {})
        body["footage"] = (
            _game_footage(record)
            if body["applies"]
            else {"available": False, "reason": None, "videos": []}
        )
        body["flags_remaining"] = len(unresolved_flags(record))
        return body

    @api.get("/pending/<path:json_filename>/games")
    def games_status(json_filename: str):
        json_path = _resolve_pending_path(json_filename)
        if json_path is None:
            return jsonify({"error": "Pending match not found."}), 404
        record, failure = _load(json_path)
        if failure:
            return failure
        return jsonify(_games_response(record))

    @api.post("/pending/<path:json_filename>/games")
    def games_decide(json_filename: str):
        json_path = _resolve_pending_path(json_filename)
        if json_path is None:
            return jsonify({"error": "Pending match not found."}), 404
        body = request.get_json(force=True, silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "The request body must be a JSON object."}), 400
        _, failure = _load(json_path)
        if failure:
            return failure
        try:
            record = pipeline.decide_games(json_path, body)
        except ReviewClosedError as exc:
            return jsonify({"error": str(exc)}), 409
        except ValueError as exc:
            # GamesReviewError (the file was readable above).
            return jsonify({"error": str(exc)}), 400
        return jsonify(_games_response(record))

    @api.get("/pending/<path:json_filename>/points/<int:source_point_number>/replay")
    def point_replay(json_filename: str, source_point_number: int):
        """The 3D replay of one tracked point, for the review modal only.

        A read-only view of what the tracker staged for the point
        (`tracking.point_replay`), the reviewer's corrections applied. A
        point with no tracking (a SwingVision import) has no replay: 404
        with `available: false`, never an empty court.
        """
        json_path = _resolve_pending_path(json_filename)
        if json_path is None:
            return jsonify({"error": "Pending match not found."}), 404
        record, failure = _load(json_path)
        if failure:
            return failure
        point = next(
            (
                p
                for s in record.sets
                for p in s.points
                if p.source_point_number == source_point_number
            ),
            None,
        )
        if point is None:
            return jsonify({"error": "No such point in this match."}), 404
        if not record.tracking or not point.tracking:
            return jsonify(
                {
                    "available": False,
                    "error": "This point was not tracked from the video, so there is no replay.",
                }
            ), 404
        # Imported only for a tracked match: it brings in the tracker.
        from tracking.point_replay import point_replay as build_replay

        current = [
            shot.to_dict()
            for shot in corrections.current_shots(record.tracking, source_point_number)
        ]
        body = build_replay(point.tracking, current, record.tracking)
        body["available"] = True
        body["source_point_number"] = source_point_number
        return jsonify(body)

    @api.post("/pending/<path:json_filename>/finalize")
    def finalize(json_filename: str):
        json_path = _resolve_pending_path(json_filename)
        if json_path is None:
            return jsonify({"error": "Pending match not found."}), 404

        # A tracked match's pros, cons and notes, if nothing looked at the
        # job since the tracker staged it.
        _carry_journal(json_path.name)
        record, failure = _load(json_path)
        if failure:
            return failure
        # An export with shots that reconstructed into no points at all is
        # refused for that reason first, before the point and games gates:
        # with a score entered, the Games & sets step could otherwise speak
        # for it and hide the real cause (load.finalize_and_load's own gate).
        if record.source_shot_count and not any(s.points for s in record.sets):
            empty = EmptyReconstructionError(record.source_shot_count)
            return jsonify({"error": str(empty), "flags": empty.flags}), 409
        flags = unresolved_flags(record)
        if flags:
            return jsonify({"error": "Unresolved review flags remain.", "flags": flags}), 409
        open_games = games_review.unresolved(record)
        if open_games:
            return jsonify(
                {
                    "error": "The games and sets do not add up yet - resolve them in the "
                    '"Games & sets" review step.',
                    "flags": open_games,
                }
            ), 409

        try:
            match_id = pipeline.finalize(json_path)
        except sqlite3.IntegrityError as exc:
            # The schema refused a value the review gate let through; nothing
            # was written (the load is one transaction). Say so, don't 500.
            logger.warning("Finalize of %s refused by the schema: %s", json_path.name, exc)
            return jsonify({"error": f"The database refused this match: {exc}"}), 400
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 409

        return jsonify({"match_id": match_id})

    # Raw data export and highlight reels (webapp/output_routes.py).
    register_output_routes(api, pipeline, import_config, webapp_config, _resolve_pending_path)
    register_match_review_routes(api, webapp_config, _resolve_pending_path)
    register_practice_note_routes(api, _connection)
    return api


def register_media_route(app: Flask, media_dir: Path) -> None:
    """Registers the static route Film Review's <video> tags load from.

    A thin, explicit wrapper (not folded into the API blueprint, which is
    JSON-only) so app.py's static-file responsibilities stay in one place.

    Args:
        app: The Flask app to register the route on.
        media_dir: Base directory uploaded match video is stored under
            (webapp_config.media_dir) - one subdirectory per match.
    """

    @app.get("/media/<path:filename>")
    def media_file(filename: str):
        return send_from_directory(media_dir, filename)
