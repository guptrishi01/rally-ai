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

import logging
import sqlite3
import threading
from dataclasses import asdict
from datetime import date as dates
from pathlib import Path

from flask import Blueprint, Flask, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename

from ai.config import AICoachConfig
from ai.journal import generate_journal_feedback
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
    all_match_ids,
    all_match_stats,
    career_stats_from_matches,
    match_stats,
    update_journal_fields,
)
from swingvision_import import corrections, footage, games_review
from swingvision_import.config import ImportConfig
from swingvision_import.db import get_connection
from swingvision_import.parse import SwingVisionParser
from swingvision_import.pipeline import SwingVisionImportPipeline
from swingvision_import.records import MatchRecord, parse_footage_rally_count
from swingvision_import.review import (
    ReviewInProgressError,
    find_loaded_pending,
    load_pending,
    slugify_filename,
    unresolved_flags,
)
from tracking.rules import parse_score

from .companion import register_companion_routes
from .config import WebAppConfig
from .integrity import (
    CHUNK_SHA256_HEADER,
    MANIFEST_FORMAT,
    MANIFEST_VERSION,
    UploadIntegrityError,
    VerifiedUpload,
    now,
    verify_zip_member,
    write_manifest,
)
from .jobs import JobRegistry
from .output_routes import register_output_routes
from .pairing import PairingStore
from .submissions import (
    IntegrityMismatch,
    Submission,
    SubmissionConflict,
    SubmissionError,
    SubmissionStore,
    assembled_uploads,
    parse_content_range,
    validate_metadata,
)
from .tracking_jobs import Launcher, TrackingJobConflict, TrackingJobError, TrackingJobs
from .uploads import (
    match_slug,
    pair_uploads,
    save_paired_videos,
    save_uploaded_videos,
    save_uploaded_xlsx,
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


def _media_folder(record: MatchRecord) -> str:
    """The media subdirectory a staged match's footage lives in.

    Keyed on the staged file's stem, so a second match against the same
    opponent on the same day ("..._2.json") keeps its own footage. For the
    first match the stem equals the old "<date>_<opponent>" name, so
    footage uploaded before this rule is still found.

    Args:
        record: The staged record.

    Returns:
        The folder name under media_dir.
    """
    if record.pending_name:
        return slugify_filename(Path(record.pending_name).stem)
    return match_slug(record.date, record.opponent)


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
        score as typed, "" when not given), no_ad, and `extra`: the
        optional intake fields the tracker CLI accepts.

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
        parse_score(score)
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
        "no_ad": form.get("no_ad") in ("on", "true", "1"),
        "extra": {k: overrides[k] for k in _TRACK_EXTRA_FIELDS if k in overrides},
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
    return argv


def create_api_blueprint(
    pipeline: SwingVisionImportPipeline,
    import_config: ImportConfig,
    webapp_config: WebAppConfig,
    tracking_launcher: Launcher | None = None,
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

    Returns:
        The configured Blueprint, ready for app.register_blueprint.
    """
    api = Blueprint("api", __name__)
    submissions = SubmissionStore(
        webapp_config.submissions_dir,
        max_submission_bytes=webapp_config.max_content_length,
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
        connection = _connection()
        try:
            try:
                stats = match_stats(connection, match_id)
            except ValueError:
                return jsonify({"error": "Match not found."}), 404
        finally:
            connection.close()
        return jsonify(asdict(stats))

    @api.put("/matches/<int:match_id>/journal")
    def update_journal(match_id: int):
        body = request.get_json(force=True, silent=True) or {}
        connection = _connection()
        try:
            try:
                update_journal_fields(
                    connection,
                    match_id,
                    pros=body.get("pros"),
                    cons=body.get("cons"),
                    notes=body.get("notes"),
                )
            except ValueError:
                return jsonify({"error": "Match not found."}), 404
            stats = match_stats(connection, match_id)
        finally:
            connection.close()
        return jsonify(asdict(stats))

    @api.post("/matches/<int:match_id>/coach")
    def coach(match_id: int):
        body = request.get_json(force=True, silent=True) or {}
        journal_text = body.get("journal_text", "")
        force = bool(body.get("force", False))

        connection = _connection()
        try:
            try:
                stats = match_stats(connection, match_id)
            except ValueError:
                return jsonify({"error": "Match not found."}), 404
        finally:
            connection.close()

        client = get_anthropic_client()
        feedback = generate_journal_feedback(
            stats, client, journal_text, config=AICoachConfig(), force=force
        )
        return jsonify(asdict(feedback))

    @api.get("/matches/<int:match_id>/media")
    def media(match_id: int):
        connection = _connection()
        try:
            try:
                stats = match_stats(connection, match_id)
            except ValueError:
                return jsonify({"error": "Match not found."}), 404
        finally:
            connection.close()

        staged = find_loaded_pending(match_id, import_config.pending_dir)
        folder = (
            _media_folder(staged) if staged is not None else match_slug(stats.date, stats.opponent)
        )
        match_dir = webapp_config.media_dir / folder
        if not match_dir.is_dir():
            return jsonify({"videos": []})
        videos = sorted(
            f"/media/{match_dir.name}/{path.name}"
            for path in match_dir.iterdir()
            if path.is_file()
        )
        return jsonify({"videos": videos})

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
        if key not in landscape_cache:
            config = LandscapeConfig()
            found = collect(
                import_config.pending_dir,
                import_config.db_path,
                SwingVisionParser(import_config),
                config,
            )
            if match is not None and match not in {m.key for m in found.matches}:
                return jsonify({"error": "No staged match with that key."}), 404
            if len(landscape_cache) >= 16:
                landscape_cache.clear()
            landscape_cache[key] = build_landscape(
                found, config, side=side, match=match, include_unconfirmed=provisional
            ).to_dict()
        return jsonify(landscape_cache[key])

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
            ValueError: If a field is invalid or the export can't be parsed
                or reconstructed; each caller decides what to answer.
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
                parse_score(final_score)
            except ValueError as exc:
                raise ValueError(f"Final score: {exc}") from exc

        pairing = pair_uploads(xlsx_files, video_files)
        # Where this match will be staged, decided before any byte is
        # written: re-uploading a match under review lands on its own file,
        # and that must be refused rather than reset every confirmation.
        slug = match_slug(date, opponent)
        upload_names = [
            f"{slug}_{secure_filename(part.xlsx.filename or '') or 'match.xlsx'}"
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

        xlsx_paths = [
            save_uploaded_xlsx(
                part.xlsx, date=date, opponent=opponent, uploads_dir=webapp_config.uploads_dir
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
            date=date,
            opponent=opponent,
            result=result,
            pending_name=pending_name,
            replace_reviewed=replace_reviewed,
            first_server_by_set=_parse_first_server_by_set(fields),
            tracked_identity=fields.get("tracked_identity") or None,
            final_score=final_score,
            **overrides,
        )
        # Two or more exports are one interrupted recording, not two
        # matches: merged into a single continuous reconstruction so a
        # set spanning the file boundary gets one correct score.
        json_path = (
            pipeline.ingest_multi_part(xlsx_paths, **ingest_kwargs)
            if pairing.is_multi_part
            else pipeline.ingest(xlsx_paths[0], **ingest_kwargs)
        )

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
            "date": record.date,
            "opponent": record.opponent,
            "flags": unresolved_flags(record),
            "games_remaining": len(games_review.unresolved(record)),
            "import_notes": record.import_notes,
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
        try:
            _, payload = _stage_match(xlsx_files, video_files, request.form)
        except ReviewInProgressError as exc:
            return jsonify({"error": str(exc), "review_in_progress": True}), 409
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(payload)

    # --- No export: track the video -------------------------------------

    @api.post("/track")
    def start_tracking():
        """Saves footage and starts tracking it as its own OS process.

        Answers 202 with the job's status as soon as the process starts;
        the match is staged hours later, when the tracker finishes.
        """
        videos = [f for f in request.files.getlist("video_file") if f and f.filename]
        if len(videos) != 1:
            return jsonify({"error": "Choose exactly one match video to track."}), 400
        try:
            fields = _parse_track_fields(request.form)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        filename = secure_filename(videos[0].filename)
        if not filename:
            return jsonify({"error": "That video's filename has nothing usable in it."}), 400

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
            message = (
                f"This video is already staged as {staged.name}. Open it from "
                "'Staged, not yet loaded' to review it."
            )
            return jsonify({"error": message, "json_filename": staged.name}), 409
        # Checked before the upload is written, so a refusal costs nothing.
        if tracking_jobs.running():
            current = tracking_jobs.status(staged.name)
            message = (
                "This match is already being tracked."
                if current is not None and current["alive"]
                else "Another match is being tracked right now. Tracking holds about 730 MB "
                "of memory and every core it can get for hours, so one runs at a time - "
                "start this one when that finishes."
            )
            return jsonify({"error": message}), 409

        saved = save_uploaded_videos(
            videos,
            date=fields["date"],
            opponent=fields["opponent"],
            media_dir=webapp_config.media_dir,
        )
        try:
            status = tracking_jobs.start(
                staged.name,
                _track_argv(saved[0], fields, import_config.pending_dir),
                date=fields["date"],
                opponent=fields["opponent"],
                video=saved[0].name,
            )
        except TrackingJobConflict as exc:  # another request started one meanwhile
            # Not left behind: nothing will ever track this copy.
            for path in saved:
                path.unlink(missing_ok=True)
            return jsonify({"error": str(exc)}), 409
        return jsonify(status), 202

    @api.get("/tracking")
    def tracking_list():
        return jsonify(tracking_jobs.list())

    @api.get("/tracking/<path:json_filename>")
    def tracking_status(json_filename: str):
        status = tracking_jobs.status(Path(json_filename).name)
        if status is None:
            return jsonify({"error": "No tracking job for that match."}), 404
        return jsonify(status)

    @api.post("/tracking/<path:json_filename>/resume")
    def tracking_resume(json_filename: str):
        try:
            status = tracking_jobs.resume(Path(json_filename).name)
        except TrackingJobConflict as exc:
            return jsonify({"error": str(exc)}), 409
        except TrackingJobError as exc:
            return jsonify({"error": str(exc)}), 404
        return jsonify(status), 202

    @api.delete("/tracking/<path:json_filename>")
    def tracking_dismiss(json_filename: str):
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

    @api.before_request
    def require_paired_device():
        """Rejects any /submissions call that isn't from a paired device.

        Enforced on localhost too, not just over --lan: the phone's own
        requests arrive the same way tests' do, and a gate that switches
        itself off depending on the interface is a gate nobody can reason
        about. /pair itself is how a device gets a token, so it is exempt;
        every other route here predates the LAN flag and is unaffected.
        """
        if not request.path.startswith("/api/submissions"):
            return None
        if pairings.is_paired(_bearer_token()):
            return None
        return jsonify({"error": "This device isn't paired. Pair it with a code first."}), 401

    @api.post("/pair")
    def pair():
        body = request.get_json(force=True, silent=True) or {}
        device = pairings.redeem(
            str(body.get("code", "")).strip(), str(body.get("device_name", "") or "phone")
        )
        if device is None:
            return jsonify({"error": "That pairing code isn't valid any more."}), 401
        return jsonify(
            {"token": device.token, "device_name": device.name, "paired_at": device.paired_at}
        )

    @api.delete("/pair")
    def unpair():
        """Revokes a paired device's token.

        A device may revoke its own token (the one it sends). From the
        laptop itself (loopback), any device's token may be revoked by
        giving it in the body - the way to cut off a lost phone.
        """
        body = request.get_json(force=True, silent=True)
        body = body if isinstance(body, dict) else {}
        token = _bearer_token()
        if body.get("token") and request.remote_addr in _LOOPBACK:
            token = str(body["token"])
        if not token or not pairings.revoke(token):
            return jsonify({"error": "No paired device has that token."}), 404
        return jsonify({"revoked": True})

    staging_guard = threading.Lock()
    staging_now: set[str] = set()

    @api.get("/submissions")
    def list_submissions():
        return jsonify([submission.to_dict() for submission in submissions.list()])

    @api.post("/submissions")
    def create_submission():
        body = request.get_json(force=True, silent=True) or {}
        try:
            metadata = validate_metadata(body.get("metadata", {}))
            submission, created = submissions.create(metadata, body.get("idempotency_key", ""))
        except SubmissionError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(submission.to_dict()), 201 if created else 200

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
        archive = Path(record.source_archive) if record.source_archive else None
        files = []
        for upload in uploads:
            state = submission.slots[str(upload.filename)]
            if upload.saved_to is None:
                raise UploadIntegrityError(f"{upload.filename} was never staged.")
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
                raise UploadIntegrityError(
                    f"{upload.filename}'s staged copy is missing from {upload.saved_to}."
                )
            files.append(entry)
        manifest = {
            "format": MANIFEST_FORMAT,
            "version": MANIFEST_VERSION,
            "submission_id": submission.submission_id,
            "idempotency_key": submission.idempotency_key,
            "json_filename": json_path.name,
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
        path = webapp_config.media_dir / f"{_media_folder(record)}.upload-manifest.json"
        write_manifest(path, manifest)
        return path, manifest

    @api.post("/submissions/<submission_id>/complete")
    def complete_submission(submission_id: str):
        submission = submissions.get(submission_id)
        if submission is None:
            return jsonify({"error": "Unknown submission."}), 404
        if submission.json_filename:
            # Already staged. A retry must not re-run ingest() and
            # overwrite the pending JSON someone may be reviewing.
            return jsonify(submission.to_dict())
        # Staging a 10 GB recording takes minutes (hash, copy, re-read). A
        # phone that timed out and retried, or the laptop's "Stage now"
        # pressed meanwhile, must not start a second copy over the first.
        with staging_guard:
            if submission_id in staging_now:
                return (
                    jsonify({"error": "This is already being staged on the laptop. Try again "
                             "in a few minutes."}),
                    409,
                )
            staging_now.add(submission_id)
        try:
            return _complete_submission(submission_id, submission)
        finally:
            with staging_guard:
                staging_now.discard(submission_id)

    def _complete_submission(submission_id: str, submission: Submission):
        """complete_submission's body, run with that submission marked as staging."""
        if submission.incomplete_slots:
            waiting = ", ".join(submission.incomplete_slots)
            return jsonify({"error": f"Still waiting on bytes for: {waiting}"}), 409
        if not submission.export_slots:
            return (
                jsonify({"error": "A submission needs at least one SwingVision .xlsx export."}),
                409,
            )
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
            return jsonify({"error": f"Not verified yet: {waiting}. Send again."}), 409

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
            submissions.mark_failed(submission_id, str(exc) or exc.__class__.__name__)
            return jsonify({"error": str(exc) or exc.__class__.__name__}), 400

        # The files now live in data/uploads/ (archived) and data/media/,
        # where the existing rules own them, so the staging copies go.
        submissions.clear_files(submission_id)
        manifest = {**manifest, "path": str(manifest_path)}
        staged = submissions.mark_staged(submission_id, payload["json_filename"], manifest)
        return jsonify(staged.to_dict() | payload)

    @api.delete("/submissions/<submission_id>")
    def delete_submission(submission_id: str):
        if not submissions.delete(submission_id):
            return jsonify({"error": "Unknown submission."}), 404
        return jsonify({"deleted": submission_id})

    # The laptop's side of the same stores: pairing QR, inbox, stage.
    register_companion_routes(
        api,
        pairings=pairings,
        submissions=submissions,
        complete=complete_submission,
        webapp_config=webapp_config,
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
        staged = []
        for json_path in sorted(pending_dir.glob("*.json")):
            try:
                record = load_pending(json_path)
            except (OSError, ValueError):
                continue  # a half-written or hand-edited file isn't fatal here
            if record.loaded_match_id is not None:
                continue  # finalized: it is in the stats now, not waiting on review
            points = [p for set_record in record.sets for p in set_record.points]
            staged.append(
                {
                    "json_filename": json_path.name,
                    "date": record.date,
                    "opponent": record.opponent,
                    "total_points": len(points),
                    # The same count finalize() gates on, so "0 left" really
                    # means it can be finalized.
                    "flags_remaining": len(unresolved_flags(record)),
                    # Open "Games & sets" discrepancies: finalize gates on
                    # these too.
                    "games_remaining": len(games_review.unresolved(record)),
                    "loaded": False,
                    "confirmed_by_footage": sum(1 for p in points if p.confirmed_by == "footage"),
                    # Tracked from video rather than imported from an export.
                    "source": "tracker" if record.tracking else "export",
                }
            )
        return jsonify(staged)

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
        for set_record in record.sets:
            for point in set_record.points:
                # A point with no winner is shown whatever its flag says:
                # it cannot be finalized until a person has chosen.
                if not point.needs_review and point.point_won is not None:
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

    def _footage_status(record, json_path: Path) -> dict:
        """Describes whether this match can be checked against footage.

        Everything here is read-only and cheap (a duration probe per file),
        so the review UI can show the true state - including *why* it can't
        run - before anyone spends anything.

        Args:
            record: The staged match record.
            json_path: Its pending JSON path.

        Returns:
            A dict for the review UI.
        """
        eligible = sum(
            1
            for set_record in record.sets
            for point in set_record.points
            if point.needs_review and point.source_point_number is not None
        )
        already = sum(
            1
            for set_record in record.sets
            for point in set_record.points
            if point.footage_check is not None
        )
        # The denominator the review UI banner shows alongside every other
        # number. Counted off the record so the caller never has to re-derive
        # it and risk disagreeing with what the pipeline reports.
        points_played = sum(
            1
            for set_record in record.sets
            for point in set_record.points
            if point.source_point_number is not None
        )
        not_in_footage = sum(
            1
            for set_record in record.sets
            for point in set_record.points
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
        }
        videos, reason = _match_videos(record)
        if reason:
            status["reason"] = reason
            return status

        try:
            exe = footage.ffmpeg_exe()
            durations = [footage.probe_duration(video, exe) for video in videos]
            shots_by_point = pipeline.shots_by_point(record) or {}
            host_name = pipeline._host_name(record)
            latest: dict[int, float] = {}
            for shots in shots_by_point.values():
                window = footage.plan_point(shots, host_name)
                if window is not None:
                    latest[window.part] = max(latest.get(window.part, 0.0), window.last_shot)
            if not latest:
                status["reason"] = (
                    "This export has no per-shot video timestamps, so points can't be "
                    "located in the footage."
                )
                return status
            footage.check_alignment(latest, durations)
        except footage.FootageAlignmentError as exc:
            status["reason"] = str(exc)
            return status
        except footage.FootageError as exc:
            status["reason"] = str(exc)
            return status

        remaining = max(0, eligible - already)
        status["available"] = remaining > 0
        list_price = footage.estimate_cost(remaining, footage.FootageConfig()).usd
        status["list_price_usd"] = list_price
        if status["backend"] == "claude-code":
            # Drawn from the signed-in subscription: no per-token bill, and
            # measured at about two minutes a reading.
            status["estimate_usd"] = 0.0
            status["estimate_minutes"] = round(remaining * _CLI_MINUTES_PER_POINT)
        else:
            status["estimate_usd"] = list_price
            status["estimate_minutes"] = round(remaining * _API_MINUTES_PER_POINT, 1)
        if remaining == 0:
            status["reason"] = "Every eligible point has already been checked against footage."
        return status

    @api.get("/pending/<path:json_filename>/footage")
    def footage_status(json_filename: str):
        json_path = _resolve_pending_path(json_filename)
        if json_path is None:
            return jsonify({"error": "Pending match not found."}), 404
        record, failure = _load(json_path)
        if failure:
            return failure
        status = _footage_status(record, json_path)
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

        client = get_anthropic_client()
        pipeline.suggest(client, json_path)
        return pending_detail(json_filename)

    @api.post("/pending/<path:json_filename>/confirm-point")
    def confirm_point(json_filename: str):
        json_path = _resolve_pending_path(json_filename)
        if json_path is None:
            return jsonify({"error": "Pending match not found."}), 404

        body = request.get_json(force=True, silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "The request body must be a JSON object."}), 400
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
        except ValueError as exc:
            # ConfirmationError, a bad field, or an unreadable staged file.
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
        try:
            exe = footage.ffmpeg_exe()
            durations = [footage.probe_duration(video, exe) for video in videos]
            latest: dict[int, float] = {}
            for shots in (pipeline.shots_by_point(record) or {}).values():
                for shot in shots:
                    if shot.video_time is not None:
                        latest[shot.source_part] = max(
                            latest.get(shot.source_part, 0.0), shot.video_time
                        )
            if not latest:
                return {
                    "available": False,
                    "reason": "This export has no per-shot video times, so games cannot be "
                    "found in the footage.",
                    "videos": [],
                }
            footage.check_alignment(latest, durations)
        except footage.FootageError as exc:
            return {"available": False, "reason": str(exc), "videos": []}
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
        try:
            record = pipeline.decide_games(json_path, body)
        except ValueError as exc:
            # GamesReviewError, or an unreadable staged file.
            return jsonify({"error": str(exc)}), 400
        return jsonify(_games_response(record))

    @api.post("/pending/<path:json_filename>/finalize")
    def finalize(json_filename: str):
        json_path = _resolve_pending_path(json_filename)
        if json_path is None:
            return jsonify({"error": "Pending match not found."}), 404

        record, failure = _load(json_path)
        if failure:
            return failure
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
