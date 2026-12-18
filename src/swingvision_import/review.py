"""Staging-JSON persistence and the review-flag gate that guards SQL loading."""

from __future__ import annotations

import dataclasses
import json
import os
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path, PurePath
from typing import TypeVar

from . import games_review
from .records import LOSING_END_TYPES, VALID_END_TYPES, WINNING_END_TYPES, MatchRecord

# Characters invalid in Windows filenames (a superset of what's invalid on
# macOS/Linux), plus whitespace collapsed to a single underscore. Opponent
# names are free text, so this can't assume they're already filename-safe.
_UNSAFE_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

T = TypeVar("T")

# Windows refuses to replace a file while another handle has it open, and
# refuses to open one while it is being replaced (PermissionError, WinError
# 5/32). The review modal polls GET /api/pending/<file> without taking
# pending_lock, and the phone polls its submission record the same way, so
# a save racing a poll is routine, not rare: with three readers looping
# while one writer saved 200 times, about 190 of the 200 saves failed
# before these retries. The waits double from BUSY_FIRST_WAIT_SECONDS up to
# BUSY_MAX_WAIT_SECONDS, about 2.5 s in all before the error is let through.
BUSY_ATTEMPTS = 30
BUSY_FIRST_WAIT_SECONDS = 0.002
BUSY_MAX_WAIT_SECONDS = 0.1


def retry_while_busy(action: Callable[[], T]) -> T:
    """Runs a file read or replace, retrying briefly while Windows says busy.

    Shared by save_pending/load_pending and webapp.submissions'
    SubmissionStore, the two stores whose files are polled by readers that
    do not hold the writer's lock.

    Args:
        action: The read or replace to attempt.

    Returns:
        Whatever action returns.

    Raises:
        PermissionError: If the file is still busy after BUSY_ATTEMPTS tries.
    """
    wait = BUSY_FIRST_WAIT_SECONDS
    for _ in range(BUSY_ATTEMPTS - 1):
        try:
            return action()
        except PermissionError:
            time.sleep(wait)
            wait = min(wait * 2, BUSY_MAX_WAIT_SECONDS)
    return action()


def slugify_filename(value: str) -> str:
    """Turns free text into a filesystem-safe filename component.

    Args:
        value: The raw text (e.g. an opponent's name) to sanitize.

    Returns:
        The text with filename-unsafe characters replaced by underscores,
        or "unknown" if nothing safe remains.
    """
    slug = _UNSAFE_FILENAME_CHARS.sub("_", value.strip())
    slug = re.sub(r"\s+", "_", slug).strip("._")
    return slug or "unknown"


def _source_names(record: MatchRecord) -> set[str]:
    """The basenames of the exports a record was built from.

    Basenames rather than full paths: the web form stores an upload as
    "<date>_<opponent>_<original name>.xlsx", which is stable for the same
    source file across re-uploads, and archiving later rewrites the entry
    to a bare member name. Comparing basenames survives both.

    Args:
        record: The staged match record.

    Returns:
        The set of source basenames; empty if the record has none.
    """
    sources = record.source_files or ([record.source_file] if record.source_file else [])
    return {PurePath(source).name for source in sources if source}


def allocate_pending_name(record: MatchRecord, pending_dir: Path) -> str:
    """Picks a staged filename, reusing one only for the very same match.

    Two competing rules meet here. CLAUDE.md says never reprocess or
    duplicate by default, so re-ingesting a match must land back on its own
    file. But two genuinely different matches against the same opponent on
    the same day used to collapse into one file and silently destroy the
    first.

    Both hold if the question is "is this the same match?" rather than "is
    the name taken?" - decided by the exports the record was built from. A
    re-ingest of the same files overwrites as before; a different match
    becomes "<date>_<opponent>_2.json".

    An interrupted recording is not this case at all: its parts arrive
    together and ingest_multi_part merges them into one record.

    A name not staged yet can still be taken: a web app tracking job is
    keyed on the name its match will stage as, from the moment it is
    registered until the tracker stages it hours later
    (`reserved_by_tracking_job`). Any other match - an export imported in
    the meantime, or another video's job - gets the next suffix, and the
    tracker itself, which allocates its name only when it stages, lands on
    the name its job reserved.

    Args:
        record: The match being staged.
        pending_dir: Where staged matches live.

    Returns:
        The filename to write to.
    """
    # Both parts slugified: the date is free text from a form too, and a
    # "../" in it must not steer the file out of pending_dir.
    stem = f"{slugify_filename(record.date)}_{slugify_filename(record.opponent)}"
    names = _source_names(record)
    suffix = 1
    while True:
        candidate = f"{stem}.json" if suffix == 1 else f"{stem}_{suffix}.json"
        path = pending_dir / candidate
        if not path.exists():
            if reserved_by_tracking_job(pending_dir, candidate, names):
                suffix += 1
                continue
            return candidate
        try:
            existing = load_pending(path)
        except (OSError, ValueError):
            return candidate  # unreadable: take it rather than orphan the name
        # Same exports means this is the same match being staged again.
        if names and _source_names(existing) == names:
            return candidate
        suffix += 1


# Where the web app keeps its tracking job records, inside pending_dir
# (webapp/tracking_jobs.py, `TrackingJobs.work_dir`; a test holds the two
# together). The tracker's progress files and checkpoints share it.
TRACKING_WORK_DIR = "tracking_work"


def reserved_by_tracking_job(pending_dir: Path, candidate: str, names: set[str]) -> bool:
    """Whether a not-yet-staged name is held by another match's tracking job.

    A web app tracking job's record (`<pending_dir>/tracking_work/<stem>
    .job.json`) is written when the job is registered - the dashboard's
    track form or a phone's video-only upload - and names the video it will
    track. Until the tracker stages that video, the name is the job's: an
    export imported for the same date and opponent, or another video's job,
    must not take it. Derived from the records on disk, so it holds across
    a server restart, and released when the job is dismissed.

    Args:
        pending_dir: Where staged matches live.
        candidate: The pending filename being considered (not on disk).
        names: The source basenames of the match asking (`_source_names`).

    Returns:
        True when a job record holds this name for a different source -
        the asking match is not that job's own video. False when there is
        no record, it names this very video (the tracker staging its own
        job), or it cannot be read (taken rather than orphan the name, as
        an unreadable staged file is).
    """
    job = pending_dir / TRACKING_WORK_DIR / f"{PurePath(candidate).stem}.job.json"
    try:
        record = json.loads(retry_while_busy(lambda: job.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return False
    video = record.get("video") if isinstance(record, dict) else None
    if not isinstance(video, str) or not video:
        return False
    return names != {PurePath(video).name}


def _fields_in_place(value: object) -> dict:
    """json.dumps' fallback: a dataclass as its fields, without copying them.

    Writes exactly what `MatchRecord.to_dict()` would (same keys, same
    order), but `dataclasses.asdict` deep-copies every nested dict first -
    on the real tracked match (a 5.8 MB staged file) that copy was over
    half of each point confirmation's time.

    Args:
        value: An object json cannot serialize by itself.

    Returns:
        The dataclass's fields by name, values as they are.

    Raises:
        TypeError: If value is not a dataclass instance (as json.dumps
            would for any value it cannot hold).
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def save_pending(record: MatchRecord, pending_dir: Path) -> Path:
    """Writes a MatchRecord to the pending-review JSON directory.

    A record that already knows its filename (record.pending_name) is
    written back to exactly that file, so the seven update paths - adding
    suggestions, footage verdicts, confirmations, archived sources - keep
    overwriting their own file rather than spawning copies. A record with
    no name yet is a new match, and gets one allocated without clobbering
    an existing match (see allocate_pending_name).

    Args:
        record: The match to stage for review.
        pending_dir: Directory to write the JSON file into; created if it
            doesn't already exist.

    Returns:
        Path to the written JSON file.
    """
    pending_dir.mkdir(parents=True, exist_ok=True)
    if not record.pending_name:
        record.pending_name = allocate_pending_name(record, pending_dir)
    path = pending_dir / record.pending_name
    # Written whole to a temporary file and swapped in, so a crash or a
    # concurrent reader never sees half a file (the review state of a
    # whole match lives in it).
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        text = json.dumps(record, default=_fields_in_place, indent=2)
        temporary.write_text(text, encoding="utf-8")
        retry_while_busy(lambda: os.replace(temporary, path))
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


_locks_guard = threading.Lock()
_locks: dict[str, threading.RLock] = {}


def pending_lock(path: Path) -> threading.RLock:
    """The lock guarding every read-modify-write of one pending JSON file.

    Several writers can work on the same staged match at once in the web
    app: a footage check or a suggestion run on a background thread while
    the reviewer confirms points. Each of them loads the record, changes it
    and saves it whole, so without a shared lock the slower one saves a
    stale copy over the other's work - a human confirmation overwritten by
    the sheet's guess. Process-local, like the web app's job registry.

    Args:
        path: The pending JSON file.

    Returns:
        A re-entrant lock, the same object for every caller naming the
        same file.
    """
    key = os.path.normcase(str(Path(path).resolve()))
    with _locks_guard:
        return _locks.setdefault(key, threading.RLock())


def point_key(set_number: int, point) -> tuple[int, int, int]:
    """Identifies a point within its record: (set, game, point number).

    Args:
        set_number: The point's set number.
        point: The PointRecord.

    Returns:
        The key used to find the same point in a fresh copy of the record.
    """
    return (set_number, point.game_number, point.point_number)


def find_pending_path(date: str, opponent: str, pending_dir: Path) -> Path | None:
    """Locates a match's pending JSON by the same naming save_pending uses.

    The name of the first match staged for a date and opponent; a second
    one that day is suffixed. For a finalized `match` row use
    pending_path_for_match, which finds the row's own file by its id.

    Args:
        date: The match's date, as stored on the `match` row.
        opponent: The match's opponent, as stored on the `match` row.
        pending_dir: Directory pending JSON files are saved into.

    Returns:
        The path, if a file with that name still exists (it may have been
        deleted after finalize(), or never existed for a direct-parse
        match with a different provenance); None otherwise.
    """
    path = pending_dir / f"{date}_{slugify_filename(opponent)}.json"
    return path if path.exists() else None


def load_pending(path: Path) -> MatchRecord:
    """Loads a staged MatchRecord back from its JSON file.

    Args:
        path: Path to a JSON file previously written by save_pending.

    Returns:
        The reconstructed MatchRecord.

    Raises:
        ValueError: If the file is not valid JSON or not shaped like a
            staged match (json.JSONDecodeError is a ValueError too).
        OSError: If the file cannot be read (a file briefly held by a save
            is retried first; see retry_while_busy).
    """
    data = json.loads(retry_while_busy(lambda: path.read_text(encoding="utf-8")))
    try:
        record = MatchRecord.from_dict(data)
    except (TypeError, AttributeError, KeyError) as exc:
        # Valid JSON that is not a staged match (a job file, a hand-edited
        # record with a typo'd key): one kind of error for every caller.
        raise ValueError(f"{path.name} is not a staged match: {exc}") from exc
    # Records staged before pending_name existed carry no name; adopt the
    # file they actually came from, so saving one back cannot allocate a
    # fresh suffixed copy of itself.
    if not record.pending_name:
        record.pending_name = path.name
    return record


class ReviewInProgressError(ValueError):
    """Raised when staging would overwrite a match someone has reviewed.

    Re-staging the same export lands on the same pending file (see
    allocate_pending_name). That is right for a fresh file, and wrong for
    one carrying human confirmations or already loaded into SQL: the
    re-stage would silently reset every decision to the guesses.
    """


class ReviewClosedError(ValueError):
    """Raised when a review write reaches a match already loaded into SQL.

    finalize() copies the staged file into the database once. A later
    confirmation, games decision, correction or background verdict would
    change only the staged file, which the point landscape, the placement
    map and staged exports still read - so two surfaces would disagree
    about the same match. The staged file is therefore closed to review
    once loaded.
    """


def ensure_open(record: MatchRecord) -> None:
    """Refuses a review write to a record already loaded into the database.

    Args:
        record: The staged record, freshly loaded under its file's lock.

    Raises:
        ReviewClosedError: If record.loaded_match_id is set.
    """
    if record.loaded_match_id is not None:
        raise ReviewClosedError(
            f"This match is already loaded into your stats (match {record.loaded_match_id}); "
            "its review is closed, so nothing was changed."
        )


def review_progress(record: MatchRecord) -> str | None:
    """Says what re-staging this record's file would throw away, if anything.

    Args:
        record: The staged record currently on disk.

    Returns:
        A sentence for the user, or None when nothing would be lost.
    """
    if record.loaded_match_id is not None:
        return (
            f"This match is already loaded into your stats (match {record.loaded_match_id})."
        )
    decided = 0
    for set_record in record.sets:
        for point in set_record.points:
            # Reconstructed and tracked points always start flagged, so a
            # cleared one was cleared by somebody, even without a name on it.
            cleared = point.source_point_number is not None and not point.needs_review
            if (
                point.confirmed_by is not None
                or point.resolved_point_end_type is not None
                or cleared
            ):
                decided += 1
    if decided:
        return (
            f"This match is already staged with {decided} point(s) reviewed; staging it "
            "again would reset them to the tracker's guesses."
        )
    return None


# What each staged file says it became, keyed by its path and remembered
# with the file's (mtime_ns, size): a tracked match's file is megabytes, and
# the shot map, placement and export ask once per match, so re-parsing every
# file on every question cost (matches x files) full parses. A file changed on
# disk (every save is an atomic replace) has a new stamp and is read again.
_UNREADABLE = object()
_loaded_ids_cache: dict[str, tuple[tuple[int, int], object, str | None]] = {}
_loaded_ids_lock = threading.Lock()


def _loaded_ids(pending_dir: Path) -> list[tuple[Path, int | None, str | None]]:
    """(path, loaded_match_id, pending_name) for every readable staged file.

    Each file is parsed only when it is new or has changed since it was
    last parsed; unreadable files are left out (and not re-read until they
    change).

    Args:
        pending_dir: Where staged matches live.

    Returns:
        One entry per readable file, in name order.
    """
    if not pending_dir.is_dir():
        return []
    found = []
    for path in sorted(pending_dir.glob("*.json")):
        try:
            info = path.stat()
        except OSError:
            continue
        stamp = (info.st_mtime_ns, info.st_size)
        key = str(path.resolve())
        with _loaded_ids_lock:
            cached = _loaded_ids_cache.get(key)
        if cached is None or cached[0] != stamp:
            try:
                record = load_pending(path)
                cached = (stamp, record.loaded_match_id, record.pending_name)
            except (OSError, ValueError):
                cached = (stamp, _UNREADABLE, None)
            with _loaded_ids_lock:
                _loaded_ids_cache[key] = cached
        if cached[1] is not _UNREADABLE:
            found.append((path, cached[1], cached[2]))
    return found


def _loaded_id_of(path: Path) -> object:
    """One file's loaded_match_id through the same cache, or _UNREADABLE."""
    for found, loaded, _ in _loaded_ids(path.parent):
        if found == path:
            return loaded
    return _UNREADABLE


def find_loaded_pending(match_id: int, pending_dir: Path) -> MatchRecord | None:
    """Finds the staged record that became a given `match` row.

    Args:
        match_id: The match row's id.
        pending_dir: Where staged matches live.

    Returns:
        The record whose loaded_match_id is match_id, or None (a match
        finalized before loaded_match_id existed, or whose file is gone).
    """
    for path, loaded, _ in _loaded_ids(pending_dir):
        if loaded == match_id:
            try:
                return load_pending(path)
            except (OSError, ValueError):
                return None
    return None


def pending_path_for_match(
    match_id: int, date: str, opponent: str, pending_dir: Path
) -> Path | None:
    """Locates the staged file a finalized `match` row was loaded from.

    Two matches against one opponent on one day are staged as
    `<date>_<opponent>.json` and `<date>_<opponent>-2.json`, so the name
    alone (find_pending_path) finds the first for both. The file's own
    loaded_match_id decides instead; only a file staged before that field
    existed is still found by name, and never one another row claims.

    Args:
        match_id: The match row's id.
        date: Its date, as stored on the row.
        opponent: Its opponent, as stored on the row.
        pending_dir: Where staged matches live.

    Returns:
        The path, or None when no staged file belongs to this row.
    """
    for path, loaded, _ in _loaded_ids(pending_dir):
        if loaded == match_id:
            return path
    path = find_pending_path(date, opponent, pending_dir)
    if path is None:
        return None
    claimed = _loaded_id_of(path)
    if claimed is _UNREADABLE:
        return path  # unreadable: the caller reports it as it always has
    return path if claimed is None else None


def claimed_match_ids(pending_dir: Path, *, excluding: str | None = None) -> set[int]:
    """The `match` rows other staged files say they became.

    Args:
        pending_dir: Where staged matches live.
        excluding: A pending filename to leave out (the record asking).

    Returns:
        Every loaded_match_id recorded in pending_dir, except excluding's.
    """
    return {
        loaded
        for _, loaded, name in _loaded_ids(pending_dir)
        if loaded is not None and name != excluding
    }


class ConfirmationError(ValueError):
    """Raised when a direct point confirmation is invalid.

    Covers both an unknown (set_number, game_number, point_number) lookup
    and a point_end_type/point_won pair that would violate
    data/schema.sql's CHECK constraint - the same consistency rule
    review_resolve.resolve_point_answer enforces on Claude's parsed output,
    applied here to a human's direct choice from the review UI instead.
    """


def confirm_point(
    record: MatchRecord,
    *,
    set_number: int,
    game_number: int,
    point_number: int,
    point_end_type: str,
    point_won: bool,
    net_approach: bool,
) -> MatchRecord:
    """Directly applies a human's manual confirmation for one flagged point.

    The browser review UI's fast path: the human picks the correct
    point_end_type/point_won/net_approach straight from controls in the
    UI, no Claude call needed. Distinct from apply_resolutions(), which
    only ever applies resolved_* fields that review_resolve.py already
    parsed from a review_answer - this sets the real fields immediately
    from the human's direct input and clears needs_review the same way.

    Args:
        record: The staged match record to update in place.
        set_number: The point's set number.
        game_number: The point's game number within that set.
        point_number: The point's number within that game.
        point_end_type: The confirmed outcome - must be one of
            records.VALID_END_TYPES.
        point_won: Whether the tracked player won the point.
        net_approach: Whether the tracked player approached the net.

    Returns:
        The same record, with the matching point's fields updated,
        needs_review cleared, and confirmed_by set to "human" - so a
        point a person signed off on stays distinguishable from one the
        footage check cleared. Not saved to disk - the caller decides when
        to persist (see save_pending).

    Raises:
        ConfirmationError: If point_end_type isn't a valid value, if it's
            inconsistent with point_won (mirrors the point table's own
            CHECK constraint) or with who served the point, or if no
            point matches the given set/game/point numbers.
    """
    if not isinstance(point_end_type, str) or point_end_type not in VALID_END_TYPES:
        raise ConfirmationError(f"not a valid point_end_type: {point_end_type!r}")
    if not isinstance(point_won, bool) or not isinstance(net_approach, bool):
        raise ConfirmationError("point_won and net_approach must be true or false")

    for set_record in record.sets:
        if set_record.set_number != set_number:
            continue
        for point in set_record.points:
            if point.game_number != game_number or point.point_number != point_number:
                continue
            apply_outcome(point, point_end_type, point_won, net_approach)
            point.confirmed_by = "human"
            return record

    raise ConfirmationError(
        f"no point at set {set_number} game {game_number} point {point_number}"
    )


# Endings that only the server's or only the receiver's side can have, in
# the tracked player's vocabulary (an opponent's ace is our return_error).
SERVING_ONLY_END_TYPES = frozenset({"ace", "double_fault"})
RECEIVING_ONLY_END_TYPES = frozenset({"return_winner", "return_error"})


def check_outcome(point, point_end_type: str, point_won: bool) -> None:
    """Refuses an outcome that contradicts itself or the point's server.

    Args:
        point: The PointRecord the outcome is for.
        point_end_type: The proposed ending.
        point_won: The proposed winner (True: the tracked player).

    Raises:
        ConfirmationError: If the pair breaks the point table's CHECK, or
            the ending cannot happen on this side of the serve.
    """
    if point_end_type not in VALID_END_TYPES:
        raise ConfirmationError(f"not a valid point_end_type: {point_end_type!r}")
    if point_end_type in WINNING_END_TYPES and not point_won:
        raise ConfirmationError(f"{point_end_type!r} requires point_won=true, got false")
    if point_end_type in LOSING_END_TYPES and point_won:
        raise ConfirmationError(f"{point_end_type!r} requires point_won=false, got true")
    if point_end_type in SERVING_ONLY_END_TYPES and not point.is_serving:
        raise ConfirmationError(
            f"{point_end_type!r} is a server's ending, but the opponent served this point "
            "(an opponent's ace is a return_error, their double fault a return_winner)"
        )
    if point_end_type in RECEIVING_ONLY_END_TYPES and point.is_serving:
        raise ConfirmationError(
            f"{point_end_type!r} is a receiver's ending, but you served this point"
        )


def apply_outcome(point, point_end_type: str, point_won: bool, net_approach: bool) -> None:
    """Writes a reviewed outcome onto a point and keeps its serve facts in step.

    The serve facts reach SQL with the point, so they must not contradict
    the reviewed ending: a double fault missed both serves; any other
    ending after a missed first serve means the second serve was in; an
    ace was the live serve landing in. A first serve that is not known
    stays unknown - nothing here invents it. Any parse of an older
    review answer is cleared, so it cannot be applied over this later
    decision.

    Args:
        point: The PointRecord to update in place.
        point_end_type: The reviewed ending.
        point_won: The reviewed winner.
        net_approach: Whether the tracked player came to the net.

    Raises:
        ConfirmationError: See check_outcome.
    """
    check_outcome(point, point_end_type, point_won)
    point.point_end_type = point_end_type
    point.point_won = point_won
    point.net_approach = net_approach
    point.needs_review = False
    if point_end_type == "double_fault":
        point.first_serve_in = False
        point.second_serve_in = False
    elif point.first_serve_in is False:
        point.second_serve_in = True
    elif point.first_serve_in is True:
        point.second_serve_in = None
    point.resolved_point_end_type = None
    point.resolved_point_won = None
    point.resolved_net_approach = None
    point.resolution_reasoning = None


def unresolved_flags(record: MatchRecord) -> list[str]:
    """Lists every point in a record that still needs manual review.

    Args:
        record: The match to check.

    Returns:
        One human-readable description per point with needs_review=True,
        identifying its set, game, point number, and outcome type - and
        per point with no winner or no ending type at all (a tracked
        point the tracker could not call), whatever its flag says: such
        a point cannot reach SQL until a person has chosen. Empty if the
        record is fully resolved and safe to finalize into SQL. A point
        the reviewer marked as not played (Games & sets) is not listed:
        it is left out of the match, so there is no winner to choose.
    """
    flags = []
    set_aside = games_review.not_played_points(record)
    for set_record in record.sets:
        for point in set_record.points:
            if point.source_point_number in set_aside:
                continue
            unknown = point.point_won is None or point.point_end_type is None
            if not point.needs_review and not unknown:
                continue
            where = (
                f"set {set_record.set_number} game {point.game_number} "
                f"point {point.point_number}"
            )
            if unknown:
                flags.append(f"{where}: who won is not known - a person has to choose")
                continue
            message = f"{where}: '{point.point_end_type}' needs confirmation"
            if point.ai_suggested_point_end_type is not None:
                message += (
                    f" (Claude suggests '{point.ai_suggested_point_end_type}': "
                    f"{point.ai_suggestion_reasoning})"
                )
            flags.append(message)
    return flags


def retally_sets(record: MatchRecord) -> MatchRecord:
    """Rebuilds what review changed: games, sets and their tallies.

    Review settles who won each point, but games, sets and the set rows
    were first built from the guesses. Left alone, SQL would keep set rows
    and game numbers that contradict the reviewed points (every point
    confirmed lost, set row 6-0 won). So at finalize, a SwingVision Shots
    reconstruction and a tracked match alike keep their games (from the
    changes of server, or the tracker's serving pattern; a tracked match
    also keeps its sets) with the reviewer's "Games & sets" decisions
    applied (`games_review.rebuild`). One rule names each game's winner:
    what its points give when they finish it by the rules, otherwise the
    reviewer's explicit decision (stored as a line on its last point's
    notes, so stats and the raw export read the same winner). Game and
    point numbers, tiebreak marks and every set row follow, and points
    marked not played are left out. A direct (Pro) parse is returned
    untouched.

    Args:
        record: The match, every point's winner known and every games
            discrepancy resolved (the finalize gates).

    Returns:
        The same record, updated in place.
    """
    return games_review.rebuild(record)
