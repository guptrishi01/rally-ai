"""Wall-practice sessions sent from the phone: kept, tracked and rendered on the laptop.

A practice session is not a match. It never becomes a match, set or point
row, never reaches the career statistics, the Statistics tab, the Journal or
any match export: it has its own view only - the session's own counts as
measured for that session (hits, rallies, strokes including "unknown",
rhythm) and a skeleton overlay to look at. **No ball speed is ever shown**:
the practice tracker does not measure one (`tracking.practice.session
.not_measured`), and `session_summary` drops any key that names a speed in
case a later tracker version adds one.

The phone sends the video through the ordinary resumable, hashed
/api/submissions flow with ``metadata.kind == "practice"``; /complete moves
the verified file here instead of staging a match (`PracticeStore.adopt`).

Layout, all under ``<media_dir>/practice/`` (gitignored - personal footage):

    <session>/item.json            the record: date, note, video, digest, jobs
    <session>/<video>              the verified video, bytes as the phone sent them
    <session>/session/             track_practice.py's --out-dir (*.practice.json)
    <session>/track.log            the tracking process's output
    <session>/skeleton-overlay.mp4 render_practice.py's output, plus its manifest
    <session>/render.log           the render process's output

**Two kinds of job, one heavy job at a time.** Tracking (scripts/track_practice.py)
and rendering (scripts/render_practice.py) each run as a detached OS process,
exactly as match tracking does (webapp/tracking_jobs.py): never a thread,
never relaunched by itself - a stopped job waits for someone at the laptop.
Only one heavy job runs on the laptop at a time *across* match tracking and
practice: `PracticeJobs.busy` is asked by match tracking too
(`TrackingJobs.other_work`), and practice asks match tracking the same way.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Protocol

from werkzeug.utils import secure_filename

from swingvision_import.review import retry_while_busy
from tracking.practice.positions import positions_statement

from .integrity import sha256_file
from .submissions import CONSENT_FIELD, consent_given
from .tracking_jobs import (
    Process,
    pid_alive,
    process_started,
    tracker_env,
    windows_job_flags,
)

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]
TRACK_PRACTICE_SCRIPT = _REPO_ROOT / "scripts" / "track_practice.py"
RENDER_PRACTICE_SCRIPT = _REPO_ROOT / "scripts" / "render_practice.py"

PRACTICE_KIND = "practice"
PRACTICE_FOLDER = "practice"
ITEM_NAME = "item.json"
SESSION_FOLDER = "session"
OVERLAY_NAME = "skeleton-overlay.mp4"
SESSION_SUFFIX = ".practice.json"
JOB_KINDS = ("track", "render")
MAX_NOTE_CHARS = 2000
# The longest "first N minutes" a person may ask for; more is the whole video.
MAX_MINUTES = 24 * 60
MAX_RALLIES = 50
_SAME_PROCESS_SECONDS = 2.0
_LOG_TAIL_BYTES = 8192
_LAUNCH_MARKER = "=== rally-ai: practice launch"
# A session folder being removed is renamed to this prefix first (never a session id).
_TRASH_PREFIX = ".removing-"
_PROGRESS_LINE = re.compile(r"^\[(?P<stage>[A-Za-z_-]+) (?P<pct>\d{1,3})%\]\s?(?P<message>.*)$")
_SESSION_ID = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}_wall_[0-9a-f]{8}$")
# Any key naming a speed is dropped from what the laptop is shown.
_SPEED_KEY = re.compile(r"speed|velocity|kmh|mph", re.IGNORECASE)


class PracticeError(ValueError):
    """A practice request that cannot be honoured as asked (400 / 404)."""


class PracticeConflict(PracticeError):
    """The practice item is in a state that forbids the request (409)."""


# --- metadata ---------------------------------------------------------------


def is_practice_metadata(raw: object) -> bool:
    """Whether submitted metadata asks for a practice session, not a match.

    Args:
        raw: The submitted metadata (anything).

    Returns:
        True only for a dict whose ``kind`` is "practice".
    """
    return isinstance(raw, dict) and raw.get("kind") == PRACTICE_KIND


def validate_practice_metadata(raw: object) -> dict[str, object]:
    """Validates a practice session's metadata: a date and an optional note.

    Nothing a match asks for (opponent, result, score) is read or kept: a
    practice session films only the player and is never scored. The
    recording-consent tick is kept (``recording_consent``), since /complete
    checks it.

    Args:
        raw: The submitted metadata, a JSON object with kind "practice".

    Returns:
        {"kind": "practice", "date": ..., "note": ... (only when given),
        "recording_consent": True (only when ticked)}.

    Raises:
        PracticeError: If the date is missing or not a real ISO date, or the
            note is not text or is too long.
    """
    if not is_practice_metadata(raw):
        raise PracticeError("Metadata must be a JSON object with kind 'practice'.")
    date = str(raw.get("date") or "").strip()
    if not date:
        raise PracticeError("Missing required field: date.")
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", date):
        raise PracticeError("date must be an ISO-8601 date (YYYY-MM-DD).")
    try:
        datetime.strptime(date, "%Y-%m-%d")
    except ValueError as exc:
        raise PracticeError(f"date is not a real date: {date}.") from exc
    cleaned: dict[str, object] = {"kind": PRACTICE_KIND, "date": date}
    # Only the player should be in frame; the tick is their word that anyone
    # else filmed agreed (checked at /complete, webapp/submissions.py).
    if consent_given(raw.get(CONSENT_FIELD)):
        cleaned[CONSENT_FIELD] = True
    note = raw.get("note")
    if note not in (None, ""):
        if not isinstance(note, str):
            raise PracticeError("note must be text.")
        note = note.strip()
        if len(note) > MAX_NOTE_CHARS:
            raise PracticeError(f"note is longer than {MAX_NOTE_CHARS} characters.")
        if note:
            cleaned["note"] = note
    return cleaned


def session_id_for(date: str, submission_id: str) -> str:
    """The practice session's folder name, fixed by the submission it came from.

    Deterministic, so a repeated /complete lands on the same session.

    Args:
        date: The session's ISO date.
        submission_id: The submission's 32-hex id.

    Returns:
        e.g. "2026-12-18_wall_1a2b3c4d".
    """
    return f"{date}_wall_{submission_id[:8]}"


# --- the summary shown on the laptop ------------------------------------------


def _without_speeds(value: object) -> object:
    """A copy of a JSON value with every key naming a speed removed."""
    if isinstance(value, dict):
        return {
            key: _without_speeds(item)
            for key, item in value.items()
            if not _SPEED_KEY.search(str(key))
        }
    if isinstance(value, list):
        return [_without_speeds(item) for item in value]
    return value


def session_summary(session: dict) -> dict:
    """What the laptop shows of a tracked practice session.

    The session's own counts only - never stored anywhere else, never a
    match statistic. Positions are image-space unless the floor was
    calibrated (``calibrated``), and no speed is included (see module doc).

    Args:
        session: A staged practice session (tracking.practice.session).

    Returns:
        Hits (and how each was found), rallies and their lengths, strokes
        (an unconfident one counted as "unknown"), sides, rhythm (tempo and
        hit-to-wall time), the range tracked, how much of it the ball and
        player were seen in, and the tracker's own "not measured" and notes.
    """
    stats = dict(session.get("stats") or {})
    per_rally = dict(stats.get("hits_per_rally") or {})
    lengths = per_rally.pop("lengths", None)
    video = session.get("video") or {}
    calibration = session.get("calibration") or {}
    summary = {
        "hits": stats.get("hits"),
        "hits_by_provenance": stats.get("hits_by_provenance"),
        "hits_confirmed_by_sound": stats.get("hits_confirmed_by_sound"),
        "wall_rebounds": stats.get("wall_rebounds"),
        "ground_bounces": stats.get("ground_bounces"),
        "rallies": stats.get("rallies"),
        "hits_per_rally": per_rally,
        "rally_lengths": lengths if isinstance(lengths, list) else [],
        "strokes": stats.get("strokes"),
        "sides": stats.get("sides"),
        "tempo_seconds": stats.get("tempo_seconds"),
        "hit_to_wall_seconds": stats.get("hit_to_wall_seconds"),
        "position_m": stats.get("position_m"),
        "calibrated": calibration.get("plane") is not None,
        # One statement, shared with the overlay's manifest, naming the
        # calibration that placed the positions (or "image space").
        "positions": positions_statement(session),
        "range_seconds": video.get("range"),
        "video_duration": video.get("duration"),
        "ball_rally_coverage": (session.get("ball") or {}).get("rally_coverage"),
        "player_found": (session.get("player") or {}).get("found"),
        "not_measured": list(session.get("not_measured") or []),
        "notes": list(session.get("notes") or []),
    }
    return _without_speeds(summary)


# --- processes ----------------------------------------------------------------


class Launcher(Protocol):
    """Starts a practice script and says whether a pid is still running.

    Injected so tests never start a real tracker or renderer.
    """

    def launch(self, argv: list[str], log_path: Path) -> Process:
        """Starts ``python <argv...>`` (argv[0] is the script).

        Args:
            argv: The script's path, then its arguments.
            log_path: Where its output goes (appended).

        Returns:
            The running process.
        """

    def is_alive(self, pid: int) -> bool:
        """Whether a process with this pid is running."""


class ScriptLauncher:
    """Starts a practice script as a detached child process.

    The same mechanism as `tracking_jobs.SubprocessLauncher`: detached so
    it outlives the web server, output unbuffered into a log, the quiet
    OpenMP thread settings filled in.
    """

    def launch(self, argv: list[str], log_path: Path) -> Process:
        """Starts the script.

        Args:
            argv: The script's path, then its arguments.
            log_path: Where its stdout and stderr go (appended).

        Returns:
            The `Popen`.
        """
        log_path.parent.mkdir(parents=True, exist_ok=True)
        options: dict = {}
        if sys.platform == "win32":  # pragma: no cover - platform branch
            options["creationflags"] = windows_job_flags()
        else:  # pragma: no cover - platform branch
            options["start_new_session"] = True
        with open(log_path, "ab") as log:
            return subprocess.Popen(
                [sys.executable, *argv],
                cwd=_REPO_ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=tracker_env(),
                **options,
            )

    def is_alive(self, pid: int) -> bool:
        """Whether the pid is running (see `tracking_jobs.pid_alive`)."""
        return pid_alive(pid)

    def started_at(self, pid: int) -> float | None:
        """When the process holding the pid was created."""
        return process_started(pid)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _one_change_at_a_time(method: Callable) -> Callable:
    """Runs a PracticeJobs method that changes state under the store's lock."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._changing:
            return method(self, *args, **kwargs)

    return wrapper


@dataclass
class PracticeJobs:
    """Received practice videos, their tracking and rendering processes.

    Attributes:
        root: ``<media_dir>/practice`` - one folder per session.
        launcher: Starts processes; `ScriptLauncher` unless injected.
        other_work: Says what other heavy job (match tracking) is running,
            as a sentence, or None - so only one runs at a time across both.
        clock: Wall-clock time, injectable for tests.
    """

    root: Path
    launcher: Launcher = field(default_factory=ScriptLauncher)
    other_work: Callable[[], str | None] = lambda: None
    clock: Callable[[], float] = time.time
    _processes: dict[tuple[str, str], Process] = field(
        default_factory=dict, init=False, repr=False
    )
    _changing: RLock = field(default_factory=RLock, init=False, repr=False)
    _summaries: dict[str, tuple[tuple, dict]] = field(
        default_factory=dict, init=False, repr=False
    )

    # --- paths ------------------------------------------------------------

    def folder(self, session_id: str) -> Path:
        """A session's folder, refusing anything that is not a session id.

        Args:
            session_id: From the URL.

        Returns:
            The folder path.

        Raises:
            PracticeError: If the id is not one this store mints (which is
                also the path-traversal guard).
        """
        if not _SESSION_ID.match(session_id or ""):
            raise PracticeError("No practice session by that name.")
        return self.root / session_id

    def _item_path(self, session_id: str) -> Path:
        return self.folder(session_id) / ITEM_NAME

    def log_path(self, session_id: str, kind: str) -> Path:
        """Where one job's output goes."""
        return self.folder(session_id) / f"{kind}.log"

    def session_dir(self, session_id: str) -> Path:
        """track_practice.py's --out-dir for this session."""
        return self.folder(session_id) / SESSION_FOLDER

    def overlay_path(self, session_id: str) -> Path:
        """Where the skeleton overlay is rendered."""
        return self.folder(session_id) / OVERLAY_NAME

    # --- records ----------------------------------------------------------

    def _read(self, session_id: str) -> dict | None:
        try:
            path = self._item_path(session_id)
        except PracticeError:
            return None
        try:
            data = json.loads(retry_while_busy(lambda: path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _write(self, item: dict) -> None:
        path = self._item_path(item["session_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(item, indent=2), encoding="utf-8")
        retry_while_busy(lambda: os.replace(temporary, path))

    # --- receiving a video --------------------------------------------------

    @_one_change_at_a_time
    def adopt(
        self,
        session_id: str,
        source: Path,
        *,
        filename: str,
        sha256: str,
        total_bytes: int,
        metadata: dict,
        submission_id: str,
    ) -> dict:
        """Takes a verified video out of a submission as a practice session.

        Moved, not copied, when the two folders share a disk (instant, no
        second copy of a multi-GB file); otherwise copied and the copy
        hashed again against the phone's SHA-256 before the original goes.
        Idempotent: a session already adopted is returned as it is.

        Args:
            session_id: From `session_id_for`.
            source: The submission's verified slot file.
            filename: The video's name as the phone sent it.
            sha256: The phone's (and the laptop's) SHA-256 of the file.
            total_bytes: The file's size.
            metadata: The validated practice metadata.
            submission_id: Where it came from, for the record.

        Returns:
            The session's status.

        Raises:
            PracticeError: If the filename has nothing usable in it, or a
                copied file does not hash to the phone's SHA-256 (nothing is
                kept then).
        """
        existing = self._read(session_id)
        if existing is not None:
            return self.status(session_id)
        name = secure_filename(filename)
        if not name:
            raise PracticeError("That video's filename has nothing usable in it.")
        folder = self.folder(session_id)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / name
        if not source.exists() and target.exists():
            # A move that finished just before the laptop stopped, its record
            # never written: keep the moved video only if it is still the
            # phone's file, byte for byte.
            digest, size = sha256_file(target)
            if digest != sha256 or size != total_bytes:
                target.unlink(missing_ok=True)
                raise PracticeError(
                    f"{name} on the laptop is not the file the phone sent; nothing was kept. "
                    "Send it again."
                )
            how = "moved (finished after a restart)"
        else:
            how = self._move_or_copy(source, target, sha256, total_bytes, name)
        item = {
            "session_id": session_id,
            "kind": PRACTICE_KIND,
            "date": metadata.get("date"),
            "note": metadata.get("note"),
            "video": name,
            "bytes": total_bytes,
            "sha256": sha256,
            "received_at": _now_iso(),
            "received_how": how,
            "submission_id": submission_id,
            "prepared_by": "phone",
            "jobs": {},
        }
        self._write(item)
        logger.info("Practice session %s received (%s, %d bytes)", session_id, how, total_bytes)
        return self.status(session_id)

    @staticmethod
    def _move_or_copy(source: Path, target: Path, sha256: str, total_bytes: int, name: str) -> str:
        """Moves a verified video into its session, or copies and re-hashes it.

        Args:
            source: The submission's slot file.
            target: Where it goes in the session folder.
            sha256: The phone's SHA-256 of it.
            total_bytes: Its size.
            name: Its file name, for messages.

        Returns:
            How it was received, for the record.

        Raises:
            PracticeError: If a copy does not hash to the phone's SHA-256.
            OSError: If the source cannot be read.
        """
        try:
            os.replace(source, target)
            how = "moved"
        except OSError:
            shutil.copyfile(source, target)
            digest, size = sha256_file(target)
            if digest != sha256 or size != total_bytes:
                target.unlink(missing_ok=True)
                raise PracticeError(
                    f"{name}'s copy on the laptop did not match the phone's SHA-256; "
                    "nothing was kept. Send it again."
                ) from None
            source.unlink(missing_ok=True)
            how = "copied and verified again"
        return how

    # --- reading state ----------------------------------------------------

    def _alive(self, session_id: str, kind: str, job: dict) -> bool:
        process = self._processes.get((session_id, kind))
        if process is not None and process.pid == job.get("pid"):
            return process.poll() is None
        if not job.get("pid") or not self.launcher.is_alive(int(job["pid"])):
            return False
        started_at = getattr(self.launcher, "started_at", None)
        recorded = job.get("process_started")
        if started_at is None or recorded is None:
            return True
        now = started_at(int(job["pid"]))
        return now is None or abs(now - float(recorded)) <= _SAME_PROCESS_SECONDS

    def _exit_code(self, session_id: str, kind: str, job: dict) -> int | None:
        process = self._processes.get((session_id, kind))
        if process is None or process.pid != job.get("pid"):
            return None
        return process.poll()

    def _log_since_launch(self, session_id: str, kind: str) -> list[str]:
        """The log's lines since the latest launch marker (its tail only)."""
        try:
            with open(self.log_path(session_id, kind), "rb") as log:
                log.seek(0, os.SEEK_END)
                log.seek(max(0, log.tell() - _LOG_TAIL_BYTES))
                tail = log.read().decode("utf-8", "replace")
        except OSError:
            return []
        lines = [line.strip() for line in tail.splitlines() if line.strip()]
        for index in range(len(lines) - 1, -1, -1):
            if lines[index].startswith(_LAUNCH_MARKER):
                return lines[index + 1 :]
        return lines

    @staticmethod
    def _progress(lines: list[str]) -> dict | None:
        for line in reversed(lines):
            found = _PROGRESS_LINE.match(line)
            if found:
                return {
                    "stage": found["stage"],
                    "percent": min(100, int(found["pct"])),
                    "message": found["message"].strip(),
                }
        return None

    @staticmethod
    def _error_line(lines: list[str], exited_badly: bool) -> str | None:
        """The line that says why a run stopped, if the log has one."""
        for line in reversed(lines):
            if line.startswith("error:") or "Error" in line.split(":")[0]:
                return line
        if exited_badly:
            for line in reversed(lines):
                if not _PROGRESS_LINE.match(line):
                    return line
        return None

    def session_file(self, session_id: str) -> Path | None:
        """The newest staged practice session for this video, if there is one."""
        folder = self.session_dir(session_id)
        if not folder.is_dir():
            return None
        found = sorted(folder.glob(f"*{SESSION_SUFFIX}"), key=lambda p: p.stat().st_mtime)
        return found[-1] if found else None

    def manifest_path(self, session_id: str) -> Path:
        """The renderer's manifest, written beside the overlay with a .json suffix."""
        return self.overlay_path(session_id).with_suffix(".json")

    def _outcome(self, session_id: str, kind: str) -> Path | None:
        """The file whose presence means a job finished, if it is there.

        A render's is its manifest, not the overlay: scripts/render_practice.py
        writes the manifest last, after the video is complete and checked, so
        an overlay with no manifest as new as the job is a render that was
        stopped part-way (the machine slept, the process was killed) and is
        never offered for playing.
        """
        if kind == "track":
            return self.session_file(session_id)
        overlay, manifest = self.overlay_path(session_id), self.manifest_path(session_id)
        return manifest if overlay.is_file() and manifest.is_file() else None

    def _job_view(self, session_id: str, kind: str, job: dict | None) -> dict:
        """One job's state: none / ready / running / done / failed / interrupted."""
        if job is None:
            outcome = self._outcome(session_id, kind)
            # A finished outcome with no job (the record was lost) still counts.
            state = "done" if outcome is not None else ("ready" if kind == "track" else "none")
            error = None
            if state == "done" and kind == "render":
                state, error = self._render_check(session_id, outcome)
            return {"state": state, "progress": None, "error": error, "launches": 0}
        alive = self._alive(session_id, kind, job)
        lines = self._log_since_launch(session_id, kind)
        code = self._exit_code(session_id, kind, job)
        outcome = self._outcome(session_id, kind)
        fresh = outcome is not None and outcome.stat().st_mtime >= float(
            job.get("started_at") or 0
        ) - 1.0
        error = None
        if alive:
            state = "running"
        elif fresh and code in (None, 0):
            state = "done"
        else:
            error = self._error_line(lines, code not in (None, 0))
            if code not in (None, 0) or error:
                state = "failed"
                error = error or f"The process stopped with exit code {code}."
            else:
                state = "interrupted"
        if kind == "render" and not alive:
            if self._superseded(session_id, float(job.get("started_at") or 0)):
                # Drawn from (or started on) an earlier tracking of this video:
                # nothing rendered belongs to the numbers now shown.
                state, error = "none", None
            elif state == "done":
                state, error = self._render_check(session_id, outcome)
        return {
            "state": state,
            "progress": self._progress(lines) if state not in ("done", "none") else None,
            "error": error,
            "launches": int(job.get("launches", 1)),
            "started_at": job.get("started_at"),
            "options": job.get("options") or {},
            "alive": alive,
        }

    def _summary(self, path: Path | None) -> dict:
        """A tracked session's summary, parsed once per version of the file.

        A tracked hour is ~11 MB of JSON (its per-frame tracks) and the
        laptop polls every few seconds, so the summary is kept keyed on the
        file's path, modification time and size, and the file is parsed
        again only when one of them changes.

        Raises:
            ValueError: If there is no file or it is not a staged session.
            OSError: If it cannot be read.
        """
        if path is None:
            raise ValueError("not a staged practice session")
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        cached = self._summaries.get(str(path))
        if cached is not None and cached[0] == key:
            return cached[1]
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("kind") != "practice_session":
            raise ValueError("not a staged practice session")
        summary = session_summary(data)
        self._summaries[str(path)] = (key, summary)
        return summary

    def _superseded(self, session_id: str, since: float) -> bool:
        """Whether the session was tracked again after `since` (a render's start)."""
        tracked = self.session_file(session_id)
        return tracked is not None and tracked.stat().st_mtime > since

    def _render_check(self, session_id: str, manifest: Path | None) -> tuple[str, str | None]:
        """A finished render's state from its manifest: done, unless it is stale or damaged.

        Read from the files, so a restarted server (which has no exit code)
        answers as the one that started the render did: an overlay drawn
        from an earlier tracking is "none" (render it again), and one whose
        manifest lists decode errors (render_practice.py exits 1 for it)
        is "failed", never Rendered.
        """
        if manifest is None:
            return "none", None
        if self._superseded(session_id, manifest.stat().st_mtime):
            return "none", None
        errors = (self._overlay_manifest(session_id) or {}).get("decode_errors")
        if errors:
            shown = "; ".join(str(e) for e in list(errors)[:3])
            return "failed", f"The overlay was written but does not decode cleanly: {shown}"
        return "done", None

    def status(self, session_id: str) -> dict | None:
        """Describes one practice session for the laptop.

        Args:
            session_id: The session.

        Returns:
            None for an unknown session. Otherwise its date, note, video
            (name, bytes, SHA-256, URL under /media/), and ``track`` /
            ``render`` job views; once tracked, ``summary`` (see
            `session_summary`), and once rendered, the overlay's URL and
            the renderer's manifest.
        """
        item = self._read(session_id)
        if item is None:
            return None
        jobs = item.get("jobs") or {}
        track = self._job_view(session_id, "track", jobs.get("track"))
        render = self._job_view(session_id, "render", jobs.get("render"))
        base = f"/media/{PRACTICE_FOLDER}/{session_id}"
        view = {
            "session_id": session_id,
            "kind": PRACTICE_KIND,
            "date": item.get("date"),
            "note": item.get("note"),
            "video": item.get("video"),
            "video_url": f"{base}/{item.get('video')}",
            "bytes": item.get("bytes"),
            "sha256": item.get("sha256"),
            "received_at": item.get("received_at"),
            "received_how": item.get("received_how"),
            "prepared_by": item.get("prepared_by"),
            "track": track,
            "render": render,
            "summary": None,
            "summary_error": None,
            "overlay_url": None,
            "overlay_manifest": None,
        }
        if track["state"] == "done":
            try:
                view["summary"] = self._summary(self.session_file(session_id))
            except (OSError, ValueError) as exc:
                view["summary_error"] = f"The tracked session could not be read ({exc})."
        if render["state"] == "done":
            overlay = self.overlay_path(session_id)
            view["overlay_url"] = f"{base}/{OVERLAY_NAME}?v={int(overlay.stat().st_mtime)}"
            view["overlay_manifest"] = self._overlay_manifest(session_id)
        return view

    def _overlay_manifest(self, session_id: str) -> dict | None:
        """The renderer's manifest beside the overlay, if it wrote one.

        scripts/render_practice.py writes it as the output's name with a
        .json suffix (skeleton-overlay.mp4 -> skeleton-overlay.json).
        """
        try:
            data = json.loads(self.manifest_path(session_id).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return _without_speeds(data) if isinstance(data, dict) else None

    def list(self) -> list[dict]:
        """Every received practice session, newest first."""
        if not self.root.is_dir():
            return []
        found = []
        for folder in self.root.iterdir():
            if folder.is_dir() and _SESSION_ID.match(folder.name):
                status = self.status(folder.name)
                if status is not None:
                    found.append(status)
        return sorted(found, key=lambda s: s.get("received_at") or "", reverse=True)

    def running(self) -> list[tuple[str, str]]:
        """(session id, job kind) of every practice process alive now."""
        alive = []
        if not self.root.is_dir():
            return alive
        for folder in self.root.iterdir():
            if not (folder.is_dir() and _SESSION_ID.match(folder.name)):
                continue
            item = self._read(folder.name) or {}
            for kind, job in (item.get("jobs") or {}).items():
                if isinstance(job, dict) and self._alive(folder.name, kind, job):
                    alive.append((folder.name, kind))
        return alive

    def busy(self) -> str | None:
        """A sentence naming the practice job running now, or None.

        Match tracking asks this before it starts (`TrackingJobs.other_work`).
        """
        running = self.running()
        if not running:
            return None
        session_id, kind = running[0]
        what = "tracked" if kind == "track" else "rendered"
        return (
            f"A wall-practice session ({session_id}) is being {what} right now. One heavy "
            "job runs on the laptop at a time - start this one when that finishes."
        )

    def _refuse_if_busy(self) -> None:
        mine = self.busy()
        if mine:
            raise PracticeConflict(mine)
        other = self.other_work()
        if other:
            raise PracticeConflict(other)

    # --- starting ---------------------------------------------------------

    def _launch(self, item: dict, kind: str, job: dict) -> None:
        session_id = item["session_id"]
        log_path = self.log_path(session_id, kind)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"{_LAUNCH_MARKER} {kind} {job.get('launches', 1)} ===\n")
        process = self.launcher.launch(list(job["argv"]), log_path)
        self._processes[(session_id, kind)] = process
        job["pid"] = process.pid
        job["started_at"] = self.clock()
        started_at = getattr(self.launcher, "started_at", None)
        job["process_started"] = None if started_at is None else started_at(process.pid)
        item.setdefault("jobs", {})[kind] = job
        self._write(item)
        logger.info("Started practice %s for %s (pid %s)", kind, session_id, process.pid)

    def _item_or_404(self, session_id: str) -> dict:
        item = self._read(session_id)
        if item is None:
            raise PracticeError("No practice session by that name.")
        return item

    @_one_change_at_a_time
    def start_track(
        self, session_id: str, *, minutes: float | None = None, hand: str = "right"
    ) -> dict:
        """Starts tracking a practice video with scripts/track_practice.py.

        Args:
            session_id: The session.
            minutes: Track only the first this-many minutes; None for all.
            hand: "right" or "left".

        Returns:
            The session's status.

        Raises:
            PracticeError: Unknown session or bad options.
            PracticeConflict: This session is being tracked or rendered, or
                another heavy job is running.
        """
        item = self._item_or_404(session_id)
        if hand not in ("right", "left"):
            raise PracticeError("hand must be right or left.")
        if minutes is not None and not (0 < minutes <= MAX_MINUTES):
            raise PracticeError(f"minutes must be more than 0 and at most {MAX_MINUTES}.")
        self._refuse_if_busy()
        argv = [
            str(TRACK_PRACTICE_SCRIPT),
            str(self.folder(session_id) / str(item["video"])),
            "--out-dir",
            str(self.session_dir(session_id)),
            "--hand",
            hand,
            "--force",
        ]
        if minutes is not None:
            argv += ["--end", f"{minutes * 60:g}"]
        previous = (item.get("jobs") or {}).get("track") or {}
        job = {
            "argv": argv,
            "options": {"minutes": minutes, "hand": hand},
            "launches": int(previous.get("launches", 0)) + 1,
        }
        self._launch(item, "track", job)
        return self.status(session_id)

    @_one_change_at_a_time
    def resume(self, session_id: str, kind: str) -> dict:
        """Starts a stopped job again with the arguments it was started with.

        Practice tracking keeps no checkpoints, so tracking starts again
        from the beginning of its range; the UI says so.

        Args:
            session_id: The session.
            kind: "track" or "render".

        Returns:
            The session's status.

        Raises:
            PracticeError: Unknown session or kind, or no such job.
            PracticeConflict: It is running or done, or another heavy job is.
        """
        if kind not in JOB_KINDS:
            raise PracticeError("kind must be track or render.")
        item = self._item_or_404(session_id)
        job = (item.get("jobs") or {}).get(kind)
        if not job:
            raise PracticeError(f"This session has no {kind} job to resume.")
        state = self._job_view(session_id, kind, job)["state"]
        if state == "running":
            raise PracticeConflict("That is still running.")
        if state == "done":
            raise PracticeConflict("That finished - start it again with new options instead.")
        self._refuse_if_busy()
        job = {**job, "launches": int(job.get("launches", 1)) + 1}
        self._launch(item, kind, job)
        return self.status(session_id)

    @_one_change_at_a_time
    def start_render(
        self,
        session_id: str,
        *,
        longest_rallies: int | None = None,
        start: float | None = None,
        end: float | None = None,
    ) -> dict:
        """Renders the skeleton overlay with scripts/render_practice.py.

        Args:
            session_id: A session already tracked.
            longest_rallies: Only the N longest rallies, or None.
            start: First second to render (with ``end``), or None.
            end: Last second to render, or None.

        Returns:
            The session's status.

        Raises:
            PracticeError: Unknown session, not tracked yet, or bad options.
            PracticeConflict: This session is busy, or another heavy job is.
        """
        item = self._item_or_404(session_id)
        session = self.session_file(session_id)
        if session is None:
            raise PracticeConflict("Track the session first - the overlay is drawn from it.")
        if longest_rallies is not None and (start is not None or end is not None):
            raise PracticeError("Choose either the longest rallies or a time range, not both.")
        if longest_rallies is not None and not 1 <= longest_rallies <= MAX_RALLIES:
            raise PracticeError(f"longest rallies must be from 1 to {MAX_RALLIES}.")
        if (start is None) != (end is None):
            raise PracticeError("A time range needs both a start and an end.")
        if start is not None and not (0 <= start < end):
            raise PracticeError("The range must start at 0 or later and end after it starts.")
        self._refuse_if_busy()
        argv = [
            str(RENDER_PRACTICE_SCRIPT),
            str(session),
            str(self.folder(session_id) / str(item["video"])),
            "--out",
            str(self.overlay_path(session_id)),
        ]
        if longest_rallies is not None:
            argv += ["--longest-rallies", str(longest_rallies)]
        elif start is not None:
            argv += ["--start", f"{start:g}", "--end", f"{end:g}"]
        previous = (item.get("jobs") or {}).get("render") or {}
        job = {
            "argv": argv,
            "options": {"longest_rallies": longest_rallies, "start": start, "end": end},
            "launches": int(previous.get("launches", 0)) + 1,
        }
        self._launch(item, "render", job)
        return self.status(session_id)

    def _sweep(self) -> None:
        """Deletes sessions moved aside for removal; one still locked waits for the next."""
        for leftover in self.root.glob(f"{_TRASH_PREFIX}*"):
            try:
                shutil.rmtree(leftover)
            except OSError as exc:
                logger.warning("Could not finish removing %s yet: %s", leftover.name, exc)

    @_one_change_at_a_time
    def remove(self, session_id: str) -> bool:
        """Deletes a practice session from the laptop: video, results and all.

        Args:
            session_id: The session.

        Returns:
            False if there was no such session.

        Raises:
            PracticeConflict: If one of its processes is still running - the
                server never kills a run - or one of its files is held open.
        """
        item = self._read(session_id)
        if item is None:
            return False
        for kind, job in (item.get("jobs") or {}).items():
            if isinstance(job, dict) and self._alive(session_id, kind, job):
                raise PracticeConflict("It is still running - wait for it to finish.")
        # Moved aside whole first, then deleted: on Windows a file held open
        # (the video playing, antivirus) refuses the move, so nothing goes
        # until everything can; a deletion stopped after the move leaves
        # only a folder no list shows, swept on the next removal.
        trash = self.root / f"{_TRASH_PREFIX}{session_id}"
        try:
            os.replace(self.folder(session_id), trash)
        except OSError as exc:
            raise PracticeConflict(
                "A file in this session is open (is its video playing, or open in another "
                f"program?) - close it and try again. Nothing was removed. ({exc.strerror})"
            ) from exc
        self._sweep()
        for kind in JOB_KINDS:
            self._processes.pop((session_id, kind), None)
        logger.info("Removed practice session %s", session_id)
        return True
