"""Footage review for a practice session (experimental): routes and the skeleton job.

The review page (`frontend/src/practice/PracticeReview.tsx`, at
`#/practice-review/<session id>`) plays the original recording and draws
over it in the browser. These routes serve what it reads:

* ``GET  /api/practice/<id>/review`` - the review document
  (`outputs.practice_review.review_document`) plus the skeleton job's state;
  gzipped when the browser accepts it (an hour of hits is ~500 KB of JSON,
  ~70 KB gzipped).
* ``GET  /api/practice/<id>/review/window?start=&end=`` - the ball and the
  skeleton for a stretch (at most two minutes), fetched as the video plays.
* ``GET  /api/practice/<id>/review/video`` - the original recording, with
  HTTP range requests, so an hour-long file scrubs without downloading it.
* ``POST /api/practice/<id>/review/skeleton`` - starts
  `scripts/practice_skeleton.py` as a detached process. It is the laptop's
  one heavy job like tracking and rendering: refused while either runs, and
  they are refused while it runs.
* ``PUT``/``DELETE /api/practice/<id>/review/wall-marks`` - optional wall
  marks (`outputs.practice_review.wall_plane`), checked before they are
  saved.

Every route answers **only the laptop** (`companion.laptop_only`), like the
other practice routes. Everything lives in the session's own folder under
``review/``: `skeleton.npz`, `skeleton.log`, `skeleton-job.json`,
`wall-marks.json`.
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from flask import Blueprint, Response, jsonify, request, send_file

from outputs import practice_review as review

from .companion import laptop_only
from .practice import _SESSION_ID, ITEM_NAME, PracticeError, PracticeJobs

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]
SKELETON_SCRIPT = _REPO_ROOT / "scripts" / "practice_skeleton.py"
REVIEW_FOLDER = "review"
SKELETON_NAME = "skeleton.npz"
SKELETON_LOG = "skeleton.log"
JOB_NAME = "skeleton-job.json"
WALL_MARKS_NAME = "wall-marks.json"
MAX_POSE_HZ = 60.0
_LAUNCH_MARKER = "=== rally-ai: skeleton launch"
_PROGRESS = re.compile(r"^\[(?P<stage>[A-Za-z_-]+) (?P<pct>\d{1,3})%\]\s?(?P<message>.*)$")
_TAIL_BYTES = 8192


class ReviewConflict(PracticeError):
    """Another heavy job is running (or this one already is)."""


def _number(value: object) -> float | None:
    """A finite number read from a job file, None for anything else."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _gzipped(payload: dict, status: int = 200) -> Response:
    """JSON, gzipped when the browser says it accepts gzip."""
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    response = Response(body, status=status, mimetype="application/json")
    response.headers["Vary"] = "Accept-Encoding"
    if "gzip" in (request.headers.get("Accept-Encoding") or "").lower():
        response.set_data(gzip.compress(body, compresslevel=6))
        response.headers["Content-Encoding"] = "gzip"
    return response


@dataclass
class SkeletonJobs:
    """The skeleton process per practice session, and the review documents.

    Attributes:
        practice: The practice store (folders, sessions, its own jobs).
        other_work: What other heavy job runs (match tracking), as a
            sentence, or None - captured before this store joined in.
        clock: Wall-clock time, injectable for tests.
    """

    practice: PracticeJobs
    other_work: Callable[[], str | None] = lambda: None
    clock: Callable[[], float] = time.time
    _processes: dict = field(default_factory=dict, init=False, repr=False)
    # Least recently used first; at most `cache_size` sessions, each kept as
    # (file key, (session, pose, marks, problem), built document).
    _documents: OrderedDict = field(default_factory=OrderedDict, init=False, repr=False)
    _own_lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _cache_lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    cache_size = 2
    """Sessions kept parsed and built: an hour's session is ~11 MB of JSON, far
    more as objects, so only the one being reviewed (and the one before) stay."""

    # --- paths ------------------------------------------------------------

    def folder(self, session_id: str) -> Path:
        """``<session folder>/review`` (the id is checked by the practice store)."""
        return self.practice.folder(session_id) / REVIEW_FOLDER

    def item(self, session_id: str) -> dict:
        """The session's record.

        Raises:
            PracticeError: For an unknown session.
        """
        path = self.practice.folder(session_id) / ITEM_NAME
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            item = None
        if not isinstance(item, dict):
            raise PracticeError("No practice session by that name.")
        return item

    def video_path(self, session_id: str) -> Path:
        """The received recording.

        Raises:
            PracticeError: For an unknown session or a missing file.
        """
        name = str(self.item(session_id).get("video") or "")
        path = self.practice.folder(session_id) / name
        if not name or path.parent != self.practice.folder(session_id) or not path.is_file():
            raise PracticeError("No practice session by that name has its video on the laptop.")
        return path

    def session_path(self, session_id: str) -> Path:
        """The staged session.

        Raises:
            ReviewConflict: When the session has not been tracked yet.
        """
        self.item(session_id)
        path = self.practice.session_file(session_id)
        if path is None:
            raise ReviewConflict(
                "This practice session has not been tracked yet: track it first, then open "
                "footage review."
            )
        return path

    # --- the document -----------------------------------------------------

    def _load(self, path: Path) -> dict:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ReviewConflict(f"The tracked session could not be read ({error}).") from error
        if not isinstance(data, dict) or data.get("kind") != "practice_session":
            raise ReviewConflict("The tracked session could not be read (not a session).")
        return data

    def _stamp(self, path: Path) -> tuple[int, int] | None:
        """A file's (modification time, size), None when it is not there."""
        try:
            found = path.stat()
        except OSError:
            return None
        return found.st_mtime_ns, found.st_size

    def _entry(self, session_id: str) -> tuple:
        """The cached (key, parts, document) for a session, read and built when changed."""
        # One request at a time: the cache is shared by the server's threads,
        # and two requests for a session not yet built would each build it.
        with self._cache_lock:
            session_path = self.session_path(session_id)
            folder = self.folder(session_id)
            key = (
                str(session_path),
                self._stamp(session_path),
                self._stamp(folder / SKELETON_NAME),
                self._stamp(folder / WALL_MARKS_NAME),
            )
            cached = self._documents.get(session_id)
            if cached is not None and cached[0] == key:
                self._documents.move_to_end(session_id)
                return cached
            parts = self._read_parts(session_path, folder)
            session, pose, marks, problem = parts
            doc = review.review_document(
                session,
                video_url=f"/api/practice/{session_id}/review/video",
                pose=pose,
                wall_marks=marks,
            )
            if problem:
                doc["wall"]["marks_problem"] = problem
            doc["session_id"] = session_id
            entry = (key, parts, doc)
            self._documents[session_id] = entry
            self._documents.move_to_end(session_id)
            while len(self._documents) > self.cache_size:
                self._documents.popitem(last=False)
            return entry

    def _parts(self, session_id: str) -> tuple[dict, review.PoseTrack | None, object, str | None]:
        """The session, its skeleton, its wall marks (and any problem reading them)."""
        return self._entry(session_id)[1]

    def _read_parts(
        self, session_path: Path, folder: Path
    ) -> tuple[dict, review.PoseTrack | None, object, str | None]:
        """Reads the session, its skeleton and its wall marks from disk."""
        session = self._load(session_path)
        pose = None
        if (folder / SKELETON_NAME).is_file():
            try:
                pose = review.load_pose_track(folder / SKELETON_NAME)
            except review.PracticeReviewError:
                pose = None
        marks, problem = None, None
        if (folder / WALL_MARKS_NAME).is_file():
            try:
                marks = json.loads((folder / WALL_MARKS_NAME).read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                problem = f"Wall marks could not be read ({error})."
        return session, pose, marks, problem

    def document(self, session_id: str) -> dict:
        """The review document with the skeleton job's state.

        Raises:
            PracticeError: For an unknown session.
            ReviewConflict: For an untracked or unreadable one.
        """
        doc = self._entry(session_id)[2]
        # A shallow copy: the cached document is shared and never changed.
        return {**doc, "skeleton_job": self.status(session_id)}

    def window(self, session_id: str, start: float, end: float) -> dict:
        """The ball and skeleton for a stretch (`practice_review.track_window`)."""
        session, pose, _marks, _problem = self._parts(session_id)
        return review.track_window(session, pose, start, end)

    def save_wall_marks(self, session_id: str, marks: object) -> dict:
        """Checks wall marks against the session, then saves them.

        Raises:
            review.PracticeReviewError: If they are malformed or refused.
        """
        session = self._parts(session_id)[0]
        plane, sentence = review.wall_plane(marks, session)
        if plane is None:
            raise review.PracticeReviewError(sentence)
        folder = self.folder(session_id)
        folder.mkdir(parents=True, exist_ok=True)
        temporary = folder / (WALL_MARKS_NAME + ".tmp")
        temporary.write_text(json.dumps(marks, indent=2), encoding="utf-8")
        os.replace(temporary, folder / WALL_MARKS_NAME)
        return self.document(session_id)

    def remove_wall_marks(self, session_id: str) -> dict:
        """Deletes the wall marks (impacts go back to image space)."""
        (self.folder(session_id) / WALL_MARKS_NAME).unlink(missing_ok=True)
        return self.document(session_id)

    # --- the skeleton job ---------------------------------------------------

    def _job(self, session_id: str) -> dict | None:
        try:
            data = json.loads((self.folder(session_id) / JOB_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _alive(self, session_id: str, job: dict) -> bool:
        process = self._processes.get(session_id)
        if process is not None and process.pid == job.get("pid"):
            return process.poll() is None
        pid = _number(job.get("pid"))
        return bool(pid) and self.practice.launcher.is_alive(int(pid))

    def _log(self, session_id: str) -> list[str]:
        try:
            with open(self.folder(session_id) / SKELETON_LOG, "rb") as log:
                log.seek(0, os.SEEK_END)
                log.seek(max(0, log.tell() - _TAIL_BYTES))
                tail = log.read().decode("utf-8", "replace")
        except OSError:
            return []
        lines = [line.strip() for line in tail.splitlines() if line.strip()]
        for index in range(len(lines) - 1, -1, -1):
            if lines[index].startswith(_LAUNCH_MARKER):
                return lines[index + 1 :]
        return lines

    def status(self, session_id: str) -> dict:
        """The skeleton job: none / running / done / failed, with progress or the reason."""
        job = self._job(session_id)
        outcome = self.folder(session_id) / SKELETON_NAME
        if job is None:
            state = "done" if outcome.is_file() else "none"
            return {"state": state, "progress": None, "error": None}
        lines = self._log(session_id)
        progress = None
        for line in reversed(lines):
            found = _PROGRESS.match(line)
            if found:
                progress = {
                    "stage": found["stage"],
                    "percent": min(100, int(found["pct"])),
                    "message": found["message"].strip(),
                }
                break
        options = job.get("options")
        view = {"state": "running", "progress": progress, "error": None,
                "options": options if isinstance(options, dict) else {}}  # fmt: skip
        if self._alive(session_id, job):
            return view
        process = self._processes.get(session_id)
        code = process.poll() if process is not None and process.pid == job.get("pid") else None
        # A job file without a readable start time (damaged, hand-edited)
        # cannot vouch for the outcome: the run is reported as stopped.
        started = _number(job.get("started_at"))
        stamp = self._stamp(outcome)
        fresh = started is not None and stamp is not None and stamp[0] / 1e9 >= started - 1.0
        if fresh and code in (None, 0):
            return {**view, "state": "done", "progress": None}
        error = next((line for line in reversed(lines) if line.startswith("error:")), None)
        if error is None:
            error = (
                f"The skeleton run stopped with exit code {code}."
                if code not in (None, 0)
                else "The skeleton run stopped before it finished; compute it again."
            )
        return {**view, "state": "failed", "progress": None, "error": error}

    def busy(self) -> str | None:
        """A sentence naming the skeleton run going now, or None."""
        root = self.practice.root
        if not root.is_dir():
            return None
        for folder in sorted(root.iterdir()):
            # Session folders only: anything else (a `.removing-<id>` left
            # mid-delete, a stray file) is not a session and is skipped.
            if not (folder.is_dir() and _SESSION_ID.match(folder.name)):
                continue
            job_file = folder / REVIEW_FOLDER / JOB_NAME
            if not job_file.is_file():
                continue
            job = self._job(folder.name)
            if job is not None and self._alive(folder.name, job):
                return (
                    f"A practice skeleton ({folder.name}) is being computed for footage review. "
                    "One heavy job runs on the laptop at a time - start this one when that "
                    "finishes."
                )
        return None

    def start(self, session_id: str, scope: str, pose_hz: float) -> dict:
        """Starts `scripts/practice_skeleton.py` for a session.

        Raises:
            PracticeError: On an unknown session or a bad option, or a
                session staged without per-frame tracks.
            ReviewConflict: While any heavy job runs.
        """
        if scope not in review.SCOPES:
            raise PracticeError(f"scope must be one of {', '.join(review.SCOPES)}.")
        if not math.isfinite(pose_hz) or not 0 < pose_hz <= MAX_POSE_HZ:
            raise PracticeError(f"pose_hz must be above 0 and at most {MAX_POSE_HZ:.0f}.")
        session_path = self.session_path(session_id)
        video = self.video_path(session_id)
        if not self._parts(session_id)[0].get("tracks"):
            raise PracticeError(
                "This session was tracked before per-frame tracks were kept, so no skeleton can "
                "be drawn. Track again."
            )
        # Check and launch under one lock - the practice store's own, which
        # practice and match tracking take for the same check - so two
        # starts cannot both see "nothing running" and both launch.
        with getattr(self.practice, "_changing", self._own_lock):
            return self._launch(session_id, session_path, video, scope, pose_hz)

    def _launch(
        self, session_id: str, session_path: Path, video: Path, scope: str, pose_hz: float
    ) -> dict:
        """Refuses while any heavy job runs, else launches (the caller holds the lock)."""
        for sentence in (self.busy(), self.practice.busy(), self.other_work()):
            if sentence:
                raise ReviewConflict(sentence)
        folder = self.folder(session_id)
        folder.mkdir(parents=True, exist_ok=True)
        log_path = folder / SKELETON_LOG
        previous = self._job(session_id) or {}
        launches = int(previous.get("launches", 0)) + 1
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"{_LAUNCH_MARKER} {launches} ===\n")
        argv = [
            str(SKELETON_SCRIPT), str(session_path), str(video),
            "--out", str(folder / SKELETON_NAME), "--scope", scope,
            "--pose-hz", f"{pose_hz:g}",
        ]  # fmt: skip
        process = self.practice.launcher.launch(argv, log_path)
        self._processes[session_id] = process
        job = {
            "pid": process.pid,
            "started_at": self.clock(),
            "launches": launches,
            "options": {"scope": scope, "pose_hz": pose_hz},
        }
        (folder / JOB_NAME).write_text(json.dumps(job, indent=2), encoding="utf-8")
        logger.info("Started the practice skeleton for %s (pid %s)", session_id, process.pid)
        return self.status(session_id)


def register_practice_review_routes(
    api: Blueprint, practice: PracticeJobs, tracking=None
) -> SkeletonJobs:
    """Adds the footage-review routes and joins the one-heavy-job rule.

    Args:
        api: The /api blueprint.
        practice: The practice store.
        tracking: The match-tracking jobs (anything with `other_work`), told
            about a running skeleton as practice is.

    Returns:
        The skeleton jobs.
    """
    jobs = SkeletonJobs(practice, other_work=practice.other_work)
    before_practice = practice.other_work
    practice.other_work = lambda: before_practice() or jobs.busy()
    if tracking is not None:
        before_tracking = tracking.other_work
        tracking.other_work = lambda: before_tracking() or jobs.busy()

    def _answer(call, success: int = 200, zipped: bool = False):
        try:
            result = call()
        except ReviewConflict as error:
            return jsonify({"error": str(error)}), 409
        except (PracticeError, review.PracticeReviewError) as error:
            text = str(error)
            return jsonify({"error": text}), 404 if text.startswith("No practice session") else 400
        return _gzipped(result, success) if zipped else (jsonify(result), success)

    @api.get("/practice/<session_id>/review")
    @laptop_only
    def practice_review_document(session_id: str):
        """The footage-review document for one tracked practice session."""
        return _answer(lambda: jobs.document(session_id), zipped=True)

    @api.get("/practice/<session_id>/review/window")
    @laptop_only
    def practice_review_window(session_id: str):
        """The ball and skeleton for ?start=&end= (seconds, at most two minutes)."""

        def window():
            try:
                start = float(request.args["start"])
                end = float(request.args["end"])
            except (KeyError, ValueError):
                raise review.PracticeReviewError("start and end must be numbers.") from None
            return jobs.window(session_id, start, end)

        return _answer(window, zipped=True)

    @api.get("/practice/<session_id>/review/video")
    @laptop_only
    def practice_review_video(session_id: str):
        """The original recording, with range requests for scrubbing."""
        try:
            path = jobs.video_path(session_id)
        except PracticeError as error:
            return jsonify({"error": str(error)}), 404
        # Absolute: send_file reads a relative path against this package,
        # not the working directory a relative --data-dir was given from.
        return send_file(Path(path).resolve(), conditional=True, max_age=0)

    @api.post("/practice/<session_id>/review/skeleton")
    @laptop_only
    def practice_review_skeleton(session_id: str):
        """Starts the skeleton. Body: {"scope": "rallies"|"all", "pose_hz": N}."""
        body = request.get_json(force=True, silent=True)
        body = body if isinstance(body, dict) else {}

        def start():
            try:
                pose_hz = float(body.get("pose_hz", 15.0))
            except (TypeError, ValueError):
                raise PracticeError("pose_hz must be a number.") from None
            return jobs.start(session_id, str(body.get("scope") or "rallies"), pose_hz)

        return _answer(start, 202)

    @api.put("/practice/<session_id>/review/wall-marks")
    @laptop_only
    def practice_review_wall_marks(session_id: str):
        """Saves wall marks after checking them; answers the new document."""
        body = request.get_json(force=True, silent=True)
        return _answer(lambda: jobs.save_wall_marks(session_id, body), zipped=True)

    @api.delete("/practice/<session_id>/review/wall-marks")
    @laptop_only
    def practice_review_wall_marks_remove(session_id: str):
        """Removes the wall marks; answers the new document."""
        return _answer(lambda: jobs.remove_wall_marks(session_id), zipped=True)

    return jobs
