"""Tracking a match video as a separate OS process, and following it.

Tracking a whole match takes hours of CPU (on the owner's laptop the
default hybrid detector measured about 468 s per minute of video, ~12 h
for a 90-minute match; the classic detector alone, about 6-8 h) and
~730 MB-1.3 GB of memory, so unlike the footage check (`webapp/jobs.py`, a
thread) it cannot live inside the web server: it runs as its own process -
`scripts/track_match.py`, the same command a person would type - and the
server only starts it and reads how far it has got.

What survives a restart, and why:

- **The job record** (`<pending_dir>/tracking_work/<staged stem>.job.json`)
  holds the exact arguments the process was started with and its pid, so
  a server that restarts can still describe the job and, if the process
  is gone, start it again with the same arguments.
- **The progress file** (`TrackerPipeline.progress_path`) is written by
  the tracker itself on every report, so it is true whichever server
  process reads it.
- **The checkpoints** make a relaunch cheap: finished chunks are not redone.

A dead job is never relaunched silently. The status says "interrupted" and
the person decides, with a resume button - a run that died because the
machine ran out of memory would only die again unattended.

A job can also be **prepared** without starting (`prepare`): a video sent
from the phone with no export is saved and registered here, state "ready",
and waits for someone at the laptop to press Start (`launch_ready`), which
is where the ball detector is chosen. Hours of CPU are never committed from
the phone.

A job also keeps the match's **journal** - pros, cons and notes typed with
the video (`journal`). The tracker's command line has no options for them,
so they never reach the tracking process: the web app writes them onto the
staged match once the tracker has staged it (`webapp/api.py`,
`_carry_journal`), and finalize then puts them on the match row as for an
imported match.

The job is keyed on the staged JSON's filename (`TrackerPipeline
.staged_path`), which is known before tracking starts: when that file
appears the match is staged, and the existing review flow takes over.
From the moment its record is written until then, the job **reserves**
that name: `swingvision_import.review.allocate_pending_name` reads the
records here and gives any other match - an export imported for the same
date and opponent, or another video's job - the next suffix, and the
tracker, which allocates its name only when it stages, lands on the one
its job reserved. Nothing new is stored for it, so it survives a restart;
dismissing a job releases the name.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Protocol

from swingvision_import.review import TRACKING_WORK_DIR, retry_while_busy

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]
TRACK_SCRIPT = _REPO_ROOT / "scripts" / "track_match.py"

# One tracking run at a time: each one holds ~730 MB and every core it can
# get for hours, and two at once on a laptop just makes both slower.
MAX_RUNNING = 1

_LOG_TAIL_BYTES = 4096
# Two readings of one process's creation time agree to well within this.
_SAME_PROCESS_SECONDS = 2.0
# Written into the log before every launch, so an error from an earlier
# attempt is never reported against the current one.
_LAUNCH_MARKER = "=== rally-ai: tracking launch"
# What scripts/track_match.py writes before an error another run cannot get
# past (no court found, a model file missing): its `NO_RESUME_MARKER`,
# restated so reading a status never imports the tracker; a test holds the
# two together. Resume runs the same command, so a job whose latest launch
# wrote this line is not resumable.
NO_RESUME_MARKER = "Tracking again will not help: "

# OpenMP threads (PyTorch's person and pose models) sleep while waiting
# instead of spinning. The laptop's overnight queue (run_overnight.cmd) has
# set these since a 2026-12-02 A/B, measured together with onnxruntime's own
# no-spin setting (which `tracking.models` now applies by default): faster,
# about half the CPU time, identical ball candidates. Defaults only - a
# value already in the server's environment is passed on unchanged.
QUIET_THREAD_ENV = {"OMP_WAIT_POLICY": "PASSIVE", "KMP_BLOCKTIME": "0"}


def tracker_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """The environment a tracking process is started with.

    Args:
        base: The environment to start from; the server's own by default.

    Returns:
        `base` with unbuffered output (so the log is current when a run
        stops) and `QUIET_THREAD_ENV` filled in where `base` sets nothing.
    """
    env = dict(os.environ if base is None else base)
    for name, value in QUIET_THREAD_ENV.items():
        env.setdefault(name, value)
    env["PYTHONUNBUFFERED"] = "1"
    return env


JOURNAL_FIELDS = ("pros", "cons", "notes")


def clean_journal(journal: dict | None) -> dict[str, str]:
    """The journal fields worth keeping: known keys with non-blank text.

    Args:
        journal: Pros, cons and notes as given (any may be missing).

    Returns:
        Only the fields with text, stripped.
    """
    kept = {}
    for key in JOURNAL_FIELDS:
        value = (journal or {}).get(key)
        if isinstance(value, str) and value.strip():
            kept[key] = value.strip()
    return kept



class BodyError(ValueError):
    """A request body that is present but is not a JSON object."""


def json_object_body(request) -> dict:
    """A job route's optional JSON body, as a dict.

    No body at all is {} (every field is optional). A body that is not a
    JSON object - a list, a string, a number, null or broken JSON - is
    refused rather than read as {}: reading it as {} started a job with
    default settings nobody asked for, and calling `.get` on it was a 500.

    Args:
        request: The Flask request.

    Returns:
        The body.

    Raises:
        BodyError: When a body was sent and it is not a JSON object.
    """
    if not request.get_data(cache=True):
        return {}
    body = request.get_json(force=True, silent=True)
    if not isinstance(body, dict):
        raise BodyError("The request body must be a JSON object.")
    return body

class TrackingJobError(Exception):
    """A request about a tracking job that cannot be honoured as asked."""


class TrackingJobConflict(TrackingJobError):
    """The job is in a state that forbids the request (e.g. still running)."""


class Process(Protocol):
    """The part of `subprocess.Popen` the job store uses."""

    pid: int

    def poll(self) -> int | None:
        """Returns the exit code, or None while still running."""


class Launcher(Protocol):
    """Starts a tracking process and says whether a pid is still running.

    Injected so tests never start a real tracking run.
    """

    def launch(self, argv: list[str], log_path: Path) -> Process:
        """Starts `scripts/track_match.py` with these arguments.

        Args:
            argv: Arguments after the script's path.
            log_path: Where its output goes.

        Returns:
            The running process.
        """

    def is_alive(self, pid: int) -> bool:
        """Whether a process with this pid is running."""


def pid_alive(pid: int) -> bool:
    """Whether a process with this pid is running, without extra packages.

    Used only for a job this server process did not start (it restarted
    since): a job it started is asked through its own `Popen`, which is
    exact. A pid can in principle be reused by an unrelated process after
    the tracker exits; the progress file going stale is the tell, and the
    resume button stays available once the pid is gone.

    Args:
        pid: The process id.

    Returns:
        True if it is running.
    """
    if pid <= 0:
        return False
    if sys.platform == "win32":  # pragma: no cover - exercised on Windows only
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:  # pragma: no cover - exercised on POSIX only
        os.kill(pid, 0)
    except ProcessLookupError:  # pragma: no cover
        return False
    except PermissionError:  # pragma: no cover
        return True
    return True  # pragma: no cover


def process_started(pid: int) -> float | None:
    """When the process now holding a pid was created, as a Unix time.

    The tell for a pid reused by an unrelated process after the tracker
    died: the creation time no longer matches the one recorded at launch.

    Args:
        pid: The process id.

    Returns:
        Seconds since the epoch, or None when it cannot be read.
    """
    if pid <= 0:
        return None
    if sys.platform == "win32":  # pragma: no cover - exercised on Windows only
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        try:
            times = [wintypes.FILETIME() for _ in range(4)]
            if not kernel32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
                return None
            created = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
            # FILETIME counts 100ns intervals since 1601-01-01.
            return created / 1e7 - 11644473600.0
        finally:
            kernel32.CloseHandle(handle)
    try:  # pragma: no cover - exercised on POSIX only
        stat = Path(f"/proc/{pid}/stat").read_text()
        ticks = int(stat.rsplit(")", 1)[1].split()[19])
        boot = next(
            float(line.split()[1])
            for line in Path("/proc/stat").read_text().splitlines()
            if line.startswith("btime")
        )
        return boot + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, StopIteration):  # pragma: no cover
        return None


def windows_job_flags() -> int:  # pragma: no cover - exercised on Windows only
    """The Windows creation flags a detached tracking or practice job is started with.

    A new process group keeps the server's Ctrl+C (and its console closing)
    away from the job, so it outlives the server. CREATE_NO_WINDOW, not
    DETACHED_PROCESS: a process with no console at all makes every console
    program it starts - ffmpeg, for each decode - open a new, visible
    terminal window (seen on a real web-launched run; closing one kills the
    decode). With CREATE_NO_WINDOW the job has a hidden console, which its
    children share.

    Returns:
        The flags for `subprocess.Popen(creationflags=...)`.
    """
    return subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW


class SubprocessLauncher:
    """Starts `scripts/track_match.py` as a detached child process.

    Detached so it outlives the web server: a restart (or the Flask
    reloader) must not kill hours of tracking. Output goes to a log file
    beside the progress file, unbuffered, so its last error line is there
    to show if it stops.
    """

    def launch(self, argv: list[str], log_path: Path) -> Process:
        """Starts the tracker.

        Args:
            argv: Arguments after the script's path.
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
                [sys.executable, str(TRACK_SCRIPT), *argv],
                cwd=_REPO_ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=tracker_env(),
                **options,
            )

    def is_alive(self, pid: int) -> bool:
        """Whether the pid is running (see `pid_alive`)."""
        return pid_alive(pid)

    def started_at(self, pid: int) -> float | None:
        """When the process holding the pid was created (see `process_started`)."""
        return process_started(pid)


def _one_change_at_a_time(method: Callable) -> Callable:
    """Runs a TrackingJobs method that changes a job under the store's lock.

    Args:
        method: The method to serialise.

    Returns:
        The wrapped method.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._changing:
            return method(self, *args, **kwargs)

    return wrapper


@dataclass
class TrackingJobs:
    """The tracking jobs this app started, on disk, and their processes.

    Every change of a job's state (start, prepare, launch_ready, resume,
    dismiss) runs under one lock, so two requests at once - Start pressed
    in two windows - cannot both read "ready" and launch two runs over the
    same checkpoints. Reads and replaces of a job record are retried while
    Windows reports the file busy (another request thread reading it), as
    the pending JSON's and the submissions' are: a busy read taken as "no
    job" would let a job be overwritten, and a busy replace after a launch
    would leave the record saying "ready" with a run going.

    Attributes:
        pending_dir: Where staged matches land; the job records, progress
            files and logs live in its `tracking_work` folder.
        launcher: Starts processes; `SubprocessLauncher` unless injected.
        clock: Wall-clock time, injectable for tests.
        other_work: Says what other heavy job is running on the laptop (a
            wall-practice tracking or rendering run, webapp/practice.py) as
            a sentence, or None - so only one heavy job runs at a time
            across match tracking and practice.
    """

    pending_dir: Path
    launcher: Launcher = field(default_factory=SubprocessLauncher)
    clock: Callable[[], float] = time.time
    other_work: Callable[[], str | None] = lambda: None
    _processes: dict[str, Process] = field(default_factory=dict, init=False, repr=False)
    _changing: RLock = field(default_factory=RLock, init=False, repr=False)
    _loaded_ids: dict[str, tuple[tuple[int, int], int | None]] = field(
        default_factory=dict, init=False, repr=False
    )

    @property
    def work_dir(self) -> Path:
        """The tracker's own work folder, shared with its progress files.

        A job record here also reserves its staged name until the match is
        staged (`swingvision_import.review.reserved_by_tracking_job`, which
        reads these records), so nothing else is staged under it meanwhile.
        """
        return self.pending_dir / TRACKING_WORK_DIR

    def _record_path(self, json_filename: str) -> Path:
        return self.work_dir / f"{Path(json_filename).stem}.job.json"

    def progress_path(self, json_filename: str) -> Path:
        """Where the tracker writes this job's progress.

        The same rule as `tracking.pipeline.TrackerPipeline.progress_path`
        (a test holds the two together), restated so reading a status
        never imports the tracker and its OpenCV dependency.

        Args:
            json_filename: The staged JSON's filename.

        Returns:
            The progress file's path.
        """
        return self.work_dir / f"{Path(json_filename).stem}.progress.json"

    def log_path(self, json_filename: str) -> Path:
        """Where the tracking process's output goes.

        Args:
            json_filename: The staged JSON's filename.

        Returns:
            The log file's path.
        """
        return self.work_dir / f"{Path(json_filename).stem}.log"

    # ------------------------------------------------------------------

    def _read_record(self, json_filename: str) -> dict | None:
        path = self._record_path(json_filename)
        try:
            return json.loads(retry_while_busy(lambda: path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return None

    def _write_record(self, record: dict) -> None:
        path = self._record_path(record["json_filename"])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        retry_while_busy(lambda: os.replace(temporary, path))

    def _alive(self, record: dict) -> bool:
        """Whether the job's process is running.

        For a process this server did not start (it restarted since), a
        running pid is not enough: once the tracker has exited, the pid
        can be handed to an unrelated process, which would hold the job -
        and every other job - as "running" for ever. The process's
        creation time, recorded at launch, must match too.
        """
        process = self._processes.get(record["json_filename"])
        if process is not None and process.pid == record.get("pid"):
            return process.poll() is None
        if not record.get("pid") or not self.launcher.is_alive(int(record["pid"])):
            return False
        started_at = getattr(self.launcher, "started_at", None)
        recorded = record.get("process_started")
        if started_at is None or recorded is None:
            return True
        now = started_at(int(record["pid"]))
        return now is None or abs(now - float(recorded)) <= _SAME_PROCESS_SECONDS

    def _exit_code(self, record: dict) -> int | None:
        """The exit code of a process this server started, when it has one."""
        process = self._processes.get(record["json_filename"])
        if process is None or process.pid != record.get("pid"):
            return None
        return process.poll()

    def _progress(self, json_filename: str) -> dict | None:
        try:
            return json.loads(self.progress_path(json_filename).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _last_error(self, json_filename: str) -> str | None:
        """The last line of the log that reads as an error, if any."""
        try:
            with open(self.log_path(json_filename), "rb") as log:
                log.seek(0, os.SEEK_END)
                log.seek(max(0, log.tell() - _LOG_TAIL_BYTES))
                tail = log.read().decode("utf-8", "replace")
        except OSError:
            return None
        lines = [line.strip() for line in tail.splitlines() if line.strip()]
        for line in reversed(lines):
            if line.startswith(_LAUNCH_MARKER):
                return None
            if line.startswith("error:") or "Error" in line.split(":")[0]:
                return line
        return None

    def _resume_ruled_out(self, json_filename: str) -> str | None:
        """The tracker's own line saying another run cannot help, from the latest launch.

        Read from the log rather than judged from the exit code or the
        error's wording: the log survives a server restart, and only the
        tracker knows which of its failures are certain to repeat.

        Returns:
            The whole line (why, and what to do instead), or None when the
            latest launch wrote none.
        """
        try:
            with open(self.log_path(json_filename), "rb") as log:
                log.seek(0, os.SEEK_END)
                log.seek(max(0, log.tell() - _LOG_TAIL_BYTES))
                tail = log.read().decode("utf-8", "replace")
        except OSError:
            return None
        for line in reversed([line.strip() for line in tail.splitlines()]):
            if line.startswith(_LAUNCH_MARKER):
                return None
            if line.startswith(NO_RESUME_MARKER):
                return line
        return None

    def _staged_elsewhere(self, json_filename: str) -> str | None:
        """The file the latest launch says it staged, when that is not this job's name.

        track_match.py prints "Staged: <path>" when it finishes. A run that
        staged under another name (its name is allocated when it stages)
        finished: it is neither interrupted nor worth resuming.
        """
        try:
            with open(self.log_path(json_filename), "rb") as log:
                log.seek(0, os.SEEK_END)
                log.seek(max(0, log.tell() - _LOG_TAIL_BYTES))
                tail = log.read().decode("utf-8", "replace")
        except OSError:
            return None
        for line in reversed([line.strip() for line in tail.splitlines()]):
            if line.startswith(_LAUNCH_MARKER):
                return None
            if line.startswith("Staged: "):
                name = Path(line[len("Staged: "):].strip()).name
                if name == json_filename or not (self.pending_dir / name).is_file():
                    return None
                return name
        return None

    # ------------------------------------------------------------------

    def status(self, json_filename: str) -> dict | None:
        """Describes one job.

        Args:
            json_filename: The staged JSON's filename the job is keyed on.

        Returns:
            None for an unknown job. Otherwise its record's description
            (date, opponent, video, started_at, launches) plus `state`:
            "ready" (prepared, never started - waiting for Start on the
            laptop), "running", "staged" (the staged file is there - review it),
            "staged_elsewhere" (finished, but the tracker staged it under
            another name, given in `staged_as` - review that file),
            "failed" (the process exited with an error, shown in
            `error`) or "interrupted" (the process is gone without
            staging or an error - the server or machine restarted; resume
            it). `resumable` says whether `resume` would take it: a
            stopped ("failed" or "interrupted") job, unless the tracker's
            own log says another run cannot help (no court found, a model
            file missing) - then `resume_advice` carries that line, why
            and what to do instead. `alive` and `progress` (the tracker's latest
            `TrackingProgress`, or None) are included either way, and
            `loaded_match_id`: the database id once the staged match has
            been finalized (`MatchRecord.loaded_match_id`), else None - a
            "staged" job whose match is already loaded has nothing left to
            review.
        """
        record = self._read_record(json_filename)
        if record is None:
            return None
        alive = self._alive(record)
        progress = self._progress(json_filename)
        staged = (self.pending_dir / json_filename).exists()
        error = None
        staged_as = None
        resume_advice = None
        if staged and (not alive or (progress or {}).get("stage") in ("staged", "skipped")):
            state = "staged"
        elif alive:
            state = "running"
        elif not record.get("launches", 1):
            state = "ready"
        elif (elsewhere := self._staged_elsewhere(json_filename)) is not None:
            # Finished, under the name the tracker allocated when it staged:
            # nothing to resume - review that file.
            state, staged_as = "staged_elsewhere", elsewhere
        else:
            code = self._exit_code(record)
            error = self._last_error(json_filename)
            if code not in (None, 0) or error:
                state = "failed"
                error = error or f"The tracking process stopped with exit code {code}."
            else:
                state = "interrupted"
            resume_advice = self._resume_ruled_out(json_filename)
        return {
            "json_filename": json_filename,
            "date": record.get("date"),
            "opponent": record.get("opponent"),
            "video": record.get("video"),
            "started_at": record.get("started_at"),
            "launches": record.get("launches", 1),
            "state": state,
            "prepared_by": record.get("prepared_by"),
            "alive": alive,
            "error": error,
            "resumable": state in ("failed", "interrupted") and resume_advice is None,
            "resume_advice": resume_advice,
            "progress": progress,
            "staged_as": staged_as,
            "loaded_match_id": (
                self._loaded_match_id(staged_as or json_filename)
                if staged or staged_as
                else None
            ),
        }

    def _loaded_match_id(self, json_filename: str) -> int | None:
        """The staged match's database id once finalized, read without the tracker.

        Reads only the one field from the staged JSON, so a status poll
        never imports the import pipeline. An unreadable file, or one not
        yet finalized, gives None.
        """
        path = self.pending_dir / json_filename
        try:
            stat = path.stat()
            key = (stat.st_mtime_ns, stat.st_size)
            cached = self._loaded_ids.get(json_filename)
            if cached is not None and cached[0] == key:
                return cached[1]
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        value = record.get("loaded_match_id") if isinstance(record, dict) else None
        found = value if isinstance(value, int) and not isinstance(value, bool) else None
        # A staged whole match is megabytes of JSON and the job list is
        # polled every few seconds: parsed again only when the file changes.
        self._loaded_ids[json_filename] = (key, found)
        return found

    def list(self) -> list[dict]:
        """Describes every job, most recently started first.

        Returns:
            One `status` per job record on disk.
        """
        if not self.work_dir.is_dir():
            return []
        statuses = [
            self.status(path.name[: -len(".job.json")] + ".json")
            for path in self.work_dir.glob("*.job.json")
        ]
        found = [status for status in statuses if status is not None]
        return sorted(found, key=lambda s: s.get("started_at") or 0, reverse=True)

    def running(self) -> list[dict]:
        """The jobs whose process is alive right now.

        Returns:
            Their statuses.
        """
        return [status for status in self.list() if status["alive"]]

    def _refuse_other_work(self) -> None:
        """Refuses to start while another heavy job (practice) is running.

        Raises:
            TrackingJobConflict: With `other_work`'s sentence.
        """
        other = self.other_work()
        if other:
            raise TrackingJobConflict(other)

    def _launch(self, record: dict) -> None:
        """Starts (or restarts) the record's process and saves its pid."""
        json_filename = record["json_filename"]
        log_path = self.log_path(json_filename)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"{_LAUNCH_MARKER} {record.get('launches', 1)} ===\n")
        process = self.launcher.launch(record["argv"], log_path)
        self._processes[json_filename] = process
        record["pid"] = process.pid
        record["started_at"] = self.clock()
        started_at = getattr(self.launcher, "started_at", None)
        record["process_started"] = None if started_at is None else started_at(process.pid)
        self._write_record(record)
        logger.info("Started tracking for %s (pid %s)", json_filename, process.pid)

    @_one_change_at_a_time
    def start(self, json_filename: str, argv: list[str], *, date: str, opponent: str,
              video: str, journal: dict | None = None) -> dict:
        """Starts tracking a match.

        Args:
            json_filename: The staged JSON's filename, from
                `TrackerPipeline.staged_path`.
            argv: `scripts/track_match.py`'s arguments, kept so the same
                run can be resumed later.
            date: The match date, for the job list.
            opponent: The opponent, for the job list.
            video: The video's filename, for the job list.
            journal: Pros, cons and notes typed with the video, kept with
                the job for the staged match (`JOURNAL_FIELDS`); blank
                fields are dropped.

        Returns:
            The new job's status.

        Raises:
            TrackingJobConflict: If this match is already being tracked, or
                another match is (one run at a time).
        """
        current = self.status(json_filename)
        if current is not None and current["alive"]:
            raise TrackingJobConflict("This match is already being tracked.")
        if len(self.running()) >= MAX_RUNNING:
            raise TrackingJobConflict(
                "Another match is being tracked right now. Tracking holds about 730 MB of "
                "memory and every core it can get for hours, so one runs at a time - start "
                "this one when that finishes."
            )
        self._refuse_other_work()
        record = {
            "json_filename": json_filename,
            "argv": list(argv),
            "date": date,
            "opponent": opponent,
            "video": video,
            "launches": 1,
        }
        if clean_journal(journal):
            record["journal"] = clean_journal(journal)
        self._launch(record)
        return self.status(json_filename)

    @_one_change_at_a_time
    def prepare(self, json_filename: str, argv: list[str], *, date: str, opponent: str,
                video: str, prepared_by: str | None = None,
                journal: dict | None = None) -> dict:
        """Registers a match for tracking without starting it.

        The job is written to disk with no process, state "ready", so it
        survives a restart and shows on the laptop's Overview until someone
        there presses Start (`launch_ready`). Nothing ever starts it by itself.

        Args:
            json_filename: The staged JSON's filename it will stage as.
            argv: `scripts/track_match.py`'s arguments, without a detector
                choice (`launch_ready` adds that).
            date: The match date, for the job list.
            opponent: The opponent, for the job list.
            video: The video's filename, for the job list.
            prepared_by: Where it came from ("phone"), for the job list.
            journal: Pros, cons and notes typed with the video (see `start`).

        Returns:
            The job's status.

        Raises:
            TrackingJobConflict: If this match already has a job.
        """
        if self._read_record(json_filename) is not None:
            raise TrackingJobConflict(
                "This video is already waiting to be tracked, or has been tracked, on the "
                "laptop - see Tracking on the Overview."
            )
        record = {
            "json_filename": json_filename,
            "argv": list(argv),
            "date": date,
            "opponent": opponent,
            "video": video,
            "launches": 0,
            "prepared_by": prepared_by,
            "prepared_at": self.clock(),
            "started_at": self.clock(),
        }
        if clean_journal(journal):
            record["journal"] = clean_journal(journal)
        self._write_record(record)
        return self.status(json_filename)

    def journal(self, json_filename: str) -> dict[str, str]:
        """The pros, cons and notes kept with a job.

        Args:
            json_filename: The job's staged JSON filename.

        Returns:
            The journal fields with text; empty for an unknown job or one
            registered with none.
        """
        record = self._read_record(json_filename)
        return clean_journal((record or {}).get("journal"))

    @_one_change_at_a_time
    def launch_ready(self, json_filename: str, extra_argv: list[str]) -> dict:
        """Starts a prepared job for the first time.

        Args:
            json_filename: The job's staged JSON filename.
            extra_argv: Arguments chosen at the laptop (the ball detector),
                appended to the prepared ones and kept, so a later resume
                runs with the same settings.

        Returns:
            Its status once started.

        Raises:
            TrackingJobError: If there is no such job.
            TrackingJobConflict: If it is not waiting to start, or another
                match is being tracked.
        """
        record = self._read_record(json_filename)
        if record is None:
            raise TrackingJobError("No tracking job for that match.")
        if self.status(json_filename)["state"] != "ready":
            raise TrackingJobConflict(
                "This match has already been started - resume it instead if it stopped."
            )
        if self.running():
            raise TrackingJobConflict(
                "Another match is being tracked right now. Tracking holds about 730 MB of "
                "memory and every core it can get for hours, so one runs at a time - start "
                "this one when that finishes."
            )
        self._refuse_other_work()
        record["argv"] = [*record["argv"], *extra_argv]
        record["launches"] = 1
        self._launch(record)
        return self.status(json_filename)

    @_one_change_at_a_time
    def resume(self, json_filename: str) -> dict:
        """Starts a stopped job again with the arguments it was started with.

        Finished chunks are taken from checkpoints, so this carries on
        rather than starting over.

        Args:
            json_filename: The job's staged JSON filename.

        Returns:
            Its status after relaunching.

        Raises:
            TrackingJobError: If there is no such job.
            TrackingJobConflict: If it is still running, already staged,
                stopped for a reason another run cannot fix (the message
                says what to do instead), or another job is running.
        """
        record = self._read_record(json_filename)
        if record is None:
            raise TrackingJobError("No tracking job for that match.")
        current = self.status(json_filename)
        if current["state"] == "ready":
            raise TrackingJobConflict(
                "This match has not been started yet - use Start on the laptop."
            )
        if current["state"] == "running":
            raise TrackingJobConflict("This match is still being tracked.")
        if current["state"] == "staged":
            raise TrackingJobConflict("This match is already staged - review it instead.")
        if current["state"] == "staged_elsewhere":
            raise TrackingJobConflict(
                f"This match is already staged, as {current['staged_as']} - review it instead."
            )
        if current["resume_advice"]:
            # The same command on the same video stops the same way: hours
            # of CPU are not committed to that.
            raise TrackingJobConflict(
                f"This match was not resumed. {current['resume_advice']} Dismiss this job "
                "when you have read it."
            )
        if self.running():
            raise TrackingJobConflict(
                "Another match is being tracked right now; resume this one when it finishes."
            )
        self._refuse_other_work()
        record["launches"] = int(record.get("launches", 1)) + 1
        self._launch(record)
        return self.status(json_filename)

    @_one_change_at_a_time
    def dismiss(self, json_filename: str) -> bool:
        """Forgets a job that is no longer running.

        Removes the job record and its log only. The progress file and
        the checkpoints stay, so starting the same video again still
        resumes; the staged match, if any, is untouched.

        Args:
            json_filename: The job's staged JSON filename.

        Returns:
            False if there was no such job.

        Raises:
            TrackingJobConflict: If it is still running - stop the process
                first; the server never kills a run it cannot restart.
        """
        current = self.status(json_filename)
        if current is None:
            return False
        if current["alive"]:
            raise TrackingJobConflict("This match is still being tracked.")
        self._record_path(json_filename).unlink(missing_ok=True)
        self.log_path(json_filename).unlink(missing_ok=True)
        self._processes.pop(json_filename, None)
        return True
