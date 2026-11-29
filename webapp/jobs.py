"""In-process tracking for the one long-running job the app has.

A footage check is minutes of work and real money, so it can't be a
synchronous request: the browser needs to show progress, and a reload
mustn't start a second one. This keeps that state in memory, deliberately -
it describes a run happening in *this* process, and a restart genuinely
ends it. Anything worth keeping (each point's verdict) is already written
into the pending JSON as the run goes, so a lost job costs progress
reporting, never results.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, is_dataclass

logger = logging.getLogger(__name__)


class JobRegistry:
    """Tracks at most one running job per staged match.

    One registry per app (see api.create_api_blueprint), so two apps in one
    process - tests, or a second server - never see each other's jobs. A
    finished job is kept for `finished_ttl_seconds`, long enough for the
    page to show its summary, then forgotten.

    Attributes:
        _jobs: Pending-JSON filename -> the latest snapshot of its job.
        _finished_at: Pending-JSON filename -> when its job finished.
    """

    def __init__(
        self,
        finished_ttl_seconds: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Initializes an empty registry.

        Args:
            finished_ttl_seconds: How long a finished job's result is kept.
            clock: Monotonic time, injectable for tests.
        """
        self._jobs: dict[str, dict] = {}
        self._finished_at: dict[str, float] = {}
        self._lock = threading.Lock()
        self._ttl = finished_ttl_seconds
        self._clock = clock

    def _forget_old(self) -> None:
        """Drops finished jobs older than the TTL; the lock must be held."""
        now = self._clock()
        for key, when in list(self._finished_at.items()):
            if now - when > self._ttl:
                self._jobs.pop(key, None)
                self._finished_at.pop(key, None)

    def start(self, key: str, run: Callable[[], object]) -> bool:
        """Starts `run` on a background thread, unless one is already going.

        Args:
            key: The pending JSON filename the job belongs to.
            run: The work to do. Its return value, if a dataclass, becomes
                the job's final summary.

        Returns:
            True if a job was started, False if one was already running.
        """
        with self._lock:
            self._forget_old()
            existing = self._jobs.get(key)
            if existing and existing["state"] == "running":
                return False
            self._jobs[key] = {"state": "running", "progress": None, "summary": None, "error": None}
            self._finished_at.pop(key, None)

        def worker() -> None:
            try:
                result = run()
            except Exception as exc:  # noqa: BLE001 - reported to the UI, not swallowed
                logger.exception("Background job failed for %s", key)
                with self._lock:
                    self._jobs[key] = {
                        "state": "failed",
                        "progress": self._jobs.get(key, {}).get("progress"),
                        "summary": None,
                        "error": str(exc),
                    }
                    self._finished_at[key] = self._clock()
                return
            with self._lock:
                self._jobs[key] = {
                    "state": "done",
                    "progress": None,
                    "summary": asdict(result) if is_dataclass(result) else None,
                    "error": None,
                }
                self._finished_at[key] = self._clock()

        threading.Thread(target=worker, name=f"job-{key}", daemon=True).start()
        return True

    def update(self, key: str, progress: object) -> None:
        """Records a running job's latest progress.

        Args:
            key: The job's key.
            progress: A dataclass snapshot of how far along it is.
        """
        with self._lock:
            job = self._jobs.get(key)
            if job and job["state"] == "running":
                job["progress"] = asdict(progress) if is_dataclass(progress) else None

    def snapshot(self, key: str) -> dict | None:
        """Returns the current state of a job, or None if there isn't one.

        Args:
            key: The job's key.

        Returns:
            A JSON-safe copy of the job's state.
        """
        with self._lock:
            self._forget_old()
            job = self._jobs.get(key)
            return dict(job) if job else None
