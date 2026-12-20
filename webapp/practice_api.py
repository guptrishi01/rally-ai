"""Routes for wall-practice sessions: the phone's /complete, and the laptop's inbox.

Two front doors, two trust rules - the same split as the phone companion:

- The phone sends a practice video through the existing /api/submissions
  routes (paired token, per-device ownership, the same chunking, hashing and
  resume), with ``metadata.kind == "practice"``. Its /complete is answered by
  `PracticeRoutes.complete`, which moves the verified video into a practice
  session instead of staging a match. Nothing is tracked from the phone.
- Everything else here - the inbox, Start, Resume, Render and Remove - is
  **loopback-only** (`companion.laptop_only`): 403 to any other machine, a
  paired phone included. Hours of CPU are committed only from the laptop.

A practice session never becomes a match: nothing here touches the
database, the pending folder or any match statistic (see webapp/practice.py).
"""

from __future__ import annotations

import logging
from pathlib import Path

from flask import Blueprint, jsonify, request

from .companion import laptop_only
from .integrity import MANIFEST_FORMAT, MANIFEST_VERSION, now, write_manifest
from .practice import (
    PracticeConflict,
    PracticeError,
    PracticeJobs,
    session_id_for,
)
from .submissions import (
    STATE_STAGED,
    IntegrityMismatch,
    Submission,
    SubmissionStore,
)
from .tracking_jobs import BodyError, json_object_body

logger = logging.getLogger(__name__)

MANIFEST_NAME = "upload-manifest.json"


def _number(value: object, name: str) -> float | None:
    """Reads an optional positive number from a JSON body.

    Args:
        value: The raw value (number, numeric string, blank or missing).
        name: The field's name, for the error.

    Returns:
        The number, or None when blank or missing.

    Raises:
        PracticeError: If it is not a number (booleans included).
    """
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        raise PracticeError(f"{name} must be a number.")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise PracticeError(f"{name} must be a number.") from exc
    if number != number or number in (float("inf"), float("-inf")):
        raise PracticeError(f"{name} must be a number.")
    return number


class PracticeRoutes:
    """The practice routes, sharing the submission store with the phone's.

    Attributes:
        jobs: The practice sessions and their processes.
        submissions: The phone companion's submission store.
    """

    def __init__(self, jobs: PracticeJobs, submissions: SubmissionStore) -> None:
        """Holds the two stores.

        Args:
            jobs: The practice sessions and their processes.
            submissions: The phone companion's submission store.
        """
        self.jobs = jobs
        self.submissions = submissions

    def _phone_answer(self, submission: Submission, session_id: str):
        """What the phone is told once its practice video is on the laptop."""
        status = self.jobs.status(session_id) or {}
        return jsonify(
            submission.phone_view()
            | (submission.staged_summary or {})
            | {
                "practice": {
                    "session_id": session_id,
                    "state": (status.get("track") or {}).get("state", "ready"),
                    "video": status.get("video"),
                }
            }
        )

    def complete(self, submission_id: str, submission: Submission):
        """/complete for a practice submission: keep the verified video, stage no match.

        The same checks as a match's /complete, in the same order - every
        byte arrived, every SHA-256 declared and matching - then the video is
        moved into a practice session (`PracticeJobs.adopt`), an upload
        manifest is written beside it, and the submission is marked staged
        (with no pending JSON: there is no match). A repeat answers as the
        first call did.

        Args:
            submission_id: The submission.
            submission: Its record as loaded.

        Returns:
            A Flask response.
        """
        if submission.state == STATE_STAGED:
            session_id = str((submission.staged_summary or {}).get("practice_session") or "")
            return self._phone_answer(submission, session_id)
        if submission.incomplete_slots:
            waiting = ", ".join(submission.incomplete_slots)
            return jsonify({"error": f"Still waiting on bytes for: {waiting}"}), 409
        if submission.export_slots or len(submission.video_slots) != 1:
            return (
                jsonify(
                    {
                        "error": (
                            "A wall-practice session is one video and nothing else. Start over "
                            "and send just the practice video."
                        )
                    }
                ),
                409,
            )
        if submission.undeclared_slots:
            missing = ", ".join(submission.undeclared_slots)
            return (
                jsonify(
                    {
                        "error": (
                            f"No SHA-256 was declared for: {missing}, so it can't be verified "
                            "and nothing was kept. Reload the phone page and send again - "
                            "bytes already here are kept."
                        ),
                        "integrity": "undeclared",
                    }
                ),
                409,
            )
        for name in submission.unverified_slots:
            try:
                self.submissions.verify_slot(submission_id, name)
            except IntegrityMismatch as exc:
                return jsonify({"error": str(exc), "integrity": "file_mismatch"}), 422
        submission = self.submissions.get(submission_id) or submission
        if submission.unverified_slots:
            waiting = ", ".join(submission.unverified_slots)
            return jsonify({"error": f"Not verified yet: {waiting}. Send again."}), 409

        (slot_name,) = submission.video_slots
        state = submission.slots[slot_name]
        session_id = session_id_for(str(submission.metadata["date"]), submission_id)
        try:
            status = self.jobs.adopt(
                session_id,
                self.submissions.slot_path(submission_id, slot_name),
                filename=slot_name,
                sha256=str(state.client_sha256),
                total_bytes=state.total_bytes,
                metadata=submission.metadata,
                submission_id=submission_id,
            )
        except FileNotFoundError:
            if self.submissions.slot_path(submission_id, slot_name).exists():
                raise
            # The verified file is gone from the submission and nothing of it
            # could be kept. The phone skips a file the laptop calls verified,
            # so reopen it: the phone's next look sees the bytes missing and
            # sends them again (it asks /complete again on this 409).
            logger.warning(
                "Practice submission %s: %s vanished before it was kept; asking for it again",
                submission_id,
                slot_name,
            )
            self.submissions.reset_slot(submission_id, slot_name)
            return (
                jsonify(
                    {
                        "error": (
                            f"Still waiting on bytes for: {slot_name} (the laptop lost its copy "
                            "before keeping it; the phone sends it again)."
                        )
                    }
                ),
                409,
            )
        except (PracticeError, OSError) as exc:
            logger.exception("Keeping practice submission %s failed", submission_id)
            reason = str(exc) if isinstance(exc, PracticeError) else (
                "The laptop could not keep the video (a disk error). Free some space and send "
                "again."
            )
            self.submissions.mark_failed(submission_id, reason)
            return jsonify({"error": reason}), 422
        manifest = {
            "format": MANIFEST_FORMAT,
            "version": MANIFEST_VERSION,
            "kind": "practice",
            "submission_id": submission.submission_id,
            "idempotency_key": submission.idempotency_key,
            "practice_session": session_id,
            "staged_at": now(),
            "hash": "sha256",
            "all_verified": True,
            "note": (
                "The original bytes the phone sent - no compression or transcoding. "
                "phone_sha256 is the phone's digest and server_sha256 the laptop's, computed "
                "from the assembled file; the file was then "
                f"{status.get('received_how', 'moved')} into the practice session."
            ),
            "files": [
                {
                    "slot": state.slot,
                    "kind": "video",
                    "bytes": state.total_bytes,
                    "phone_sha256": state.client_sha256,
                    "server_sha256": state.server_sha256,
                    "server_verified_at": state.verified_at,
                    "chunks_hashed": state.chunks_hashed,
                    "chunks_rejected": state.chunks_rejected,
                    "staged_sha256": state.server_sha256,
                    "staged_as": str(status.get("video")),
                }
            ],
        }
        write_manifest(self.jobs.folder(session_id) / MANIFEST_NAME, manifest)
        self.submissions.clear_files(submission_id)
        notes = [
            "A wall-practice session: it waits on the laptop until you press Start under "
            "Wall practice on the Overview. It is never counted as a match."
        ]
        staged = self.submissions.mark_staged(
            submission_id,
            "",
            manifest,
            {
                "practice_session": session_id,
                "staged_label": f"Wall practice {submission.metadata['date']}",
                "upload_notes": notes,
                "parts": [],
            },
        )
        return self._phone_answer(staged or submission, session_id)

    # --- laptop routes -----------------------------------------------------

    def register(self, api: Blueprint) -> None:
        """Adds the loopback-only /api/practice routes to the /api blueprint.

        Args:
            api: The /api blueprint.
        """
        jobs = self.jobs

        def _answer(call, success: int = 200):
            try:
                result = call()
            except PracticeConflict as exc:
                return jsonify({"error": str(exc)}), 409
            except PracticeError as exc:
                text = str(exc)
                code = 404 if text.startswith("No practice session") else 400
                return jsonify({"error": text}), code
            return jsonify(result), success

        @api.get("/practice")
        @laptop_only
        def practice_list():
            """Every practice session received from the phone, newest first."""
            return jsonify({"sessions": jobs.list(), "busy": jobs.busy()})

        @api.get("/practice/<session_id>")
        @laptop_only
        def practice_status(session_id: str):
            """One practice session: its video, jobs, summary and overlay."""

            def find():
                status = jobs.status(session_id)
                if status is None:
                    raise PracticeError("No practice session by that name.")
                return status

            return _answer(find)

        @api.post("/practice/<session_id>/track")
        @laptop_only
        def practice_track(session_id: str):
            """Starts tracking. Body: {"minutes": optional N, "hand": "right"|"left"}."""
            try:
                body = json_object_body(request)
            except BodyError as exc:
                return jsonify({"error": str(exc)}), 400

            def start():
                minutes = _number(body.get("minutes"), "minutes")
                hand = str(body.get("hand") or "right")
                return jobs.start_track(session_id, minutes=minutes, hand=hand)

            return _answer(start, 202)

        @api.post("/practice/<session_id>/resume")
        @laptop_only
        def practice_resume(session_id: str):
            """Relaunches a stopped job with its own arguments. Body: {"kind"}."""
            try:
                body = json_object_body(request)
            except BodyError as exc:
                return jsonify({"error": str(exc)}), 400
            return _answer(lambda: jobs.resume(session_id, str(body.get("kind") or "")), 202)

        @api.post("/practice/<session_id>/render")
        @laptop_only
        def practice_render(session_id: str):
            """Renders the skeleton overlay.

            Body: {"mode": "longest", "rallies": N} | {"mode": "range",
            "start_minutes": a, "end_minutes": b} | {"mode": "all"}.
            """
            try:
                body = json_object_body(request)
            except BodyError as exc:
                return jsonify({"error": str(exc)}), 400

            def render():
                mode = str(body.get("mode") or "longest")
                if mode == "longest":
                    rallies = _number(body.get("rallies"), "rallies")
                    count = 5 if rallies is None else rallies
                    if count != int(count):
                        raise PracticeError("rallies must be a whole number.")
                    return jobs.start_render(session_id, longest_rallies=int(count))
                if mode == "range":
                    start = _number(body.get("start_minutes"), "start_minutes")
                    end = _number(body.get("end_minutes"), "end_minutes")
                    if start is None or end is None:
                        raise PracticeError("A time range needs both a start and an end.")
                    return jobs.start_render(session_id, start=start * 60, end=end * 60)
                if mode == "all":
                    return jobs.start_render(session_id)
                raise PracticeError("mode must be longest, range or all.")

            return _answer(render, 202)

        @api.delete("/practice/<session_id>")
        @laptop_only
        def practice_remove(session_id: str):
            """Deletes a session from the laptop (the phone keeps its own video)."""

            def remove():
                if not jobs.remove(session_id):
                    raise PracticeError("No practice session by that name.")
                return {"removed": session_id}

            return _answer(remove)


def media_root(media_dir: Path) -> Path:
    """Where practice sessions live: ``<media_dir>/practice``.

    Args:
        media_dir: WebAppConfig.media_dir.

    Returns:
        The practice folder.
    """
    return media_dir / "practice"
