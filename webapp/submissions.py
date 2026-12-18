"""Disk-backed submissions: what the phone owns until the server accepts it.

A submission is the phone companion's unit of work. Metadata (how the
match felt, entered at the court) is sent first and alone, because it is
irreplaceable and tiny; the files follow later over Wi-Fi, in resumable
chunks, because a full recording is ~11 GB and a single POST that dies at
80% is not acceptable.

**Why this is on disk and webapp/jobs.py is not.** jobs.py keeps its state
in memory on purpose: it describes a footage check running in *this*
process, and a restart genuinely ends that run - everything worth keeping
is already in the pending JSON. A submission is the opposite. It outlives
any one request by design: the metadata may sit for hours before the files
arrive, and a half-uploaded recording that a restart forgot would have to
be re-sent from byte zero. So this follows the pending-JSON pattern
instead - one JSON file per submission, re-read rather than cached, so
state after a restart is the state before it.

Layout, all under submissions_dir (gitignored - personal match data):

    <id>/submission.json   the record: metadata, state, per-slot progress
    <id>/<slot>            one sparse file per slot, written at offsets

A **slot is the filename** the phone is sending ("set2.xlsx", "set2.mp4").
That is not incidental: webapp/uploads.py pairs an export with the footage
sharing its stem and reads part order off the same names, so keying slots
by filename means /complete can hand pair_uploads exactly what the browser
form hands it, and the pairing rule stays in one place.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import math
import re
import shutil
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from werkzeug.utils import secure_filename

from swingvision_import.records import parse_footage_rally_count
from swingvision_import.review import retry_while_busy
from tracking.rules import EnteredSet, parse_score

from .integrity import (
    VerifiedUpload,
    normalise_sha256,
    now,
    sha256_file,
)

logger = logging.getLogger(__name__)

STATE_AWAITING_FILES = "awaiting_files"
STATE_UPLOADING = "uploading"
STATE_STAGED = "staged"
STATE_FAILED = "failed"

_CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")
_SUBMISSION_ID = re.compile(r"^[0-9a-f]{32}$")
_RECORD_NAME = "submission.json"
# A normal phone chunk (8 MB) is checked in memory; anything larger spills
# to a temporary file in the submissions directory.
_SPOOL_BYTES = 9 * 1024 * 1024
_BLOCK = 1024 * 1024
# Free space kept on the laptop beyond what a submission's files need, so
# staging never fills the disk to the last byte (the pending JSON, the
# export archive and the operating system all need room too).
DISK_MARGIN_BYTES = 1_000_000_000

# An unstaged upload with no bytes for this long no longer has room kept
# for it when another upload is admitted (check_free_space).
RESERVE_QUIET_HOURS = 24
_GB = 1_000_000_000


def _gigabytes(size: int, up: bool) -> str:
    """Formats a byte count in GB to one decimal, rounded one way.

    A need is rounded up and free space down, so a real shortfall never
    reads as "needs about 1.0 GB; it has 1.0 GB".

    Args:
        size: Bytes.
        up: Round up (True) or down (False) to the next 0.1 GB.

    Returns:
        The figure, e.g. "18.1".
    """
    tenths = size * 10 / _GB
    rounded = math.ceil(tenths) if up else math.floor(tenths)
    return f"{rounded / 10:.1f}"

# The most sets a match can have in this app: best of three, a deciding
# match tiebreak counting as the third (finalize refuses more, but only
# after every point has been reviewed - so the form refuses it first).
MAX_SETS = 3


def _set_won_by_me(one: EnteredSet) -> bool | None:
    """Says who won one entered set, read with the user's games first.

    Only a finished set has a winner: six or more games (or points, for a
    match tiebreak) and two clear, or 7-6. Anything else - a set cut
    short, or a format with shorter sets - counts for nobody, so it can
    never make a result look contradicted.

    Args:
        one: The set as tracking.rules.parse_score read it.

    Returns:
        True if the user won it, False if the opponent did, None if it
        did not finish.
    """
    high, low = max(one.host, one.guest), min(one.host, one.guest)
    if high < 6 or not (high - low >= 2 or (high, low) == (7, 6)):
        return None
    return one.host > one.guest


_STOPPED_EARLY_HINT = (
    "If the match was retired or stopped early, leave the final score blank - "
    "it is optional, and the match can be sent without it."
)
"""The way through for a retired or stopped match, which this check would
otherwise refuse (lost while ahead on finished sets, or won by retirement
while behind). It only names what is already allowed: the score is optional."""


def check_final_score(text: str, result: str) -> tuple[EnteredSet, ...]:
    """Reads an entered final score and checks it against the result.

    The one rule for every intake front door (the phone's
    validate_metadata and the web form's staging both call it): the
    score must be readable, have at most MAX_SETS sets, and must not give
    the other side more finished sets than the side the result says won.
    Equal counts (a match stopped early) are allowed.

    Args:
        text: The score as typed, the user's games first, e.g. "7-6(2), 6-2".
        result: "W" or "L", already validated.

    Returns:
        The sets as tracking.rules.parse_score read them.

    Raises:
        ValueError: With a plain-English sentence (no "Final score:"
            prefix - each caller adds its own) when the score cannot be
            read, has too many sets, or contradicts the result.
    """
    sets = parse_score(text)
    if len(sets) > MAX_SETS:
        raise ValueError(
            f"{text.strip()!r} has {len(sets)} sets, but a match here has at most "
            f"{MAX_SETS} (a deciding match tiebreak counts as the third set)."
        )
    winners = [_set_won_by_me(one) for one in sets]
    mine, theirs = winners.count(True), winners.count(False)
    if result == "W" and theirs > mine:
        raise ValueError(
            f"{text.strip()!r} gives your opponent {theirs} set(s) to your {mine}, but the "
            "result says you won. Write your games first, or change the result. "
            + _STOPPED_EARLY_HINT
        )
    if result == "L" and mine > theirs:
        raise ValueError(
            f"{text.strip()!r} gives you {mine} set(s) to your opponent's {theirs}, but the "
            "result says you lost. Write your games first, or change the result. "
            + _STOPPED_EARLY_HINT
        )
    return sets


_REQUIRED_FIELDS = ("date", "opponent", "result")
_TEXT_FIELDS = (
    "location",
    "pros",
    "cons",
    "notes",
    "reviewer_note",
    "tracked_identity",
    "player_appearance",
    # The tracker's questions, for a video sent with no export: the
    # player's own name (how the tracker labels their shots) and the
    # opponent's, if it differs from `opponent`.
    "host_name",
    "guest_name",
)
# The tracker's other questions, each one of a fixed set of answers, with
# the same sentence the dashboard's tracking form gives for a wrong one.
_CHOICE_FIELDS = {
    "host_starts": (
        ("near", "far"),
        "Say which end you started at: near (the camera's end) or far.",
    ),
    "host_hand": (("right", "left"), "host hand must be right or left."),
    "guest_hand": (("right", "left"), "guest hand must be right or left."),
}
_RATING_FIELDS = ("energy_rating", "mental_rating")
# The uploader's word that everyone filmed agreed to being recorded
# (CLAUDE.md, Consent): the phone's tick, kept on the submission only.
CONSENT_FIELD = "recording_consent"
_CONSENT_YES = (True, "true", "yes", "on", "1")


def consent_given(value: object) -> bool:
    """Whether a submitted consent answer is a yes (the box was ticked)."""
    return value in _CONSENT_YES


def consent_refusal(metadata: dict) -> str | None:
    """Why /complete must not keep this upload yet, or None when it may.

    Args:
        metadata: The submission's stored metadata.

    Returns:
        The sentence the phone shows (it says what to do next), or None.
    """
    if metadata.get(CONSENT_FIELD) is True:
        return None
    who = (
        "that only you are in the video, or that anyone else filmed agreed to it"
        if metadata.get("kind") == "practice"
        else "that the other player agreed to being recorded"
    )
    return (
        f"The laptop keeps a recording only with your word {who}. Tick the box "
        "on the phone and press Confirm - nothing has to be sent again."
    )
_SET_NUMBERS = (1, 2, 3)
_SERVERS = ("me", "opponent")
_RESULTS = ("W", "L")
# How a "No-ad scoring" box arrives: a JSON boolean from the phone, or the
# strings an HTML checkbox and the web form's own parser already accept.
_NO_AD_ON = ("on", "true", "1")
_NO_AD_OFF = ("off", "false", "0")


class SubmissionError(ValueError):
    """A submission was malformed: bad metadata, bad slot, or a bad chunk."""


class SubmissionConflict(SubmissionError):
    """A chunk contradicts what the server already holds for that slot.

    Separate from SubmissionError so the API can answer 409 (the client's
    own state is out of step) rather than 400 (the request is nonsense).
    """


def _still_coming(submission: Submission) -> bool:
    """Whether another upload's outstanding bytes should be kept free for it.

    Not when it is staged, failed (it needs someone to act, not room), or
    has had no bytes for RESERVE_QUIET_HOURS: an abandoned upload must not
    hold its reservation for ever. If such a phone comes back and the disk
    is full by then, that chunk is refused in words (write_chunk).
    """
    if submission.state in (STATE_STAGED, STATE_FAILED):
        return False
    try:
        changed = datetime.fromisoformat(submission.updated_at)
    except (TypeError, ValueError):
        return True
    if changed.tzinfo is None:
        changed = changed.replace(tzinfo=timezone.utc)
    quiet = datetime.now(timezone.utc) - changed
    return quiet.total_seconds() < RESERVE_QUIET_HOURS * 3600


def _disk_full(error: OSError) -> bool:
    """Whether an OSError means the disk is full (POSIX ENOSPC, or Windows'
    ERROR_DISK_FULL / ERROR_HANDLE_DISK_FULL)."""
    return error.errno == errno.ENOSPC or getattr(error, "winerror", None) in (39, 112)


class InsufficientSpace(SubmissionError):
    """The laptop's disk has too little free space for this submission.

    Raised before a byte is written, so the phone is told at the first chunk
    rather than twenty minutes into an 11 GB upload. The API answers 409,
    not 507: the phone page retries every 5xx forever as "waiting for the
    network" (frontend/src/mobile/client.ts, isRetryable), so a 507 would
    never reach the person as words; a 409 is shown.
    """


class IntegrityMismatch(SubmissionError):
    """Bytes did not hash to the SHA-256 the phone declared for them.

    For a chunk, nothing was recorded and the phone should resend it. For a
    whole file, the mismatch is kept on the slot (verify_error) and /complete
    refuses until the file is re-declared or re-sent. The API answers 422.
    """


def _now() -> str:
    """Returns the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _bare_name(staged_as: object) -> str:
    """The last component of a staged location, with every folder dropped.

    ``staged_as`` is a laptop path ("C:\\...\\data\\media\\m\\clip.mp4") or an
    archive member ("C:\\...\\m_exports.zip::set1.xlsx"); either is cut to
    the file's own name ("clip.mp4", "set1.xlsx"). Both separators are
    split on, whatever the server's own operating system.

    Args:
        staged_as: The manifest's staged_as value.

    Returns:
        The bare file or member name.
    """
    text = str(staged_as).rsplit("::", 1)[-1]
    return re.split(r"[\\/]", text)[-1]


def phone_safe_manifest(manifest: dict | None) -> dict | None:
    """An upload manifest with every laptop path taken out, for a phone.

    Drops the manifest's own ``path`` and cuts each file's ``staged_as``
    down to the bare file or archive member name (_bare_name). Every
    digest, size, timestamp and ``all_verified`` is kept as it is.

    Args:
        manifest: The manifest as stored on the submission, or None.

    Returns:
        A new dict (the stored one is not changed), or None when given None.
    """
    if manifest is None:
        return None
    safe = {key: value for key, value in manifest.items() if key != "path"}
    files = []
    for entry in manifest.get("files") or []:
        if isinstance(entry, dict) and "staged_as" in entry:
            entry = {**entry, "staged_as": _bare_name(entry["staged_as"])}
        files.append(entry)
    if "files" in manifest:
        safe["files"] = files
    return safe


def parse_content_range(header: str | None) -> tuple[int, int, int]:
    """Parses a `Content-Range: bytes start-end/total` upload header.

    Only the fully-specified form is accepted. "bytes */total" and a
    missing header are both refused rather than guessed at, because
    guessing an offset is how a resumed upload silently corrupts a file.

    Args:
        header: The raw header value, or None if the client sent none.

    Returns:
        (start, end, total), with end inclusive, as HTTP defines it.

    Raises:
        SubmissionError: If the header is missing, malformed, inverted, or
            reaches past the declared total.
    """
    match = _CONTENT_RANGE.match((header or "").strip())
    if match is None:
        raise SubmissionError(
            "A chunk must carry a Content-Range header of the form 'bytes start-end/total'."
        )
    start, end, total = (int(group) for group in match.groups())
    if end < start:
        raise SubmissionError(f"Content-Range {start}-{end} ends before it starts.")
    if total <= 0 or end >= total:
        raise SubmissionError(f"Content-Range {start}-{end}/{total} reaches past the file's size.")
    return start, end, total


def merge_range(spans: list[tuple[int, int]], new: tuple[int, int]) -> list[tuple[int, int]]:
    """Folds one received byte span into a sorted, non-overlapping list.

    Adjacent spans join ((0, 9) and (10, 19) become (0, 19)), so a file
    that arrived in order is held as one span however many chunks it took,
    and a genuine gap stays visible as two.

    Args:
        spans: The spans already received, sorted and disjoint.
        new: The (start, end) span just received, end inclusive.

    Returns:
        A new sorted, disjoint list including `new`.
    """
    merged: list[tuple[int, int]] = []
    for span_start, span_end in sorted([*spans, new]):
        if not merged:
            merged.append((span_start, span_end))
            continue
        last_start, last_end = merged[-1]
        if span_start <= last_end + 1:
            merged[-1] = (last_start, max(last_end, span_end))
        else:
            merged.append((span_start, span_end))
    return merged


def validate_metadata(raw: object) -> dict[str, object]:
    """Validates and normalises the metadata the phone submitted.

    Checked here rather than at ingest() time because this is the one
    moment the phone is still holding the user's typed answers: a 400 now
    is a fixable form error, while a bad date discovered at /complete is a
    staged match with the wrong name.

    Args:
        raw: The submitted metadata, expected to be a JSON object.

    Returns:
        Only the recognised, non-blank fields, with the result upper-cased
        and ratings coerced to int - ready to splat into ingest(). The
        tracker's answers (host_name, guest_name, host_starts, host_hand,
        guest_hand) are kept when given, for a video sent with no export;
        whether they are complete is checked by the tracking form's own
        validator (api._parse_track_fields). An
        entered final_score is kept as typed (trimmed) once
        check_final_score accepts it (readable, at most three sets, not
        contradicting the result), and no_ad is kept as True
        only when the box was ticked; staging turns it into
        ad_scoring=False exactly as it does for the web form.

    Raises:
        SubmissionError: If a required field is missing, any value is out
            of range for data/schema.sql's own CHECK constraints, the final
            score cannot be read, has more than three sets or contradicts
            the result, or no_ad is not a yes/no answer.
    """
    if not isinstance(raw, dict):
        raise SubmissionError("Metadata must be a JSON object.")

    cleaned: dict[str, object] = {}
    for name in _REQUIRED_FIELDS:
        value = str(raw.get(name) or "").strip()
        if not value:
            raise SubmissionError(f"Missing required field: {name}.")
        cleaned[name] = value

    if not re.match(r"^\d{4}-\d{2}-\d{2}$", str(cleaned["date"])):
        raise SubmissionError("date must be an ISO-8601 date (YYYY-MM-DD).")
    try:
        datetime.strptime(str(cleaned["date"]), "%Y-%m-%d")
    except ValueError as exc:
        raise SubmissionError(f"date is not a real date: {cleaned['date']}.") from exc

    cleaned["result"] = str(cleaned["result"]).upper()
    if cleaned["result"] not in _RESULTS:
        raise SubmissionError("result must be 'W' or 'L'.")

    for name in _TEXT_FIELDS:
        value = str(raw.get(name) or "").strip()
        if value:
            cleaned[name] = value

    for name, (choices, sentence) in _CHOICE_FIELDS.items():
        value = raw.get(name)
        if value in (None, ""):
            continue
        if value not in choices:
            raise SubmissionError(sentence)
        cleaned[name] = value

    for name in _RATING_FIELDS:
        value = raw.get(name)
        if value in (None, ""):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            raise SubmissionError(f"{name} must be a whole number from 1 to 5.")
        try:
            rating = int(value)
        except ValueError as exc:
            raise SubmissionError(f"{name} must be a whole number from 1 to 5.") from exc
        if not 1 <= rating <= 5:
            raise SubmissionError(f"{name} must be a whole number from 1 to 5.")
        cleaned[name] = rating

    if consent_given(raw.get(CONSENT_FIELD)):
        cleaned[CONSENT_FIELD] = True

    try:
        rally_count = parse_footage_rally_count(raw.get("footage_rally_count"))
    except ValueError as exc:
        raise SubmissionError(f"footage_rally_count: {exc}") from exc
    if rally_count is not None:
        cleaned["footage_rally_count"] = rally_count

    final_score = raw.get("final_score")
    if final_score not in (None, ""):
        if not isinstance(final_score, str):
            raise SubmissionError("Final score must be written as text, for example 6-4, 7-6(2).")
        final_score = final_score.strip()
        if final_score:
            # Read now, while the phone still holds the form: the same reader
            # the Games & sets step checks the games against.
            try:
                check_final_score(final_score, str(cleaned["result"]))
            except ValueError as exc:
                raise SubmissionError(f"Final score: {exc}") from exc
            cleaned["final_score"] = final_score

    no_ad = raw.get("no_ad")
    if no_ad not in (None, "", False):
        if no_ad is True or (isinstance(no_ad, str) and no_ad.lower() in _NO_AD_ON):
            cleaned["no_ad"] = True
        elif not (isinstance(no_ad, str) and no_ad.lower() in _NO_AD_OFF):
            raise SubmissionError("no_ad must be true or false.")

    for key, value in raw.items():
        if not key.startswith("first_server_set"):
            continue
        if not value:
            continue
        suffix = key[len("first_server_set") :]
        if not suffix.isdigit() or int(suffix) not in _SET_NUMBERS:
            raise SubmissionError(f"Unknown field: {key}.")
        if value not in _SERVERS:
            raise SubmissionError(f"{key} must be 'me' or 'opponent'.")
        cleaned[key] = value

    return cleaned


@dataclass
class SlotState:
    """Upload progress for one file of a submission.

    Attributes:
        slot: The sanitized filename this slot holds, which is also the
            name /complete hands to the export/footage pairing rule.
        total_bytes: The file's full size, as every chunk's Content-Range
            declares it.
        received: Sorted, disjoint (start, end) spans already on disk.
        client_sha256: The whole file's SHA-256 as the phone declared it.
        server_sha256: The SHA-256 the server computed from the assembled
            file on disk, once complete and declared.
        verified_at: When server_sha256 was found equal to client_sha256.
        verify_error: Why the last whole-file check failed, if it did.
        revision: Bumped on every chunk that actually wrote bytes, so a hash
            computed outside the lock can tell the file changed under it.
        chunks_hashed: Chunks accepted that carried a matching SHA-256.
        chunks_rejected: Chunks refused because their SHA-256 did not match.
    """

    slot: str
    total_bytes: int
    received: list[tuple[int, int]] = field(default_factory=list)
    client_sha256: str | None = None
    server_sha256: str | None = None
    verified_at: str | None = None
    verify_error: str | None = None
    revision: int = 0
    chunks_hashed: int = 0
    chunks_rejected: int = 0

    @property
    def received_bytes(self) -> int:
        """How many bytes of this file the server actually holds."""
        return sum(end - start + 1 for start, end in self.received)

    @property
    def complete(self) -> bool:
        """Whether the whole file has arrived, with no gaps."""
        return self.received == [(0, self.total_bytes - 1)]

    @property
    def verified(self) -> bool:
        """Whether every byte arrived and the file hashes to the phone's digest."""
        return (
            self.complete
            and self.client_sha256 is not None
            and self.server_sha256 == self.client_sha256
        )

    @property
    def next_offset(self) -> int:
        """The first byte still missing - where a resume should carry on.

        Returns:
            0 when nothing contiguous has arrived yet (out-of-order chunks
            left a hole at the front), total_bytes when the file is
            complete, otherwise the byte after the leading run.
        """
        if self.complete:
            return self.total_bytes
        if self.received and self.received[0][0] == 0:
            return self.received[0][1] + 1
        return 0

    @property
    def missing_ranges(self) -> list[tuple[int, int]]:
        """Every span the server is still waiting on, in order."""
        missing: list[tuple[int, int]] = []
        cursor = 0
        for start, end in self.received:
            if start > cursor:
                missing.append((cursor, start - 1))
            cursor = end + 1
        if cursor < self.total_bytes:
            missing.append((cursor, self.total_bytes - 1))
        return missing

    def to_dict(self) -> dict[str, object]:
        """Returns the JSON-safe view the phone and dashboard both read."""
        return {
            "slot": self.slot,
            "total_bytes": self.total_bytes,
            "received_bytes": self.received_bytes,
            "complete": self.complete,
            "next_offset": self.next_offset,
            "missing_ranges": [list(span) for span in self.missing_ranges],
            "client_sha256": self.client_sha256,
            "server_sha256": self.server_sha256,
            "verified": self.verified,
            "verified_at": self.verified_at,
            "verify_error": self.verify_error,
            "revision": self.revision,
            "chunks_hashed": self.chunks_hashed,
            "chunks_rejected": self.chunks_rejected,
        }


@dataclass
class Submission:
    """One match the phone has handed, or is handing, to the server.

    Attributes:
        submission_id: Server-assigned id, also its directory name.
        idempotency_key: The phone's own per-submission UUID. A retry
            carrying a key already seen returns the original submission
            rather than creating a second one.
        metadata: The validated intake fields (see validate_metadata).
        state: One of awaiting_files / uploading / staged / failed.
        created_at: ISO-8601 timestamp of when the metadata arrived.
        updated_at: ISO-8601 timestamp of the last change.
        slots: Slot name -> its upload progress.
        json_filename: The staged pending JSON, once /complete has run.
        error: Why it failed, if it did.
        manifest: The upload manifest written when it was staged: every
            file's size, the phone's and the server's SHA-256, and where
            the verified copy was staged (see webapp/integrity.py).
        staged_summary: What the first /complete reported about the staging
            that cannot be read back from the pending JSON later (the
            export/footage pairing, its notes, the staged label), so a
            retried /complete can repeat it. None until staged.
    """

    submission_id: str
    idempotency_key: str
    metadata: dict[str, object]
    state: str = STATE_AWAITING_FILES
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    slots: dict[str, SlotState] = field(default_factory=dict)
    json_filename: str | None = None
    error: str | None = None
    manifest: dict | None = None
    staged_summary: dict | None = None

    @property
    def export_slots(self) -> list[str]:
        """The .xlsx slots. With none, a single video is tracked instead."""
        return sorted(name for name in self.slots if name.lower().endswith(".xlsx"))

    @property
    def video_slots(self) -> list[str]:
        """Every non-export slot, i.e. the footage."""
        return sorted(name for name in self.slots if not name.lower().endswith(".xlsx"))

    @property
    def incomplete_slots(self) -> list[str]:
        """Slots still missing bytes, so /complete must refuse."""
        return sorted(name for name, slot in self.slots.items() if not slot.complete)

    @property
    def undeclared_slots(self) -> list[str]:
        """Slots whose whole-file SHA-256 the phone never declared."""
        return sorted(name for name, slot in self.slots.items() if slot.client_sha256 is None)

    @property
    def unverified_slots(self) -> list[str]:
        """Slots not yet proven byte-identical to what the phone holds."""
        return sorted(name for name, slot in self.slots.items() if not slot.verified)

    def to_dict(self) -> dict[str, object]:
        """Returns the JSON-safe view used both on disk and over the API."""
        return {
            "submission_id": self.submission_id,
            "idempotency_key": self.idempotency_key,
            "metadata": dict(self.metadata),
            "state": self.state,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "files": [self.slots[name].to_dict() for name in sorted(self.slots)],
            "json_filename": self.json_filename,
            "error": self.error,
            "manifest": self.manifest,
            "staged_summary": self.staged_summary,
        }

    def phone_view(self) -> dict[str, object]:
        """Returns the view sent to a paired phone: to_dict with no laptop paths.

        The manifest's own location and each file's ``staged_as`` name
        folders on the laptop (its user's home directory, among others), and
        the phone uses none of it. Over plain HTTP on the LAN they would
        reach every paired device, so they are cut down here. The on-disk
        record and the loopback-only laptop inbox keep the full manifest.

        Returns:
            to_dict()'s view, its manifest passed through phone_safe_manifest.
        """
        view = self.to_dict()
        view["manifest"] = phone_safe_manifest(self.manifest)
        return view

    @classmethod
    def from_dict(cls, data: dict) -> Submission:
        """Rebuilds a submission from its on-disk record.

        Args:
            data: The parsed submission.json contents.

        Returns:
            The reconstructed Submission.

        Raises:
            KeyError, TypeError, ValueError: If the record is malformed -
            the store treats any of these as "skip this one".
        """
        slots = {}
        for raw in data.get("files", []):
            slots[raw["slot"]] = SlotState(
                slot=raw["slot"],
                total_bytes=int(raw["total_bytes"]),
                received=[(int(start), int(end)) for start, end in raw.get("received", [])],
                client_sha256=raw.get("client_sha256"),
                server_sha256=raw.get("server_sha256"),
                verified_at=raw.get("verified_at"),
                verify_error=raw.get("verify_error"),
                revision=int(raw.get("revision", 0)),
                chunks_hashed=int(raw.get("chunks_hashed", 0)),
                chunks_rejected=int(raw.get("chunks_rejected", 0)),
            )
        return cls(
            submission_id=data["submission_id"],
            idempotency_key=data["idempotency_key"],
            metadata=dict(data.get("metadata", {})),
            state=data.get("state", STATE_AWAITING_FILES),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            slots=slots,
            json_filename=data.get("json_filename"),
            error=data.get("error"),
            manifest=data.get("manifest"),
            staged_summary=data.get("staged_summary"),
        )


@dataclass(frozen=True)
class ChunkResult:
    """The outcome of one chunk upload.

    Attributes:
        slot: That slot's progress after the chunk.
        duplicate: True if the server already held every byte of it, so
            nothing was written. Re-sending a chunk is a no-op by design:
            a phone that lost the response has no way to know whether its
            bytes landed, and must be free to just send them again.
    """

    slot: SlotState
    duplicate: bool

    def to_dict(self) -> dict[str, object]:
        """Returns the JSON-safe view the phone reads to decide what's next."""
        return {**self.slot.to_dict(), "duplicate": self.duplicate}


class SubmissionStore:
    """Submissions on disk, one directory each.

    Reads always come off disk rather than a cache, so a restart, a second
    worker thread, or a hand-edited record all see the same state. The lock
    only serialises this process's writes.

    Attributes:
        root: The directory holding one subdirectory per submission.
    """

    def __init__(
        self,
        root: Path,
        *,
        max_submission_bytes: int | None = None,
        max_chunk_bytes: int | None = None,
        disk_margin_bytes: int = DISK_MARGIN_BYTES,
    ) -> None:
        """Builds a store over a directory, which need not exist yet.

        Args:
            root: Where submissions live (WebAppConfig.submissions_dir).
            max_submission_bytes: The most every file of one submission
                may declare together (WebAppConfig.max_content_length);
                None for no cap.
            max_chunk_bytes: The most one chunk may carry; None for no cap.
            disk_margin_bytes: Free space to keep beyond what a
                submission's files need (see check_free_space).
        """
        self.root = root
        self._lock = Lock()
        self.max_submission_bytes = max_submission_bytes
        self.max_chunk_bytes = max_chunk_bytes
        self.disk_margin_bytes = disk_margin_bytes

    # --- paths ---------------------------------------------------------

    def _directory(self, submission_id: str) -> Path | None:
        """Resolves a submission id to its directory.

        Args:
            submission_id: The id from the URL.

        Returns:
            The directory, or None if the id isn't one this store mints -
            which is also the path-traversal guard, since nothing but 32
            hex characters is ever turned into a path.
        """
        if not _SUBMISSION_ID.match(submission_id or ""):
            return None
        return self.root / submission_id

    def slot_path(self, submission_id: str, slot: str) -> Path:
        """Returns where one slot's bytes are assembled.

        Args:
            submission_id: The submission's id.
            slot: The slot name.

        Returns:
            The file path.

        Raises:
            SubmissionError: If the id or slot name is unusable.
        """
        directory = self._directory(submission_id)
        if directory is None:
            raise SubmissionError(f"Unknown submission: {submission_id}.")
        return directory / safe_slot(slot)

    # --- records -------------------------------------------------------

    def _record_path(self, submission_id: str) -> Path | None:
        directory = self._directory(submission_id)
        return None if directory is None else directory / _RECORD_NAME

    def _save(self, submission: Submission) -> None:
        """Writes a submission's record atomically.

        Args:
            submission: The record to persist.
        """
        submission.updated_at = _now()
        path = self._record_path(submission.submission_id)
        if path is None:
            raise SubmissionError(f"Unknown submission: {submission.submission_id}.")
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = submission.to_dict()
        # The API view reports derived progress only; the record has to
        # keep the raw spans, since they are what makes a resume exact.
        payload["files"] = [
            {**submission.slots[name].to_dict(),
             "received": [list(span) for span in submission.slots[name].received]}
            for name in sorted(submission.slots)
        ]
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        # The phone polls this record without the store's lock; on Windows
        # its open handle makes the replace fail for a moment.
        retry_while_busy(lambda: temporary.replace(path))

    def get(self, submission_id: str) -> Submission | None:
        """Loads one submission.

        Args:
            submission_id: The id from the URL.

        Returns:
            The submission, or None if the id is unknown or unreadable.
        """
        path = self._record_path(submission_id)
        if path is None or not path.exists():
            return None
        try:
            text = retry_while_busy(lambda: path.read_text(encoding="utf-8"))
            return Submission.from_dict(json.loads(text))
        except (OSError, ValueError, TypeError, KeyError):
            logger.warning("Skipping an unreadable submission record: %s", path)
            return None

    def list(self) -> list[Submission]:
        """Lists every submission on disk, newest last.

        Returns:
            One Submission per readable record; a half-written or
            hand-edited one is skipped rather than fatal, same as
            api.py's /api/pending listing.
        """
        if not self.root.is_dir():
            return []
        found = []
        for directory in sorted(self.root.iterdir()):
            if not directory.is_dir():
                continue
            submission = self.get(directory.name)
            if submission is not None:
                found.append(submission)
        return sorted(found, key=lambda s: s.created_at)

    def create(self, metadata: dict[str, object], idempotency_key: str) -> tuple[Submission, bool]:
        """Records a new submission, or returns the one this key already made.

        Args:
            metadata: Already-validated metadata (see validate_metadata).
            idempotency_key: The phone's per-submission UUID.

        Returns:
            (submission, created). `created` is False when the key was
            already accepted - the original record is returned untouched,
            so a retry can never rewrite metadata the server has, nor
            stage the same match twice under two names.

        Raises:
            SubmissionError: If no idempotency key was given.
        """
        key = str(idempotency_key or "").strip()
        if not key:
            raise SubmissionError("Missing required field: idempotency_key.")
        with self._lock:
            for existing in self.list():
                if existing.idempotency_key == key:
                    return existing, False
            submission = Submission(
                submission_id=uuid.uuid4().hex,
                idempotency_key=key,
                metadata=dict(metadata),
            )
            self._save(submission)
        logger.info("Accepted submission %s (awaiting files)", submission.submission_id)
        return submission, True

    def delete(self, submission_id: str) -> bool:
        """Abandons a submission, chunks and all.

        Args:
            submission_id: The submission to remove.

        Returns:
            True if something was removed, False if the id was unknown.
        """
        directory = self._directory(submission_id)
        if directory is None or not directory.is_dir():
            return False
        with self._lock:
            shutil.rmtree(directory)
        logger.info("Deleted submission %s", submission_id)
        return True

    # --- disk space ----------------------------------------------------

    @staticmethod
    def _still_needed(submission: Submission, new_slot_bytes: int = 0) -> int:
        """The disk space a submission will still take before it is staged.

        Twice its declared files (staging copies them while the submission's
        own copy still exists) - once for a wall-practice video, which is
        moved into its session (webapp/practice.py adopt) - less the bytes
        already received, which are already on disk.

        Args:
            submission: The submission.
            new_slot_bytes: The declared size of a slot not yet on the record.

        Returns:
            Bytes, never below zero.
        """
        slots = submission.slots.values()
        declared = new_slot_bytes + sum(state.total_bytes for state in slots)
        already_here = sum(state.received_bytes for state in slots)
        copies = 1 if submission.metadata.get("kind") == "practice" else 2
        return max(0, copies * declared - already_here)

    def check_free_space(self, submission: Submission, new_slot_bytes: int = 0) -> None:
        """Refuses a submission the laptop's disk cannot stage.

        Staging copies every file out of the submission's directory while
        the submission's own copy still exists, so at the peak each file is
        on disk twice: the space needed is twice the declared total plus
        DISK_MARGIN_BYTES - except a wall-practice video, which is moved into
        its session rather than copied and so needs its size once. Bytes
        already received are already on disk (no longer free), so they are
        taken off what is still needed - which is why the same rule gives
        "the files once more, plus the margin" at /complete. When a new
        file is admitted, what every other upload still coming needs is
        reserved on top - not one staged, failed or quiet for
        RESERVE_QUIET_HOURS, and not at /complete. The disk
        measured is the one holding the submissions directory; the staging
        folders are assumed to share it.

        Args:
            submission: The submission as it stands.
            new_slot_bytes: The declared size of a slot not yet on the
                record (its first chunk is the one being checked), or 0.

        Raises:
            InsufficientSpace: If free space is below what is still needed,
                with the two figures in gigabytes.
        """
        # Every other upload not yet staged has its outstanding bytes
        # reserved too: two phones sending at once must not both count on
        # the same free space and fill the disk half-way through.
        reserved = (
            sum(
                self._still_needed(other)
                for other in self.list()
                if other.submission_id != submission.submission_id
                and _still_coming(other)
            )
            # Only when admitting a new file. At /complete (no new file) the
            # files are all here, and an upload that may never finish must
            # not block one that has; if that one later runs out of room,
            # it is told then.
            if new_slot_bytes
            else 0
        )
        needed = self._still_needed(submission, new_slot_bytes) + self.disk_margin_bytes + reserved
        where = self.root
        while not where.exists() and where.parent != where:
            where = where.parent
        free = shutil.disk_usage(where).free
        if free < needed:
            logger.warning(
                "Submission %s refused: %d bytes free, %d needed",
                submission.submission_id,
                free,
                needed,
            )
            others = (
                f" (of which {_gigabytes(reserved, up=True)} GB is kept for other uploads "
                "not yet finished - drop any that is not coming under 'From your phone')"
                if reserved
                else ""
            )
            raise InsufficientSpace(
                f"The laptop needs about {_gigabytes(needed, up=True)} GB free{others}; it "
                f"has {_gigabytes(free, up=False)} GB. Free some space on the laptop and send "
                "again - nothing was written."
            )

    def _check_total_cap(self, submission: Submission, new_slot_bytes: int) -> None:
        """Refuses a new slot that would take the submission past its cap.

        Declared sizes are what a sparse write would grow the files to, so
        they are what has to stay within the cap.

        Args:
            submission: The submission as it stands.
            new_slot_bytes: The declared size of the slot being added.

        Raises:
            SubmissionError: If the declared total would pass
                max_submission_bytes.
        """
        declared = new_slot_bytes + sum(s.total_bytes for s in submission.slots.values())
        if self.max_submission_bytes is not None and declared > self.max_submission_bytes:
            raise SubmissionError(
                f"This upload's files add up to {_gigabytes(declared, up=True)} GB; a phone "
                f"upload may be at most {_gigabytes(self.max_submission_bytes, up=False)} GB "
                f"(the limit is {self.max_submission_bytes} bytes). Send a shorter recording, "
                "or raise WebAppConfig.max_submission_bytes."
            )

    # --- chunks --------------------------------------------------------

    def write_chunk(
        self,
        submission_id: str,
        slot: str,
        start: int,
        end: int,
        total: int,
        data,
        chunk_sha256: str | None = None,
    ) -> ChunkResult:
        """Writes one chunk of one slot at its byte offset, after checking it.

        The body is first spooled (in memory up to the size of a normal
        phone chunk, on disk beyond) and hashed while it streams in. Only a
        chunk of the declared length whose SHA-256 matches `chunk_sha256`
        reaches the slot's file - so a chunk damaged in transit never
        overwrites a byte, and is not recorded as received. The file is
        written sparsely (seek, then write), so chunks may arrive in any
        order and the assembled bytes are identical either way. A chunk the
        server already holds in full is not written again.

        Args:
            submission_id: The submission being uploaded to.
            slot: The slot (filename) this chunk belongs to.
            start: First byte offset, inclusive.
            end: Last byte offset, inclusive.
            total: The whole file's size, from Content-Range.
            data: The chunk's bytes, or a binary stream holding exactly
                them (a request body), which is spooled in pieces rather
                than read into memory whole.
            chunk_sha256: The chunk's SHA-256 as the phone computed it
                (X-Chunk-SHA256), or None from a client that sends none -
                accepted, because the whole-file check before staging still
                catches any damage; it is just caught later and costs a
                whole-file resend instead of one chunk.

        Returns:
            The slot's progress, and whether this chunk was a duplicate.

        Raises:
            SubmissionError: If the submission or slot name is unusable,
                the body's length disagrees with the declared range, a
                cap (chunk size, the submission's total) would be passed,
                or the SHA-256 header is malformed.
            IntegrityMismatch: If the body does not hash to chunk_sha256.
            InsufficientSpace: If this is a new slot's first chunk and the
                disk lacks the space staging the submission would need.
            SubmissionConflict: If the slot's total size changed between
                chunks, or the submission has already been staged.
        """
        length = end - start + 1
        if isinstance(data, (bytes, bytearray)) and len(data) != length:
            raise SubmissionError(
                f"Chunk is {len(data)} bytes but Content-Range declares {length}."
            )
        if end >= total or end < start or total <= 0:
            raise SubmissionError(
                f"Content-Range {start}-{end}/{total} reaches past the file's size."
            )
        if self.max_chunk_bytes is not None and length > self.max_chunk_bytes:
            raise SubmissionError(
                f"A chunk may carry at most {self.max_chunk_bytes} bytes; this one is {length}."
            )
        expected = None
        if chunk_sha256:
            try:
                expected = normalise_sha256(chunk_sha256)
            except ValueError as exc:
                raise SubmissionError(f"X-Chunk-SHA256: {exc}") from exc
        name = safe_slot(slot)
        if self._directory(submission_id) is None:
            raise SubmissionError(f"Unknown submission: {submission_id}.")
        current = self.get(submission_id)
        if current is not None and current.state != STATE_STAGED and name not in current.slots:
            # The first chunk of a new file: check the cap, then the disk,
            # before a byte of it (even the spool) is written. The cap goes
            # first so a submission that is simply too big is told that.
            self._check_total_cap(current, total)
            self.check_free_space(current, new_slot_bytes=total)
        self.root.mkdir(parents=True, exist_ok=True)

        with tempfile.SpooledTemporaryFile(max_size=_SPOOL_BYTES, dir=self.root) as spool:
            received, digest = _spool_chunk(data, spool, length)
            if received != length:
                raise SubmissionError(
                    f"Chunk is {received} bytes but Content-Range declares {length}."
                )
            with self._lock:
                submission = self.get(submission_id)
                if submission is None:
                    raise SubmissionError(f"Unknown submission: {submission_id}.")
                if submission.state == STATE_STAGED:
                    raise SubmissionConflict(
                        "This submission has already been staged; its files can't be changed."
                    )
                state = submission.slots.get(name)
                if state is None:
                    # Checked again under the lock: another slot may have
                    # been added since the check above. The disk is checked
                    # here too, so two first chunks arriving together can't
                    # both pass on the same free space - the slot is saved
                    # (its size reserved) before the lock is released, and
                    # the next first chunk's check counts it. A chunk
                    # refused here wrote only its spool, which is discarded.
                    self._check_total_cap(submission, total)
                    self.check_free_space(submission, new_slot_bytes=total)
                    state = SlotState(slot=name, total_bytes=total)
                    submission.slots[name] = state
                elif state.total_bytes != total:
                    raise SubmissionConflict(
                        f"{name} was declared as {state.total_bytes} bytes, now {total}."
                    )

                if expected is not None and digest != expected:
                    # Counted on the record (an audit of the transport), but
                    # nothing is written and the range stays missing.
                    state.chunks_rejected += 1
                    self._save(submission)
                    raise IntegrityMismatch(
                        f"{name}: bytes {start}-{end} arrived damaged (sha256 {digest[:12]}, "
                        f"phone sent {expected[:12]}). Nothing was recorded; send them again."
                    )
                if expected is not None:
                    state.chunks_hashed += 1

                duplicate = any(
                    span_start <= start and end <= span_end
                    for span_start, span_end in state.received
                )
                if not duplicate:
                    path = self.slot_path(submission_id, name)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    spool.seek(0)
                    try:
                        with open(path, "r+b" if path.exists() else "wb") as handle:
                            handle.seek(start)
                            shutil.copyfileobj(spool, handle, _BLOCK)
                    except OSError as exc:
                        if not _disk_full(exc):
                            raise
                        # Free space is checked at a file's first chunk;
                        # something else can fill the disk later. Said like
                        # that check (409, in words), not a 500 the phone
                        # would retry silently for ever. The range is not
                        # recorded, so it is asked for again.
                        free = shutil.disk_usage(self.root).free
                        logger.warning(
                            "Submission %s: disk full writing %s at %d (%d bytes free)",
                            submission_id,
                            name,
                            start,
                            free,
                        )
                        raise InsufficientSpace(
                            f"The laptop's disk filled up during the upload ("
                            f"{_gigabytes(free, up=False)} GB free). Free some space on "
                            "the laptop and send again - it carries on from here."
                        ) from exc
                    state.received = merge_range(state.received, (start, end))
                    # The file changed: any earlier whole-file verdict is void.
                    state.revision += 1
                    state.server_sha256 = None
                    state.verified_at = None
                    state.verify_error = None
                if submission.state == STATE_AWAITING_FILES:
                    submission.state = STATE_UPLOADING
                self._save(submission)
        return ChunkResult(slot=state, duplicate=duplicate)

    # --- whole-file verification ---------------------------------------

    def declare_sha256(self, submission_id: str, slot: str, sha256: str) -> SlotState:
        """Records the phone's whole-file SHA-256 and, if complete, checks it.

        The server's digest is always computed from the assembled file on
        disk, streamed, never from anything the phone said - so it is an
        independent reading of what was actually stored.

        Args:
            submission_id: The submission.
            slot: The slot the digest is for.
            sha256: The phone's hex SHA-256 of the whole file.

        Returns:
            The slot's state afterwards. `verified` is True on a match;
            when the file is still incomplete, the digest is only recorded
            and checked once the last byte has arrived (by a later
            declaration or by /complete's verify_slot).

        Raises:
            SubmissionError: If the id, slot or digest is unusable, or no
                bytes of that slot have arrived yet.
            SubmissionConflict: If the submission was already staged.
            IntegrityMismatch: If the stored file hashes differently.
        """
        try:
            digest = normalise_sha256(sha256)
        except ValueError as exc:
            raise SubmissionError(str(exc)) from exc
        name = safe_slot(slot)
        with self._lock:
            submission = self.get(submission_id)
            if submission is None:
                raise SubmissionError(f"Unknown submission: {submission_id}.")
            if submission.state == STATE_STAGED:
                raise SubmissionConflict("This submission has already been staged.")
            state = submission.slots.get(name)
            if state is None:
                raise SubmissionError(f"No bytes of {name} have arrived yet.")
            if state.client_sha256 != digest:
                state.client_sha256 = digest
                state.server_sha256 = None
                state.verified_at = None
                state.verify_error = None
                self._save(submission)
        return self.verify_slot(submission_id, name)

    def verify_slot(self, submission_id: str, slot: str) -> SlotState:
        """Hashes a complete slot's file from disk and compares it.

        The hash runs outside the store's lock (a 10 GB file takes a
        while); if a chunk changed the file meanwhile (its revision moved),
        the verdict is discarded rather than recorded against bytes it did
        not read. A slot already verified is not hashed again here - the
        staging copy is re-checked independently by VerifiedUpload.

        Args:
            submission_id: The submission.
            slot: The slot to check.

        Returns:
            The slot's state: verified, or still incomplete/undeclared (in
            which case nothing was hashed).

        Raises:
            SubmissionError: If the submission or slot is unknown.
            IntegrityMismatch: If the file on disk hashes differently from
                the phone's declared digest (also recorded as verify_error).
        """
        name = safe_slot(slot)
        submission = self.get(submission_id)
        if submission is None or name not in submission.slots:
            raise SubmissionError(f"Unknown upload: {name}.")
        state = submission.slots[name]
        if state.verified or not state.complete or state.client_sha256 is None:
            return state
        revision = state.revision
        digest, size = sha256_file(self.slot_path(submission_id, name))

        with self._lock:
            submission = self.get(submission_id)
            if submission is None or name not in submission.slots:
                raise SubmissionError(f"Unknown upload: {name}.")
            state = submission.slots[name]
            if state.revision != revision or not state.complete or state.client_sha256 is None:
                # Bytes moved while hashing: say nothing rather than record
                # a verdict about a file that no longer exists.
                return state
            if digest == state.client_sha256 and size == state.total_bytes:
                state.server_sha256 = digest
                state.verified_at = now()
                state.verify_error = None
                self._save(submission)
                logger.info(
                    "Verified %s/%s: sha256 %s, %d bytes", submission_id, name, digest, size
                )
                return state
            state.server_sha256 = digest
            state.verified_at = None
            state.verify_error = (
                f"{name} did not verify: the laptop's copy ({size} bytes, sha256 "
                f"{digest[:12]}) differs from the phone's (sha256 {state.client_sha256[:12]})."
            )
            self._save(submission)
            message = state.verify_error
        logger.warning("Submission %s: %s", submission_id, message)
        raise IntegrityMismatch(message)

    def reset_slot(self, submission_id: str, slot: str) -> bool:
        """Forgets one slot's bytes and hashes, so it is sent again from zero.

        The phone's answer to a whole-file mismatch it cannot explain
        locally: start that one file over, keep everything else.

        Args:
            submission_id: The submission.
            slot: The slot to drop.

        Returns:
            True if a slot was dropped, False if there was none by that name.

        Raises:
            SubmissionError: If the submission is unknown.
            SubmissionConflict: If it was already staged.
        """
        name = safe_slot(slot)
        with self._lock:
            submission = self.get(submission_id)
            if submission is None:
                raise SubmissionError(f"Unknown submission: {submission_id}.")
            if submission.state == STATE_STAGED:
                raise SubmissionConflict("This submission has already been staged.")
            if name not in submission.slots:
                return False
            del submission.slots[name]
            self.slot_path(submission_id, name).unlink(missing_ok=True)
            self._save(submission)
        logger.info("Reset %s/%s; it will be sent again", submission_id, name)
        return True

    # --- completion ----------------------------------------------------

    def record_consent(self, submission_id: str) -> Submission | None:
        """Records the uploader's recording-consent tick on a submission.

        For an upload sent before the phone carried the tick: it is already
        on the laptop, and must be confirmable rather than stranded. Only
        this one field changes; the rest of the metadata stays as created.

        Args:
            submission_id: The submission.

        Returns:
            The updated submission, or None if the id is unknown.

        Raises:
            SubmissionConflict: If it is already staged.
        """
        with self._lock:
            submission = self.get(submission_id)
            if submission is None:
                return None
            if submission.state == STATE_STAGED:
                raise SubmissionConflict("This upload is already on the laptop.")
            submission.metadata[CONSENT_FIELD] = True
            self._save(submission)
            return submission

    def mark_staged(
        self,
        submission_id: str,
        json_filename: str,
        manifest: dict | None = None,
        staged_summary: dict | None = None,
    ) -> Submission | None:
        """Records that /complete staged this submission's pending JSON.

        Args:
            submission_id: The submission.
            json_filename: The staged pending-JSON filename.
            manifest: The upload manifest (what was verified, and where it
                was staged), kept on the record after its files are cleared.
            staged_summary: The parts of /complete's answer a retry can't
                rebuild from the pending JSON (see Submission.staged_summary).

        Returns:
            The updated submission, or None if the id is unknown.
        """
        with self._lock:
            submission = self.get(submission_id)
            if submission is None:
                return None
            submission.state = STATE_STAGED
            submission.json_filename = json_filename
            submission.error = None
            if manifest is not None:
                submission.manifest = manifest
            if staged_summary is not None:
                submission.staged_summary = staged_summary
            self._save(submission)
        return submission

    def mark_failed(self, submission_id: str, error: str) -> Submission | None:
        """Records why a submission couldn't be staged, so it can be retried.

        Args:
            submission_id: The submission.
            error: The reason, shown verbatim to the user.

        Returns:
            The updated submission, or None if the id is unknown.
        """
        with self._lock:
            submission = self.get(submission_id)
            if submission is None:
                return None
            submission.state = STATE_FAILED
            submission.error = error
            self._save(submission)
        return submission

    def clear_files(self, submission_id: str) -> None:
        """Deletes a submission's assembled files, keeping its record.

        Called once the files have moved into data/uploads/ and
        data/media/, where the existing archiving and pairing rules own
        them. The record itself stays, because the dashboard still lists
        the submission and names the pending JSON it became.

        Args:
            submission_id: The submission whose staging area to empty.
        """
        directory = self._directory(submission_id)
        if directory is None or not directory.is_dir():
            return
        with self._lock:
            for path in directory.iterdir():
                if path.is_file() and path.name != _RECORD_NAME:
                    path.unlink()


def _spool_chunk(data, spool, length: int, block: int = _BLOCK) -> tuple[int, str]:
    """Copies a chunk into a spool, hashing it on the way.

    Args:
        data: The bytes, or a binary stream with a read(size) method.
        spool: A writable temporary file.
        length: The bytes the chunk declares; a stream is never read past
            one byte more than this (enough to tell it was too long).
        block: How much of a stream to read at a time.

    Returns:
        (bytes the chunk actually held - up to length + 1, SHA-256 hex of
        what was spooled).
    """
    if isinstance(data, (bytes, bytearray)):
        spool.write(data)
        return len(data), hashlib.sha256(data).hexdigest()
    digest = hashlib.sha256()
    received = 0
    while received <= length:
        piece = data.read(min(block, length + 1 - received))
        if not piece:
            break
        kept = piece[: max(0, length - received)]
        spool.write(kept)
        digest.update(kept)
        received += len(piece)
    return received, digest.hexdigest()


def safe_slot(slot: str) -> str:
    """Validates a slot name, which is also the filename it will be saved as.

    Sanitizing is not enough on its own here: a name that *changes* under
    secure_filename means the client sent something it shouldn't have
    (a path, a traversal, a reserved name), and silently accepting the
    sanitized version would also break the filename-pairing rule the slot
    name exists to feed. So anything that isn't already safe is refused.

    Args:
        slot: The slot name from the URL.

    Returns:
        The slot name, unchanged.

    Raises:
        SubmissionError: If the name is empty, unsafe, or reserved.
    """
    name = (slot or "").strip()
    # The record and its temporary copy (written then swapped in) are the
    # store's own files: a slot by either name would be overwritten by, or
    # overwrite, the submission's record.
    reserved = name.lower().startswith(_RECORD_NAME) or name.lower().endswith(".tmp")
    if not name or reserved or secure_filename(name) != name:
        raise SubmissionError(f"Unusable filename for an upload slot: {slot!r}.")
    return name


@contextmanager
def assembled_uploads(store: SubmissionStore, submission: Submission):
    """Presents a submission's verified files as uploaded files.

    This is what lets /complete go through exactly the same staging path
    as the browser's intake form: webapp/uploads.py pairs and saves
    FileStorage objects, so the assembled chunks are handed over as
    FileStorage objects too, named as the phone named them. No parallel
    ingest or pairing logic exists. They are VerifiedUpload objects, so
    every copy staging makes is re-read from disk and checked against the
    phone's SHA-256 before anything is parsed from it.

    Args:
        store: The store holding the assembled files.
        submission: The submission to open; every slot must be verified.

    Yields:
        (xlsx_files, video_files), both lists of VerifiedUpload, in
        slot-name order - pair_uploads applies the natural sort and pairing
        itself.

    Raises:
        SubmissionError: If a slot has not been verified.
    """
    unverified = submission.unverified_slots
    if unverified:
        raise SubmissionError(f"Not verified yet: {', '.join(unverified)}.")
    streams = []

    def open_slot(name: str) -> VerifiedUpload:
        state = submission.slots[name]
        stream = store.slot_path(submission.submission_id, name).open("rb")
        streams.append(stream)
        return VerifiedUpload(
            stream,
            name,
            expected_sha256=str(state.client_sha256),
            expected_bytes=state.total_bytes,
        )

    try:
        xlsx_files = [open_slot(name) for name in submission.export_slots]
        video_files = [open_slot(name) for name in submission.video_slots]
        yield xlsx_files, video_files
    finally:
        for stream in streams:
            stream.close()
