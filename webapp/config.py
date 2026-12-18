"""Configuration for the intake web UI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from ai.config import AICoachConfig

_REPO_ROOT = Path(__file__).resolve().parents[1]

_DEFAULT_MAX_UPLOAD_MB = 32 * 1024  # 32 GB


def _max_upload_bytes() -> int:
    """Reads the upload cap from RALLYAI_MAX_UPLOAD_MB, in megabytes.

    Returns:
        The cap in bytes, falling back to the default if the variable is
        unset or isn't a positive integer - a typo in an env var should
        not silently shrink the limit to something that rejects uploads.
    """
    raw = os.environ.get("RALLYAI_MAX_UPLOAD_MB", "")
    try:
        megabytes = int(raw)
    except ValueError:
        megabytes = _DEFAULT_MAX_UPLOAD_MB
    if megabytes <= 0:
        megabytes = _DEFAULT_MAX_UPLOAD_MB
    return megabytes * 1024 * 1024


@dataclass(frozen=True)
class WebAppConfig:
    """Settings for where uploaded files land.

    Attributes:
        uploads_dir: Where uploaded SwingVision .xlsx exports are staged
            before parsing (gitignored - personal match data, not code).
        media_dir: Where uploaded match video is stored, one subdirectory
            per match (gitignored - personal match data, not code).
        submissions_dir: Where the phone companion's in-flight submissions
            live - one subdirectory per submission, holding its record and
            its partially-uploaded files (gitignored - personal match data,
            not code). Files move out of here into uploads_dir/media_dir on
            completion, so the existing archiving and pairing rules apply
            unchanged.
        pairing_code_ttl_seconds: How long a pairing code shown on the
            laptop stays redeemable. Short on purpose: it is a one-time
            secret typed or scanned off the screen, and the long-lived
            thing it hands back (a device token) is what the phone keeps.
        max_content_length: Flask's upload size cap, in bytes, covering
            the whole multipart body - every export and every clip in one
            request. Match footage is what makes this large: an hour of
            1080p is comfortably several GB, and two matches at once
            doubles it. Override with RALLYAI_MAX_UPLOAD_MB when even this
            isn't enough; the cap exists at all so a runaway request
            fails fast instead of filling the disk.
        max_submission_bytes: The most every file of one phone submission
            may declare together. Separate from max_content_length, which
            caps one request - a phone sends 8 MB a request, so that cap
            never sees the file's size. A phone recording is one file:
            4K at 60 fps is about 400-440 MB a minute on an iPhone, so a
            90-minute match is up to ~40 GB and two hours ~53 GB. 256 GiB
            leaves room for that; the real guard is the free-space check
            (webapp/submissions.py check_free_space), which refuses at the
            first chunk what the laptop's disk cannot hold.
        max_chunk_bytes: The most one phone upload chunk may carry. Each
            chunk is written to disk as it streams in, but a cap keeps a
            single request from being unbounded.
        lan: Whether the server was started with `--lan`, i.e. bound to
            every interface so a phone on the same Wi-Fi can reach it.
            Only describes the bind - it opens nothing by itself - so the
            pairing panel can say plainly when a phone cannot connect yet.
        coach: Where the AI tips are cached (`reports_dir` read by
            /report, `journal_feedback_dir` written by the Journal's
            reflection). Injected like every other folder here, so a test
            app never reads or overwrites the real ones in ai/.
    """

    uploads_dir: Path = _REPO_ROOT / "data" / "uploads"
    media_dir: Path = _REPO_ROOT / "data" / "media"
    submissions_dir: Path = _REPO_ROOT / "data" / "submissions"
    pairing_code_ttl_seconds: int = 300
    max_content_length: int = field(default_factory=_max_upload_bytes)
    max_submission_bytes: int = 256 * 1024**3
    max_chunk_bytes: int = 64 * 1024 * 1024
    lan: bool = False
    coach: AICoachConfig = field(default_factory=AICoachConfig)

    @property
    def pairing_path(self) -> Path:
        """Where paired device tokens and outstanding codes are kept.

        Derived from submissions_dir rather than configured separately, so
        the one gitignored directory covers every bit of phone-companion
        state and a test only has to redirect one field.

        Returns:
            The pairing state file's path.
        """
        return self.submissions_dir / "pairing.json"
