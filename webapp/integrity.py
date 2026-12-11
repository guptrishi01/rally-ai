"""Byte-for-byte integrity for files the phone hands to the laptop.

The phone companion moves a ~10 GB recording over Wi-Fi in thousands of
chunks, across page reloads and screen locks. "Every byte position
arrived" (what webapp/submissions.py's received ranges prove) is not the
same as "every byte is the one the phone sent", so three SHA-256 checks
stand between the phone's file and a staged match:

1. **Per chunk** - the phone sends each chunk's SHA-256 in the
   `X-Chunk-SHA256` header; the server hashes the body as it spools it and
   refuses (422, nothing recorded) on a mismatch, so the phone resends that
   chunk alone.
2. **Whole file** - the phone declares the file's SHA-256 (computed
   incrementally as it reads the file for upload); the server hashes the
   assembled file from disk and compares. /complete refuses to stage a
   submission unless every file matched.
3. **Staged copy** - staging copies each file out of the submission area
   (into data/uploads/ and data/media/). VerifiedUpload re-reads the copy
   from disk after writing it and compares it with the phone's hash again,
   so the bytes a match is reviewed from are the verified bytes, not merely
   a copy of them. An export is then packed into a zip by archive_sources;
   its zip member is hashed once more (verify_zip_member).

No compression or transcoding happens anywhere on this path: the original
file's bytes are what is sent, hashed and stored. (Zipping H.264 was
measured at -0.0% savings, and re-encoding is lossy - either would make
"the same bytes" impossible to check.) The one deliberate exception is the
.xlsx export, which archive_sources deflates losslessly after staging; its
member is checked against the phone's hash, so that too is proven exact.

Every result is recorded in an upload manifest (write_manifest), saved
beside the match's media folder and on the submission record, so "was this
file intact?" can be answered later from disk, not from memory.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from werkzeug.datastructures import FileStorage

CHUNK_SHA256_HEADER = "X-Chunk-SHA256"
MANIFEST_FORMAT = "rally-ai/upload-manifest"
MANIFEST_VERSION = 1
_BLOCK = 8 * 1024 * 1024
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")

logger = logging.getLogger(__name__)


class UploadIntegrityError(ValueError):
    """Bytes on disk do not match the SHA-256 the phone declared for them."""


def now() -> str:
    """Returns the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def normalise_sha256(value: object) -> str:
    """Validates a hex SHA-256 digest and lower-cases it.

    Args:
        value: The digest as sent by a client.

    Returns:
        The 64-character lower-case hex digest.

    Raises:
        ValueError: If it is not 64 hex characters.
    """
    text = str(value or "").strip().lower()
    if not _SHA256_HEX.match(text):
        raise ValueError("A SHA-256 must be 64 hexadecimal characters.")
    return text


def sha256_stream(stream, block: int = _BLOCK) -> tuple[str, int]:
    """Hashes a binary stream from its current position to its end.

    Args:
        stream: Anything with read(size).
        block: How much to read at a time - memory use is bounded by this,
            whatever the stream's length.

    Returns:
        (hex digest, bytes read).
    """
    digest = hashlib.sha256()
    size = 0
    while True:
        piece = stream.read(block)
        if not piece:
            break
        digest.update(piece)
        size += len(piece)
    return digest.hexdigest(), size


def sha256_file(path: Path, block: int = _BLOCK) -> tuple[str, int]:
    """Hashes a file on disk, streamed (a 10 GB file never sits in memory).

    Args:
        path: The file.
        block: Read size.

    Returns:
        (hex digest, file size in bytes).
    """
    with open(path, "rb") as handle:
        return sha256_stream(handle, block)


def verify_zip_member(archive: Path, member: str, expected_sha256: str) -> str:
    """Hashes one member of a zip, as extracted, against an expected digest.

    Args:
        archive: The zip file.
        member: The member's name inside it.
        expected_sha256: The digest the original bytes had.

    Returns:
        The member's digest (equal to expected_sha256).

    Raises:
        UploadIntegrityError: If the member is missing or differs. Its text
            names the member and the archive's bare file name only: it is
            sent to the phone and kept on the submission, so it never carries
            the underlying exception, whose text (an OSError's above all)
            can hold the laptop's full path. That exception goes to the
            laptop's log instead.
    """
    try:
        with zipfile.ZipFile(archive) as bundle, bundle.open(member) as stream:
            digest, _ = sha256_stream(stream)
    except (KeyError, OSError, zipfile.BadZipFile) as exc:
        logger.error(
            "Could not read %s back from %s: %s: %s", member, archive, type(exc).__name__, exc
        )
        raise UploadIntegrityError(
            f"{member} could not be read back from the laptop's staged archive ({archive.name})."
        ) from exc
    if digest != expected_sha256:
        raise UploadIntegrityError(
            f"{member} in {archive.name} does not match what the phone sent "
            f"(archive sha256 {digest[:12]}, phone {expected_sha256[:12]})."
        )
    return digest


class VerifiedUpload(FileStorage):
    """A FileStorage whose save() proves the saved copy is the declared bytes.

    webapp/uploads.py saves uploads with file.save(dest). Handing it these
    instead of plain FileStorage objects means the staging path stays the
    one the browser form uses, while every copy made from a phone
    submission is re-read from disk and compared with the phone's own
    SHA-256 before anything is parsed from it. A copy that differs is
    deleted and staging stops with UploadIntegrityError.

    Attributes:
        expected_sha256: The SHA-256 the phone declared (and the server
            already matched on the submission's own copy).
        expected_bytes: The file's size.
        saved_to: Where save() wrote the verified copy, once it has.
        staged_sha256: The digest of that copy, read back from disk.
        staged_verified_at: When it was checked.
    """

    def __init__(self, stream, filename: str, *, expected_sha256: str, expected_bytes: int):
        super().__init__(stream=stream, filename=filename)
        self.expected_sha256 = expected_sha256
        self.expected_bytes = expected_bytes
        self.saved_to: Path | None = None
        self.staged_sha256: str | None = None
        self.staged_verified_at: str | None = None

    def save(self, dst, buffer_size: int = _BLOCK) -> None:  # noqa: D102 - see class docstring
        if not isinstance(dst, (str, os.PathLike)):
            raise TypeError("A verified upload can only be saved to a path.")
        path = Path(dst)
        with open(path, "wb") as out:
            while True:
                piece = self.stream.read(buffer_size)
                if not piece:
                    break
                out.write(piece)
            out.flush()
            os.fsync(out.fileno())
        digest, size = sha256_file(path)
        if digest != self.expected_sha256 or size != self.expected_bytes:
            path.unlink(missing_ok=True)
            raise UploadIntegrityError(
                f"{self.filename}: the copy saved for staging does not match what the phone "
                f"sent ({size} bytes, sha256 {digest[:12]}; expected {self.expected_bytes} "
                f"bytes, sha256 {self.expected_sha256[:12]}). Nothing was staged."
            )
        self.saved_to = path
        self.staged_sha256 = digest
        self.staged_verified_at = now()


def write_manifest(path: Path, manifest: dict) -> None:
    """Writes an upload manifest atomically (temp file, then replace).

    Args:
        path: Where to write it.
        manifest: The manifest dict (see api.py's complete_submission).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(path)
