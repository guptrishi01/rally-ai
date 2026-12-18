"""Saves uploaded files to disk with sanitized, non-traversable paths.

werkzeug's secure_filename strips path separators, ".." segments, and
non-ASCII-unsafe characters from user-supplied filenames before anything
touches the filesystem - a hostile upload filename (e.g. containing "../")
can't escape uploads_dir/media_dir.

Also the home of the export/footage pairing rule for a multi-part match
(a recording cut and resumed): each SwingVision export is matched to the
video of the same stem, so "set2.xlsx" and "set2.mp4" travel together and
the parts reach ingest_multi_part in the order their filenames imply -
not the order the browser happened to hand them over in.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from swingvision_import.review import slugify_filename

_DIGITS = re.compile(r"([0-9]+)")
# Letters and digits of any script: a name written wholly in Japanese,
# Cyrillic, ... must still pair ("セット一.xlsx" with "セット一.MOV").
_UNSAFE = re.compile(r"[^\w.-]")
_NON_ALNUM = re.compile(r"[\W_]+")


def part_key(filename: str) -> str:
    """Reduces an uploaded filename to the token that pairs it with others.

    The sanitized stem, lowercased, with every run of anything but a letter
    or digit made one "_": "Set 2.xlsx", "set-2.MP4" and "set.2.mov" all
    reduce to "set_2" and so belong to the same part. Sanitizing is
    secure_filename's, step for step, except that letters and digits of
    every script are kept (accents are still folded: "café" is "cafe"):
    the key only pairs files and never names one on disk, and dropping
    every non-ASCII letter made "セット一.xlsx" and "セット二.xlsx" both
    "xlsx". Extension and case
    are dropped because the two files come off different devices (the
    SwingVision app and a phone's camera roll) and rarely agree on either.
    The browser's preview (frontend/src/partKey.ts) applies the same rule;
    both are tested against tests/webapp/part_key_cases.json.

    Args:
        filename: The client-supplied filename.

    Returns:
        The pairing key, or "" if nothing survived sanitizing.
    """
    text = unicodedata.normalize("NFKD", filename or "")
    text = "".join(c for c in text if not unicodedata.category(c).startswith("M"))
    text = "_".join(text.replace("/", " ").replace("\\", " ").split())
    text = _UNSAFE.sub("", text).strip("._")
    dot = text.rfind(".")
    stem = text[:dot] if dot > 0 else text
    return _NON_ALNUM.sub("_", stem.lower()).strip("_")


def _natural_key(key: str) -> tuple[object, ...]:
    """Sort key that orders embedded numbers numerically.

    Plain lexicographic order puts "part10" before "part2", which would
    hand ingest_multi_part the parts out of play order - the one thing it
    can't recover from on its own.

    Args:
        key: A pairing key from part_key.

    Returns:
        A tuple of alternating text/number segments, safe to sort.
    """
    return tuple(
        int(part) if part.isascii() and part.isdigit() else part for part in _DIGITS.split(key)
    )


@dataclass(frozen=True)
class MatchPart:
    """One export and the footage that belongs with it.

    Attributes:
        index: 1-based position in play order.
        key: The shared pairing key (see part_key).
        xlsx: The SwingVision export for this part.
        videos: Footage whose filename stem matches this part's export.
    """

    index: int
    key: str
    xlsx: FileStorage
    videos: list[FileStorage]


@dataclass(frozen=True)
class UploadPairing:
    """The result of pairing a submission's exports with its footage.

    Attributes:
        parts: Every export, in play order, with its matched footage.
        unpaired_videos: Footage that matched no export's filename.
        notes: Human-readable, informational only - never blocks an
            import, same as MatchRecord.import_notes.
    """

    parts: list[MatchPart]
    unpaired_videos: list[FileStorage]
    notes: list[str]

    @property
    def is_multi_part(self) -> bool:
        """Whether this submission is an interrupted, multi-file recording."""
        return len(self.parts) > 1


def pair_uploads(
    xlsx_files: list[FileStorage], video_files: list[FileStorage]
) -> UploadPairing:
    """Pairs each export with the footage sharing its filename, in play order.

    A single export is the trivial case: it is the whole match, so every
    uploaded clip belongs to it and filenames are not required to agree.
    With two or more exports the filename *is* the ordering and the link
    to footage, so anything that doesn't line up gets reported back.

    Args:
        xlsx_files: The uploaded SwingVision exports (at least one).
        video_files: The uploaded footage; may be empty (video is optional).

    Returns:
        The pairing, including notes about anything that didn't match.
    """
    ordered = sorted(xlsx_files, key=lambda f: _natural_key(part_key(f.filename or "")))
    notes: list[str] = []

    if len(ordered) < 2:
        parts = [
            MatchPart(index=1, key=part_key(f.filename or ""), xlsx=f, videos=list(video_files))
            for f in ordered
        ]
        return UploadPairing(parts=parts, unpaired_videos=[], notes=notes)

    by_key: dict[str, list[FileStorage]] = {}
    for video in video_files:
        by_key.setdefault(part_key(video.filename or ""), []).append(video)

    parts: list[MatchPart] = []
    for index, xlsx in enumerate(ordered, start=1):
        key = part_key(xlsx.filename or "")
        parts.append(MatchPart(index=index, key=key, xlsx=xlsx, videos=by_key.pop(key, [])))

    unpaired = [video for videos in by_key.values() for video in videos]

    notes.append(
        "Part order read from filenames: "
        + ", ".join(f"{part.index}. {part.xlsx.filename}" for part in parts)
    )
    if video_files:
        missing = [part for part in parts if not part.videos]
        if missing:
            notes.append(
                "No footage matched these exports by filename: "
                + ", ".join(part.xlsx.filename or "(unnamed)" for part in missing)
            )
        if unpaired:
            notes.append(
                "These clips matched no export filename and were kept unpaired: "
                + ", ".join(video.filename or "(unnamed)" for video in unpaired)
            )
        if not missing and not unpaired:
            notes.append(
                f"Every part's export and footage matched by filename ({len(parts)} parts)."
            )

    return UploadPairing(parts=parts, unpaired_videos=unpaired, notes=notes)


def upload_filename(name: str | None, fallback: str = "upload") -> str:
    """An uploaded file's name made safe for disk, keeping its extension.

    werkzeug's secure_filename drops every non-ASCII character, so a name
    whose stem is all non-ASCII ("練習.mov") came out as "mov": no
    extension, so Film Review (which lists videos by extension) did not
    show the video, and an export was not recognisably an .xlsx. Such a
    file is named ``<fallback>.<extension>`` instead. A name with nothing
    usable and no extension is still "" (the caller's own rule applies).

    Args:
        name: The filename the browser sent.
        fallback: The stem to use when sanitizing loses the extension.

    Returns:
        A name secure_filename leaves unchanged, or "".
    """
    cleaned = secure_filename(name or "")
    suffix = Path(name or "").suffix
    extension = re.sub(r"[^A-Za-z0-9]", "", suffix[1:])
    if extension and not cleaned.lower().endswith(f".{extension.lower()}"):
        return secure_filename(f"{fallback}.{extension}")
    return cleaned


def match_slug(date: str, opponent: str) -> str:
    """Builds the same filesystem-safe match identifier the savers below use.

    Public (not just an internal helper) since api.py's Film Review media
    lookup needs to reconstruct the same per-match subdirectory name that
    save_uploaded_videos originally saved into, from just a match's
    date/opponent.

    Args:
        date: The match date.
        opponent: The opponent's name.

    Returns:
        A filesystem-safe "<date>_<slugified opponent>" identifier.
    """
    # Both parts slugified: the date arrives as free text from a form, and a
    # "../" in it must never steer a file out of uploads_dir or media_dir.
    return f"{slugify_filename(date)}_{slugify_filename(opponent)}"


def save_uploaded_xlsx(
    file: FileStorage, *, date: str, opponent: str, uploads_dir: Path, prefix: str = ""
) -> Path:
    """Saves an uploaded SwingVision export to uploads_dir.

    Args:
        file: The uploaded .xlsx file.
        date: The match date, used to namespace the saved filename.
        opponent: The opponent's name, used to namespace the saved filename.
        uploads_dir: Directory to save into; created if it doesn't exist.
        prefix: Optional sanitized prefix for the saved name ("part02__"),
            for exports of one match whose names sanitize alike.

    Returns:
        Path to the saved file, safe to pass to SwingVisionParser.parse.
    """
    uploads_dir.mkdir(parents=True, exist_ok=True)
    filename = upload_filename(file.filename, fallback="export") or "match.xlsx"
    dest = uploads_dir / f"{match_slug(date, opponent)}_{prefix}{filename}"
    file.save(dest)
    return dest


def save_uploaded_videos(
    files: list[FileStorage],
    *,
    date: str,
    opponent: str,
    media_dir: Path,
    prefix: str = "",
    folder: str | None = None,
) -> list[Path]:
    """Saves uploaded match video into a per-match subdirectory of media_dir.

    Args:
        files: Uploaded video files (may be empty - video is optional).
        date: The match date, used to namespace the per-match subdirectory.
        opponent: The opponent's name, used to namespace the subdirectory.
        media_dir: Base directory for all matches' video; created if it
            doesn't exist.
        prefix: Optional sanitized prefix prepended to each saved filename
            (see save_paired_videos). Empty by default, so a single-part
            match keeps the exact filename the user uploaded.
        folder: The per-match subdirectory to use instead of
            "<date>_<opponent>" - the staged file's stem, so two matches
            on the same day against the same opponent keep their footage
            apart. Sanitized here.

    Returns:
        Paths to every file actually saved (skips empty file inputs).
    """
    match_dir = media_dir / (
        slugify_filename(folder) if folder else match_slug(date, opponent)
    )
    saved: list[Path] = []
    for file in files:
        if not file or not file.filename:
            continue
        filename = upload_filename(file.filename, fallback="video")
        if not filename:
            continue
        match_dir.mkdir(parents=True, exist_ok=True)
        dest = match_dir / f"{prefix}{filename}"
        file.save(dest)
        saved.append(dest)
    return saved


def save_paired_videos(
    pairing: UploadPairing,
    *,
    date: str,
    opponent: str,
    media_dir: Path,
    folder: str | None = None,
) -> list[Path]:
    """Saves a pairing's footage so its filenames carry the part order.

    A multi-part match's clips are saved as "partNN__<original name>", and
    anything that matched no export as "unpaired__<original name>". Film
    Review lists a match's media with a plain sorted() over the directory,
    so encoding the order into the name is what makes clips play back in
    the order they were recorded - and "p" sorting before "u" keeps the
    unpaired stragglers at the end rather than interleaved.

    A single-part match is written exactly as before, with no prefix:
    there is only one part, so there is no order to encode and no reason
    to rename the user's file.

    Args:
        pairing: The result of pair_uploads.
        date: The match date, used to namespace the per-match subdirectory.
        opponent: The opponent's name, used to namespace the subdirectory.
        media_dir: Base directory for all matches' video.
        folder: See save_uploaded_videos.

    Returns:
        Paths to every file actually saved.
    """
    saved: list[Path] = []
    for part in pairing.parts:
        prefix = f"part{part.index:02d}__" if pairing.is_multi_part else ""
        saved.extend(
            save_uploaded_videos(
                part.videos,
                date=date,
                opponent=opponent,
                media_dir=media_dir,
                prefix=prefix,
                folder=folder,
            )
        )
    saved.extend(
        save_uploaded_videos(
            pairing.unpaired_videos,
            date=date,
            opponent=opponent,
            media_dir=media_dir,
            prefix="unpaired__",
            folder=folder,
        )
    )
    return saved
