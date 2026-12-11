"""Finds the recording a tracked match was made from, for Film Review.

A tracked match reaches the app three ways, and its video ends up in two
kinds of place:

* the phone's video-only upload and the dashboard's "No export - track the
  video" form save it under `data/media/<date>_<opponent>/` - a folder every
  match against that opponent that day shares, while the staged file of a
  second such match is "<date>_<opponent>_2.json";
* `scripts/track_match.py` leaves it wherever it was recorded or copied.

Either way the staged record's `tracking.video` names the exact file the
tracker read. That - and only that - is what Film Review plays and highlight
reels cut from. Nothing here takes a path from a request: the only paths
looked at are the one the staged record names and the record's own media
folder, and only a file with a video extension is ever returned, so a record
naming anything else cannot turn a route into a file reader.
"""

from __future__ import annotations

from pathlib import Path

from werkzeug.utils import secure_filename

from swingvision_import.records import MatchRecord
from swingvision_import.review import slugify_filename

from .uploads import match_slug

VIDEO_TYPES: dict[str, str] = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
}
"""The only file types the tracked-video route will serve, with their MIME types."""

NO_VIDEO_UPLOADED = "No video was uploaded with this match."


def media_folder(record: MatchRecord) -> str:
    """The media subdirectory a staged match's footage lives in.

    Keyed on the staged file's stem, so a second match against the same
    opponent on the same day ("..._2.json") keeps its own footage. For the
    first match the stem equals the old "<date>_<opponent>" name, so
    footage uploaded before this rule is still found.

    Args:
        record: The staged record.

    Returns:
        The folder name under media_dir.
    """
    if record.pending_name:
        return slugify_filename(Path(record.pending_name).stem)
    return match_slug(record.date, record.opponent)


def is_video(path: Path) -> bool:
    """Whether a path has one of the video extensions this app serves.

    Args:
        path: Any path.

    Returns:
        True for .mp4/.m4v/.mov/.mkv/.webm/.avi, in any letter case.
    """
    return path.suffix.lower() in VIDEO_TYPES


def tracked_video(record: MatchRecord, media_dir: Path) -> tuple[Path | None, str | None]:
    """The recording a tracked match was made from, or why it cannot be played.

    Looks first at the absolute path the tracker recorded, then - by the
    recorded file name, sanitized as uploads are - in the record's own media
    folder only (so a video copied back there by hand is found, but another
    match's video in a shared folder never is). A relative recorded path is
    not used: it would resolve against wherever the server was started.

    Args:
        record: A staged record with a `tracking` block.
        media_dir: The app's media root.

    Returns:
        (the video file, None) when found, else (None, a sentence saying why
        that names the file but not the folder it was recorded in).
    """
    video = (record.tracking or {}).get("video") or {}
    recorded = str(video.get("path") or "")
    name = str(video.get("name") or Path(recorded).name)
    if not name:
        return None, "The tracking record names no video file, so there is nothing to play."
    if not is_video(Path(name)):
        return None, f"The tracked recording ({name}) is not a video file, so it is not played."
    folder = media_folder(record)
    candidates = [Path(recorded)] if recorded and Path(recorded).is_absolute() else []
    # Base names only: a recorded name with separators in it cannot climb
    # out of the match's own folder.
    names = dict.fromkeys((Path(name).name, secure_filename(name)))
    candidates += [media_dir / folder / n for n in names if n]
    for candidate in candidates:
        if is_video(candidate) and candidate.is_file():
            return candidate, None
    return None, (
        f"The recording this match was tracked from ({name}) is not on disk any more: not "
        f"where it was tracked from, nor in data/media/{folder}/. Put it back in either "
        "place to watch it here."
    )
