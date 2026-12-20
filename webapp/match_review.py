"""Footage review routes for a staged, tracked match (experimental).

Thin wrappers, like the rest of the API: `outputs.match_review` builds the
document, and this only finds the staged JSON and the recording.

* `GET /api/pending/<file>/footage-review` - the document the page reads,
  gzipped when the browser accepts it, plus `video_available` and, when the
  recording cannot be played, `video_problem` saying why. The running
  figures and the court map do not need the picture, so they load anyway.
* `GET /api/pending/<file>/footage-review/video` - the recording, streamed
  with HTTP range requests so seeking a 90-minute file does not download it.

Both answer the laptop only, like review itself. A match imported from
SwingVision is refused (409), as the highlight reels refuse it: the page
draws only Rally AI's own tracking. Built documents are kept for the last
two staged files, keyed on the file's time and size, so polling and
re-opening do not re-read a 6 MB staged file each time.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from pathlib import Path

from flask import Blueprint, jsonify, send_file

from outputs import match_review
from outputs.timeline import NotTrackedError
from swingvision_import.review import load_pending

from .companion import laptop_only
from .config import WebAppConfig
from .match_video import VIDEO_TYPES, tracked_video
from .practice_review import _gzipped

logger = logging.getLogger(__name__)

CACHE_SIZE = 2


class UnreadableStagedMatch(Exception):
    """A staged file that is gone, damaged or not a staged match."""


def register_match_review_routes(
    api: Blueprint, webapp_config: WebAppConfig, resolve_pending
) -> None:
    """Adds the match footage-review routes to the API blueprint.

    Args:
        api: The /api blueprint.
        webapp_config: Where media lives.
        resolve_pending: The blueprint's path-traversal-safe pending-file
            resolver (None for a file that is not a staged match).
    """
    cache: OrderedDict = OrderedDict()
    lock = threading.Lock()

    def _record_and_doc(path: Path):
        """(record, document) for a staged file, from the cache when unchanged.

        Raises:
            NotTrackedError: For a SwingVision import.
            UnreadableStagedMatch: For a file that is gone or is not a
                staged match.
        """
        try:
            return _cached(path)
        except NotTrackedError:
            raise
        except (OSError, ValueError) as error:
            logger.warning("Unreadable staged match %s: %s", path.name, error)
            raise UnreadableStagedMatch(
                f"{path.name} could not be read as a staged match."
            ) from error

    def _cached(path: Path):
        """`_record_and_doc` without the error translation."""
        found = path.stat()
        key = (found.st_mtime_ns, found.st_size)
        with lock:
            cached = cache.get(path)
            if cached is not None and cached[0] == key:
                cache.move_to_end(path)
                return cached[1], cached[2]
        record = load_pending(path)
        doc = match_review.review_document(
            record, video_url=f"/api/pending/{path.name}/footage-review/video"
        )
        with lock:
            cache[path] = (key, record, doc)
            cache.move_to_end(path)
            while len(cache) > CACHE_SIZE:
                cache.popitem(last=False)
        return record, doc

    @api.get("/pending/<path:json_filename>/footage-review")
    @laptop_only
    def match_footage_review(json_filename: str):
        path = resolve_pending(json_filename)
        if path is None:
            return jsonify({"error": "Pending match not found."}), 404
        try:
            record, doc = _record_and_doc(path)
        except NotTrackedError as error:
            return jsonify({"error": str(error)}), 409
        except UnreadableStagedMatch as error:
            return jsonify({"error": str(error)}), 422
        video, problem = tracked_video(record, webapp_config.media_dir)
        return _gzipped(
            {
                **doc,
                "json_filename": path.name,
                "video_available": video is not None,
                "video_problem": problem,
            }
        )

    @api.get("/pending/<path:json_filename>/footage-review/video")
    @laptop_only
    def match_footage_review_video(json_filename: str):
        path = resolve_pending(json_filename)
        if path is None:
            return jsonify({"error": "Pending match not found."}), 404
        try:
            record, _doc = _record_and_doc(path)
        except NotTrackedError as error:
            return jsonify({"error": str(error)}), 409
        except UnreadableStagedMatch as error:
            return jsonify({"error": str(error)}), 422
        video, problem = tracked_video(record, webapp_config.media_dir)
        if video is None:
            return jsonify({"error": problem}), 404
        # Absolute: send_file reads a relative path against this package.
        return send_file(
            Path(video).resolve(),
            mimetype=VIDEO_TYPES[video.suffix.lower()],
            conditional=True,
            max_age=0,
        )
