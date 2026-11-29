"""POST /api/setup-check: the pre-match camera check, as a thin JSON route.

Takes one photo or short clip, runs `tracking.setup_check.check_setup` on it
and answers with the verdict, the advice and an annotated preview (inline,
base64 JPEG). The upload is a throwaway: it is written to a temporary folder
under a `secure_filename`d name and deleted when the request ends, so nothing
from a setup check is kept on disk.

Kept in its own Blueprint rather than in `api.py`, which it shares nothing
with: no pipeline, no staged match, no database.
"""

from __future__ import annotations

import base64
import logging
import tempfile
from pathlib import Path

from flask import Blueprint, jsonify, request
from werkzeug.utils import secure_filename

from tracking import setup_check
from tracking.config import TrackerConfig

logger = logging.getLogger(__name__)

ACCEPTED = setup_check.IMAGE_SUFFIXES | setup_check.VIDEO_SUFFIXES


def create_setup_check_blueprint(
    config: setup_check.SetupCheckConfig | None = None,
    tracker: TrackerConfig | None = None,
) -> Blueprint:
    """Builds the setup-check Blueprint.

    Args:
        config: Check settings; defaults to `SetupCheckConfig()`.
        tracker: Tracker settings; defaults to `TrackerConfig()`.

    Returns:
        The Blueprint, to be registered under /api.
    """
    blueprint = Blueprint("setup_check", __name__)
    base = config or setup_check.SetupCheckConfig()

    @blueprint.post("/setup-check")
    def check():
        """Checks one uploaded photo or clip.

        Form fields: `setup_file` (required), `record` (optional, a
        `setup_check.RECORD_MODES` name; used for photos only).
        """
        upload = request.files.get("setup_file")
        if upload is None or not upload.filename:
            return jsonify({"error": "Add a photo or a short clip of the court first."}), 400
        name = secure_filename(upload.filename) or "upload"
        suffix = Path(name).suffix.lower()
        if suffix not in ACCEPTED:
            return (
                jsonify(
                    {
                        "error": (
                            f"'{name}' is not a photo or video this check reads. Use a JPEG or "
                            "PNG photo, or an MP4/MOV clip."
                        )
                    }
                ),
                400,
            )
        try:
            settings = setup_check.with_record_mode(base, request.form.get("record") or None)
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        with tempfile.TemporaryDirectory(prefix="rally-setup-") as folder:
            path = Path(folder) / name
            upload.save(path)
            try:
                result = setup_check.check_setup(path, settings, tracker)
            except setup_check.SetupCheckError as error:
                return jsonify({"error": str(error)}), 422
        body = result.to_dict()
        encoded = result.preview_jpeg()
        body["preview"] = (
            None
            if encoded is None
            else "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")
        )
        logger.info("Setup check on %s: %s", name, "abstained" if not result.ok else result.score)
        return jsonify(body)

    return blueprint
