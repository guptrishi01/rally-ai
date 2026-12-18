"""Routes for the two output features: raw data export and highlight reels.

Thin wrappers, like the rest of the API: `outputs.raw_export` builds the
document, `outputs.highlights` renders, and this only finds the match, the
staged JSON and the recording, and hands the result back.

* `GET /api/pending/<file>/export?format=json|csv` - a staged match.
* `GET /api/matches/<id>/export?format=json|csv` - a finalized match,
  joined to its staged JSON where the two agree.
* `GET /api/matches/<id>/highlights` - rendered reels for a match, whether a
  new one can be made (and why not), and the running job.
* `POST /api/matches/<id>/highlights` - start a reel: `{"selection":
  "longest"|"break_points"|"picked", "count", "points", "overlay"}`. Rendering
  runs on a background thread (`webapp.jobs.JobRegistry`); its progress,
  resolution and duration come back through the GET.

Rendered files go to `<media_dir>/<match>/highlights/`, which is gitignored
like the rest of `data/media/` and served by the existing `/media/` route.
Film Review's own clip listing only lists files, so the folder does not show
up there as a clip.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from flask import Blueprint, Response, jsonify, request

from outputs import highlights, match_view, raw_export
from swingvision_import.config import ImportConfig
from swingvision_import.db import get_connection
from swingvision_import.review import find_loaded_pending, load_pending, pending_path_for_match

from .config import WebAppConfig
from .jobs import JobRegistry
from .match_video import media_folder, tracked_video
from .uploads import match_slug

logger = logging.getLogger(__name__)


EXPORT_FORMATS = ("json", "csv")


def _download(document: dict, stem: str, fmt: str) -> Response:
    """The export as a JSON file or a zip of CSV tables."""
    if fmt == "csv":
        body = raw_export.zip_bytes(raw_export.csv_bundle(document))
        return Response(
            body,
            mimetype="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{stem}.export_csv.zip"'},
        )
    return Response(
        json.dumps(document, indent=2, ensure_ascii=False),
        mimetype="application/json",
        headers={"Content-Disposition": f'attachment; filename="{stem}.export.json"'},
    )


def register_output_routes(
    api: Blueprint,
    pipeline: object,
    import_config: ImportConfig,
    webapp_config: WebAppConfig,
    resolve_pending,
) -> None:
    """Adds the export and highlight routes to the API blueprint.

    Args:
        api: The /api blueprint.
        pipeline: The shared `SwingVisionImportPipeline` (re-reads a
            SwingVision import's shots for the export).
        import_config: Where the database and staged JSON are.
        webapp_config: Where media lives.
        resolve_pending: The blueprint's path-traversal-safe pending-file
            resolver.
    """
    jobs = JobRegistry()

    def _format():
        """The requested format, or None for one that is not offered."""
        fmt = request.args.get("format", "json")
        return fmt if fmt in EXPORT_FORMATS else None

    def _bad_format():
        return jsonify({"error": "format must be json or csv."}), 400

    @api.get("/pending/<path:json_filename>/export")
    def export_pending(json_filename: str):
        fmt = _format()
        if fmt is None:
            return _bad_format()
        json_path = resolve_pending(json_filename)
        if json_path is None:
            return jsonify({"error": "Pending match not found."}), 404
        document = raw_export.export_staged(json_path, pipeline)
        return _download(document, json_path.stem, fmt)

    @api.get("/matches/<int:match_id>/export")
    def export_match(match_id: int):
        fmt = _format()
        if fmt is None:
            return _bad_format()
        connection = get_connection(import_config.db_path, import_config.schema_path)
        try:
            try:
                document = raw_export.export_finalized(
                    connection, match_id, import_config.pending_dir, pipeline
                )
            except ValueError:
                return jsonify({"error": "Match not found."}), 404
        finally:
            connection.close()
        return _download(document, f"match_{match_id}", fmt)

    def _match_source(match_id: int):
        """(record, video, highlights folder, reason): what a reel needs."""
        connection = get_connection(import_config.db_path, import_config.schema_path)
        try:
            row = connection.execute(
                "SELECT date, opponent FROM match WHERE match_id = ?", (match_id,)
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            return None, None, None, "Match not found."
        # Found by the row's id (a second match against the same opponent
        # that day is "<date>_<opponent>-2.json"; the name would hand it the
        # first match's record), by name only for a file staged before that.
        record = find_loaded_pending(match_id, import_config.pending_dir)
        if record is None:
            path = pending_path_for_match(match_id, row[0], row[1], import_config.pending_dir)
            if path is None:
                folder = webapp_config.media_dir / match_slug(row[0], row[1]) / "highlights"
                return None, None, folder, "Its staged match (with the tracking) is not on disk."
            record = load_pending(path)
        folder = webapp_config.media_dir / media_folder(record) / "highlights"
        if not record.tracking:
            return (
                record,
                None,
                folder,
                ("Highlights use Rally AI's own tracking; this match was imported from an export."),
            )
        video, reason = tracked_video(record, webapp_config.media_dir)
        return record, video, folder, reason

    def _renders(folder: Path | None) -> list[dict]:
        """Rendered reels with the URL Film Review plays them from."""
        if folder is None:
            return []
        prefix = f"/media/{folder.parent.name}/{folder.name}"
        return [
            {**entry, "url": f"{prefix}/{entry['video']}"}
            for entry in highlights.list_rendered(folder)
        ]

    @api.get("/matches/<int:match_id>/highlights")
    def highlight_status(match_id: int):
        record, video, folder, reason = _match_source(match_id)
        if record is None and folder is None:
            return jsonify({"error": reason}), 404
        return jsonify(
            {
                "renders": _renders(folder),
                "available": reason is None,
                "reason": reason,
                "job": jobs.snapshot(f"highlights-{match_id}"),
            }
        )

    @api.post("/matches/<int:match_id>/highlights")
    def start_highlights(match_id: int):
        record, video, folder, reason = _match_source(match_id)
        if record is None and folder is None:
            return jsonify({"error": reason}), 404
        if reason is not None:
            return jsonify({"error": reason}), 409
        body = request.get_json(force=True, silent=True)
        if body is None:
            body = {}
        if not isinstance(body, dict):
            return jsonify({"error": "The request body must be a JSON object."}), 400
        selection = body.get("selection", "longest")
        count = body.get("count", 5)
        points = body.get("points") or []
        overlay = body.get("overlay", False)
        if not isinstance(selection, str):
            return jsonify({"error": "selection must be text."}), 400
        if not isinstance(count, int) or isinstance(count, bool):
            return jsonify({"error": "count must be a whole number."}), 400
        if not isinstance(points, list) or not all(isinstance(p, str) for p in points):
            return jsonify({"error": "points must be a list of point ids."}), 400
        if not isinstance(overlay, bool):
            return jsonify({"error": "overlay must be true or false."}), 400
        try:
            picks = list(points)
            chosen, notes = highlights.select_points(
                match_view.build_views(record), selection, count, picks
            )
        except (ValueError, TypeError) as error:
            return jsonify({"error": str(error)}), 400
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out = folder / f"{selection}{'_overlay' if overlay else ''}_{stamp}.mp4"
        key = f"highlights-{match_id}"

        def run():
            """Renders the reel, reporting progress to the job registry."""
            return highlights.render_reel(
                record,
                video,
                out,
                chosen,
                overlay=overlay,
                notes=notes,
                progress=lambda p: jobs.update(key, p),
            )

        if not jobs.start(key, run):
            return jsonify({"error": "A reel for this match is already being made."}), 409
        return jsonify({"started": True, "output": out.name, "points": len(chosen)}), 202
