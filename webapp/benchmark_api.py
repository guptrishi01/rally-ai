"""/api routes for the benchmark labelling tool and event corrections in review.

Thin wrappers, like the rest of `webapp/api.py`:

* `/api/label/...` - the labelling tool (`frontend/src/label/LabelTool.tsx`):
  start a match's label file (`tracking.benchmark.sample_match`), read the
  samples with the tracker's prefill, save ball and window labels, step
  through frames decoded from the video by timestamp, and score the
  tracker against what is labelled so far. A match's label file is bound
  to its recording's SHA-256 (`benchmark.open_labels`): another
  recording's file of the same staged name is never opened or written.
  The TrackNet CSV (a training format) is served only for a recording the
  split manifest holds in train or val. A *blind* label file (made by
  `scripts/ball_label_task.py`) is served with no prefill and no strata,
  and its scoring route is refused - it is scored offline afterwards.
* `/api/pending/<file>/shots/<point>` - event corrections from the review
  modal (`swingvision_import.corrections`). Every correction is also
  written into the match's label file as benchmark labels.

Frames are decoded on demand, a short window at a time, and kept as JPEGs
in a small in-process cache so stepping frame by frame is quick. Label
files live outside the repository (`tracking.benchmark.BenchmarkConfig.labels_dir`).
"""

from __future__ import annotations

import getpass
import logging
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from flask import Blueprint, Response, jsonify, request

from swingvision_import import corrections
from swingvision_import.pipeline import SwingVisionImportPipeline
from swingvision_import.review import ReviewClosedError, load_pending

logger = logging.getLogger(__name__)

# (video, start, end, width) -> frames with `.pts` and `.image` (RGB uint8).
FrameReader = Callable[[Path, float, float, int | None], Iterable]


def _default_reader(video: Path, start: float, end: float, width: int | None):
    """Decodes frames with the tracker's own PTS-exact reader."""
    from tracking import video as video_stage

    return video_stage.iter_frames(video, start=start, end=end, width=width)


def _encode_jpeg(image) -> bytes:
    """One RGB frame as JPEG bytes."""
    import cv2

    ok, buffer = cv2.imencode(
        ".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85]
    )
    if not ok:  # pragma: no cover - cv2 encodes any uint8 image
        raise ValueError("Could not encode the frame.")
    return buffer.tobytes()


@dataclass
class _Window:
    """Decoded frames of one short stretch: (pts, jpeg, width, height)."""

    video: Path
    width: int | None
    frames: list[tuple[float, bytes, int, int]]

    def covers(self, video: Path, width: int | None, t: float) -> bool:
        """Whether this window holds the frame shown at moment t."""
        return (
            self.video == video
            and self.width == width
            and bool(self.frames)
            and self.frames[0][0] - 1e-4 <= t <= self.frames[-1][0] + 1e-4
        )


class FrameCache:
    """Frames decoded a short window at a time, kept as JPEGs, least recent dropped.

    Args:
        reader: Decodes frames; the tracker's PTS reader by default.
        half_window: Seconds decoded either side of a requested moment.
        max_windows: Windows kept.
    """

    def __init__(
        self,
        reader: FrameReader | None = None,
        half_window: float = 0.6,
        max_windows: int = 6,
    ) -> None:
        self._reader = reader or _default_reader
        self._half = half_window
        self._max = max_windows
        self._windows: OrderedDict[int, _Window] = OrderedDict()
        self._next = 0
        self._lock = threading.Lock()

    def _decode(self, video: Path, t: float, width: int | None) -> _Window:
        """Decodes the window around t and caches it."""
        frames = []
        for frame in self._reader(video, max(0.0, t - self._half), t + self._half, width):
            height, frame_width = frame.image.shape[:2]
            frames.append((float(frame.pts), _encode_jpeg(frame.image), frame_width, height))
        window = _Window(video, width, frames)
        self._windows[self._next] = window
        self._next += 1
        while len(self._windows) > self._max:
            self._windows.popitem(last=False)
        return window

    def _find(self, video: Path, width: int | None, t: float) -> _Window:
        """A cached window covering t, or a freshly decoded one."""
        for key, window in self._windows.items():
            if window.covers(video, width, t):
                self._windows.move_to_end(key)
                return window
        return self._decode(video, t, width)

    def frame(
        self, video: Path, t: float, step: int = 0, width: int | None = None
    ) -> tuple[float, bytes, int, int]:
        """The frame shown at t, moved `step` frames on (negative: back).

        Args:
            video: The recording.
            t: The moment, PTS seconds.
            step: Frames to move from the frame shown at t.
            width: Decode at this width (full size when None).

        Returns:
            (its pts, JPEG bytes, image width, image height).

        Raises:
            LookupError: When there is no frame there (before the start,
                after the end, or an undecodable stretch).
        """
        with self._lock:
            window = self._find(video, width, float(t))
            times = [f[0] for f in window.frames]
            index = next((i for i, p in enumerate(times) if p >= t - 1e-4), None)
            if index is None:
                raise LookupError(f"No frame at {t:.3f}s.")
            wanted = index + int(step)
            if 0 <= wanted < len(times):
                return window.frames[wanted]
            # Past this window's edge: decode a window around where the frame
            # should be, then count on from the edge frame, found there by
            # its own timestamp (never by an assumed frame rate).
            edge = len(times) - 1 if wanted >= len(times) else 0
            spacing = (times[-1] - times[0]) / max(1, len(times) - 1) or 1 / 30
            estimate = max(0.0, times[edge] + (wanted - edge) * spacing)
            fresh = self._decode(video, estimate, width)
            if not fresh.frames:
                # Nothing decodes beyond this edge (the video's end): stay on it.
                return window.frames[edge]
            fresh_times = [f[0] for f in fresh.frames]
            anchor = next(
                (i for i, p in enumerate(fresh_times) if abs(p - times[edge]) < 1e-4), None
            )
            if anchor is not None and 0 <= anchor + wanted - edge < len(fresh_times):
                return fresh.frames[anchor + wanted - edge]
            # Beyond the video's start or end: the nearest frame there is.
            return min(fresh.frames, key=lambda f: abs(f[0] - estimate))


class _Views:
    """The tracker view of the last match opened, rebuilt when its file changes."""

    def __init__(self) -> None:
        self._key = None
        self._view = None
        self._lock = threading.Lock()

    def get(self, json_path: Path, record, build):
        """The view for a staged file, built once per file version."""
        key = (str(json_path), json_path.stat().st_mtime_ns)
        with self._lock:
            if self._key != key:
                self._view = build(record)
                self._key = key
            return self._view


def create_benchmark_blueprint(
    pipeline: SwingVisionImportPipeline,
    resolve_pending: Callable[[str], Path | None],
    benchmark_config,
    frame_reader: FrameReader | None = None,
    view_builder: Callable | None = None,
) -> Blueprint:
    """Builds the labelling and correction routes.

    Args:
        pipeline: The shared import pipeline (for corrections).
        resolve_pending: Pending file name -> its path inside the pending
            folder, or None (the same path-traversal guard as /pending).
        benchmark_config: `tracking.benchmark.BenchmarkConfig`.
        frame_reader: Decodes frames; tests inject one so no video is read.
        view_builder: record -> `TrackerView`; `benchmark.tracker_view` by
            default. Tests inject one.

    Returns:
        The Blueprint, for registering under /api.
    """
    from tracking import benchmark, benchmark_eval

    api = Blueprint("benchmark_api", __name__)
    frames = FrameCache(frame_reader)
    views = _Views()
    build = view_builder or benchmark.tracker_view
    file_lock = threading.Lock()

    def _who(body: dict) -> str:
        """Who made a label or correction: the request's name, else the OS user."""
        name = str(body.get("by") or "").strip()
        if name:
            return name[:80]
        try:
            return getpass.getuser()
        except Exception:  # noqa: BLE001 - no user name available is not fatal
            return "reviewer"

    def _open(json_filename: str):
        """(path, record) for a tracked staged match, or an error response."""
        json_path = resolve_pending(json_filename)
        if json_path is None:
            return None, None, (jsonify({"error": "Pending match not found."}), 404)
        record = load_pending(json_path)
        if not record.tracking or record.tracking.get("shots") is None:
            return (
                None,
                None,
                (
                    jsonify({"error": "Only a match tracked from video can be labelled."}),
                    400,
                ),
            )
        return json_path, record, None

    def _video(record) -> dict:
        """Where the recording is and whether it can be read."""
        video = (record.tracking or {}).get("video") or {}
        path = Path(video.get("path") or "")
        available = bool(video.get("path")) and path.is_file()
        return {
            "available": available or frame_reader is not None,
            "name": video.get("name"),
            "width": video.get("width"),
            "height": video.get("height"),
            "fps": video.get("nominal_fps"),
            "reason": None
            if available or frame_reader is not None
            else "The recording named in this match is not on disk, so frames cannot be shown.",
        }

    def _state(record, view, data, note: str | None = None) -> dict:
        """Everything the labelling tool shows for a match.

        A blind label file (`tracking.ball_task`) sends no tracker answer
        and no stratum, so nothing on the page can anchor the labeller.
        `recording_note` says when the file could not be confirmed to be
        about this match's recording (`benchmark.check_label_file_for`).
        """
        blind = bool(data.get("blind"))
        labelled_ball = {b["sample"]: b for b in data["ball"]}
        windows = {w["sample"]: w for w in data["windows"]}
        samples = []
        for sample in data["samples"]:
            entry = dict(sample)
            if blind:
                entry["stratum"] = {}
                entry["prefill"] = (
                    {"ball": None}
                    if sample["kind"] == "ball_frame"
                    else {"events": [], "point": None}
                )
            else:
                entry["prefill"] = benchmark.prefill(view, sample)
            if sample["kind"] == "ball_frame":
                entry["label"] = labelled_ball.get(sample["id"])
            else:
                entry["label"] = None
                if sample["id"] in windows:
                    entry["label"] = {
                        "window": windows[sample["id"]],
                        "events": [e for e in data["events"] if e.get("sample") == sample["id"]],
                        "point": next(
                            (p for p in data["points"] if p.get("sample") == sample["id"]), None
                        ),
                    }
            samples.append(entry)
        return {
            "exists": True,
            "match": data["match"],
            "split": data["split"],
            "created": data["created"],
            "updated": data["updated"],
            "label_file": str(benchmark.label_path(benchmark_config, record)),
            "recording_note": note,
            "progress": benchmark.progress(data),
            "blind": blind,
            "strata": {} if blind else data["sampling"]["strata"],
            "samples": samples,
            "video": _video(record),
            "host_name": view.host,
            "guest_name": view.guest,
            "fps": view.fps,
            "strokes": list(benchmark.STROKES),
        }

    def _load_or_none(record):
        """The match's label file (or None), refused if it labels another recording."""
        return _load_with_note(record)[0]

    def _load_with_note(record):
        """(label file or None, note) - `benchmark.open_labels`, bound to the recording."""
        _, data, note = benchmark.open_labels(benchmark_config, record)
        return data, note

    @api.get("/label")
    def label_matches():
        """Lists tracked staged matches and how far each one's labelling has got."""
        pending_dir = pipeline.config.pending_dir
        found = []
        for json_path in sorted(pending_dir.glob("*.json")) if pending_dir.is_dir() else []:
            try:
                record = load_pending(json_path)
            except (OSError, ValueError):
                continue
            if not record.tracking or record.tracking.get("shots") is None:
                continue
            try:
                data = _load_or_none(record)
            except benchmark.LabelFileError:
                data = None
            found.append(
                {
                    "json_filename": json_path.name,
                    "date": record.date,
                    "opponent": record.opponent,
                    "started": data is not None,
                    "split": None if data is None else data["split"],
                    "progress": None if data is None else benchmark.progress(data),
                }
            )
        return jsonify(found)

    @api.get("/label/<path:json_filename>")
    def label_state(json_filename: str):
        json_path, record, error = _open(json_filename)
        if error:
            return error
        try:
            data, note = _load_with_note(record)
        except benchmark.LabelFileError as exc:
            return jsonify({"error": str(exc)}), 409
        if data is None or not data["samples"]:
            return jsonify(
                {
                    "exists": data is not None,
                    "samples": [],
                    "video": _video(record),
                    "label_file": str(benchmark.label_path(benchmark_config, record)),
                }
            )
        view = views.get(json_path, record, build)
        return jsonify(_state(record, view, data, note))

    @api.post("/label/<path:json_filename>/start")
    def label_start(json_filename: str):
        body = request.get_json(force=True, silent=True)
        if body is None:
            body = {}
        if not isinstance(body, dict):
            return jsonify({"error": "The request body must be a JSON object."}), 400
        json_path, record, error = _open(json_filename)
        if error:
            return error
        view = views.get(json_path, record, build)
        with file_lock:
            try:
                data, note = _load_with_note(record)
                if data is None or not data["samples"]:
                    requested = body.get("split")
                    if requested not in (None, "test") and (
                        benchmark.lookup_split(benchmark_config, record) is None
                    ):
                        # Joining train or val is a deliberate act, never a
                        # dropdown: an unregistered match is recorded as test.
                        raise benchmark.LabelFileError(
                            f"This recording is not registered, and the labelling tool records "
                            f"a new match only as test. To use it for {requested}, register "
                            "it deliberately first: python scripts/register_split.py <video> "
                            f"--split {requested} --name <label> --labels-dir <folder>."
                        )
                    split = benchmark.assign_split(benchmark_config, record, requested)
                    samples = benchmark.sample_match(view, benchmark_config)
                    fresh = benchmark.new_label_file(
                        record, view, samples, split=split, config=benchmark_config
                    )
                    if data is not None:  # keep labels corrections already wrote
                        fresh["events"] = data["events"]
                    data = fresh
                    benchmark.merge_correction_labels(data, record)
                    benchmark.save_labels(benchmark.label_path(benchmark_config, record), data)
            except benchmark.LabelFileError as exc:
                return jsonify({"error": str(exc)}), 400
        return jsonify(_state(record, view, data, note))

    @api.get("/label/<path:json_filename>/frame")
    def label_frame(json_filename: str):
        json_path, record, error = _open(json_filename)
        if error:
            return error
        video = Path(((record.tracking or {}).get("video") or {}).get("path") or "")
        if frame_reader is None and not video.is_file():
            return jsonify({"error": _video(record)["reason"]}), 404
        try:
            t = float(request.args.get("t", ""))
            step = int(request.args.get("step", "0"))
            width = request.args.get("width")
            width = int(width) if width else None
        except ValueError:
            return jsonify({"error": "t must be seconds; step and width whole numbers."}), 400
        try:
            pts, jpeg, image_width, image_height = frames.frame(video, t, step, width)
        except LookupError as exc:
            return jsonify({"error": str(exc)}), 404
        except Exception as exc:  # noqa: BLE001 - a decode failure is reported, not raised
            logger.warning("Frame decode failed at %.3fs: %s", t, exc)
            return jsonify({"error": f"Could not decode the frame: {exc}"}), 502
        view = views.get(json_path, record, build)
        exact = view.frame_of(pts)
        index = exact if exact is not None else int(round((pts - view.start_time) * view.fps))
        source = view.image_size
        response = Response(jpeg, mimetype="image/jpeg")
        response.headers.update(
            {
                "X-Frame-Pts": f"{pts:.6f}",
                "X-Frame-Index": str(index),
                "X-Frame-Index-Exact": "1" if exact is not None else "0",
                "X-Image-Width": str(image_width),
                "X-Image-Height": str(image_height),
                "X-Source-Width": str(source[0]),
                "X-Source-Height": str(source[1]),
                "Cache-Control": "private, max-age=3600",
            }
        )
        return response

    def _save(record, change):
        """Applies a change to the label file under the lock and saves it."""
        with file_lock:
            data = _load_or_none(record)
            if data is None:
                raise benchmark.LabelFileError("Start labelling this match first.")
            result = change(data)
            benchmark.save_labels(benchmark.label_path(benchmark_config, record), data)
        return data, result

    @api.post("/label/<path:json_filename>/ball")
    def label_ball(json_filename: str):
        body = request.get_json(force=True, silent=True)
        if body is None:
            body = {}
        if not isinstance(body, dict):
            return jsonify({"error": "The request body must be a JSON object."}), 400
        json_path, record, error = _open(json_filename)
        if error:
            return error
        view = views.get(json_path, record, build)
        try:
            data, label = _save(
                record,
                lambda data: benchmark.set_ball_label(
                    data,
                    view,
                    str(body.get("sample")),
                    visibility=body.get("visibility"),
                    x=body.get("x"),
                    y=body.get("y"),
                    pts=body.get("pts"),
                    frame=body.get("frame"),
                    uncertain=bool(body.get("uncertain")),
                    by=_who(body),
                    visibility_tier=body.get("visibility_tier"),
                ),
            )
        except (benchmark.LabelFileError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"label": label, "progress": benchmark.progress(data)})

    @api.post("/label/<path:json_filename>/window")
    def label_window(json_filename: str):
        body = request.get_json(force=True, silent=True)
        if body is None:
            body = {}
        if not isinstance(body, dict):
            return jsonify({"error": "The request body must be a JSON object."}), 400
        json_path, record, error = _open(json_filename)
        if error:
            return error
        view = views.get(json_path, record, build)
        try:
            data, saved = _save(
                record,
                lambda data: benchmark.set_window_labels(
                    data,
                    view,
                    str(body.get("sample")),
                    events=body.get("events") or [],
                    point=body.get("point"),
                    complete=bool(body.get("complete")),
                    by=_who(body),
                ),
            )
        except (benchmark.LabelFileError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({**saved, "progress": benchmark.progress(data)})

    @api.get("/label/<path:json_filename>/report")
    def label_report(json_filename: str):
        json_path, record, error = _open(json_filename)
        if error:
            return error
        try:
            data = _load_or_none(record)
        except benchmark.LabelFileError as exc:
            return jsonify({"error": str(exc)}), 409
        if data is None:
            return jsonify({"error": "Nothing is labelled for this match yet."}), 404
        if data.get("blind"):
            return (
                jsonify(
                    {
                        "error": "This is a blind labelling task: it is scored afterwards "
                        "(scripts/ball_label_task.py score), so no score can steer the "
                        "labelling."
                    }
                ),
                409,
            )
        view = views.get(json_path, record, build)
        report = benchmark_eval.score(data, view, tolerance_s=benchmark_config.event_tolerance_s)
        return jsonify({"lines": report.lines(), "report": report.to_dict()})

    @api.get("/label/<path:json_filename>/tracknet.csv")
    def label_tracknet(json_filename: str):
        _, record, error = _open(json_filename)
        if error:
            return error
        try:
            data = _load_or_none(record)
        except benchmark.LabelFileError as exc:
            return jsonify({"error": str(exc)}), 409
        if data is None:
            return jsonify({"error": "Nothing is labelled for this match yet."}), 404
        # TrackNet's CSV is a training format: like the dataset exporter, it is
        # given only for a recording the split manifest - read by the label
        # file's own SHA-256 - holds in train or val. Test labels never leave.
        try:
            if data["split"] == "test":
                raise benchmark.LabelFileError(
                    "These are test-split labels (a held-out benchmark); they are not exported "
                    "in a training format."
                )
            benchmark.check_label_file_split(benchmark_config, data, data["split"])
        except benchmark.LabelFileError as exc:
            return jsonify({"error": str(exc)}), 409
        return Response(benchmark.tracknet_csv(data), mimetype="text/csv")

    def _point_view(record, number: int) -> dict:
        """A point's shots as corrected, its fields and its correction history."""
        point = corrections.find_point(record, number)
        names = record.tracking.get("settings") or {}
        return {
            "source_point_number": number,
            "point_won": point.point_won,
            "point_end_type": point.point_end_type,
            "is_serving": point.is_serving,
            "first_serve_in": point.first_serve_in,
            "second_serve_in": point.second_serve_in,
            "net_approach": point.net_approach,
            "needs_review": point.needs_review,
            "confirmed_by": point.confirmed_by,
            "players": [names.get("host_name"), names.get("guest_name")],
            "strokes": list(corrections.VALID_STROKES),
            "results": list(corrections.VALID_RESULTS),
            "shot_types": list(corrections.VALID_SHOT_TYPES),
            "shots": [s.to_dict() for s in corrections.current_shots(record.tracking, number)],
            "history": corrections.history(record.tracking, number),
            "video": _video(record),
        }

    @api.get("/pending/<path:json_filename>/shots/<int:point_number>")
    def point_shots(json_filename: str, point_number: int):
        _, record, error = _open(json_filename)
        if error:
            return error
        try:
            return jsonify(_point_view(record, point_number))
        except corrections.CorrectionError as exc:
            return jsonify({"error": str(exc)}), 404

    @api.post("/pending/<path:json_filename>/shots/<int:point_number>")
    def correct_point_shots(json_filename: str, point_number: int):
        body = request.get_json(force=True, silent=True)
        if body is None:
            body = {}
        if not isinstance(body, dict):
            return jsonify({"error": "The request body must be a JSON object."}), 400
        json_path, record, error = _open(json_filename)
        if error:
            return error
        operations = body.get("operations")
        if not isinstance(operations, list):
            return jsonify({"error": "Send the corrections as a list called operations."}), 400
        try:
            result = pipeline.correct_shots(
                json_path,
                point_number,
                operations,
                by=_who(body),
                reason=(str(body["reason"])[:500] if body.get("reason") else None),
            )
        except ReviewClosedError as exc:
            return jsonify({"error": str(exc)}), 409
        except corrections.CorrectionError as exc:
            return jsonify({"error": str(exc)}), 400
        record = load_pending(json_path)
        labels_written = None
        label_note = None
        try:
            with file_lock:
                # Bound to the recording: another recording's file of the
                # same staged name is refused, never written into.
                path, data, unverified = benchmark.open_labels(benchmark_config, record)
                if unverified:
                    label_note = unverified
                if data is None:
                    split = benchmark.assign_split(benchmark_config, record)
                    data = benchmark.new_label_file(
                        record, _names_view(record), [], split=split, config=benchmark_config
                    )
                labels_written = benchmark.merge_correction_labels(data, record)
                benchmark.save_labels(path, data)
        except (benchmark.LabelFileError, OSError) as exc:
            # The correction itself is saved; only the benchmark copy failed.
            label_note = f"The correction is saved, but its benchmark labels were not: {exc}"
            logger.warning(label_note)
        view = _point_view(record, point_number)
        view.update(
            winner_basis=result.winner_basis,
            notes=result.notes + ([label_note] if label_note else []),
            benchmark_labels=labels_written,
        )
        return jsonify(view)

    def _names_view(record):
        """A view with only the players' names, enough to start an empty label file."""
        names = record.tracking.get("settings") or {}
        return benchmark.TrackerView(
            rows=[], host=names.get("host_name", ""), guest=names.get("guest_name", "")
        )

    return api
