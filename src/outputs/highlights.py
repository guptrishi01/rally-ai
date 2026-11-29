"""Overlay clips and highlight reels from the original recording.

Two products, both drawn only from the app's own tracking:

* `render_clip` - one stretch (or one point) with the overlay, as one MP4.
* `render_reel` - chosen points (longest rallies, break points, or points
  picked by id) cut and joined, each after a short title card. Without an
  overlay, points are **stream-copied** (the camera's own packets; only the
  title cards are encoded, in the source's codec so the reel joins without a
  second encode). With an overlay, each point is encoded with its overlay -
  only those seconds, never the whole match.

Every output gets a manifest (`<name>.json` beside it) stating its
resolution, duration, codec, each segment's requested and actual range and
how it was made, the source video and staged match it came from, and
whether it decoded cleanly afterwards.

Point times are the tracker's (`video_time` on the video's own PTS). A match
imported from a SwingVision export has no such times on the video's clock
and no tracking of the app's own, so it is refused here rather than cut
with another product's data.
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from swingvision_import.records import MatchRecord

from . import match_view, media
from .artifacts import TrackerArtifacts, load_artifacts, work_folder_of
from .config import HighlightConfig, OverlayConfig
from .render import (
    ProgressFn,
    RenderProgress,
    even_size,
    render_overlay_segment,
    render_title_segment,
)
from .timeline import PointMark, Timeline, outcome_text

logger = logging.getLogger(__name__)

MANIFEST_SCHEMA = "rally-ai/render-manifest"
MANIFEST_VERSION = "1.0.0"
SELECTIONS = ("longest", "break_points", "picked")


class HighlightError(ValueError):
    """A reel or clip cannot be made as asked."""


@dataclass(frozen=True)
class Segment:
    """One piece of a reel.

    Attributes:
        kind: "title" or "point".
        point_id: The point it shows (also set for its title card).
        start: First moment wanted, PTS seconds (None for a title).
        end: Last moment wanted.
        lines: A title card's text.
    """

    kind: str
    point_id: str | None
    start: float | None = None
    end: float | None = None
    lines: tuple[str, ...] = ()


@dataclass
class Manifest:
    """What a rendered file is and how it was made.

    Attributes:
        schema: `MANIFEST_SCHEMA`.
        schema_version: `MANIFEST_VERSION`.
        kind: "clip" or "reel".
        output: The video file's name.
        resolution: "WxH" as probed from the output.
        duration_seconds: As probed from the output.
        video_codec: As probed.
        size_bytes: The file's size.
        sha256: Its checksum.
        overlay: Whether the overlay is drawn.
        generated_at: ISO timestamp.
        render_seconds: Wall-clock time the render took.
        source_video: The recording's file name.
        source_video_checksum: Its SHA-256 as the tracker recorded it (not
            recomputed here).
        staged_match: The staged JSON the data came from.
        data_source: Always "rally-ai-tracker".
        clock: "video_pts".
        segments: Per segment: kind, point_id, requested and actual range,
            method ("stream_copy" / "encoded_overlay" / "title_card").
        decode_errors: ffmpeg's complaints decoding the output (empty when
            clean).
        notes: Anything a viewer should know.
    """

    kind: str
    output: str
    overlay: bool
    resolution: str = ""
    duration_seconds: float = 0.0
    video_codec: str = ""
    size_bytes: int = 0
    sha256: str = ""
    generated_at: str = ""
    render_seconds: float = 0.0
    source_video: str = ""
    source_video_checksum: str | None = None
    staged_match: str | None = None
    data_source: str = "rally-ai-tracker"
    clock: str = "video_pts"
    segments: list[dict] = field(default_factory=list)
    decode_errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    schema: str = MANIFEST_SCHEMA
    schema_version: str = MANIFEST_VERSION

    def write(self, path: Path) -> Path:
        """Writes the manifest as JSON.

        Args:
            path: Where.

        Returns:
            The path written.
        """
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path


def require_tracked(record: MatchRecord) -> None:
    """Refuses a match with no tracking of the app's own.

    Args:
        record: The match.

    Raises:
        HighlightError: If it has no tracking block.
    """
    if not record.tracking:
        raise HighlightError(
            "Highlights and overlays use Rally AI's own tracking, and this match was imported "
            "from an export, not tracked from video."
        )


def check_video(record: MatchRecord, info: media.MediaInfo) -> list[str]:
    """Checks a video is the recording the match was tracked from.

    The tracker recorded the file's checksum, size and duration; hashing a
    multi-gigabyte file on every render is too slow, so the size and
    duration are compared instead and the name is noted.

    Args:
        record: The tracked match.
        info: The video's description.

    Returns:
        One sentence per mismatch; empty when it matches.
    """
    video = (record.tracking or {}).get("video") or {}
    problems = []
    if video.get("width") and (video["width"], video["height"]) != (info.width, info.height):
        problems.append(
            f"the video is {info.resolution}, but the match was tracked on "
            f"{video['width']}x{video['height']}"
        )
    duration = video.get("duration")
    if duration and abs(float(duration) - info.duration) > 1.0:
        problems.append(
            f"the video lasts {info.duration:.1f} s, but the tracked recording lasted "
            f"{float(duration):.1f} s"
        )
    return problems


def parse_picks(picks: Sequence[str]) -> tuple[set[str], set[int]]:
    """Reads a list of picked points.

    Args:
        picks: Point ids ("s1g4p3") and/or attempt numbers ("12" or "a12").

    Returns:
        (point ids, attempt numbers).

    Raises:
        HighlightError: If an entry is neither.
    """
    ids, numbers = set(), set()
    for raw in picks:
        text = str(raw).strip()
        if not text:
            continue
        if text.startswith("s") and "g" in text and "p" in text:
            ids.add(text)
        elif text.lstrip("a").isdigit():
            numbers.add(int(text.lstrip("a")))
        else:
            raise HighlightError(f"{text!r} is neither a point id (s1g4p3) nor an attempt number.")
    return ids, numbers


def select_points(
    views: Sequence[match_view.PointView],
    selection: str,
    count: int = 5,
    picks: Sequence[str] = (),
) -> tuple[list[match_view.PointView], list[str]]:
    """Chooses the points for a reel.

    Args:
        views: Every point of the match.
        selection: "longest" (most shots in the deciding rally),
            "break_points" (the receiver one point from the game - only
            where the game's earlier points are all known), or "picked".
        count: How many for "longest".
        picks: Point ids or attempt numbers for "picked".

    Returns:
        (points in play order, notes on what could not be decided).

    Raises:
        HighlightError: For an unknown selection or nothing to show.
    """
    timed = [v for v in views if v.start is not None and v.end is not None]
    notes: list[str] = []
    if selection == "longest":
        ranked = sorted(timed, key=lambda v: (-(v.rally_length or 0), v.start))
        chosen = ranked[: max(1, count)]
    elif selection == "break_points":
        chosen = [v for v in timed if v.score.break_point() is True]
        undecided = sum(1 for v in timed if v.score.break_point() is None)
        if undecided:
            notes.append(
                f"{undecided} point(s) could not be judged for break point: an earlier point in "
                "their game has no winner."
            )
    elif selection == "picked":
        ids, numbers = parse_picks(picks)
        chosen = [v for v in timed if v.point_id in ids or (v.point.source_point_number in numbers)]
        missing = ids - {v.point_id for v in chosen}
        if missing:
            notes.append(f"Not found or not timed: {', '.join(sorted(missing))}.")
    else:
        raise HighlightError(f"Unknown selection {selection!r}; use one of {SELECTIONS}.")
    if not chosen:
        raise HighlightError(f"No points match the selection {selection!r}.")
    chosen.sort(key=lambda v: v.start)
    return chosen, notes


def title_lines(view: match_view.PointView, host: str, guest: str) -> tuple[str, ...]:
    """A point's title card text.

    Args:
        view: The point.
        host: The tracked player's name.
        guest: The opponent's name.

    Returns:
        Heading, then the rally length and outcome - the outcome worded so a
        suggestion or unknown is never stated as fact.
    """
    score = view.score
    heading = f"Set {score.set_number}  Game {score.game_number}  Point {score.point_number}"
    lines = [heading]
    if view.rally_length:
        lines.append(f"Rally of {view.rally_length} shot(s)")
    if score.break_point():
        lines.append("Break point")
    mark = PointMark(view=view, shots=(), suggestion=match_view.suggestion(view.point))
    lines.append(outcome_text(mark, host, guest))
    return tuple(lines)


def plan_reel(
    chosen: Sequence[match_view.PointView],
    record: MatchRecord,
    duration: float,
    config: HighlightConfig | None = None,
) -> list[Segment]:
    """Lays out a reel: a title card then the point, for each chosen point.

    Args:
        chosen: The points, in play order.
        record: The match (for names).
        duration: The video's length, to clamp to.
        config: Padding and title length.

    Returns:
        The segments, in order.
    """
    config = config or HighlightConfig()
    host, guest = match_view.host_name(record), match_view.guest_name(record)
    segments = []
    for view in chosen[: config.max_points]:
        if config.title_seconds > 0:
            segments.append(Segment("title", view.point_id, lines=title_lines(view, host, guest)))
        start = max(0.0, float(view.start) - config.pre_roll_seconds)
        end = min(duration, float(view.end) + config.post_roll_seconds)
        segments.append(Segment("point", view.point_id, start, end))
    return segments


def _artifacts_for(
    record: MatchRecord, start: float, end: float, work_folder: Path | None
) -> TrackerArtifacts | None:
    """The ball path and events around a stretch, when checkpoints exist."""
    folder = work_folder or work_folder_of(record.tracking)
    if folder is None:
        return None
    chunks = ((record.tracking or {}).get("run") or {}).get("chunks")
    return load_artifacts(folder, start - 1.0, end + 1.0, chunks=chunks)


def _finish(
    manifest: Manifest,
    out: Path,
    began: float,
    progress: ProgressFn | None = None,
) -> Manifest:
    """Probes and verifies the output and fills in the manifest."""
    if progress:
        progress(RenderProgress("verifying", message=f"checking {out.name} decodes cleanly"))
    info = media.probe(out)
    manifest.resolution = info.resolution
    manifest.duration_seconds = round(info.duration, 3)
    manifest.video_codec = info.video_codec
    manifest.size_bytes = out.stat().st_size
    manifest.sha256 = media.sha256(out)
    manifest.decode_errors = media.decode_errors(out)[:20]
    manifest.generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest.render_seconds = round(time.monotonic() - began, 1)
    manifest.write(out.with_suffix(".json"))
    if progress:
        progress(
            RenderProgress(
                "done",
                message=f"{out.name}: {manifest.resolution}, {manifest.duration_seconds:.1f} s",
            )
        )
    return manifest


def _base_manifest(record: MatchRecord, video: Path, kind: str, out: Path, overlay: bool):
    """A manifest with the source filled in."""
    tracked = (record.tracking or {}).get("video") or {}
    return Manifest(
        kind=kind,
        output=out.name,
        overlay=overlay,
        source_video=video.name,
        source_video_checksum=tracked.get("checksum"),
        staged_match=record.pending_name,
    )


def render_clip(
    record: MatchRecord,
    video: Path,
    out: Path,
    start: float | None = None,
    end: float | None = None,
    point: str | None = None,
    width: int | None = None,
    work_folder: Path | None = None,
    config: HighlightConfig | None = None,
    overlay_config: OverlayConfig | None = None,
    progress: ProgressFn | None = None,
) -> Manifest:
    """Renders one stretch (or one point) of the recording with the overlay.

    Args:
        record: The tracked match.
        video: Its original recording.
        out: The MP4 to write (H.264, with the source's audio).
        start: First moment, PTS seconds (or give `point`).
        end: End of the stretch.
        point: A point id ("s1g4p3"): its span plus the configured padding.
        width: Output width; the source's when None.
        work_folder: The tracker's work folder, when not the one recorded.
        config: Padding, frame rate and encoder settings.
        overlay_config: Overlay settings.
        progress: Called as the render goes.

    Returns:
        The manifest (also written beside `out`).

    Raises:
        HighlightError: If the match is not tracked, the video does not
            match, or the stretch is not valid.
    """
    began = time.monotonic()
    config = config or HighlightConfig()
    require_tracked(record)
    info = media.probe(video)
    problems = check_video(record, info)
    if problems:
        raise HighlightError("This is not the tracked recording: " + "; ".join(problems) + ".")
    if point is not None:
        view = next((v for v in match_view.build_views(record) if v.point_id == point), None)
        if view is None or view.start is None:
            raise HighlightError(f"No timed point {point!r} in this match.")
        start = max(0.0, view.start - config.pre_roll_seconds)
        end = min(info.duration, view.end + config.post_roll_seconds)
    if start is None or end is None or end <= start:
        raise HighlightError("Give a point, or a start and end with end after start.")
    end = min(end, info.duration)
    artifacts = _artifacts_for(record, start, end, work_folder)
    timeline = Timeline(record, artifacts, overlay_config)  # tracked: checked above
    settings = media.settings_for("h264", "mp4", config.x264_preset, config.x265_preset, config.crf)
    if settings is None:
        raise HighlightError("No working H.264 encoder (libx264) in this ffmpeg.")
    out.parent.mkdir(parents=True, exist_ok=True)
    result = render_overlay_segment(
        video,
        timeline,
        start,
        end,
        out,
        info,
        settings,
        fps=config.output_fps,
        width=width,
        progress=progress,
        audio_bitrate=config.audio_bitrate,
    )
    manifest = _base_manifest(record, video, "clip", out, overlay=True)
    manifest.segments.append(
        {
            "kind": "point" if point else "range",
            "point_id": point,
            "requested_start": start,
            "requested_end": end,
            "actual_start": start,
            "actual_end": start + result.frames / config.output_fps,
            "method": "encoded_overlay",
            "frames": result.frames,
        }
    )
    if artifacts is None:
        manifest.notes.append("No tracker checkpoints: the ball path is not drawn.")
    return _finish(manifest, out, began, progress=progress)


def render_reel(
    record: MatchRecord,
    video: Path,
    out: Path,
    chosen: Sequence[match_view.PointView],
    overlay: bool = False,
    width: int | None = None,
    work_folder: Path | None = None,
    config: HighlightConfig | None = None,
    overlay_config: OverlayConfig | None = None,
    progress: ProgressFn | None = None,
    notes: Sequence[str] = (),
) -> Manifest:
    """Cuts the chosen points into one reel with title cards.

    Args:
        record: The tracked match.
        video: Its original recording.
        out: The MP4 to write.
        chosen: The points (`select_points`).
        overlay: Draw the overlay on every point (encoded); otherwise the
            points are stream-copied and only title cards are encoded.
        width: Output width for an overlay reel; ignored for a copy reel,
            which keeps the source's size (copied packets cannot be scaled).
        work_folder: The tracker's work folder, when not the one recorded.
        config: Padding, titles and encoder settings.
        overlay_config: Overlay settings.
        progress: Called as the render goes.
        notes: Notes from the selection, carried into the manifest.

    Returns:
        The manifest (also written beside `out`).

    Raises:
        HighlightError: If the match is not tracked or the video does not
            match it.
    """
    began = time.monotonic()
    config = config or HighlightConfig()
    require_tracked(record)
    info = media.probe(video)
    problems = check_video(record, info)
    if problems:
        raise HighlightError("This is not the tracked recording: " + "; ".join(problems) + ".")
    segments = plan_reel(chosen, record, info.duration, config)
    manifest = _base_manifest(record, video, "reel", out, overlay)
    manifest.notes.extend(notes)
    if overlay:
        codec = "h264"
        size = even_size(info.width, info.height, width)
    else:
        codec = info.video_codec
        size = (info.width, info.height)
        if width is not None:
            manifest.notes.append(
                "A stream-copied reel keeps the source's size; the requested width was ignored."
            )
    settings = media.settings_for(
        codec, "mpegts", config.x264_preset, config.x265_preset, config.crf
    )
    if settings is None:
        if overlay:
            raise HighlightError("No working H.264 encoder (libx264) in this ffmpeg.")
        segments = [s for s in segments if s.kind != "title"]
        manifest.notes.append(
            f"No working {codec} encoder here, so title cards were left out rather than "
            "re-encoding the copied points."
        )
    workdir = Path(
        tempfile.mkdtemp(prefix="reel_", dir=out.parent if out.parent.exists() else None)
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    parts: list[Path] = []
    try:
        for index, segment in enumerate(segments, start=1):
            part = workdir / f"{index:03d}_{segment.kind}.ts"
            if segment.kind == "title":
                if progress:
                    progress(RenderProgress("title", index, len(segments), message="title card"))
                result = render_title_segment(
                    part,
                    segment.lines,
                    size,
                    config.title_seconds,
                    config.output_fps,
                    settings,
                    info if info.audio_codec else None,
                )
                manifest.segments.append(
                    {
                        "kind": "title",
                        "point_id": segment.point_id,
                        "lines": list(segment.lines),
                        "seconds": result.frames / config.output_fps,
                        "method": "title_card",
                        "encoder": settings.encoder,
                    }
                )
            elif overlay:
                artifacts = _artifacts_for(record, segment.start, segment.end, work_folder)
                timeline = Timeline(record, artifacts, overlay_config)
                result = render_overlay_segment(
                    video,
                    timeline,
                    segment.start,
                    segment.end,
                    part,
                    info,
                    settings,
                    fps=config.output_fps,
                    width=width,
                    progress=progress,
                    segment=(index, len(segments)),
                    audio_bitrate=config.audio_bitrate,
                )
                manifest.segments.append(
                    {
                        "kind": "point",
                        "point_id": segment.point_id,
                        "requested_start": segment.start,
                        "requested_end": segment.end,
                        "actual_start": segment.start,
                        "actual_end": segment.start + result.frames / config.output_fps,
                        "method": "encoded_overlay",
                        "frames": result.frames,
                        "ball_path": artifacts is not None,
                    }
                )
            else:
                if progress:
                    progress(
                        RenderProgress(
                            "copying",
                            index,
                            len(segments),
                            message=f"segment {index}/{len(segments)}: stream copy",
                        )
                    )
                keys = media.keyframes_between(
                    video, max(0.0, segment.start - 6.0), segment.start + 0.01, info
                )
                begin = media.copy_start(keys, segment.start)
                if begin is None:
                    begin = max(0.0, segment.start - 6.0)
                    manifest.notes.append(
                        f"No keyframe found before {segment.point_id}; copied from {begin:.2f} s."
                    )
                media.run_checked(media.cut_copy_command(video, part, begin, segment.end, info))
                manifest.segments.append(
                    {
                        "kind": "point",
                        "point_id": segment.point_id,
                        "requested_start": segment.start,
                        "requested_end": segment.end,
                        "actual_start": begin,
                        "actual_end": segment.end,
                        "method": "stream_copy",
                        "note": (
                            f"starts {segment.start - begin:.2f} s early, at the keyframe "
                            "before the requested moment (copy cannot start between keyframes)"
                        ),
                    }
                )
            parts.append(part)
        if progress:
            progress(RenderProgress("joining", len(segments), len(segments), message="joining"))
        media.concat(parts, out, codec if overlay else info.video_codec)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    return _finish(manifest, out, began, progress=progress)


def list_rendered(folder: Path) -> list[dict]:
    """Lists rendered videos in a folder by their manifests.

    Args:
        folder: Where renders were written.

    Returns:
        One entry per manifest whose video exists, newest first: the
        manifest's fields plus "video" (the file name).
    """
    if not folder.is_dir():
        return []
    entries = []
    for manifest_path in folder.glob("*.json"):
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("schema") != MANIFEST_SCHEMA:
            continue
        video = folder / str(data.get("output", ""))
        if video.is_file():
            entries.append({**data, "video": video.name})
    entries.sort(key=lambda e: e.get("generated_at", ""), reverse=True)
    return entries
