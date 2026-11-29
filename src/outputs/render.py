"""Rendering an overlay segment: decode, draw at each frame's own PTS, encode.

**Sync.** The recording is variable-frame-rate (phones drop frames), so the
output is paced, not counted: output frame k is shown at
`start + k / fps`, and it carries the source frame *on screen* at that moment
- the latest one whose presentation timestamp is at or before it (`paced`).
The overlay for that output frame is drawn from `timeline.state(frame.pts)`,
the source frame's own timestamp, so what is drawn always belongs to the
pixels it is drawn on; a dropped source frame is held, exactly as a player
would hold it, and never invented. The audio is cut from the same PTS range.

**Memory.** Frames stream from one ffmpeg decoder into one encoder; at most
the current frame, the next one and the composed copy are alive at once.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2

from .media import EncodeSettings, FrameEncoder, MediaInfo
from .overlay import compose, title_card
from .timeline import Timeline

logger = logging.getLogger(__name__)


@dataclass
class RenderProgress:
    """How far a render has got.

    Attributes:
        stage: "planning", "copying", "rendering", "title", "joining",
            "verifying" or "done".
        segment: 1-based segment being worked on.
        segments: How many there are.
        frames_done: Frames encoded in this segment so far.
        frames_total: Frames this segment will have (0 for a copy).
        message: One line for a person.
    """

    stage: str
    segment: int = 0
    segments: int = 0
    frames_done: int = 0
    frames_total: int = 0
    message: str = ""


ProgressFn = Callable[[RenderProgress], None]


@dataclass(frozen=True)
class SegmentResult:
    """One rendered segment.

    Attributes:
        path: The file written.
        start: First moment covered, PTS seconds (None for a title card).
        end: Last moment.
        frames: Frames encoded (0 for a copy).
        seconds: Wall-clock seconds the render took.
    """

    path: Path
    start: float | None
    end: float | None
    frames: int
    seconds: float


def output_ticks(start: float, end: float, fps: float) -> list[float]:
    """The moments a constant-rate output shows, from `start` up to `end`.

    Args:
        start: First moment, seconds.
        end: End of the stretch (exclusive).
        fps: Output rate.

    Returns:
        start + k / fps for k = 0 .. round((end - start) * fps) - 1;
        at least one tick.

    Raises:
        ValueError: If the stretch is empty or the rate not positive.
    """
    if fps <= 0:
        raise ValueError("fps must be positive.")
    if end <= start:
        raise ValueError("end must be after start.")
    count = max(1, round((end - start) * fps))
    return [start + k / fps for k in range(count)]


def paced(frames: Iterable, ticks: Sequence[float]) -> Iterator[tuple[float, object]]:
    """Pairs each output tick with the source frame on screen at that moment.

    Lazy: frames are pulled only as the ticks pass them, so a stream of any
    length is walked with one frame of lookahead.

    Args:
        frames: Source frames with a `.pts`, in display order.
        ticks: Output moments, ascending.

    Yields:
        (tick, frame): the latest frame whose pts is at or before the tick
        (the first frame for ticks before it - the stretch is decoded from
        a little before its start, so this only happens at the very
        beginning of a file).
    """
    iterator = iter(frames)
    current = next(iterator, None)
    if current is None:
        return
    upcoming = next(iterator, None)
    for tick in ticks:
        while upcoming is not None and upcoming.pts <= tick + 1e-6:
            current, upcoming = upcoming, next(iterator, None)
        yield tick, current


def _default_frames(video: Path, start: float, end: float) -> Iterator:
    """Decodes a stretch with the tracker's PTS-exact frame reader."""
    from tracking.video import iter_frames

    return iter_frames(video, start=start, end=end)


def even_size(width: int, height: int, target_width: int | None) -> tuple[int, int]:
    """An output size with even dimensions (yuv420p needs them).

    Args:
        width: Source width.
        height: Source height.
        target_width: Wanted width, or None to keep the source's.

    Returns:
        (width, height), both even.
    """
    if target_width is None or target_width >= width:
        return width - width % 2, height - height % 2
    scaled = round(height * target_width / width)
    return target_width - target_width % 2, scaled - scaled % 2


def render_overlay_segment(
    video: Path,
    timeline: Timeline,
    start: float,
    end: float,
    out: Path,
    info: MediaInfo,
    settings: EncodeSettings,
    fps: float = 60.0,
    width: int | None = None,
    progress: ProgressFn | None = None,
    segment: tuple[int, int] = (1, 1),
    frame_source: Callable[[Path, float, float], Iterable] | None = None,
    encoder_factory: Callable[..., object] | None = None,
    audio_bitrate: str = "128k",
) -> SegmentResult:
    """Renders one stretch of the video with the overlay drawn on it.

    Args:
        video: The original recording.
        timeline: The match's overlay timeline.
        start: First moment, PTS seconds.
        end: End of the stretch, PTS seconds.
        out: The file to write (.mp4 or .ts, per `settings.container`).
        info: The recording's description.
        settings: Encoder and container.
        fps: Output rate.
        width: Output width; the source's when None.
        progress: Called as frames are encoded.
        segment: (index, count) for progress reports.
        frame_source: (video, start, end) -> frames with `.pts` and
            `.image`; the tracker's decoder when omitted. Tests inject
            synthetic frames.
        encoder_factory: Builds the encoder (`FrameEncoder`'s signature);
            tests inject a recorder.
        audio_bitrate: AAC bitrate.

    Returns:
        What was written.
    """
    began = time.monotonic()
    ticks = output_ticks(start, end, fps)
    size = even_size(info.width, info.height, width)
    factory = encoder_factory or FrameEncoder
    encoder = factory(
        out,
        size,
        fps,
        settings,
        audio=(video, start, end, info),
        duration=len(ticks) / fps,
        audio_bitrate=audio_bitrate,
    )
    source = frame_source or _default_frames
    # Decode from a little before the start so the first tick has the frame
    # on screen at that moment, not the next one.
    frames = source(video, max(0.0, start - 0.25), end + 0.05)
    composed = None
    composed_for = None
    written = 0
    try:
        for _tick, frame in paced(frames, ticks):
            if frame is not composed_for:
                image = compose(frame.image, timeline.state(frame.pts), timeline)
                if image.shape[1] != size[0] or image.shape[0] != size[1]:
                    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                composed, composed_for = image, frame
            encoder.write(composed)
            written += 1
            if progress is not None and (written % 30 == 0 or written == len(ticks)):
                progress(
                    RenderProgress(
                        "rendering",
                        segment[0],
                        segment[1],
                        written,
                        len(ticks),
                        f"segment {segment[0]}/{segment[1]}: frame {written}/{len(ticks)}",
                    )
                )
        if written == 0:
            raise ValueError(f"No video frames between {start:.2f}s and {end:.2f}s.")
        encoder.close()
    except BaseException:
        abort = getattr(encoder, "abort", None)
        if abort is not None:
            abort()
        raise
    finally:
        close = getattr(frames, "close", None)
        if close is not None:
            close()
    return SegmentResult(out, start, end, written, time.monotonic() - began)


def render_title_segment(
    out: Path,
    lines: Sequence[str],
    size: tuple[int, int],
    seconds: float,
    fps: float,
    settings: EncodeSettings,
    audio_like: MediaInfo | None,
    encoder_factory: Callable[..., object] | None = None,
) -> SegmentResult:
    """Renders a still title card as a short segment.

    Args:
        out: The file to write.
        lines: The card's text.
        size: (width, height).
        seconds: How long it stays.
        fps: Output rate.
        settings: Encoder and container.
        audio_like: When given, a silent track matching its audio is added
            so the card concatenates with segments that have sound.
        encoder_factory: Builds the encoder; tests inject a recorder.

    Returns:
        What was written.
    """
    began = time.monotonic()
    frames = max(1, round(seconds * fps))
    image = title_card(size, lines)
    factory = encoder_factory or FrameEncoder
    encoder = factory(out, size, fps, settings, silent_audio=audio_like, duration=frames / fps)
    try:
        for _ in range(frames):
            encoder.write(image)
        encoder.close()
    except BaseException:
        abort = getattr(encoder, "abort", None)
        if abort is not None:
            abort()
        raise
    return SegmentResult(out, None, None, frames, time.monotonic() - began)
