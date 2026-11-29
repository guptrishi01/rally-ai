"""ffmpeg for the renderer: probing, keyframes, stream-copy cuts, encoding, concat.

The rule this module exists to keep: **re-encode only what changed.** A
point with no overlay is cut by stream copy - the original HEVC/H.264
packets, untouched - starting at the keyframe at or before the requested
moment (copy cannot start between keyframes; the actual start is reported,
never hidden). Only frames that carry an overlay, and title cards, are
encoded. Segments are written as MPEG-TS, whose in-band parameter sets let
an encoded segment sit between copied ones, and joined by the concat
demuxer without a second encode. The whole match is never re-encoded.

ffmpeg comes from `swingvision_import.footage.ffmpeg_exe` (imageio-ffmpeg's
bundled binary, or PATH). Every function takes a `runner` so tests can check
command construction without running ffmpeg.
"""

from __future__ import annotations

import hashlib
import logging
import re
import subprocess
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_DURATION = re.compile(r"Duration:\s*(\d+):(\d+):([\d.]+)")
_VIDEO = re.compile(r"Stream #\d+:\d+.*?: Video: (\w+).*?[ ,](\d{2,5})x(\d{2,5})[ ,\[]")
_FPS = re.compile(r"([\d.]+)(k?) tbr")
_AUDIO = re.compile(r"Stream #\d+:\d+.*?: Audio: (\w+).*?(\d+) Hz, ([\w.()]+)")
_START = re.compile(r"start:\s*(-?[\d.]+)")
_TIME_BASE = re.compile(r"#tb 0:\s*(\d+)/(\d+)")

Runner = Callable[..., subprocess.CompletedProcess]


class MediaError(RuntimeError):
    """ffmpeg failed, or a file is not what a step needs."""


def ffmpeg_exe() -> str:
    """Locates ffmpeg (imageio-ffmpeg's bundled binary, else PATH).

    Returns:
        The binary's path.

    Raises:
        MediaError: If no ffmpeg can be found.
    """
    from swingvision_import import footage

    try:
        return footage.ffmpeg_exe()
    except footage.FootageError as error:
        raise MediaError(str(error)) from error


@dataclass(frozen=True)
class MediaInfo:
    """What a step needs to know about a media file.

    Attributes:
        path: The file.
        duration: Seconds.
        width: Pixels.
        height: Pixels.
        video_codec: e.g. "hevc", "h264".
        fps: The stream's nominal rate (tbr).
        start_time: The container's start offset, seconds (ffmpeg adds it
            to `-ss`, so a PTS is converted by subtracting it).
        audio_codec: e.g. "aac", or None when there is no audio.
        audio_rate: Sample rate, Hz.
        audio_layout: "mono" / "stereo" / ...
    """

    path: Path
    duration: float
    width: int
    height: int
    video_codec: str
    fps: float
    start_time: float = 0.0
    audio_codec: str | None = None
    audio_rate: int | None = None
    audio_layout: str | None = None

    @property
    def resolution(self) -> str:
        """ "1920x1080"."""
        return f"{self.width}x{self.height}"


def parse_header(path: Path, header: str) -> MediaInfo:
    """Reads `ffmpeg -i`'s description of a file.

    Args:
        path: The file it describes.
        header: ffmpeg's stderr.

    Returns:
        The file's description.

    Raises:
        MediaError: If no video stream or duration is described.
    """
    video = _VIDEO.search(header)
    duration = _DURATION.search(header)
    if video is None or duration is None:
        raise MediaError(f"{path.name}: no video stream ffmpeg can describe.")
    line = header[video.start() : header.find("\n", video.start())]
    fps = _FPS.search(line)
    audio = _AUDIO.search(header)
    start = _START.search(header)
    hours, minutes, seconds = duration.groups()
    return MediaInfo(
        path=path,
        duration=int(hours) * 3600 + int(minutes) * 60 + float(seconds),
        width=int(video.group(2)),
        height=int(video.group(3)),
        video_codec=video.group(1),
        fps=float(fps.group(1)) * (1000.0 if fps.group(2) else 1.0) if fps else 0.0,
        start_time=float(start.group(1)) if start else 0.0,
        audio_codec=audio.group(1) if audio else None,
        audio_rate=int(audio.group(2)) if audio else None,
        audio_layout=audio.group(3).split("(")[0] if audio else None,
    )


def probe(path: Path | str, runner: Runner = subprocess.run) -> MediaInfo:
    """Describes a media file without decoding it.

    Args:
        path: The file.
        runner: `subprocess.run` or a test double.

    Returns:
        Its description.

    Raises:
        MediaError: If the file is missing or has no video.
    """
    path = Path(path)
    if not path.is_file():
        raise MediaError(f"{path}: no such file.")
    result = runner(
        [ffmpeg_exe(), "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
        errors="replace",
    )
    return parse_header(path, result.stderr)


def parse_keyframes(framecrc: str) -> list[float]:
    """Reads keyframe timestamps from ffmpeg's `framecrc` output.

    A packet line ends with ", F=0x.." when its flags are not exactly
    "keyframe"; bit 0 of those flags is still the keyframe bit.

    Args:
        framecrc: ffmpeg's stdout for `-c copy -f framecrc`.

    Returns:
        Keyframe PTS in seconds, sorted.
    """
    base = _TIME_BASE.search(framecrc)
    if base is None:
        return []
    time_base = Fraction(int(base.group(1)), int(base.group(2)))
    keys = []
    for line in framecrc.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        flags = next((p for p in parts if p.startswith("F=")), None)
        key = flags is None or int(flags[2:], 16) & 1
        if key:
            keys.append(float(int(parts[2]) * time_base))
    return sorted(keys)


def keyframes_between(
    path: Path,
    start: float,
    end: float,
    info: MediaInfo,
    runner: Runner = subprocess.run,
) -> list[float]:
    """Finds the video's keyframes in a stretch, without decoding.

    Args:
        path: The video.
        start: First moment, PTS seconds.
        end: Last moment.
        info: The video's description (for its start offset).
        runner: `subprocess.run` or a test double.

    Returns:
        Keyframe PTS in the stretch (on the video's own clock), sorted.
    """
    seek = max(0.0, start - info.start_time)
    result = runner(
        [
            ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{seek:.6f}",
            "-t",
            f"{max(0.0, end - start):.6f}",
            "-copyts",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-c",
            "copy",
            "-f",
            "framecrc",
            "-",
        ],
        capture_output=True,
        text=True,
        errors="replace",
    )
    return [k for k in parse_keyframes(result.stdout) if k <= end + 1e-6]


def copy_start(keyframes: Sequence[float], wanted: float) -> float | None:
    """The keyframe a stream-copy cut must start from.

    Args:
        keyframes: Keyframe PTS, sorted.
        wanted: The moment the segment should start.

    Returns:
        The latest keyframe at or before `wanted`, or None if none is.
    """
    before = [k for k in keyframes if k <= wanted + 1e-6]
    return before[-1] if before else None


def cut_copy_command(
    video: Path, out: Path, start: float, end: float, info: MediaInfo
) -> list[str]:
    """The ffmpeg command for a stream-copy cut to MPEG-TS.

    Args:
        video: The source.
        out: The .ts to write.
        start: A keyframe's PTS (see `copy_start`).
        end: Where to stop, PTS.
        info: The source's description.

    Returns:
        The command.
    """
    command = [
        ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        # ffmpeg adds the container start offset to -ss; a hair past the
        # keyframe so rounding never lands on the one before it.
        "-ss",
        f"{max(0.0, start - info.start_time + 0.0005):.6f}",
        "-i",
        str(video),
        "-t",
        f"{end - start:.6f}",
        "-map",
        "0:v:0",
    ]
    if info.audio_codec:
        command += ["-map", "0:a:0"]
    command += ["-c", "copy", "-f", "mpegts", str(out)]
    return command


def run_checked(command: Sequence[str], runner: Runner = subprocess.run) -> None:
    """Runs an ffmpeg command, raising on failure.

    Args:
        command: The command.
        runner: `subprocess.run` or a test double.

    Raises:
        MediaError: If ffmpeg exits non-zero.
    """
    result = runner(list(command), capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        raise MediaError(f"ffmpeg failed: {(result.stderr or '').strip()[-400:]}")


@dataclass(frozen=True)
class EncodeSettings:
    """How frames are encoded.

    Attributes:
        codec: "h264" or "hevc".
        encoder: The ffmpeg encoder ("libx264", "libx265", "hevc_qsv").
        args: Its arguments.
        container: "mp4" for a standalone file, "mpegts" for a segment.
    """

    codec: str
    encoder: str
    args: tuple[str, ...]
    container: str = "mp4"


def encoder_args(encoder: str, preset: str, crf: int, segment: bool = False) -> tuple[str, ...]:
    """Arguments for one of the supported encoders.

    Args:
        encoder: "libx264", "libx265" or "hevc_qsv".
        preset: The x264/x265 preset.
        crf: Quality factor.
        segment: Whether the output is a segment to be joined to others.
            Segments get no B-frames, so every frame's decode time equals
            its presentation time: with B-frames the first decode time of
            one segment falls before the last of the one before it, and
            the joined file's timestamps go backwards at each join
            (measured: "non monotonically increasing dts" on every join).

    Returns:
        The arguments after `-c:v <encoder>`.
    """
    no_b = ("-bf", "0") if segment else ()
    if encoder == "libx264":
        return ("-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", *no_b)
    if encoder == "libx265":
        # A thread pool made the bundled x265 several times slower on a
        # loaded 8-core machine (80 s vs 14 s for 120 1080p frames).
        params = "log-level=error:pools=none" + (":bframes=0" if segment else "")
        return ("-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", "-x265-params", params)
    if encoder == "hevc_qsv":
        return ("-global_quality", str(crf), "-pix_fmt", "nv12", *no_b)
    raise ValueError(f"Unsupported encoder {encoder!r}.")


_WORKING: dict[str, bool] = {}


def encoder_works(encoder: str, runner: Runner = subprocess.run) -> bool:
    """Whether an encoder actually runs here (a hardware one may not).

    Args:
        encoder: The ffmpeg encoder.
        runner: `subprocess.run` or a test double.

    Returns:
        True when a 16-frame test encode succeeds. Cached per process.
    """
    if encoder in _WORKING:
        return _WORKING[encoder]
    command = [
        ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=640x360:r=30:d=0.5",
        "-frames:v",
        "16",
        "-c:v",
        encoder,
        *encoder_args(encoder, "ultrafast", 30),
        "-f",
        "null",
        "-",
    ]
    try:
        ok = runner(command, capture_output=True, text=True, errors="replace").returncode == 0
    except OSError:
        ok = False
    _WORKING[encoder] = ok
    return ok


def settings_for(
    codec: str,
    container: str,
    preset_264: str = "veryfast",
    preset_265: str = "veryfast",
    crf: int = 22,
    runner: Runner = subprocess.run,
) -> EncodeSettings | None:
    """Encode settings for a codec, using an encoder that works here.

    Args:
        codec: "h264" or "hevc".
        container: "mp4" or "mpegts".
        preset_264: libx264 preset.
        preset_265: libx265 preset.
        crf: Quality factor.
        runner: `subprocess.run` or a test double.

    Returns:
        The settings, or None when no encoder for the codec works.
    """
    if codec == "h264":
        candidates = [("libx264", preset_264)]
    elif codec == "hevc":
        candidates = [("hevc_qsv", preset_265), ("libx265", preset_265)]
    else:
        return None
    for encoder, preset in candidates:
        if encoder_works(encoder, runner):
            args = encoder_args(encoder, preset, crf, segment=container == "mpegts")
            return EncodeSettings(codec, encoder, args, container)
    return None


class FrameEncoder:
    """Encodes RGB frames piped one at a time, with optional source audio.

    Frames are written as they come and never held: a segment of any
    length costs one frame of memory here.

    Attributes:
        out: The file being written.
        frames: Frames written so far.
    """

    def __init__(
        self,
        out: Path,
        size: tuple[int, int],
        fps: float,
        settings: EncodeSettings,
        audio: tuple[Path, float, float, MediaInfo] | None = None,
        silent_audio: MediaInfo | None = None,
        duration: float | None = None,
        audio_bitrate: str = "128k",
    ) -> None:
        """Starts ffmpeg.

        Args:
            out: Where to write.
            size: (width, height) of the frames.
            fps: Constant output rate.
            settings: Encoder and container.
            audio: (source, start PTS, end PTS, source info) to take audio
                from, or None.
            silent_audio: Write a silent track matching this file's audio
                (for title cards between segments that have audio).
            duration: Output length, seconds (bounds the audio).
            audio_bitrate: AAC bitrate.

        Raises:
            MediaError: If ffmpeg cannot be started.
        """
        self.out = out
        self.frames = 0
        width, height = size
        command = [
            ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps}",
            "-i",
            "-",
        ]
        audio_info = None
        if audio is not None and audio[3].audio_codec:
            source, start, end, audio_info = audio
            command += [
                "-ss",
                f"{max(0.0, start - audio_info.start_time):.6f}",
                "-t",
                f"{end - start:.6f}",
                "-i",
                str(source),
            ]
        elif silent_audio is not None and silent_audio.audio_codec:
            audio_info = silent_audio
            layout = silent_audio.audio_layout or "mono"
            command += [
                "-f",
                "lavfi",
                "-i",
                f"anullsrc=r={silent_audio.audio_rate or 48000}:cl={layout}",
            ]
        command += ["-map", "0:v:0"]
        if audio_info is not None:
            command += [
                "-map",
                "1:a:0",
                "-c:a",
                "aac",
                "-b:a",
                audio_bitrate,
                "-ar",
                str(audio_info.audio_rate or 48000),
                "-ac",
                "1" if (audio_info.audio_layout or "mono") == "mono" else "2",
            ]
        command += ["-c:v", settings.encoder, *settings.args, "-r", f"{fps}"]
        if duration is not None:
            command += ["-t", f"{duration:.6f}"]
        if settings.container == "mp4":
            tag = "hvc1" if settings.codec == "hevc" else "avc1"
            command += ["-tag:v", tag, "-movflags", "+faststart", "-f", "mp4"]
        else:
            command += ["-f", "mpegts"]
        command.append(str(out))
        self.command = command
        try:
            self._process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
            )
        except OSError as error:
            raise MediaError(f"Could not start ffmpeg: {error}") from error
        self._errors: list[str] = []
        self._reader = threading.Thread(target=self._drain, daemon=True)
        self._reader.start()
        self._size = size

    def _drain(self) -> None:
        """Keeps ffmpeg's stderr from filling and stalling the pipe."""
        for raw in self._process.stderr:
            self._errors.append(raw.decode("utf-8", errors="replace").strip())
            del self._errors[:-20]

    def write(self, frame: np.ndarray) -> None:
        """Encodes one frame.

        Args:
            frame: (H, W, 3) uint8 RGB, of the size given at start.

        Raises:
            MediaError: If the frame has the wrong size or ffmpeg died.
        """
        height, width = frame.shape[:2]
        if (width, height) != self._size:
            raise MediaError(
                f"Frame is {width}x{height}, expected {self._size[0]}x{self._size[1]}."
            )
        try:
            self._process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        except (BrokenPipeError, OSError) as error:
            raise MediaError(f"ffmpeg stopped: {' | '.join(self._errors[-3:])}") from error
        self.frames += 1

    def close(self) -> None:
        """Finishes the file.

        Raises:
            MediaError: If ffmpeg exits with an error.
        """
        try:
            self._process.stdin.close()
        except OSError:
            pass
        code = self._process.wait()
        self._reader.join(timeout=5)
        if code != 0:
            raise MediaError(f"ffmpeg failed: {' | '.join(self._errors[-3:])}")

    def abort(self) -> None:
        """Stops ffmpeg without finishing the file."""
        if self._process.poll() is None:
            self._process.kill()
            self._process.wait()


def concat_command(parts: Sequence[Path], list_file: Path, out: Path, codec: str) -> list[str]:
    """The ffmpeg command joining MPEG-TS segments into one MP4 by stream copy.

    Args:
        parts: The segments, in order.
        list_file: Where the concat list is (written by `concat`).
        out: The MP4 to write.
        codec: "hevc" or "h264", for the sample-entry tag.

    Returns:
        The command.
    """
    return [
        ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-map",
        "0",
        "-c",
        "copy",
        "-tag:v",
        "hvc1" if codec == "hevc" else "avc1",
        "-movflags",
        "+faststart",
        str(out),
    ]


def parse_video_span(framecrc: str) -> float | None:
    """How long a file's video runs on the file's own timeline.

    From the file's earliest packet in any stream (where a concat demuxer
    starts it) to the end of its last video frame. MPEG-TS segments start
    their audio before their video (AAC priming: 21 ms measured), so the
    video's own first-to-last span is too short by that much, and the next
    segment's first frame would land on this one's last.

    Args:
        framecrc: ffmpeg's stdout for `-map 0 -c copy -f framecrc`.

    Returns:
        Seconds, or None when there are no video packets.
    """
    bases = {
        int(m.group(1)): Fraction(int(m.group(2)), int(m.group(3)))
        for m in re.finditer(r"#tb (\d+):\s*(\d+)/(\d+)", framecrc)
    }
    kinds = dict(
        (int(m.group(1)), m.group(2)) for m in re.finditer(r"#media_type (\d+):\s*(\w+)", framecrc)
    )
    starts, video_ends = [], []
    for line in framecrc.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        stream = int(parts[0])
        base = bases.get(stream)
        if base is None:
            continue
        pts, duration = int(parts[2]), int(parts[3])
        starts.append(pts * base)
        if kinds.get(stream, "video") == "video":
            video_ends.append((pts + duration) * base)
    if not video_ends:
        return None
    return float(max(video_ends) - min(starts))


def video_span(path: Path, runner: Runner = subprocess.run) -> float | None:
    """How long a file's video runs, read from its packets without decoding.

    Args:
        path: The file.
        runner: `subprocess.run` or a test double.

    Returns:
        Seconds from the file's earliest packet to its last video frame's
        end, or None when it has no video packets.
    """
    result = runner(
        [
            ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-map",
            "0",
            "-c",
            "copy",
            "-f",
            "framecrc",
            "-",
        ],
        capture_output=True,
        text=True,
        errors="replace",
    )
    return parse_video_span(result.stdout)


def concat(parts: Sequence[Path], out: Path, codec: str, runner: Runner = subprocess.run) -> None:
    """Joins segments into one MP4 without re-encoding.

    Each part's exact video length is given to the concat demuxer: left to
    itself it measures an MPEG-TS file from its first to its last
    timestamp, one frame short, and every join then repeats a timestamp
    (measured on a synthetic reel: "non monotonically increasing dts" once
    per join).

    Args:
        parts: MPEG-TS segments, in order, all one codec and size.
        out: The MP4 to write.
        codec: Their video codec.
        runner: `subprocess.run` or a test double.

    Raises:
        MediaError: If ffmpeg fails.
    """
    list_file = out.with_suffix(".concat.txt")
    lines = []
    for part in parts:
        escaped = str(Path(part).resolve()).replace("\\", "/").replace("'", r"'\''")
        lines.append(f"file '{escaped}'")
        span = video_span(Path(part), runner)
        if span is not None:
            lines.append(f"duration {span:.6f}")
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        run_checked(concat_command(parts, list_file, out, codec), runner)
    finally:
        list_file.unlink(missing_ok=True)


def decode_errors(path: Path, runner: Runner = subprocess.run) -> list[str]:
    """Checks a file two ways: every frame decodes, and timestamps only go forward.

    The decode keeps each frame's own timestamp and time base
    (`-fps_mode passthrough -enc_time_base:v demux`): otherwise the null
    muxer rounds frames onto a coarser clock and reports "non monotonically
    increasing dts" for a file whose packets are in perfect order (measured:
    5 such reports on a stream-copied reel with 0 of 5,979 packets out of
    order; 2 on a synthetic reel with 0 of 83, gone with the file's own time
    base). Packet order is then checked directly.

    Args:
        path: The file.
        runner: `subprocess.run` or a test double.

    Returns:
        ffmpeg's error lines and any backwards video timestamp; empty when
        the file is clean.
    """
    result = runner(
        [
            ffmpeg_exe(),
            "-hide_banner",
            "-v",
            "error",
            "-i",
            str(path),
            "-fps_mode",
            "passthrough",
            "-enc_time_base:v",
            "demux",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        errors="replace",
    )
    lines = [line for line in (result.stderr or "").splitlines() if line.strip()]
    if result.returncode != 0 and not lines:
        lines = [f"ffmpeg exited with {result.returncode}"]
    packets = runner(
        [
            ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-c",
            "copy",
            "-f",
            "framecrc",
            "-",
        ],
        capture_output=True,
        text=True,
        errors="replace",
    )
    previous = None
    for number, line in enumerate(
        (row for row in (packets.stdout or "").splitlines() if row[:1].isdigit()), start=1
    ):
        dts = int(line.split(",")[1])
        if previous is not None and dts <= previous:
            lines.append(f"video packet {number}: decode timestamp {dts} after {previous}")
        previous = dts
    return lines


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    """A file's SHA-256, read in chunks.

    Args:
        path: The file.
        chunk: Bytes per read.

    Returns:
        Hex digest.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()
