"""ffmpeg command construction and output parsing, with a fake runner."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from outputs import media

HEADER = """Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'rec.mp4':
  Duration: 01:35:41.90, start: 0.016667, bitrate: 5441 kb/s
  Stream #0:0[0x1](und): Audio: aac (LC) (mp4a / 0x6134706D), 48000 Hz, mono, fltp, 95 kb/s
  Stream #0:1[0x2](und): Video: hevc (Main) (hvc1 / 0x31637668), yuv420p(tv, bt709), 1920x1080, 5319 kb/s, 59.72 fps, 60 tbr, 600 tbn (default)
"""  # noqa: E501

FRAMECRC = """#tb 0: 1/600
#media_type 0: video
0,      59603,      59603,       10,   190146, 0x7f319f87
0,      59613,      59613,       10,     2566, 0xf770cd93, F=0x10
0,      60193,      60193,       10,   192383, 0xef072596
0,      60203,      60203,       10,     3345, 0x024768be, F=0x0
0,      60783,      60783,       10,   194080, 0x49a0e35b, F=0x11
"""


class Runner:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.calls = []
        self.result = subprocess.CompletedProcess([], returncode, stdout, stderr)

    def __call__(self, command, **kwargs):
        self.calls.append(list(command))
        return self.result


@pytest.fixture(autouse=True)
def _fake_ffmpeg(monkeypatch):
    monkeypatch.setattr(media, "ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(media, "_WORKING", {})


def test_parse_header_reads_video_and_audio():
    info = media.parse_header(Path("rec.mp4"), HEADER)
    assert info.duration == pytest.approx(5741.9)
    assert info.resolution == "1920x1080" and info.video_codec == "hevc"
    assert info.fps == 60.0 and info.start_time == pytest.approx(0.016667)
    assert (info.audio_codec, info.audio_rate, info.audio_layout) == ("aac", 48000, "mono")
    with pytest.raises(media.MediaError):
        media.parse_header(Path("x"), "nothing here")


def test_probe_needs_a_file(tmp_path):
    with pytest.raises(media.MediaError):
        media.probe(tmp_path / "missing.mp4")
    path = tmp_path / "rec.mp4"
    path.write_bytes(b"x")
    assert media.probe(path, Runner(stderr=HEADER)).width == 1920


def test_keyframes_are_read_from_packet_flags():
    assert media.parse_keyframes(FRAMECRC) == pytest.approx([59603 / 600, 60193 / 600, 60783 / 600])
    assert media.parse_keyframes("no time base") == []
    assert media.copy_start([1.0, 2.0, 3.0], 2.5) == 2.0
    assert media.copy_start([1.0, 2.0], 2.0) == 2.0
    assert media.copy_start([3.0], 2.0) is None


def test_keyframes_between_seeks_on_the_container_clock():
    info = media.parse_header(Path("rec.mp4"), HEADER)
    runner = Runner(stdout=FRAMECRC)
    keys = media.keyframes_between(Path("rec.mp4"), 99.0, 100.5, info, runner)
    command = runner.calls[0]
    assert command[command.index("-ss") + 1] == f"{99.0 - info.start_time:.6f}"
    assert "framecrc" in command and "copy" in command
    assert keys == pytest.approx([59603 / 600, 60193 / 600])


def test_cut_copy_is_a_stream_copy_from_the_keyframe():
    info = media.parse_header(Path("rec.mp4"), HEADER)
    command = media.cut_copy_command(Path("rec.mp4"), Path("o.ts"), 100.0, 110.0, info)
    assert command[command.index("-c") + 1] == "copy"
    assert float(command[command.index("-ss") + 1]) == pytest.approx(100.0 - 0.016667 + 0.0005)
    assert float(command[command.index("-t") + 1]) == pytest.approx(10.0)
    assert "0:a:0" in command and command[-3:] == ["-f", "mpegts", "o.ts"]


def test_run_checked_raises_with_ffmpegs_message():
    media.run_checked(["ffmpeg"], Runner())
    with pytest.raises(media.MediaError, match="boom"):
        media.run_checked(["ffmpeg"], Runner(1, stderr="boom"))


def test_settings_pick_a_working_encoder():
    runner = Runner()
    settings = media.settings_for("hevc", "mpegts", runner=runner)
    assert settings.encoder == "hevc_qsv" and settings.container == "mpegts"
    media._WORKING.clear()  # the fixture's own dict, restored afterwards
    failing = Runner(returncode=1)
    assert media.settings_for("hevc", "mp4", runner=failing) is None
    assert media.settings_for("vp9", "mp4", runner=runner) is None
    assert media.settings_for("h264", "mp4", runner=Runner()).encoder == "libx264"
    assert "pools=none" in " ".join(media.encoder_args("libx265", "fast", 20))
    with pytest.raises(ValueError):
        media.encoder_args("nope", "fast", 20)


def test_concat_joins_by_stream_copy(tmp_path):
    runner = Runner()
    parts = [tmp_path / "a.ts", tmp_path / "b.ts"]
    media.concat(parts, tmp_path / "out.mp4", "hevc", runner)
    # One packet scan per part for its exact length, then the join itself.
    assert len(runner.calls) == 3 and "framecrc" in runner.calls[0]
    command = runner.calls[-1]
    assert command[command.index("-c") + 1] == "copy"
    assert command[command.index("-tag:v") + 1] == "hvc1"
    assert not (tmp_path / "out.concat.txt").exists()


def test_video_span_counts_the_last_frame():
    # 5 packets of 10 ticks from 59603 to 60783: (60793 - 59603) / 600.
    assert media.parse_video_span(FRAMECRC) == pytest.approx((60793 - 59603) / 600)
    assert media.parse_video_span("#tb 0: 1/600") is None
    assert media.parse_video_span("nothing") is None


def test_concat_states_each_parts_exact_length(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(media, "video_span", lambda path, runner=None: 1.5)
    monkeypatch.setattr(
        media,
        "run_checked",
        lambda command, runner=None: seen.append(
            Path(command[command.index("-i") + 1]).read_text(encoding="utf-8")
        ),
    )
    media.concat([tmp_path / "a.ts"], tmp_path / "o.mp4", "h264")
    assert "duration 1.500000" in seen[0]


def test_decode_errors_reports_ffmpeg_complaints():
    assert media.decode_errors(Path("x"), Runner()) == []
    assert media.decode_errors(Path("x"), Runner(1, stderr="bad frame\n")) == ["bad frame"]
    assert media.decode_errors(Path("x"), Runner(1)) == ["ffmpeg exited with 1"]
    runner = Runner()
    media.decode_errors(Path("x"), runner)
    assert "passthrough" in runner.calls[0]  # no rounding onto a fixed rate
    backwards = "#tb 0: 1/90000\n0, 100, 100, 10, 5, 0x1\n0, 90, 90, 10, 5, 0x2\n"
    assert media.decode_errors(Path("x"), Runner(stdout=backwards)) == [
        "video packet 2: decode timestamp 90 after 100"
    ]
    assert media.decode_errors(Path("x"), Runner(stdout=FRAMECRC)) == []


def test_sha256(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"abc")
    assert media.sha256(path).startswith("ba7816bf")


class _Pipe:
    """A stdin that has been closed by a dead ffmpeg."""

    def write(self, data):
        raise BrokenPipeError("pipe closed")

    def close(self):
        raise OSError("already closed")


class _DeadFfmpeg:
    """An ffmpeg process that complained and exited with an error."""

    def __init__(self, *args, **kwargs):
        self.stdin = _Pipe()
        self.stderr = [b"Unknown encoder 'libx265'\n", b"Conversion failed!\n"]

    def wait(self):
        return 1

    def poll(self):
        return 1


def _encoder(tmp_path):
    settings = media.EncodeSettings("h264", "libx264", ())
    encoder = media.FrameEncoder(tmp_path / "x.mp4", (4, 2), 30.0, settings)
    encoder._reader.join(timeout=5)  # ffmpeg's complaints have been read
    return encoder


def test_an_encoder_that_cannot_start_ffmpeg_says_so(tmp_path, monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("no such file: ffmpeg")

    monkeypatch.setattr(media.subprocess, "Popen", missing)
    with pytest.raises(media.MediaError, match="Could not start ffmpeg: no such file"):
        media.FrameEncoder(tmp_path / "x.mp4", (4, 2), 30.0, media.EncodeSettings("h264", "x", ()))


def test_a_frame_written_to_a_dead_ffmpeg_reports_what_ffmpeg_said(tmp_path, monkeypatch):
    monkeypatch.setattr(media.subprocess, "Popen", _DeadFfmpeg)
    encoder = _encoder(tmp_path)
    with pytest.raises(media.MediaError, match="ffmpeg stopped: Unknown encoder .* Conversion"):
        encoder.write(np.zeros((2, 4, 3), dtype=np.uint8))
    assert encoder.frames == 0


def test_closing_an_encoder_whose_ffmpeg_failed_raises_its_message(tmp_path, monkeypatch):
    monkeypatch.setattr(media.subprocess, "Popen", _DeadFfmpeg)
    encoder = _encoder(tmp_path)
    # The already-closed stdin is not the error; ffmpeg's exit status is.
    with pytest.raises(media.MediaError, match="ffmpeg failed: .*Conversion failed!"):
        encoder.close()


def test_video_span_skips_packets_of_a_stream_with_no_time_base():
    # Stream 1 has no "#tb" line: its ticks cannot be read as seconds.
    unknown = FRAMECRC + "1,          0,          0,     1024,      300, 0x00000000\n"
    assert media.parse_video_span(unknown) == pytest.approx((60793 - 59603) / 600)
