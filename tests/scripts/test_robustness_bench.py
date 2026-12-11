"""Tests for the robustness bench CLI: windows, clips that keep the clock, commands, report."""

from __future__ import annotations

import argparse
import json
import subprocess

import pytest

from scripts import robustness_bench as bench
from swingvision_import import footage
from tracking import perturb, video


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    """Four seconds of 30fps 320x180 picture with a tone, like a tiny recording."""
    path = tmp_path_factory.mktemp("bench") / "source.mp4"
    subprocess.run(
        [
            footage.ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=320x180:rate=30:duration=4",
            "-f", "lavfi", "-i", "sine=frequency=800:duration=4",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
        ],  # fmt: skip
        check=True,
        capture_output=True,
    )
    return path


def test_a_window_is_name_equals_start_colon_end():
    window = bench.parse_window("A=5258:5298")
    assert window == bench.Window("A", 5258.0, 5298.0) and window.duration == 40.0
    for bad in ("A=10:5", "=1:2", "A=x:2", "A B=1:2"):
        with pytest.raises(argparse.ArgumentTypeError):
            bench.parse_window(bad)


def test_variants_are_chosen_by_name_in_the_standard_order():
    assert [p.name for p in bench.chosen_variants(None)] == list(perturb.STANDARD_VARIANTS)
    assert [p.name for p in bench.chosen_variants("all")] == list(perturb.STANDARD_VARIANTS)
    assert [p.name for p in bench.chosen_variants("night, original,clay")] == ["night", "clay"]
    with pytest.raises(SystemExit, match="unknown"):
        bench.chosen_variants("night,psychedelic")


def test_frame_timing_variants_are_ffmpeg_filters_that_keep_the_clock(tmp_path):
    window = bench.Window("A", 100.0, 140.0)
    drops = bench.ffmpeg_only_command(
        "ffmpeg", tmp_path / "s.mp4", window, perturb.STANDARD_VARIANTS["drops"], 60.0, tmp_path
    )
    joined = " ".join(drops)
    assert "select='not(between(n," in joined and "passthrough" in joined
    assert drops[drops.index("-output_ts_offset") + 1] == "100.000000"
    small = bench.ffmpeg_only_command(
        "ffmpeg", tmp_path / "s.mp4", window, perturb.STANDARD_VARIANTS["res540"], 60.0, tmp_path
    )
    assert "fps=60,scale=-2:540:flags=area" in small
    muted = bench.ffmpeg_only_command(
        "ffmpeg", tmp_path / "s.mp4", window, perturb.STANDARD_VARIANTS["noaudio"], 60.0, tmp_path
    )
    assert "-an" in muted and "0:a:0?" not in muted
    slow = bench.ffmpeg_only_command(
        "ffmpeg", tmp_path / "s.mp4", window, perturb.STANDARD_VARIANTS["fps30"], 60.0, tmp_path
    )
    assert "fps=30" in slow


@pytest.mark.parametrize("name", ["identity", "night", "res540"])
def test_a_clip_keeps_the_source_s_clock_and_sound(source, tmp_path, name):
    info = video.probe(source)
    window = bench.Window("W", 1.0, 3.0)
    clip = tmp_path / f"{name}.mp4"
    made = bench.make_clip(source, info, window, perturb.STANDARD_VARIANTS[name], clip)

    assert made["variant"] == name and made["bytes"] > 0
    loaded = video.load_video(clip)
    assert abs(loaded.index.pts[0] - 1.0) < 0.05
    assert abs(loaded.index.pts[-1] - 3.0) < 0.1
    assert loaded.info.height == (540 if name == "res540" else 180)
    header = subprocess.run(
        [footage.ffmpeg_exe(), "-hide_banner", "-i", str(clip)], capture_output=True, text=True
    ).stderr
    assert "Audio:" in header


def test_per_frame_variants_refuse_frame_timing_changes(source, tmp_path):
    mixed = perturb.Perturbation("mixed", "both", gain=0.5, fps=30.0)
    with pytest.raises(ValueError, match="frame rate"):
        bench.make_clip(source, video.probe(source), bench.Window("W", 1, 2), mixed, tmp_path / "m")


def test_the_original_is_tracked_from_the_source_with_its_range(tmp_path):
    window = bench.Window("A", 5258.0, 5298.0)
    original = bench.track_command(tmp_path / "src.mp4", tmp_path, window, None, True)
    assert original[original.index("--start") + 1] == "5258"
    assert "--no-pose" in original and "--chunk-seconds" not in original
    chunked = bench.track_command(
        tmp_path / "c.mp4", tmp_path, window, perturb.STANDARD_VARIANTS["creep-chunked"], False
    )
    assert "--start" not in chunked
    assert chunked[chunked.index("--chunk-seconds") + 1] == "15"
    assert "--ball-detector" not in chunked
    classic = bench.track_command(tmp_path / "c.mp4", tmp_path, window, None, False, "classic")
    assert classic[classic.index("--ball-detector") + 1] == "classic"


def test_the_report_has_one_row_per_variant_with_its_verdict():
    result = {
        "variant": "night",
        "baseline": "identity",
        "warnings": {"staged": True, "setup_score": 66.4, "setup_rating": "fair",
                     "fired": ["conditions_dark"]},  # fmt: skip
        "vs_baseline": {
            "shots_loose": {
                "shot_recall": {"hits": 6, "total": 12},
                "shot_precision": {"hits": 6, "total": 8},
                "recall_by_side": {"near": {"hits": 5, "total": 6}, "far": {"hits": 1, "total": 6}},
                "serve_recall": {"hits": 1, "total": 2},
            },
            "shots": {"shot_recall": {"hits": 3, "total": 12}},
        },
        "calibration_error": {"start": {"max_source_px": 0.4}, "end": None},
        "measures": {"points_one_to_one": [1, 2]},
        "vs_export": {"shots": {"shot_recall": {"hits": 5, "total": 12}}},
        "verdict": {"status": "degraded-said"},
    }
    failed = {
        "variant": "fisheye",
        "warnings": {"staged": False, "setup_score": None, "fired": []},
        "verdict": {"status": "silent"},
    }
    header, rule, row, other = bench.report_rows([result, failed])
    assert header.count("|") == rule.count("|")
    assert "| night | identity | yes | 0.4/- | 66 fair | 6/12 50% / 6/8 75% | 3/12 25% |" in row
    assert "1/6 17%" in row and "1/2 50%" in row and "conditions_dark" in row
    assert row.endswith("degraded-said |")
    assert "| fisheye | - | NO | -/- | - |" in other and other.endswith("silent |")
    assert bench._pct(None) == "-" and bench._pct((0, 0)) == "0/0"


def test_a_marked_variant_borrows_a_clip_and_gets_the_keypoints_a_person_would_click(tmp_path):
    window = bench.Window("A", 10.0, 50.0)
    marked = perturb.STANDARD_VARIANTS["night-marked"]
    assert bench.clip_path(tmp_path, window, marked) == tmp_path / "A" / "night" / "night.mp4"
    folder = tmp_path / "A" / "night-marked"
    assert bench.write_keypoints(tmp_path, window, marked, (1920, 1080), folder) is None
    pending = tmp_path / "A" / "original" / "pending"
    pending.mkdir(parents=True)
    homography = [[60.0, -8.0, 960.0], [0.0, -25.0, 1000.0], [0.0, -0.035, 1.0]]
    (pending / "m.json").write_text(
        json.dumps({"tracking": {"calibration": {"homography": homography}}}), "utf-8"
    )
    path = bench.write_keypoints(tmp_path, window, marked, (1920, 1080), folder)
    written = json.loads(path.read_text("utf-8"))
    assert written["image_size"] == [1920, 1080]
    assert written["points"] and not any(n.startswith("far_baseline") for n in written["points"])
    assert all(0 <= x < 1920 and 0 <= y < 1080 for x, y in written["points"].values())


def test_clips_are_compared_with_identity_when_it_was_staged():
    assert bench.baseline_for("night", {"original": {}, "identity": {}}) == "identity"
    assert bench.baseline_for("identity", {"original": {}, "identity": {}}) == "original"
    assert bench.baseline_for("night", {"original": {}}) == "original"


def test_the_bench_refuses_to_write_inside_the_repository(source, capsys):
    status = bench.main(
        ["make", str(source), "--window", "A=1:2", "--out", str(bench._REPO_ROOT / "x")]
    )
    assert status == 2 and "outside the repository" in capsys.readouterr().out
    assert bench.main(["make", "missing.mp4", "--window", "A=1:2", "--out", "x"]) == 2
