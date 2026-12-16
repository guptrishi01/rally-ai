"""Tests for the measure_conditions CLI. No video is decoded here."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from scripts import measure_conditions as mc
from tests.tracking.conftest import exact_calibration, make_camera
from tracking import conditions
from tracking.ball import SceneStats


@pytest.fixture
def calibration():
    """An exact calibration of the standard test camera."""
    return exact_calibration(make_camera())


def _fake_sampler(calls):
    def sample_video(video, times, calibration):
        calls.append((video, list(times), calibration))
        samples = [
            conditions.ConditionSample(t, 110.0 + t / 100, 22.0, (80.0, 118.0, 170.0), -90.0)
            for t in times
            if t != 40.0
        ]
        return samples, [40.0] if 40.0 in times else []

    return sample_video


def test_samples_are_appended_and_built_into_a_reference(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(mc.conditions, "sample_video", _fake_sampler(calls))
    samples = tmp_path / "samples.jsonl"
    video = tmp_path / "match.mp4"
    assert mc.main(["sample", str(video), str(samples), "--end", "60", "--every", "20"]) == 0
    assert mc.main(["sample", str(video), str(samples), "--start", "60", "--end", "100"]) == 0
    assert calls[0][1] == [0.0, 20.0, 40.0, 60.0] and calls[0][2] is None
    assert "3 sample(s) written" in capsys.readouterr().out
    read, failed = mc.read_samples(samples)
    assert [s.pts for s in read] == [0.0, 20.0, 60.0, 90.0] and failed == 1

    monkeypatch.setattr(
        mc.video_stage,
        "probe",
        lambda path: SimpleNamespace(duration=100.0, width=1920, height=1080),
    )
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"rally_coverage": 0.88, "rally_mean_confidence": 0.43}))
    out = tmp_path / "reference.json"
    code = mc.main(
        [
            "build",
            str(samples),
            str(video),
            "--detector",
            "motion-ball",
            "--sha256",
            "b" * 64,
            "--tracking-baseline",
            str(baseline),
            "--measured",
            "2026-11-25",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    reference = conditions.load_reference(out)
    assert reference.samples == 4 and reference.failed_samples == 1
    assert reference.video == {
        "name": "match.mp4",
        "sha256": "b" * 64,
        "duration": 100.0,
        "width": 1920,
        "height": 1080,
    }
    assert reference.tracking["rally_coverage"] == 0.88
    assert reference.method.startswith("4 single frames, one seek each, from 0s to 90s")


def test_a_calibration_file_or_automatic_calibration_is_used(tmp_path, monkeypatch, calibration):
    calls = []
    monkeypatch.setattr(mc.conditions, "sample_video", _fake_sampler(calls))
    saved = tmp_path / "calibration.json"
    saved.write_text(json.dumps(calibration.to_dict()))
    samples = tmp_path / "s.jsonl"
    args = ["sample", "v.mp4", str(samples), "--end", "0"]
    assert mc.main([*args, "--calibration", str(saved)]) == 0
    assert calls[-1][2].image_size == calibration.image_size
    results = iter(
        [SimpleNamespace(ok=True, calibration=calibration), SimpleNamespace(ok=False, reason="no")]
    )
    monkeypatch.setattr(mc, "calibrate_video", lambda video, at: next(results))
    assert mc.main([*args, "--calibrate-at", "5"]) == 0 and calls[-1][2] is calibration
    assert mc.main([*args, "--calibrate-at", "5"]) == 2


def test_an_empty_samples_file_cannot_build_a_reference(tmp_path, monkeypatch, capsys):
    samples = tmp_path / "s.jsonl"
    samples.write_text("\n")
    monkeypatch.setattr(
        mc.video_stage, "probe", lambda path: SimpleNamespace(duration=1.0, width=1, height=1)
    )
    code = mc.main(["build", str(samples), "v.mp4", "--detector", "d", "--sha256", "c" * 64])
    assert code == 2 and "at least one sample" in capsys.readouterr().err


def test_burst_starts_are_spread_like_staging_and_refuse_a_short_stretch():
    assert mc.burst_starts(0.0, 11.0, 2, 1.0) == [2.5, 7.5]
    assert mc.burst_starts(0.0, 11.0, 0, 1.0) == []
    with pytest.raises(ValueError, match="shorter than one"):
        mc.burst_starts(5.0, 5.5, 4, 1.0)


def test_crispness_bursts_are_written_and_built_into_the_reference(tmp_path, monkeypatch):
    """The reference gets the crispness spread the smear warning compares against."""
    seen = []

    def fake_sample_crispness(video, starts, seconds):
        starts = list(starts)
        seen.append((video, starts, seconds))
        # Bursts at 2.5 and 12.5 measure; 7.5 is quiet; 17.5 cannot be decoded.
        return conditions.CrispnessReading((1.2, 1.6), (starts[1],), (starts[3],), seconds)

    monkeypatch.setattr(mc.conditions, "sample_crispness", fake_sample_crispness)
    monkeypatch.setattr(mc.conditions, "sample_video", _fake_sampler([]))
    samples = tmp_path / "samples.jsonl"
    video = tmp_path / "match.mp4"
    assert mc.main(["sample", str(video), str(samples), "--end", "20", "--every", "20"]) == 0
    code = mc.main(
        ["crispness", str(video), str(samples), "--end", "21", "--bursts", "4", "--seconds", "1"]
    )
    assert code == 0
    assert seen == [(video, [2.5, 7.5, 12.5, 17.5], 1.0)]
    values, quiet, failed, lengths = mc.read_crispness(samples)
    assert values == [1.2, 1.6] and quiet == 1 and failed == 1 and lengths == {1.0}
    # Court samples are read unchanged beside the crispness lines.
    read, _ = mc.read_samples(samples)
    assert [s.pts for s in read] == [0.0, 20.0]

    monkeypatch.setattr(
        mc.video_stage,
        "probe",
        lambda path: SimpleNamespace(duration=21.0, width=1920, height=1080),
    )
    out = tmp_path / "reference.json"
    args = ["build", str(samples), str(video), "--detector", "motion-ball", "--sha256", "b" * 64]
    assert mc.main([*args, "--measured", "2026-12-11", "--out", str(out)]) == 0
    reference = conditions.load_reference(out)
    assert reference.crispness is not None and reference.crispness.p50 == pytest.approx(1.4)
    assert reference.extra["crispness"]["bursts"] == 2
    assert reference.extra["crispness"]["measured"] == "2026-12-11"
    assert "1 too quiet to say, 1 undecodable" in reference.extra["crispness"]["method"]
    # And the smear warning can now judge a run against it.
    scene = SceneStats(30, 110.0, 22.0, (80.0, 118.0, 170.0), -90.0)
    check = conditions.compare(scene, reference, crispness=0.4)
    assert check.measures["crispness_compared"] is True
    assert any("smeared" in finding for finding in check.conditions)


def test_a_reference_built_without_crispness_bursts_says_the_smear_check_is_off(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(mc.conditions, "sample_video", _fake_sampler([]))
    samples = tmp_path / "samples.jsonl"
    assert mc.main(["sample", "v.mp4", str(samples), "--end", "0"]) == 0
    monkeypatch.setattr(
        mc.video_stage, "probe", lambda path: SimpleNamespace(duration=1.0, width=1, height=1)
    )
    out = tmp_path / "reference.json"
    code = mc.main(
        ["build", str(samples), "v.mp4", "--detector", "d", "--sha256", "c" * 64, "--out", str(out)]
    )
    assert code == 0 and "no crispness spread" in capsys.readouterr().out
    assert conditions.load_reference(out).crispness is None
