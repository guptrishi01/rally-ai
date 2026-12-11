"""Tests for per-stage timing (`tracking.timing`) and its files from the pipeline."""

from __future__ import annotations

import json
import sys
import time
from types import SimpleNamespace

import pytest

from tracking import timing
from tracking.config import PipelineConfig, TrackerConfig

from . import test_pipeline as pipeline_tests
from .test_pipeline import ingest, make_pipeline


@pytest.fixture
def scripted():
    """The 6-4 set the pipeline tests track."""
    return pipeline_tests.P.build(*pipeline_tests.a_set())


@pytest.fixture
def import_config(tmp_path):
    """Staging into a scratch folder."""
    return pipeline_tests.ImportConfig(
        pending_dir=tmp_path / "pending", db_path=tmp_path / "rally.db"
    )


def test_stages_add_up_wall_and_cpu_time():
    clock = timing.StageClock()
    with clock.stage("work"):
        end = time.perf_counter() + 0.02
        while time.perf_counter() < end:
            pass
    with clock.stage("work"):
        pass
    clock.add("other", 1.5, 0.5)
    assert clock.wall["work"] >= 0.02 and clock.cpu["work"] >= 0.0
    assert clock.wall["other"] == 1.5 and clock.cpu["other"] == 0.5
    assert clock.stage("work") is clock.stage("work")  # reused, no allocation per frame


def test_a_stage_is_timed_even_when_it_raises():
    clock = timing.StageClock()
    with pytest.raises(ValueError), clock.stage("broken"):
        raise ValueError("boom")
    assert "broken" in clock.wall


def test_a_wrapped_iterable_times_only_producing_its_items():
    clock = timing.StageClock()

    def slow():
        """Each item takes 10 ms to make."""
        for item in range(3):
            end = time.perf_counter() + 0.01
            while time.perf_counter() < end:
                pass
            yield item

    seen = []
    for item in clock.timed_iter("decode", slow()):
        with clock.stage("use"):
            seen.append(item)
    assert seen == [0, 1, 2]
    assert clock.wall["decode"] >= 0.03
    assert clock.wall["use"] < clock.wall["decode"]


def test_a_chunk_record_lists_stages_in_order_and_what_was_outside_them():
    clock = timing.StageClock()
    clock.add("events", 2.0, 1.0)
    clock.add("decode", 1.0, 1.0)
    clock.add("mystery", 0.5, 0.5)
    window = {"index": 3, "start": 450.0, "end": 600.0, "read_start": 442.0, "read_end": 608.0}
    record = timing.chunk_timing(
        clock,
        index=3,
        window=window,
        frames_decoded=9960,
        frames_owned=9000,
        ball_detector="motion-ball-v1",
        providers=["CPUExecutionProvider"],
        candidates={"frames": 9960, "candidates": 40000, "sidecar_bytes": 1234},
    )
    assert list(record["stages"]) == ["decode", "events", "mystery"]
    assert record["video_seconds"] == 150.0 and record["read_seconds"] == 166.0
    assert record["unaccounted"]["wall"] == pytest.approx(record["total"]["wall"] - 3.5)
    assert record["onnx_providers"] == ["CPUExecutionProvider"]
    assert record["candidates"]["candidates"] == 40000
    assert set(timing.THREAD_VARIABLES) <= set(record["threads"])
    assert record["threads"]["cpu_count"] >= 1
    json.dumps(record)


def test_peak_memory_is_read_on_this_platform():
    peak, how = timing.peak_rss()
    assert peak is not None and peak > 10 * 2**20
    assert how is not None


def test_peak_memory_that_cannot_be_read_is_none(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32" if sys.platform != "win32" else "linux")
    import builtins

    real = builtins.__import__

    def refuse(name, *args, **kwargs):
        """Neither ctypes nor resource is available."""
        if name in ("ctypes", "resource"):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    assert timing.peak_rss() == (None, None)


def test_onnx_providers_are_found_through_a_hybrid_and_are_none_for_classic():
    session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    other = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider", "DmlExecutionProvider"])
    model = SimpleNamespace(
        coarse=SimpleNamespace(session=session), fine=SimpleNamespace(session=other)
    )
    hybrid = SimpleNamespace(
        _classic=SimpleNamespace(name="motion"), _learned=SimpleNamespace(_model=model)
    )
    assert timing.onnx_providers(hybrid) == ["CPUExecutionProvider", "DmlExecutionProvider"]
    assert timing.onnx_providers(SimpleNamespace(name="motion-ball-v1")) is None

    def broken():
        """A stand-in session that cannot say."""
        raise RuntimeError("no")

    assert (
        timing.onnx_providers(SimpleNamespace(session=SimpleNamespace(get_providers=broken)))
        is None
    )


def test_a_run_summary_adds_chunks_up_per_video_minute():
    def record(chunk, wall, decode):
        return {
            "chunk": chunk,
            "video_seconds": 150.0,
            "frames_decoded": 9000,
            "total": {"wall": wall, "cpu": 2 * wall},
            "stages": {"decode": {"wall": decode, "cpu": decode}, "zeta": {"wall": 1.0, "cpu": 0}},
            "peak_rss_bytes": 100 * chunk,
            "ball_detector": "motion-ball-v1",
            "onnx_providers": ["CPUExecutionProvider"] if chunk else None,
            "threads": {"OMP_NUM_THREADS": "4"},
        }

    summary = timing.summarize([record(0, 300.0, 60.0), record(1, 600.0, 90.0)])
    assert summary["chunks"] == 2 and summary["video_seconds"] == 300.0
    assert summary["seconds_per_video_minute"] == {"wall": 180.0, "cpu": 360.0}
    assert summary["stages"]["decode"] == {
        "wall": 150.0,
        "cpu": 150.0,
        "wall_per_video_minute": 30.0,
    }
    assert list(summary["stages"]) == ["decode", "zeta"]
    assert summary["peak_rss_bytes"] == 100 and summary["frames_decoded"] == 18000
    assert summary["onnx_providers"] == ["CPUExecutionProvider"]
    assert timing.summarize([]) is None
    line = timing.summary_line(summary)
    assert line.startswith("Timing: 2 chunk(s), 5.0 video min in 900s wall / 1800s CPU")
    assert "(180.0 s per video minute)" in line and "decode 150s" in line
    assert timing.summary_line(None) == "Timing: no chunk timing was recorded."
    empty = timing.summarize([{"chunk": 0, "total": {}}])
    assert empty["seconds_per_video_minute"]["wall"] is None
    assert "s per video minute" not in timing.summary_line(empty)


def test_unreadable_or_foreign_timing_files_are_left_out(tmp_path, caplog):
    good = tmp_path / "a.json"
    timing.write_json(good, {"format": timing.TIMING_FORMAT, "chunk": 0})
    (tmp_path / "b.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "c.json").write_text(json.dumps({"format": 99}), encoding="utf-8")
    records = timing.read_records([good, tmp_path / "b.json", tmp_path / "c.json"])
    assert records == [{"format": timing.TIMING_FORMAT, "chunk": 0}]
    assert "unreadable" in caplog.text
    assert not list(tmp_path.glob("*.tmp"))


# --------------------------------------------------------------------------
# From the pipeline
# --------------------------------------------------------------------------


def test_every_tracked_chunk_leaves_a_timing_record_and_the_run_a_summary(
    calibration, scripted, import_config, tmp_path
):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    ingest(pipeline, tmp_path)
    folder = next(p for p in (import_config.pending_dir / "tracking_work").iterdir() if p.is_dir())
    records = [
        json.loads((folder / f"chunk_{i:04d}_timing.json").read_text(encoding="utf-8"))
        for i in range(4)
    ]
    for index, record in enumerate(records):
        assert record["chunk"] == index and record["video_seconds"] == pytest.approx(300.0)
        assert record["frames_owned"] == 1500 + (index == 3)  # the last chunk owns its end
        assert record["frames_decoded"] > record["frames_owned"]  # the overlap is read too
        assert {"calibration", "decode", "players", "ball_detector", "linking", "audio"} <= set(
            record["stages"]
        )
        assert {"events", "poses", "candidates_save", "checkpoint_save"} <= set(record["stages"])
        assert record["ball_detector"] == "no-ball-v1" and record["onnx_providers"] is None
        assert record["candidates"]["frames"] == record["frames_decoded"]
    summary = json.loads((folder / "timing_summary.json").read_text(encoding="utf-8"))
    assert summary == pipeline.last_timing
    assert summary["chunks"] == 4 and summary["video_seconds"] == pytest.approx(1200.0)


def test_a_resumed_runs_summary_includes_the_chunks_timed_before(
    calibration, scripted, import_config, tmp_path
):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)

    class Killed(Exception):
        """Stands in for the OS killing the process."""

    def kill_after_two(progress):
        if progress.stage == "tracking" and progress.chunks_done == 2:
            raise Killed

    with pytest.raises(Killed):
        ingest(pipeline, tmp_path, progress=kill_after_two)
    resumed, _ = make_pipeline(calibration, scripted, import_config)
    ingest(resumed, tmp_path)
    assert resumed.last_timing["chunk_indexes"] == [0, 1, 2, 3]


def test_timing_can_be_switched_off(calibration, scripted, import_config, tmp_path):
    config = TrackerConfig(pipeline=PipelineConfig(chunk_seconds=300.0, record_timing=False))
    pipeline, _ = make_pipeline(calibration, scripted, import_config, config=config)
    ingest(pipeline, tmp_path)
    folder = next(p for p in (import_config.pending_dir / "tracking_work").iterdir() if p.is_dir())
    assert not list(folder.glob("*timing*.json"))
    assert pipeline.last_timing is None


def test_a_timing_file_that_cannot_be_written_is_only_logged(
    calibration, scripted, import_config, tmp_path, monkeypatch, caplog
):
    def refuse(*_args, **_kwargs):
        """A full disk."""
        raise OSError("disk full")

    monkeypatch.setattr(timing, "write_json", refuse)
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    ingest(pipeline, tmp_path)
    assert "Could not write chunk 0's timing" in caplog.text
    assert pipeline.last_timing is None


def test_a_timing_summary_that_cannot_be_made_is_only_logged(
    calibration, scripted, import_config, tmp_path, monkeypatch, caplog
):
    def refuse(*_args, **_kwargs):
        """A chunk record that cannot be read back."""
        raise ValueError("unreadable timing record")

    monkeypatch.setattr(timing, "summarize", refuse)
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    assert ingest(pipeline, tmp_path).exists()  # the match is still staged
    assert "Could not write the run's timing summary: unreadable timing record" in caplog.text
    assert pipeline.last_timing is None


def test_peak_memory_off_windows_comes_from_getrusage(monkeypatch):
    fake = SimpleNamespace(RUSAGE_SELF=0, getrusage=lambda _who: SimpleNamespace(ru_maxrss=2048))
    monkeypatch.setitem(sys.modules, "resource", fake)
    monkeypatch.setattr(sys, "platform", "linux")
    assert timing.peak_rss() == (2048 * 1024, "getrusage.ru_maxrss")
    monkeypatch.setattr(sys, "platform", "darwin")
    assert timing.peak_rss() == (2048, "getrusage.ru_maxrss")


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows call")
def test_a_failed_windows_memory_call_reads_as_none(monkeypatch):
    import ctypes

    real = ctypes.WinDLL

    class Failing:
        """A function returning 0 (failure)."""

        argtypes = None

        def __call__(self, *_args):
            return 0

    def failing_library(name):
        if name == "psapi":
            return SimpleNamespace(GetProcessMemoryInfo=Failing())
        return real(name)

    monkeypatch.setattr(ctypes, "WinDLL", failing_library)
    assert timing.peak_rss() == (None, None)


def test_provider_search_stops_at_its_depth_and_survives_a_broken_detector():
    deep = SimpleNamespace(session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]))
    chain = SimpleNamespace(_model=SimpleNamespace(model=SimpleNamespace(coarse=deep)))
    assert timing.onnx_providers(chain, depth=1) is None
    assert timing.onnx_providers(chain) == ["CPUExecutionProvider"]

    class Broken:
        """A detector whose attributes cannot be read."""

        def __getattr__(self, name):
            raise RuntimeError(name)

    assert timing.onnx_providers(Broken()) is None
