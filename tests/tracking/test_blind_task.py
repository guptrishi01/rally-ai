"""Tests for the generalised blind ball task: the sampling design and its guarantees."""

from __future__ import annotations

import json
import random
from collections import Counter

import numpy as np
import pytest

from tests.swingvision_import.tracked_match import tracked_record
from tracking import ball_task, benchmark, blind_task
from tracking.benchmark import BallLookup

FPS = 60.0
SHA = "a" * 64


def track(end=60.0, *, gone=(), shift=(), y=400.0):
    """A 60 fps track with a far ball everywhere except `gone` spans; `shift` moves x 30 px."""
    frames = np.arange(0, int(end * FPS))
    pts = frames / FPS
    state = np.ones(len(frames), dtype=np.int8)
    xy = np.tile([900.0, y], (len(frames), 1))
    for low, high in shift:
        xy[(pts >= low) & (pts < high), 0] += 30.0
    for low, high in gone:
        inside = (pts >= low) & (pts < high)
        state[inside] = 0
        xy[inside] = np.nan
    return BallLookup(frames, pts, state, np.full(len(frames), 0.9), xy)


def end_of(x, y):
    return "far" if y < 540 else "near"


NO_BALL = [(5, 8), (25, 28), (45, 48)]


def detectors():
    """classic/hybrid agree; learned also loses the ball at 12-14 s and is 30 px off at 30-32 s."""
    return {
        "hybrid": track(gone=NO_BALL),
        "learned": track(gone=[*NO_BALL, (12, 14)], shift=[(30, 32)]),
        "classic": track(gone=NO_BALL),
    }


def tables(lookups, config):
    stretch = ball_task.Stretch("match", 0.0, 60.0, "play")
    return [
        ball_task.frame_table(
            stretch, lookups, end_of=end_of, events=[20.0, 40.0], config=config.table_config()
        )
    ]


def test_systematic_samples_have_equal_inclusion_probability():
    assert blind_task.systematic(5, 9, random.Random(1)) == [0, 1, 2, 3, 4]
    assert blind_task.systematic(5, 0, random.Random(1)) == []
    seen = Counter()
    for seed in range(3000):
        chosen = blind_task.systematic(10, 3, random.Random(seed))
        assert len(chosen) == len(set(chosen)) == 3
        seen.update(chosen)
    for k in range(10):
        assert seen[k] / 3000 == pytest.approx(0.3, abs=0.04)


def test_allocation_follows_weights_and_hands_on_what_a_full_stratum_cannot_take():
    sizes = {"far": 100, "event": 2, "other": 50}
    assert blind_task.allocate(sizes, {"far": 1, "event": 1}, 10) == {
        "far": 8,
        "event": 2,
        "other": 0,
    }
    assert blind_task.allocate(sizes, {"far": 3, "event": 1}, 4) == {
        "far": 3,
        "event": 1,
        "other": 0,
    }
    assert blind_task.allocate({"far": 1}, {"far": 1}, 5) == {"far": 1}


def test_frames_get_one_primary_stratum_by_priority():
    config = blind_task.DesignConfig()
    lookups = detectors()
    table = tables(lookups, config)[0]
    primary, candidate, covered = blind_task.frame_strata(table, list(lookups), config)
    at = {round(float(p), 3): i for i, p in enumerate(table.pts)}

    def at_t(t):
        return at[round(t, 3)]

    assert primary[at_t(13.0)] == "presence_disagree" and candidate[at_t(13.0)]
    assert primary[at_t(31.0)] == "position_disagree" and not candidate[at_t(31.0)]
    assert primary[at_t(6.0)] == "no_ball" and candidate[at_t(6.0)]
    assert primary[at_t(20.0)] == "event"
    assert primary[at_t(2.0)] == "far"  # every ball here is in the far half
    assert covered.all()


def test_clusters_are_fixed_lattice_runs_every_detector_covers():
    config = blind_task.DesignConfig(run_length=3, run_stride=3)
    lookups = detectors()
    lookups["classic"] = track(end=30.0, gone=NO_BALL)  # covers only the first half
    clusters = blind_task.clusters_of(tables(lookups, config), list(lookups), config)
    assert clusters and all(c["pts"] < 30.0 for c in clusters)
    for c in clusters:
        assert len(c["frames"]) == 3 and all(f % 3 == 0 for f in c["frames"])
        assert np.all(np.diff(c["frames"]) == 3)
        assert c["id"] == f"c{c['frames'][0] // 9:07d}"
        assert c["stratum"] == min(c["strata"], key=blind_task.PRIORITY.index)
    assert len({c["id"] for c in clusters}) == len(clusters)
    # a stretch ending mid-cluster drops that cluster; an overlapping stretch adds no copy
    lookups = detectors()
    cut = [
        ball_task.frame_table(ball_task.Stretch("m", 0.0, 1.0), lookups, end_of=end_of),
        ball_task.frame_table(ball_task.Stretch("m", 0.5, 1.2), lookups, end_of=end_of),
        ball_task.frame_table(ball_task.Stretch("m", 90.0, 99.0), lookups, end_of=end_of),
    ]
    clusters = blind_task.clusters_of(cut, list(lookups), config)
    # frames 0-72 are in play: the cluster 72, 75, 78 is cut at 72, so it is left out
    assert [c["frames"][0] for c in clusters] == list(range(0, 64, 9))
    assert {c["table"] for c in clusters} == {0, 1}


def test_time_blocks_cut_the_match_evenly():
    assert blind_task._block(5.0, 5.0, 5.0, 4) == "q1"  # a single cluster
    assert [blind_task._block(t, 0.0, 100.0, 4) for t in (0, 24.9, 25, 99, 100)] == [
        "q1",
        "q1",
        "q2",
        "q4",
        "q4",
    ]


def _build(config, lookups=None):
    lookups = lookups or detectors()
    return blind_task.build(tables(lookups, config), lookups, video_sha256=SHA, config=config)


def test_the_no_ball_minimum_is_met_and_spread_across_the_match():
    config = blind_task.DesignConfig(
        frames=90,
        control_fraction=0.1,
        min_no_ball_frames=60,
        weights=(("presence_disagree", 1), ("far", 1)),  # nothing asks for no-ball frames
    )
    samples, entries, summary = _build(config)
    candidates = [e for e in entries if e["no_ball_candidate"]]
    assert len(candidates) >= 60
    assert summary["no_ball"]["met"] and summary["no_ball"]["topped_up_clusters"] > 0
    assert summary["no_ball"]["achieved"] == len(candidates)
    spans_hit = {k for e in candidates for k, (a, b) in enumerate(NO_BALL) if a <= e["pts"] < b}
    assert spans_hit == {0, 1, 2}  # systematic in time order: every no-ball stretch is reached
    assert len(samples) > 90  # the minimum may take the task over its budget


def test_a_population_short_of_no_ball_frames_says_so():
    config = blind_task.DesignConfig(frames=60, min_no_ball_frames=10_000)
    _, entries, summary = _build(config)
    assert not summary["no_ball"]["met"]
    assert summary["no_ball"]["achieved"] == sum(e["no_ball_candidate"] for e in entries)


def test_every_frame_records_its_probability_cluster_and_recording():
    config = blind_task.DesignConfig(frames=150, min_no_ball_frames=30)
    samples, entries, summary = _build(config)
    p_control = summary["control"]["probability"]
    assert p_control == pytest.approx(
        summary["control"]["clusters"] / summary["population"]["clusters"]
    )
    assert summary["control"]["clusters"] == round(150 * 0.25 / 3)
    for e in entries:
        p_stratum = summary["strata"][e["primary_stratum"]]["probability"]
        expected = 1 - (1 - p_control) * (1 - p_stratum)
        assert e["sampling_probability"] == pytest.approx(expected, abs=1e-8)
        assert e["video_sha256"] == SHA and e["run_id"].startswith("c")
        assert e["stratum"] == e["selected_by"][0]
        assert e["block"] in {"q1", "q2", "q3", "q4"}
        assert set(e["predictions"]) == {"hybrid", "learned", "classic"}
    control = [e for e in entries if "control" in e["selected_by"]]
    assert control and all(e["stratum"] == "control" for e in control)
    weightless = [s for s in summary["strata"] if not dict(config.weights).get(s)]
    for name in weightless:  # reached only through the control
        assert summary["strata"][name]["drawn"] == 0
    by_run = Counter(e["run_id"] for e in entries)
    assert set(by_run.values()) == {3}
    assert [e["position"] for e in entries[:3]] == [0, 1, 2]
    # the label file's samples say nothing about why or what
    assert all(s["stratum"] == {} for s in samples)
    assert "predictions" not in json.dumps(samples) and "control" not in json.dumps(samples)


def test_the_order_mixes_groups_in_every_prefix_and_the_task_is_reproducible():
    config = blind_task.DesignConfig(frames=150, min_no_ball_frames=30)
    _, entries, _ = _build(config)
    _, again, _ = _build(config)
    assert [e["frame"] for e in entries] == [e["frame"] for e in again]
    _, other, _ = _build(blind_task.DesignConfig(frames=150, min_no_ball_frames=30, seed=5))
    assert [e["frame"] for e in entries] != [e["frame"] for e in other]
    first_runs = list(dict.fromkeys(e["run_id"] for e in entries))
    groups = {e["run_id"]: e["stratum"] for e in entries}
    half = {groups[r] for r in first_runs[: len(first_runs) // 2]}
    assert {"control", "presence_disagree"} <= half


def test_the_task_file_is_version_two_and_loads(tmp_path):
    config = blind_task.DesignConfig(frames=60, min_no_ball_frames=10)
    _, entries, summary = _build(config)
    task = blind_task.task_file(
        match_key="m",
        label_file="m.labels.json",
        video_sha256=SHA,
        split="test",
        entries=entries,
        summary=summary,
        sources={"hybrid": ["a"]},
        runs={"hybrid": "a.json"},
        stretches=[ball_task.Stretch("match", 0, 60)],
        config=config,
        created="2026-12-02T00:00:00+00:00",
    )
    path = ball_task.save_json(tmp_path / "m.task.json", task)
    loaded = ball_task.load_task(path)
    assert loaded["version"] == 2 and loaded["design"]["no_ball"]["minimum"] == 10
    assert loaded["config"]["frames"] == 60 and loaded["hidden_from_labeller"]
    assert loaded["counts"]["runs"] == len({e["run_id"] for e in entries})


def _record(checksum=SHA):
    record = tracked_record()
    record.tracking["video"]["checksum"] = checksum
    return record


def test_only_a_recording_registered_as_test_is_accepted(tmp_path):
    settings = benchmark.BenchmarkConfig(labels_dir=tmp_path / "test")
    benchmark.register_video(settings, SHA, "test", "night match")
    assert blind_task.require_test_split(settings, _record()) == SHA
    train = benchmark.BenchmarkConfig(labels_dir=tmp_path / "train")
    benchmark.register_video(train, SHA, "train", "practice court")
    with pytest.raises(blind_task.NotATestRecording, match="train split"):
        blind_task.require_test_split(train, _record())
    empty = benchmark.BenchmarkConfig(labels_dir=tmp_path / "none")
    with pytest.raises(blind_task.NotATestRecording, match="not in the split manifest"):
        blind_task.require_test_split(empty, _record())
    assert not (tmp_path / "none" / "splits.json").exists()  # a check never records anything
    with pytest.raises(blind_task.NotATestRecording, match="no SHA-256"):
        blind_task.require_test_split(settings, _record("abc123"))
