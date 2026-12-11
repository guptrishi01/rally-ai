"""Tests for the blind ball-labelling task: choosing frames and scoring detectors."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tracking import ball_task, benchmark
from tracking.benchmark import BallLookup, LabelFileError

FPS = 60.0


def lookup(start=0.0, end=10.0, *, state=1, x=900.0, y=400.0, skip=(), offset=0):
    """A 60 fps track with one ball everywhere (overridable per frame by callers)."""
    frames = np.array(
        [f for f in range(int(start * FPS), int(end * FPS)) if f not in skip], dtype=int
    )
    n = len(frames)
    return BallLookup(
        frames + offset,
        frames / FPS,
        np.full(n, state, dtype=np.int8),
        np.full(n, 0.9),
        np.tile([x, y], (n, 1)).astype(float),
    )


def end_of(x, y):
    return "far" if y < 540 else "near"


def test_merge_joins_runs_and_refuses_another_video():
    a, b = lookup(0, 1), lookup(0.5, 2, y=800)
    merged = ball_task.merge_lookups([a, b])
    assert len(merged.frame_numbers) == 120
    assert merged.at(frame=40)["y"] == 400.0  # the earlier run wins a shared frame
    assert merged.at(frame=100)["y"] == 800.0
    with pytest.raises(ValueError, match="No ball tracks"):
        ball_task.merge_lookups([])
    other = lookup(0, 1)
    other.frame_pts = other.frame_pts + 0.5
    with pytest.raises(ValueError, match="not the same video"):
        ball_task.merge_lookups([a, other])


def test_exact_reading_never_takes_a_neighbouring_frame():
    track = lookup(0, 1, skip={30})
    assert ball_task.exact_reading(track, 31 / FPS)["frame"] == 31
    assert ball_task.exact_reading(track, 30 / FPS) is None  # BallLookup.at would take 29 or 31
    assert ball_task.exact_reading(track, 31 / FPS + 0.001)["frame"] == 31  # cached order reused
    empty = BallLookup(
        np.array([], int), np.array([]), np.array([]), np.array([]), np.zeros((0, 2))
    )
    assert ball_task.exact_reading(empty, 1.0) is None
    assert ball_task.has_ball(None) is False
    assert ball_task.has_ball({"state": "none"}) is False
    assert ball_task.has_ball({"state": "bridged"}) is True


def _detectors():
    """classic: far ball throughout; v2: no ball 2-3 s, moved 30 px at 4-5 s; fast near at 6-7 s."""
    classic = lookup(0, 10)
    v2 = lookup(0, 10)
    pts = v2.frame_pts
    gone = (pts >= 2) & (pts < 3)
    v2.state[gone] = 0
    v2.image_xy[gone] = np.nan
    v2.image_xy[(pts >= 4) & (pts < 5), 0] += 30
    fast = (pts >= 6) & (pts < 7)
    classic.image_xy[fast, 1] = 800.0
    classic.image_xy[fast, 0] = 900.0 + 25.0 * np.arange(fast.sum())
    v2.image_xy[fast] = classic.image_xy[fast]
    classic.state[(pts >= 8) & (pts < 8.5)] = 2
    return {"classic": classic, "v2": v2}


def test_frames_are_tagged_by_what_makes_them_hard():
    lookups = _detectors()
    lookups["empty"] = BallLookup(
        np.array([], int), np.array([]), np.array([], np.int8), np.array([]), np.zeros((0, 2))
    )
    stretch = ball_task.Stretch("b1", 1.0, 9.0, "p1")
    table = ball_task.frame_table(
        stretch,
        lookups,
        end_of=end_of,
        events=[5.5, 50.0, 1.0 + 0.5 / FPS],
        pairs=[("classic", "v2"), ("classic", "missing")],
    )
    at = {round(float(p), 3): i for i, p in enumerate(table.pts)}

    def tags(t):
        return table.tags_at(at[round(t, 3)])

    assert "disagree" in tags(2.5) and "far" in tags(2.5)  # classic has a ball, v2 none
    assert "disagree" in tags(4.5)  # 30 px apart
    assert "disagree" not in tags(1.5)
    assert "near_fast" in tags(6.5) and "far" not in tags(6.5)
    assert "near_fast" not in tags(5.9)  # a far ball is never "near fast"
    assert "bridged" in tags(8.2)
    assert "event" in tags(5.5) and "event" in tags(5.5 + 3 / FPS)
    assert "event" not in tags(5.5 + 4 / FPS)
    assert not table.covered["empty"].any()
    assert (
        ball_task.frame_table(ball_task.Stretch("b1", 20, 30), lookups, end_of=end_of).frames.size
        == 0
    )


def test_an_event_off_any_frame_is_not_placed():
    track = lookup(0, 2, skip=set(range(55, 66)))
    table = ball_task.frame_table(
        ball_task.Stretch("b", 0, 2), {"a": track}, end_of=end_of, events=[1.0]
    )
    assert not table.tags["event"].any()


def _tables(config):
    lookups = _detectors()
    stretches = [ball_task.Stretch("b1", 0.5, 9.5, "p1"), ball_task.Stretch("b2", 0.5, 9.5, "p2")]
    # b2 is a second "block" reusing the same synthetic track
    tables = [
        ball_task.frame_table(
            s, lookups, end_of=end_of, events=[5.5], pairs=[("classic", "v2")], config=config
        )
        for s in stretches
    ]
    return tables, lookups


def test_runs_are_short_spaced_and_never_overlap():
    config = ball_task.TaskConfig(frames=10_000, run_length=4, run_stride=2, min_gap_s=0.5)
    tables, _ = _tables(config)
    tables.append(
        ball_task.frame_table(ball_task.Stretch("b3", 50, 60), _detectors(), end_of=end_of)
    )  # nothing there
    runs = ball_task.choose_runs(tables, config)
    assert {r["stratum"] for r in runs} == {name for name, _ in config.weights}
    seen: dict[int, set] = {0: set(), 1: set()}
    for run in runs:
        assert np.all(np.diff(run["frames"]) == 2) and len(run["frames"]) == 4
        assert not seen[run["table"]] & set(run["frames"])
        seen[run["table"]] |= set(run["frames"])
    disagree = [r for r in runs if r["stratum"] == "disagree"]
    assert {tables[r["table"]].stretch.block for r in disagree} == {"b1", "b2"}
    for r in disagree:
        assert tables[r["table"]].tags["disagree"][r["anchor"]]
    starts = sorted((r["table"], tables[r["table"]].pts[r["frames"][0]]) for r in disagree)
    for (t1, a), (t2, b) in zip(starts, starts[1:], strict=False):
        assert t1 != t2 or b - a >= 0.5


def test_a_run_at_the_start_or_end_of_a_stretch_stays_inside_it():
    config = ball_task.TaskConfig(run_length=3, run_stride=2)
    table = ball_task.frame_table(
        ball_task.Stretch("b", 0, 10 / FPS), {"a": lookup(0, 1)}, end_of=end_of
    )
    assert ball_task._run_at(table, 0, config) == [0, 2, 4]
    assert ball_task._run_at(table, 9, config) is None
    assert ball_task._run_at(table, 5, config) == [3, 5, 7]


def test_the_order_mixes_strata_and_blocks_in_every_prefix_and_stops_at_the_budget():
    config = ball_task.TaskConfig(
        frames=48,
        run_length=2,
        run_stride=1,
        min_gap_s=0.0,
        weights=(("random", 2), ("bridged", 1)),
        block_weights=(("b1", 2),),
    )
    tables, _ = _tables(config)
    runs = ball_task.choose_runs(tables, config)
    assert sum(len(r["frames"]) for r in runs) == 48
    strata = [r["stratum"] for r in runs]
    assert strata[:6] == ["random", "random", "bridged"] * 2
    blocks = [tables[r["table"]].stretch.block for r in runs if r["stratum"] == "random"]
    assert blocks[:6] == ["b1", "b2", "b1"] * 2  # b1 twice per turn of the blocks
    few = ball_task.choose_runs(
        tables[:1], ball_task.TaskConfig(frames=10_000, weights=(("bridged", 1),))
    )
    assert 0 < len(few) < 10  # the stratum ran dry before the budget


def test_the_task_hides_why_and_what_from_the_label_file():
    config = ball_task.TaskConfig(frames=60)
    tables, lookups = _tables(config)
    samples, entries = ball_task.build_task(tables, lookups, config)
    assert 60 <= len(samples) < 60 + config.run_length
    assert all(s["stratum"] == {} and s["kind"] == "ball_frame" for s in samples)
    assert "predictions" not in json.dumps(samples)
    assert [s["id"] for s in samples] == [e["id"] for e in entries]
    first = entries[0]
    assert first["stratum"] == "disagree" and first["position"] == 0
    assert set(first["predictions"]) == {"classic", "v2"}
    assert first["predictions"]["classic"]["frame"] == first["frame"]
    summary = ball_task.counts(entries)
    assert summary["frames"] == len(entries)
    assert sum(summary["by_stratum"].values()) == len(entries)
    assert sum(summary["by_block"].values()) == len(entries)
    assert summary["tagged"]["far"] > 0
    task = ball_task.new_task_file(
        match_key="m",
        label_file="m.labels.json",
        entries=entries,
        sources={"classic": ["a"], "v2": ["b"]},
        stretches=[t.stretch for t in tables],
        config=config,
        notes=["synthetic"],
        created="2026-11-29T00:00:00+00:00",
    )
    assert task["hidden_from_labeller"] and task["counts"] == summary


def test_task_files_round_trip_and_bad_ones_are_refused(tmp_path):
    path = ball_task.save_json(
        tmp_path / "x" / "t.task.json",
        {"format": ball_task.TASK_FORMAT, "version": 1, "entries": []},
    )
    assert ball_task.load_task(path)["entries"] == []
    (tmp_path / "bad.json").write_text('{"format": "other"}', encoding="utf-8")
    with pytest.raises(LabelFileError, match="not a Rally AI ball task"):
        ball_task.load_task(tmp_path / "bad.json")
    (tmp_path / "new.json").write_text(
        json.dumps({"format": ball_task.TASK_FORMAT, "version": 99}), encoding="utf-8"
    )
    with pytest.raises(LabelFileError, match="newer"):
        ball_task.load_task(tmp_path / "new.json")


def _label(sample, visibility="visible", x=900.0, y=400.0, pts=None, uncertain=False):
    return {
        "sample": sample,
        "pts": pts,
        "visibility": visibility,
        "x": x if visibility == "visible" else None,
        "y": y if visibility == "visible" else None,
        "uncertain": uncertain,
    }


def test_scoring_counts_every_measure_with_its_denominator():
    lookups = _detectors()
    lookups["short"] = lookup(0, 1)  # covers none of the labelled frames
    task = {
        "entries": [
            {"id": "b1", "pts": 1.5, "stratum": "random", "block": "b1", "tags": []},
            {"id": "b2", "pts": 2.5, "stratum": "disagree", "block": "b1", "tags": ["far"]},
            {"id": "b3", "pts": 4.5, "stratum": "disagree", "block": "b2", "tags": []},
            {"id": "b4", "pts": 2.6, "stratum": "random", "block": "b2", "tags": []},
            {"id": "b5", "pts": 3.5, "stratum": "random", "block": "b2", "tags": []},
        ]
    }
    labels = {
        "ball": [
            _label("b1", pts=1.5, x=903.0),  # both right (3 px)
            _label("b2", pts=2.5),  # classic right, v2 missed
            _label("b3", pts=4.5 + 1 / FPS, x=900.0),  # stepped a frame; v2 30 px off
            _label("b4", visibility="not_visible", pts=2.6),  # classic false ball, v2 right
            _label("b5", pts=3.5, uncertain=True),
            _label("zz", pts=9.0),
        ]
    }
    result = ball_task.score_task(labels, task, lookups, within_px=(5.0, 10.0), end_of=end_of)
    # b3 was labelled on a stepped-to frame: scored apart, in no other figure
    assert result["labelled"] == 3 and result["set_aside_uncertain"] == 1
    assert result["not_in_task"] == 1 and result["moved_off_sample"] == 1
    classic = result["detectors"]["classic"]["all"]
    assert classic["ball_visible"] == 2 and classic["ball_not_visible"] == 1
    assert classic["within_5px"]["recall"] == {"hits": 2, "total": 2, "value": 1.0}
    assert classic["within_5px"]["precision"]["hits"] == 2
    assert classic["within_5px"]["precision"]["total"] == 3
    assert classic["false_ball"] == {"hits": 1, "total": 1, "value": 1.0}
    v2 = result["detectors"]["v2"]["all"]
    assert v2["missed"] == {"hits": 1, "total": 2, "value": 0.5}
    assert v2["within_10px"]["recall"]["hits"] == 1
    assert v2["within_10px"]["placed_wrong"]["hits"] == 0
    assert v2["false_ball"]["hits"] == 0
    stepped = result["stepped"]["v2"]["stepped:all"]
    assert stepped["ball_visible"] == 1 and stepped["within_10px"]["placed_wrong"]["hits"] == 1
    assert result["detectors"]["short"]["all"]["not_covered"] == 3
    assert result["population"] is None  # a version-1 task records no probabilities
    assert result["false_positive"]["classic"]["rate"] is None  # 1 no-ball label: refused
    groups = list(result["detectors"]["v2"])
    assert groups[0] == "all"
    assert groups.index("stratum:disagree") < groups.index("stratum:random")
    assert groups.index("stratum:random") < groups.index("block:b1") < groups.index("half:far")
    assert groups[-1] == "tag:far"
    lines = ball_task.report_lines(result)
    assert any("not covered: 3" in line for line in lines)
    assert any(line.startswith("  classic") and "2/2 (100%)" in line for line in lines)
    assert any("stepped-to frames" in line for line in lines)
    assert any("at least 50 needed" in line for line in lines)
    assert any("n/a" in line for line in ball_task.report_lines(result, radius=5.0))


def test_scoring_without_a_calibration_leaves_out_the_halves():
    task = {"entries": [{"id": "b1", "pts": 1.5, "stratum": "random", "block": "b", "tags": []}]}
    labels = {"ball": [_label("b1", pts=1.5)]}
    result = ball_task.score_task(labels, task, {"a": lookup(0, 2)})
    assert not any(g.startswith("half:") for g in result["detectors"]["a"])
    odd = {"entries": [{"id": "b1", "pts": 1.5, "stratum": "random", "block": "b", "tags": []}]}
    result = ball_task.score_task(labels, odd, {"a": lookup(0, 2)}, end_of=lambda x, y: None)
    assert not any(g.startswith("half:") for g in result["detectors"]["a"])
    assert ball_task._group_order("other:x")[0] == 7  # after every known kind of group


def test_a_blind_label_file_records_no_prefill(tmp_path):
    from tests.swingvision_import.tracked_match import tracked_record
    from tests.tracking.benchmark_helpers import view

    record = tracked_record()
    tracker = view(record)
    sample = {
        "id": "b0001",
        "kind": "ball_frame",
        "pts": 10.2,
        "frame": 510,
        "point_number": None,
        "stratum": {},
    }
    data = benchmark.new_label_file(
        record,
        tracker,
        [sample],
        split="test",
        config=benchmark.BenchmarkConfig(labels_dir=tmp_path),
    )
    data["blind"] = True
    label = benchmark.set_ball_label(
        data, tracker, "b0001", visibility="visible", x=900, y=400, by="tester"
    )
    assert label["prefill"] is None and label["changed"] is None
    benchmark.validate(data)
    data["blind"] = "yes"
    with pytest.raises(LabelFileError, match="blind"):
        benchmark.validate(data)


def test_the_cluster_bootstrap_has_known_answers_and_is_reproducible():
    clusters = ["r1", "r1", "r2", "r2", "r3", "r3"]
    certain = ball_task.cluster_bootstrap([True] * 6, [False] * 6, clusters, resamples=500)
    assert certain["difference"] == 1.0 and certain["ci95"] == [1.0, 1.0]
    assert certain["a_only"] == 6 and certain["b_only"] == 0 and certain["clusters"] == 3
    # one cluster each way: every resample's difference is -1, 0 or 1
    even = ball_task.cluster_bootstrap(
        [True, True, False, False], [False, False, True, True], ["x", "x", "y", "y"]
    )
    assert even["difference"] == 0.0 and even["ci95"] == [-1.0, 1.0]
    rng = np.random.default_rng(3)
    a, b = rng.random(200) < 0.7, rng.random(200) < 0.5
    groups = [f"r{k // 4}" for k in range(200)]
    first = ball_task.cluster_bootstrap(a, b, groups, seed=7)
    assert first == ball_task.cluster_bootstrap(a, b, groups, seed=7)
    assert first["ci95"][0] <= first["difference"] <= first["ci95"][1]
    lonely = ball_task.cluster_bootstrap([True], [False], ["r1"])
    assert lonely["ci95"] is None and "fewer than two clusters" in lonely["note"]
    empty = ball_task.cluster_bootstrap([], [], [])
    assert empty["difference"] is None and empty["frames"] == 0


def test_runs_of_identical_frames_do_not_narrow_the_interval():
    """Four copies of each frame give the interval of the frames alone, not a narrower one."""
    rng = np.random.default_rng(1)
    a, b = rng.random(40) < 0.6, rng.random(40) < 0.4
    alone = ball_task.cluster_bootstrap(a, b, [f"r{k}" for k in range(40)], seed=2)
    copied = ball_task.cluster_bootstrap(
        np.repeat(a, 4), np.repeat(b, 4), [f"r{k}" for k in range(40) for _ in range(4)], seed=2
    )
    assert copied["ci95"] == alone["ci95"] and copied["frames"] == 160


def _v2_entry(ident, pts, probability, run, **extra):
    return {
        "id": ident,
        "pts": pts,
        "stratum": extra.pop("stratum", "control"),
        "primary_stratum": "far",
        "block": "q1",
        "tags": [],
        "run_id": run,
        "sampling_probability": probability,
        **extra,
    }


def _half_gone(end=10.0):
    """A track with a ball before 5 s and none after."""
    track = lookup(0, end)
    track.state[track.frame_pts >= 5] = 0
    track.image_xy[track.frame_pts >= 5] = np.nan
    return track


def test_population_rates_are_weighted_by_sampling_probability():
    task = {
        "entries": [
            _v2_entry("b1", 1.0, 1.0, "c1"),  # found; certain to be chosen
            _v2_entry("b2", 6.0, 0.25, "c2", stratum="far"),  # missed; one in four chosen
        ]
    }
    labels = {"ball": [_label("b1", pts=1.0), _label("b2", pts=6.0)]}
    result = ball_task.score_task(labels, task, {"a": _half_gone()})
    assert result["detectors"]["a"]["all"]["within_10px"]["recall"]["value"] == 0.5  # raw
    population = result["population"]["a"]
    assert population["recall"] == {"frames": 2, "value": pytest.approx(1 / 5)}
    assert population["missed"]["value"] == pytest.approx(4 / 5)
    assert population["false_ball"] == {"frames": 0, "value": None}
    assert "primary:far" in result["detectors"]["a"]
    assert any("Population estimate" in line for line in ball_task.report_lines(result))


def test_false_ball_rates_need_enough_no_ball_frames_and_hidden_balls_are_apart():
    entries = [_v2_entry(f"b{k}", t, 0.5, f"c{k}") for k, t in enumerate((1.0, 6.0, 7.0, 2.0))]
    labels = {
        "ball": [
            {**_label("b0", "not_visible", pts=1.0), "visibility_tier": "absent"},  # false ball
            _label("b1", "not_visible", pts=6.0),  # an older label: no tier
            _label("b2", "not_visible", pts=7.0),
            {**_label("b3", "not_visible", pts=2.0), "visibility_tier": "hidden"},
        ]
    }
    track = {"a": _half_gone()}
    refused = ball_task.score_task(labels, {"entries": entries}, track, min_no_ball=4)
    fp = refused["false_positive"]["a"]
    assert fp["rate"] is None and fp["no_ball_frames"] == 3 and "at least 4" in fp["refused"]
    assert fp["hidden_frames"] == 1 and fp["ball_placed_while_hidden"] == 1
    reported = ball_task.score_task(labels, {"entries": entries}, track, min_no_ball=3)
    fp = reported["false_positive"]["a"]
    assert fp["rate"] == pytest.approx(1 / 3) and fp["refused"] is None
    groups = reported["detectors"]["a"]
    assert groups["tier:hidden"]["ball_not_visible"] == 0
    assert groups["tier:hidden"]["ball_hidden"] == 1
    assert groups["tier:absent"]["false_ball"]["hits"] == 1
    lines = ball_task.report_lines(reported)
    assert any("1/3 (33.3%)" in line and "hidden" in line for line in lines)


def test_hidden_balls_are_not_counted_as_no_ball_frames_or_false_balls_in_any_group():
    """The group table agrees with `false_positive`: a hidden ball is counted apart."""
    entries = [_v2_entry(f"b{k}", t, 0.5, f"c{k}") for k, t in enumerate((1.0, 6.0, 2.0))]

    def labelled(tiers):
        return {
            "ball": [
                {**_label(f"b{k}", "not_visible", pts=t), "visibility_tier": tier}
                for k, (t, tier) in enumerate(zip((1.0, 6.0, 2.0), tiers))
            ]
        }

    track = {"a": _half_gone()}  # a ball at 1.0 s and 2.0 s, none at 6.0 s
    result = ball_task.score_task(
        labelled(("hidden", "hidden", "absent")), {"entries": entries}, track
    )
    every = result["detectors"]["a"]["all"]
    assert every["ball_not_visible"] == 1
    assert every["false_ball"] == {"hits": 1, "total": 1, "value": 1.0}
    assert every["ball_hidden"] == 2
    assert every["ball_placed_while_hidden"] == {"hits": 1, "total": 2, "value": 0.5}
    assert every["labelled_frames"] == 3
    assert every["within_10px"]["precision"]["total"] == 1  # the hidden ball is not a placement
    fp = result["false_positive"]["a"]
    assert (fp["false_ball"], fp["no_ball_frames"]) == (1, 1)
    assert (fp["ball_placed_while_hidden"], fp["hidden_frames"]) == (1, 2)
    lines = ball_task.report_lines(result)
    hidden_lines = [line for line in lines if line.strip().startswith("hidden ball:")]
    assert hidden_lines and "2 frame(s)" in hidden_lines[0] and "1/2" in hidden_lines[0]
    assert not any("hidden ball" in line for line in lines if line.startswith("  a "))
    # the first hidden label (a ball placed on it) relabelled absent is a false ball
    absent = ball_task.score_task(
        labelled(("absent", "hidden", "absent")), {"entries": entries}, track
    )["detectors"]["a"]["all"]
    assert absent["false_ball"] == {"hits": 2, "total": 2, "value": 1.0}
    assert absent["ball_hidden"] == 1


def test_a_hidden_ball_on_a_stepped_to_frame_is_counted_apart_too():
    entries = [_v2_entry("b0", 1.0, 0.5, "c0")]
    labels = {
        "ball": [{**_label("b0", "not_visible", pts=1.0 + 1 / FPS), "visibility_tier": "hidden"}]
    }
    result = ball_task.score_task(labels, {"entries": entries}, {"a": _half_gone()})
    stepped = result["stepped"]["a"]["stepped:all"]
    assert stepped["ball_hidden"] == 1 and stepped["false_ball"]["total"] == 0
    lines = ball_task.report_lines(result)
    assert any(line.strip().startswith("hidden ball: 1 frame(s)") for line in lines)


def test_pairs_are_compared_on_the_same_frames_with_a_cluster_interval():
    classic, v2 = lookup(0, 10), lookup(0, 10)
    v2.image_xy[:, 0] += 30.0  # v2 always 30 px off
    entries = [_v2_entry(f"b{k}", 0.5 + k * 0.1, 0.5, f"c{k // 3}") for k in range(9)]
    labels = {"ball": [_label(e["id"], pts=e["pts"]) for e in entries]}
    result = ball_task.score_task(
        labels, {"entries": entries}, {"classic": classic, "v2": v2}, resamples=200
    )
    (pair,) = result["comparisons"]
    hit = pair["hit_rate"]
    assert (pair["a"], pair["b"]) == ("classic", "v2")
    assert hit["difference"] == 1.0 and hit["ci95"] == [1.0, 1.0] and hit["clusters"] == 3
    assert pair["false_ball"]["frames"] == 0
    lines = ball_task.report_lines(result)
    assert any("classic - v2 hit_rate" in line and "[+1.000, +1.000]" in line for line in lines)
