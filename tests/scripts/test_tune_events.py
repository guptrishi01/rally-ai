"""Tests for the tune_events CLI, on a real-rules run of a scripted video.

Nothing decodes real footage or loads a model: the run is
`tests/tracking/test_replay.py`'s scripted rallies, tracked once per module,
and the "export" is built from that run's own checkpoints.
"""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from scripts import tune_events
from swingvision_import.raw import RawShotRow
from tests.tracking.conftest import exact_calibration, make_camera
from tests.tracking.test_replay import make_tracker, track
from tracking import pipeline as tp
from tracking import replay
from tracking.config import EventConfig

OFFSET = 2.0


def _row(pts, side, bounce=None):
    """An export row at a video-clock moment (stored on the export's clock)."""
    return RawShotRow(
        point_number=1,
        shot_number=1,
        player="",
        shot_type="in_play",
        stroke="Forehand",
        result="In",
        video_time=pts - OFFSET,
        hit_side=side,
        bounce_x=None if bounce is None else bounce[0],
        bounce_y=None if bounce is None else bounce[1],
    )


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A tracked work folder with sidecars, and an export made from its events."""
    camera = make_camera()
    tmp_path = tmp_path_factory.mktemp("tune-cli")
    pipeline, _ = make_tracker(camera, exact_calibration(camera), tmp_path)
    folder = track(pipeline, tmp_path)
    store = tp.CheckpointStore(folder)
    rows = []
    for index in replay.sidecar_indexes(folder):
        checkpoint = store.load_chunk(index)
        window = checkpoint.window
        bounces = [b for b in checkpoint.bounces if window.owns(b.pts)]
        for hit in checkpoint.hits:
            if not window.owns(hit.pts):
                continue
            after = [b for b in bounces if b.pts > hit.pts]
            rows.append(_row(hit.pts, hit.side, after[0].court_xy if after else None))
    rows.sort(key=lambda r: r.video_time)
    return SimpleNamespace(folder=folder, rows=rows, tmp=tmp_path)


@pytest.fixture
def exported(run, monkeypatch):
    """Points the CLI's export reader at the run's own events."""
    monkeypatch.setattr(tune_events, "reference_rows", lambda _path: list(run.rows))
    return run


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------


def test_the_grid_starts_with_the_shipped_settings_and_lists_each_once():
    settings = tune_events.grid_settings()
    shipped = EventConfig()
    assert settings[0] == {name: getattr(shipped, name) for name in tune_events.GRID}
    assert len(settings) == 27 and len({json.dumps(s, sort_keys=True) for s in settings}) == 27


def test_a_grid_must_name_real_settings_and_include_the_shipped_value():
    with pytest.raises(ValueError, match="not an EventConfig"):
        tune_events.grid_settings({"no_such_setting": (1.0,)})
    with pytest.raises(ValueError, match="leaves out its shipped value"):
        tune_events.grid_settings({"min_kink_mps": (1.0, 2.0)})


def test_overrides_replace_only_the_event_settings_named():
    config = tune_events.config_with({"min_kink_mps": 3.5})
    assert config.events.min_kink_mps == 3.5
    assert config.events.min_kink_ratio == EventConfig().min_kink_ratio
    assert tune_events.label({"min_kink_mps": 3.5, "fit_seconds": 0.17}) == (
        "min_kink_mps=3.5 fit_seconds=0.17"
    )


def test_overrides_are_read_back_and_checked(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"events": {"min_kink_mps": 3.5}}), encoding="utf-8")
    assert tune_events.read_overrides(good) == {"min_kink_mps": 3.5}
    missing = tmp_path / "missing.json"
    missing.write_text(json.dumps({"other": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="no 'events'"):
        tune_events.read_overrides(missing)
    unknown = tmp_path / "unknown.json"
    unknown.write_text(json.dumps({"events": {"nope": 1}}), encoding="utf-8")
    with pytest.raises(ValueError, match="not an EventConfig"):
        tune_events.read_overrides(unknown)


# --------------------------------------------------------------------------
# Blocks and scoring
# --------------------------------------------------------------------------


def test_blocks_are_contiguous_and_the_last_keeps_its_end():
    edges = tune_events.blocks(0.0, 10.0, 4)
    assert edges == [(0.0, 2.5), (2.5, 5.0), (5.0, 7.5), (7.5, 10.0)]
    assert tune_events.block_of(2.5, edges) == 1
    assert tune_events.block_of(10.0, edges) == 3
    assert tune_events.block_of(10.5, edges) is None
    assert tune_events.blocks(0.0, 1.0, 0) == [(0.0, 1.0)]


def test_hits_and_bounces_are_counted_per_block_and_end():
    reference = [
        _row(1.0, "near", (0.0, 20.0)),  # found: far bounce at 1.5
        _row(2.0, "far", (0.0, 5.0)),  # its bounce is missed
        _row(6.0, "far"),  # missed hit, no bounce to look for
        _row(7.0, "near", (0.0, 22.0)),  # bounce on the wrong half only
        _row(30.0, "near"),  # outside the blocks
    ]
    found = tune_events.Found(
        hits=((1.05, "near"), (2.0, "far"), (4.0, "near"), (7.1, "near"), (40.0, "far")),
        bounces=(
            (1.5, "far", 0.0, 21.0),
            (3.0, "far", 0.0, 21.0),
            (7.5, "near", 0.0, 3.0),
            (40.0, "near", 0.0, 3.0),
        ),
    )
    edges = tune_events.blocks(0.0, 10.0, 2)
    scored = tune_events.score(reference, found, edges, OFFSET, 0.15)
    first, second = scored["blocks"]
    assert first["near"]["ref_shots"] == 1 and first["near"]["ref_matched"] == 1
    assert first["far"]["ref_shots"] == 1 and first["far"]["ref_matched"] == 1
    assert first["near"]["hits"] == 2 and first["near"]["hits_matched"] == 1
    assert second["far"]["ref_shots"] == 1 and second["far"]["ref_matched"] == 0
    assert second["near"]["hits_matched"] == 1
    assert first["far"]["ref_bounces"] == 1 and first["far"]["ref_bounces_found"] == 1
    assert first["near"]["ref_bounces"] == 1 and first["near"]["ref_bounces_found"] == 0
    assert second["far"]["ref_bounces"] == 1 and second["far"]["ref_bounces_found"] == 0
    # The 3.0s bounce lies inside the 2.0s shot's flight, but on the far half,
    # not the near half that shot landed on: unsupported.
    assert first["far"]["bounces"] == 2 and first["far"]["bounces_supported"] == 1
    assert second["near"]["bounces"] == 1 and second["near"]["bounces_supported"] == 0
    assert scored["bounce_errors_m"]["far"] == [pytest.approx(1.0)]
    whole = tune_events.summary(scored, (0, 1))
    assert whole["all"]["hit_recall"] == {"hits": 3, "total": 4, "value": 0.75}
    assert whole["near"]["hit_recall"]["total"] == 2
    assert whole["far"]["hit_precision"] == {"hits": 1, "total": 1, "value": 1.0}


def test_events_on_an_unknown_end_are_left_out_of_the_counts():
    reference = [_row(1.0, None)]
    found = tune_events.Found(hits=((1.0, "unknown"),), bounces=((1.2, "unknown", 0.0, 0.0),))
    scored = tune_events.score(reference, found, [(0.0, 5.0)], OFFSET, 0.15)
    assert tune_events.pooled(scored, (0,)) == tune_events._empty()


def test_a_measure_with_nothing_to_measure_is_none_not_zero():
    m = tune_events.measures(tune_events._empty())
    assert m["hit_recall"]["value"] is None and m["hit_f1"] is None
    assert tune_events.ratio(1, 4) == 0.25


def _table(*f1_by_block):
    """Fake sweep rows whose hit F1 per block is as given (recall = precision)."""
    rows = []
    for number, per_block in enumerate(f1_by_block):
        blocks = []
        for value in per_block:
            counts = tune_events._empty()
            counts.update(ref_shots=100, ref_matched=round(value * 100))
            counts.update(hits=100, hits_matched=round(value * 100))
            blocks.append({"near": counts, "far": tune_events._empty()})
        rows.append({"settings": {"n": number}, "scored": {"blocks": blocks}})
    return rows


def test_the_best_setting_wins_and_ties_go_to_the_shipped_one():
    table = _table((0.5, 0.5), (0.6, 0.4), (0.5, 0.5))
    assert tune_events.best(table, (0,)) == 1
    assert tune_events.best(table, (0, 1)) == 0


def test_cross_validation_scores_each_choice_on_the_block_it_did_not_see():
    # Setting 1 is better on blocks 0 and 1 but worse on block 2.
    table = _table((0.5, 0.5, 0.5), (0.9, 0.9, 0.3))
    result = tune_events.cross_validate(table, 3)
    chosen = [fold["chosen"] for fold in result["folds"]]
    assert chosen == [{"n": 1}, {"n": 1}, {"n": 1}]
    assert result["folds_better"] == 2 and result["folds_worse"] == 1
    held = result["pooled"]
    assert held["chosen"]["hit_recall"]["hits"] == 90 + 90 + 30
    assert held["shipped"]["hit_recall"]["hits"] == 150
    assert result["folds"][2]["chosen_held_out"]["all"]["hit_recall"]["value"] == 0.3


# --------------------------------------------------------------------------
# The commands, on the scripted run
# --------------------------------------------------------------------------


def test_link_caches_every_chunk_and_reuses_the_cache(run, tmp_path, capsys):
    cache = tmp_path / "cache"
    assert tune_events.main(["link", str(run.folder), "--cache", str(cache)]) == 0
    assert "3 chunk(s) linked" in capsys.readouterr().out
    assert sorted(p.name for p in cache.iterdir()) == [
        f"chunk_{i:04d}_linked.pkl" for i in range(3)
    ]
    lines = []
    again = tune_events.linked_chunks(run.folder, cache, log=lines.append)
    assert lines == [] and [c.checkpoint.window.index for c in again] == [0, 1, 2]


def test_the_cache_never_serves_another_runs_linked_tracks(run, tmp_path):
    """Critic T7: the cache was keyed by chunk index alone, so pointing --cache at
    another run (or a re-tracked one) silently replayed the wrong tracks."""
    import os
    import shutil

    cache = tmp_path / "cache"
    tune_events.linked_chunks(run.folder, cache, log=lambda _line: None)
    other = tmp_path / "other-run"
    shutil.copytree(run.folder, other)
    lines = []
    tune_events.linked_chunks(other, cache, log=lines.append)
    assert lines == [f"Linked chunk {i}." for i in range(3)]

    retracked = sorted(other.glob("chunk_0001_candidates.npz"))[0]
    later = retracked.stat().st_mtime + 60
    os.utime(retracked, (later, later))
    lines.clear()
    again = tune_events.linked_chunks(other, cache, log=lines.append)
    assert lines == ["Linked chunk 1."]
    assert [c.checkpoint.window.index for c in again] == [0, 1, 2]
    assert tune_events.run_events(again, {}) == tune_events.run_events(
        tune_events.linked_chunks(run.folder, tmp_path / "fresh"), {}
    )


def test_a_folder_without_sidecars_is_a_problem_not_a_traceback(tmp_path, capsys):
    assert tune_events.main(["link", str(tmp_path), "--cache", str(tmp_path / "c")]) == 2
    assert "No candidate sidecars" in capsys.readouterr().err


def test_the_shipped_settings_find_exactly_what_was_tracked(run, tmp_path):
    chunks = tune_events.linked_chunks(run.folder, tmp_path / "cache")
    found = tune_events.run_events(chunks, {})
    assert [round(pts, 6) for pts, _ in found.hits] == [
        round(r.video_time + OFFSET, 6) for r in run.rows
    ]


def test_sweep_writes_the_table_the_validation_and_the_choice(exported, tmp_path, capsys):
    out = tmp_path / "out"
    args = [
        "sweep",
        str(exported.folder),
        "--cache",
        str(tmp_path / "cache"),
        "--reference",
        "export.xlsx",
        "--clock-offset",
        str(OFFSET),
        "--out",
        str(out),
        "--folds",
        "3",
    ]
    assert tune_events.main(args) == 0
    text = capsys.readouterr().out
    assert "weak reference, not accuracy" in text and "Blocked cross-validation" in text
    results = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    assert len(results["table"]) == 27 and len(results["blocks"]) == 3
    assert len(results["cross_validation"]["folds"]) == 3
    shipped = results["table"][0]["whole_run"]["all"]
    # The export is the run's own hits, so the shipped settings agree fully.
    assert shipped["hit_recall"]["value"] == 1.0 and shipped["hit_precision"]["value"] == 1.0
    assert results["chosen_is_shipped"] is True
    chosen = json.loads((out / "chosen_overrides.json").read_text(encoding="utf-8"))
    assert chosen["events"] == results["table"][0]["settings"]
    assert "not a shipped default" in chosen["note"]


def test_score_compares_frozen_overrides_with_the_shipped_settings(exported, tmp_path, capsys):
    overrides = tmp_path / "o.json"
    overrides.write_text(json.dumps({"events": {"min_kink_mps": 1e6}}), encoding="utf-8")
    out = tmp_path / "out"
    args = [
        "score",
        str(exported.folder),
        "--cache",
        str(tmp_path / "cache"),
        "--reference",
        "export.xlsx",
        "--clock-offset",
        str(OFFSET),
        "--out",
        str(out),
        "--overrides",
        str(overrides),
    ]
    assert tune_events.main(args) == 0
    assert "shipped:" in capsys.readouterr().out
    results = json.loads((out / "score.json").read_text(encoding="utf-8"))
    shipped = results["shipped"]["measures"]["all"]["hit_recall"]
    candidate = results["candidate"]["measures"]["all"]["hit_recall"]
    assert shipped["value"] == 1.0 and candidate["hits"] < shipped["hits"]
    assert results["overrides"] == {"min_kink_mps": 1e6}


def test_settings_can_be_replayed_in_parallel_workers(run, tmp_path, monkeypatch):
    # Threads stand in for processes: same mapping, no interpreter start-up.
    monkeypatch.setattr(tune_events, "ProcessPoolExecutor", ThreadPoolExecutor)
    cache = tmp_path / "cache"
    chunks = tune_events.linked_chunks(run.folder, cache)
    settings = [{}, {"min_kink_mps": 1e6}]
    parallel = tune_events.replay_settings(chunks, cache, settings, workers=2)
    assert parallel == tune_events.replay_settings(chunks, cache, settings, workers=1)
    assert len(parallel[1].hits) < len(parallel[0].hits)


def test_rewrite_makes_a_copy_whose_checkpoints_carry_the_replayed_events(run, tmp_path, capsys):
    cache = tmp_path / "cache"
    dest = tmp_path / "copy"
    assert (
        tune_events.main(["rewrite", str(run.folder), "--cache", str(cache), "--dest", str(dest)])
        == 0
    )
    assert "shipped settings" in capsys.readouterr().out
    target = dest / run.folder.name
    original, copied = tp.CheckpointStore(run.folder), tp.CheckpointStore(target)
    assert copied.read_manifest() == original.read_manifest()
    for index in range(3):
        a, b = original.load_chunk(index), copied.load_chunk(index)
        assert a.hits == b.hits and a.bounces == b.bounces and a.nets == b.nets
    # The run's own folder is never the destination, and a copy is not overwritten.
    with pytest.raises(ValueError, match="already holds checkpoints"):
        tune_events.rewrite(
            SimpleNamespace(work_dir=run.folder, cache=cache, overrides=None, dest=dest)
        )
    with pytest.raises(ValueError, match="run's own work folder"):
        tune_events.rewrite(
            SimpleNamespace(
                work_dir=run.folder, cache=cache, overrides=None, dest=run.folder.parent
            )
        )


def test_rewrite_applies_overrides(run, tmp_path):
    overrides = tmp_path / "o.json"
    overrides.write_text(json.dumps({"events": {"min_kink_mps": 1e6}}), encoding="utf-8")
    target = tune_events.rewrite(
        SimpleNamespace(
            work_dir=run.folder, cache=tmp_path / "cache", overrides=overrides, dest=tmp_path / "d"
        )
    )
    written = json.loads((target / "tune_events.json").read_text(encoding="utf-8"))
    assert written["events"] == {"min_kink_mps": 1e6}
    original = tp.CheckpointStore(run.folder).load_chunk(0)
    assert tp.CheckpointStore(target).load_chunk(0).hits != original.hits


def test_the_code_version_is_recorded_or_left_out(monkeypatch):
    assert tune_events.code_version()
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("no git")))
    assert tune_events.code_version() is None
