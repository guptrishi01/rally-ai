"""Tests for the candidate sidecars and event-only replay (`tracking.replay`).

The key proof: a match tracked through the real pipeline - real ball
linking (`ball.link_candidates`), real event rules (`events.detect_events`),
real player tracker - writes a sidecar per chunk from which, with the
settings unchanged, `replay_chunk` reproduces exactly the hits, bounces and
nets that chunk's checkpoint holds. Only the ball candidates, the people
and the audio are scripted: a rally flown through the test camera
(`rally.fly`), with clutter and missed frames, so linking has real choices
to make.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from swingvision_import.config import ImportConfig
from tracking import pipeline as tp
from tracking import players, replay
from tracking.ball import BallCandidate, FrameCandidates
from tracking.calibrate import CalibrationResult
from tracking.config import DeadTimeConfig, EventConfig, PipelineConfig, TrackerConfig
from tracking.deadtime import DeadTimePlan
from tracking.events import AudioOnsets
from tracking.players import PersonDetection
from tracking.stitch import CompactBallTrack

from . import rally
from .rally import Stroke
from .test_pipeline import SETUP, SyntheticVideo

FPS = 60.0
RALLY = (
    Stroke("near", (-2.0, 17.5), 0.9, 0.5),
    Stroke("far", (1.5, 5.0), 1.0, 0.45),
    Stroke("near", (0.5, 26.5), 0.9, 0.4),
)
STARTS = (1.0, 11.0, 21.0)
DURATION = 30.0


class Clock:
    """The moment of the frame most recently handed out (shared by the fakes)."""

    def __init__(self):
        self.pts = 0.0
        self.number = 0


class ScriptedRallies:
    """Rallies flown through the test camera, looked up by time."""

    def __init__(self, camera):
        self.scripts = [rally.fly(RALLY, begins=start, fps=FPS) for start in STARTS]
        self.camera = camera

    def ball_at(self, pts):
        """The ball's (x, y) pixels and blob size at a moment, or None between rallies."""
        for script in self.scripts:
            index = int(round((pts - script.times[0]) * FPS))
            if 0 <= index < len(script.times):
                point = script.points[index : index + 1]
                xy = rally.to_image(self.camera, point)[0]
                return (float(xy[0]), float(xy[1])), float(rally.ball_extent(self.camera, point)[0])
        return None

    def feet_at(self, pts, side):
        """Where a player stands: where they hit their nearest shot, else home."""
        homes = {"near": (0.0, -0.5), "far": (0.0, 24.3)}
        best = None
        for script in self.scripts:
            for hit, feet, stroke in zip(script.hits, script.feet, script.strokes):
                if stroke.side == side and (best is None or abs(hit - pts) < best[0]):
                    best = (abs(hit - pts), feet)
        return best[1] if best is not None and best[0] < 2.5 else homes[side]

    def hits_between(self, start, end):
        """Every scripted hit in a stretch."""
        return [h for s in self.scripts for h in s.hits if start <= h <= end]


class ScriptedBallDetector:
    """Proposes the scripted ball (missed now and then) plus clutter.

    `prepare` reads the shared clock, so each prepared frame is its frame
    number; `detect` turns the current one into candidates.
    """

    span = 1

    def __init__(self, clock, rallies, name="scripted-ball-v1"):
        self.clock, self.rallies, self.name = clock, rallies, name

    def prepare(self, _image):
        """The frame's number and time."""
        return (self.clock.number, self.clock.pts)

    def detect(self, _before, current, _after):
        """The ball (unless missed) and clutter, best first."""
        number, pts = current
        found = []
        ball = self.rallies.ball_at(pts)
        if ball is not None and number % 11 != 0:
            found.append(BallCandidate(ball[0], 0.8 + 0.01 * (number % 7), ball[1]))
        # A fixed light that blinks, and a wandering speck.
        if number % 3 == 0:
            found.append(BallCandidate((120.0, 80.0), 0.35, 6.0))
        found.append(BallCandidate((400.0 + 37.0 * (number % 13), 300.0), 0.2, 0.0))
        return sorted(found, key=lambda c: -c.score)


class FollowingPlayers:
    """A person detector that sees both players where the script puts them."""

    name = "following-v1"

    def __init__(self, clock, rallies, calibration):
        self.clock, self.rallies, self.calibration = clock, rallies, calibration
        self.region = players.player_region(calibration)

    def detect(self, _image):
        """Both players, as boxes inside the player region."""
        left, top, _, _ = self.region
        out = []
        for side in ("near", "far"):
            box = rally.person_box(self.calibration, self.rallies.feet_at(self.clock.pts, side))
            shifted = (box[0] - left, box[1] - top, box[2] - left, box[3] - top)
            out.append(PersonDetection(tuple(float(v) for v in shifted), 0.9))
        return out


def make_tracker(camera, calibration, tmp_path, config=None, **stages):
    """A pipeline whose ball, people and sounds are scripted but whose rules are real."""
    clock = Clock()
    rallies = ScriptedRallies(camera)
    video = SyntheticVideo(duration=DURATION, fps=FPS)

    def frames(path, start, end, index):
        """The synthetic video's frames, setting the shared clock as each is handed out."""
        for frame in video.frames(path, start, end, index):
            clock.pts, clock.number = frame.pts, frame.index
            yield frame

    def audio(_video, start, end):
        """A crack at every scripted hit, and one stray noise per rally."""
        times = sorted(rallies.hits_between(start, end) + [s + 2.05 for s in STARTS])
        times = [t for t in times if start <= t <= end]
        return AudioOnsets(np.array(times, dtype=float), np.full(len(times), 2.0))

    parts = dict(
        person_detector=FollowingPlayers(clock, rallies, calibration),
        use_pose=False,
        ball_detector=lambda _cal, _fps: ScriptedBallDetector(clock, rallies),
        audio_reader=audio,
        frame_reader=frames,
        video_loader=video.load,
        calibrator=lambda _video, _at: CalibrationResult(calibration, None, calibration.quality),
    )
    parts.update(stages)
    config = config or TrackerConfig(
        pipeline=PipelineConfig(chunk_seconds=10.0, overlap_seconds=3.0)
    )
    imports = ImportConfig(pending_dir=tmp_path / "pending", db_path=tmp_path / "rally.db")
    pipeline = tp.TrackerPipeline(config, imports, tp.TrackerStages(**parts))
    return pipeline, SimpleNamespace(clock=clock, rallies=rallies, audio=audio)


def track(pipeline, tmp_path):
    """Tracks and stages the scripted video; returns the work folder."""
    path = pipeline.ingest(
        tmp_path / "match.mp4", SETUP, date="2026-08-21", opponent="Guest", result="W"
    )
    source = pipeline._load_video(tmp_path / "match.mp4")
    first, last = float(source.index.pts[0]), float(source.index.pts[-1])
    assert path.exists()
    return pipeline.work_folder(source, first, last)


@pytest.fixture(scope="module")
def tracked(tmp_path_factory, camera):
    """One real-rules tracking run of the scripted video, shared by the tests."""
    from .conftest import exact_calibration

    calibration = exact_calibration(camera)
    tmp_path = tmp_path_factory.mktemp("replay")
    pipeline, fakes = make_tracker(camera, calibration, tmp_path)
    folder = track(pipeline, tmp_path)
    return SimpleNamespace(
        folder=folder, pipeline=pipeline, fakes=fakes, calibration=calibration, tmp=tmp_path
    )


# --------------------------------------------------------------------------
# The key proof
# --------------------------------------------------------------------------


def test_replay_with_unchanged_settings_reproduces_every_chunk_exactly(tracked):
    store = tp.CheckpointStore(tracked.folder)
    indexes = replay.sidecar_indexes(tracked.folder)
    assert indexes == [0, 1, 2]
    totals = {"hits": 0, "bounces": 0, "nets": 0}
    for index in indexes:
        result = replay.replay_chunk(tracked.folder, index, tracked.pipeline.config)
        checkpoint = store.load_chunk(index)
        # Exactly the same events, field for field, in the same order.
        assert result.hits == checkpoint.hits
        assert result.bounces == checkpoint.bounces
        assert result.nets == checkpoint.nets
        # And the linked ball path is the one the checkpoint kept, frame for frame.
        packed = CompactBallTrack.from_track(
            result.ball,
            keep=checkpoint.window.owns,
            segment_offset=index * tp._SEGMENT_STRIDE,
        )
        for name in ("frame_numbers", "frame_pts", "state", "confidence", "image_xy", "segment"):
            assert np.array_equal(
                getattr(packed, name), getattr(checkpoint.ball, name), equal_nan=True
            ), name
        assert packed.source == checkpoint.ball.source == "scripted-ball-v1"
        assert result.changed == () and result.audio == "cached" and result.notes == ()
        comparisons = replay.compare(result)
        assert all(item.identical for item in comparisons)
        for item in comparisons:
            totals[item.kind] += item.replay
    # The proof is only worth something if the rules actually found events.
    assert totals["hits"] >= 6 and totals["bounces"] >= 3


def test_the_sidecar_holds_exactly_what_linking_consumed(
    camera, calibration, tmp_path, monkeypatch
):
    consumed = []
    real = tp.link_candidates

    def spy(frames, *args, **kwargs):
        """Keeps what linking was given."""
        consumed.append(tuple(frames))
        return real(frames, *args, **kwargs)

    monkeypatch.setattr(tp, "link_candidates", spy)
    # A dead stretch splits the stream mid-chunk (stream.finish, a fresh stream).
    config = TrackerConfig(
        pipeline=PipelineConfig(chunk_seconds=10.0, overlap_seconds=3.0),
        dead_time=DeadTimeConfig(enabled=True),
    )
    pipeline, _ = make_tracker(camera, calibration, tmp_path, config=config)
    pipeline._dead_time = lambda _video, start, end: DeadTimePlan(
        start, end, ((start, 5.0), (8.0, end)), ((5.0, 8.0),), 0, {}
    )
    folder = track(pipeline, tmp_path)
    assert len(consumed) == 3
    for index, frames in enumerate(consumed):
        sidecar = replay.load_sidecar(folder / f"chunk_{index:04d}_candidates.npz")
        assert sidecar.frames == frames
    # The split left unsearched frames inside chunk 0, which were kept as they were.
    first = consumed[0]
    unsearched = [f.pts for f in first if not f.searched]
    assert any(4.9 < pts < 5.1 for pts in unsearched)
    assert all(not (5.0 <= f.pts < 8.0) for f in first)
    # And replay still reproduces the chunk across the split.
    for index in range(3):
        result = replay.replay_chunk(folder, index, config)
        assert all(item.identical for item in replay.compare(result))


def test_the_sidecar_records_what_it_belongs_to(tracked):
    sidecar = replay.load_sidecar(tracked.folder / "chunk_0001_candidates.npz")
    manifest = tp.CheckpointStore(tracked.folder).read_manifest()
    meta = sidecar.meta
    assert meta["format"] == replay.SIDECAR_FORMAT and meta["chunk"] == 1
    assert meta["video_checksum"] == manifest["video_checksum"]
    assert meta["fingerprint"] == manifest["fingerprint"]
    assert meta["ball_source"] == "scripted-ball-v1"
    assert meta["audio"] == "cached" and len(sidecar.audio.times) > 0
    # The whole read window, overlap included.
    window = sidecar.window
    assert window.read_start == pytest.approx(7.0) and window.read_end == pytest.approx(23.0)
    assert sidecar.frames[0].pts == pytest.approx(7.0)
    assert sidecar.frames[-1].pts == pytest.approx(23.0)
    assert meta["frames"] == len(sidecar.frames)
    assert meta["candidates"] == sum(len(f.candidates) for f in sidecar.frames)
    # The players' inputs include the overlap on both sides.
    assert sidecar.players.near[0].pts < window.start
    assert sidecar.players.near[-1].pts > window.end


# --------------------------------------------------------------------------
# With other settings
# --------------------------------------------------------------------------


def test_replay_uses_the_current_settings_and_says_which_changed(tracked):
    config = tracked.pipeline.config
    stricter = replace(config, events=replace(config.events, audio_min_strength=99.0))
    result = replay.replay_chunk(tracked.folder, 1, stricter)
    assert result.changed == ("events",)
    assert any("audio settings" in note for note in result.notes)
    lines = replay.describe(result, replay.compare(result))
    assert "settings changed since tracking: events" in lines[0]
    assert any("NOTE:" in line for line in lines)


def test_fresh_audio_can_be_given_instead_of_the_cached_onsets(tracked):
    silent = replay.replay_chunk(tracked.folder, 0, tracked.pipeline.config, audio=None)
    assert silent.audio == "none"
    heard = replay.replay_chunk(
        tracked.folder, 0, tracked.pipeline.config, audio=tracked.fakes.audio(None, 0.0, 13.0)
    )
    assert heard.audio == "reread"
    assert all(item.identical for item in replay.compare(heard))


def test_a_differing_replay_is_reported_with_its_times(tracked):
    config = tracked.pipeline.config

    # No players: no kink can be attributed, so no hits.
    def no_players(ball, _players, calibration, audio, events_config):
        """The real rules, without the players."""
        from tracking import events

        return events.detect_events(ball, None, calibration, audio, events_config)

    result = replay.replay_chunk(tracked.folder, 0, config, event_detector=no_players)
    hits = replay.compare(result)[0]
    assert hits.checkpoint > 0 and hits.replay == 0 and not hits.identical
    assert len(hits.only_checkpoint) == hits.checkpoint
    line = replay.describe(result, replay.compare(result))[1]
    assert "differs" in line and "only in checkpoint at" in line


def test_a_changed_event_is_listed_as_changed_not_missing():
    window = replace(_window(), index=0)
    hit = SimpleNamespace(pts=1.0, side="near", to_dict=lambda: {"pts": 1.0, "c": 1})
    other = SimpleNamespace(pts=1.0, side="near", to_dict=lambda: {"pts": 1.0, "c": 2})
    extra = SimpleNamespace(pts=2.0, side="far", to_dict=lambda: {"pts": 2.0})
    checkpoint = SimpleNamespace(hits=(hit,), bounces=(), nets=())
    result = SimpleNamespace(
        checkpoint=checkpoint,
        hits=(other, extra),
        bounces=(),
        nets=(),
        window=window,
        changed=(),
        audio="cached",
        notes=(),
    )
    hits = replay.compare(result)[0]
    assert hits.changed == (1.0,) and hits.same == 0 and not hits.identical
    many = replay._times(list(range(10)))
    assert many.endswith("(+2 more)")
    line = replay.describe(result, replay.compare(result))[1]
    assert "changed at 1.00s" in line and "only in replay at 2.00s" in line


def _window():
    from tracking.stitch import ChunkWindow

    return ChunkWindow(0, 0.0, 10.0, 0.0, 13.0)


# --------------------------------------------------------------------------
# Refusals
# --------------------------------------------------------------------------


def _copy_run(tracked, tmp_path):
    """A private copy of the tracked work folder, to tamper with."""
    import shutil

    copy = tmp_path / "work"
    shutil.copytree(tracked.folder, copy)
    return copy


def test_a_sidecar_from_another_run_is_refused(tracked, tmp_path):
    folder = _copy_run(tracked, tmp_path)
    store = tp.CheckpointStore(folder)
    manifest = store.read_manifest()
    store.write_manifest({**manifest, "fingerprint": "0" * 16})
    with pytest.raises(replay.SidecarMismatchError, match="tracker fingerprint"):
        replay.replay_chunk(folder, 0)
    store.write_manifest({**manifest, "video_checksum": "beef"})
    with pytest.raises(replay.SidecarMismatchError, match="video checksum"):
        replay.replay_chunk(folder, 0)
    store.manifest_path.unlink()
    with pytest.raises(replay.SidecarMismatchError, match="no readable manifest"):
        replay.replay_chunk(folder, 0)


def test_a_sidecar_for_another_window_is_refused(tracked, tmp_path):
    folder = _copy_run(tracked, tmp_path)
    # Chunk 1's sidecar where chunk 0's belongs.
    (folder / "chunk_0000_candidates.npz").unlink()
    (folder / "chunk_0001_candidates.npz").rename(folder / "chunk_0000_candidates.npz")
    with pytest.raises(replay.SidecarMismatchError, match="window"):
        replay.replay_chunk(folder, 0)


def _rewrite_meta(path: Path, **changes):
    """Rewrites a sidecar's metadata in place."""
    with np.load(path, allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    meta = json.loads(str(arrays["meta"]))
    meta.update(changes)
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **arrays)


def test_a_sidecar_of_another_format_or_unreadable_is_refused(tracked, tmp_path):
    folder = _copy_run(tracked, tmp_path)
    path = folder / "chunk_0000_candidates.npz"
    _rewrite_meta(path, format=99)
    with pytest.raises(replay.SidecarMismatchError, match="format 99"):
        replay.load_sidecar(path)
    path.write_bytes(b"not a zip")
    with pytest.raises(replay.SidecarError, match="unreadable"):
        replay.load_sidecar(path)
    with pytest.raises(replay.SidecarError, match="No candidate sidecar"):
        replay.load_sidecar(folder / "chunk_0042_candidates.npz")
    with pytest.raises(replay.SidecarError, match="no readable checkpoint"):
        replay.replay_chunk(folder, 42)


def test_a_sidecar_with_broken_player_inputs_is_refused(tracked, tmp_path):
    folder = _copy_run(tracked, tmp_path)
    path = folder / "chunk_0000_candidates.npz"
    with np.load(path, allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    np.savez_compressed(path, **{**arrays, "players": np.frombuffer(b"junk", dtype=np.uint8)})
    with pytest.raises(replay.SidecarError, match="unreadable player inputs"):
        replay.load_sidecar(path)
    import pickle

    junk = np.frombuffer(pickle.dumps({"not": "players"}), dtype=np.uint8)
    np.savez_compressed(path, **{**arrays, "players": junk})
    with pytest.raises(replay.SidecarError, match="no player inputs"):
        replay.load_sidecar(path)


def test_a_run_without_a_calibration_cannot_be_replayed(tracked, tmp_path, monkeypatch):
    folder = _copy_run(tracked, tmp_path)
    (folder / "calibration.json").unlink()
    real = tp.CheckpointStore.load_chunk

    def without(self, index):
        """The checkpoint as an old one, carrying no calibration."""
        return replace(real(self, index), calibration=None)

    monkeypatch.setattr(tp.CheckpointStore, "load_chunk", without)
    with pytest.raises(replay.SidecarError, match="No calibration"):
        replay.replay_chunk(folder, 0)


# --------------------------------------------------------------------------
# Writing (and not writing) sidecars
# --------------------------------------------------------------------------


def test_sidecars_can_be_switched_off_and_a_stale_one_is_removed(camera, calibration, tmp_path):
    config = TrackerConfig(
        pipeline=PipelineConfig(chunk_seconds=10.0, overlap_seconds=3.0, save_candidates=False)
    )
    pipeline, _ = make_tracker(camera, calibration, tmp_path, config=config)
    source = pipeline._load_video(tmp_path / "match.mp4")
    folder = pipeline.work_folder(source, 0.0, DURATION)
    folder.mkdir(parents=True)
    stale = folder / "chunk_0000_candidates.npz"
    stale.write_bytes(b"from an earlier tracking of this chunk")
    track(pipeline, tmp_path)
    assert not list(folder.glob("*_candidates.npz"))
    timing = json.loads((folder / "chunk_0000_timing.json").read_text(encoding="utf-8"))
    assert timing["candidates"] is None


def test_a_sidecar_that_cannot_be_written_never_stops_the_run(
    camera, calibration, tmp_path, monkeypatch, caplog
):
    def refuse(*_args, **_kwargs):
        """A full disk."""
        raise OSError("disk full")

    monkeypatch.setattr(replay, "save_sidecar", refuse)
    pipeline, _ = make_tracker(camera, calibration, tmp_path)
    folder = track(pipeline, tmp_path)
    assert not list(folder.glob("*_candidates.npz"))
    assert "Could not write chunk 0's candidates" in caplog.text


def test_candidates_that_cannot_be_packed_never_stop_the_run(
    camera, calibration, tmp_path, monkeypatch, caplog
):
    def refuse(_frames):
        """A candidate of a shape nobody expected."""
        raise TypeError("odd candidate")

    monkeypatch.setattr(replay, "pack_candidates", refuse)
    pipeline, _ = make_tracker(camera, calibration, tmp_path)
    folder = track(pipeline, tmp_path)
    assert not list(folder.glob("*_candidates.npz"))
    assert "Could not pack chunk 0's candidates" in caplog.text
    assert len(list(folder.glob("chunk_*.pkl"))) == 3


def test_candidates_round_trip_exactly_through_their_arrays():
    frames = (
        FrameCandidates(7, 0.1, (), searched=False),
        FrameCandidates(
            8,
            0.116666,
            (
                BallCandidate((np.float32(10.25), 20.5), np.float32(0.75), 4.0),
                BallCandidate((1e-7, 539.999), 0.1),
            ),
        ),
        FrameCandidates(9, 0.13333333333333333, ()),
    )
    packed = replay.pack_candidates(frames)
    assert packed["count"].tolist() == [0, 2, 0]
    assert replay.unpack_candidates(packed) == frames
    assert replay.unpack_candidates(replay.pack_candidates(())) == ()
    broken = dict(packed, x=packed["x"][:1])
    with pytest.raises(replay.SidecarError, match="do not fit"):
        replay.unpack_candidates(broken)


def test_a_folder_lists_its_sidecars(tmp_path):
    for name in (
        "chunk_0002_candidates.npz",
        "chunk_0000_candidates.npz",
        "chunk_x_candidates.npz",
    ):
        (tmp_path / name).write_bytes(b"")
    assert replay.sidecar_indexes(tmp_path) == [0, 2]


def test_the_settings_a_replay_compares_cover_linking_and_events():
    config = TrackerConfig()
    names = replay.settings_reprs(config)
    assert set(names) == {"ball", "events", "players", "stitch_margin_seconds"}
    assert (
        replay.audio_settings(replace(config, events=EventConfig(audio_min_strength=1.5)))[
            "audio_min_strength"
        ]
        == 1.5
    )


# --------------------------------------------------------------------------
# Linking once, events many times; a replay as a checkpoint
# --------------------------------------------------------------------------


def test_linking_once_then_replaying_events_matches_a_whole_replay(tracked):
    config = tracked.pipeline.config
    linked = replay.link_chunk(tracked.folder, 1, config)
    assert linked.audio_source == "cached" and linked.notes == ()
    assert linked.checkpoint.window.index == 1
    whole = replay.replay_chunk(tracked.folder, 1, config)
    again = replay.replay_linked(linked, config)
    assert again.hits == whole.hits and again.bounces == whole.bounces
    assert again.nets == whole.nets and again.changed == ()
    # Only the events change when only event settings do; the ball is reused.
    blind = replace(config, events=replace(config.events, min_kink_mps=1e6))
    stricter = replay.replay_linked(linked, blind)
    assert stricter.changed == ("events",)
    assert len(stricter.events.hits) < len(again.events.hits)
    frames = [o.frame for o in again.events.ball.observations]
    assert [o.frame for o in stricter.events.ball.observations] == frames


def test_a_linked_chunk_carries_fresh_audio_and_its_notes(tracked):
    config = tracked.pipeline.config
    silent = replay.link_chunk(tracked.folder, 0, config, audio=None)
    assert silent.audio is None and silent.audio_source == "none"
    deaf = replace(config, events=replace(config.events, audio_min_strength=99.0))
    noted = replay.link_chunk(tracked.folder, 0, deaf)
    assert any("audio settings" in note for note in noted.notes)
    assert replay.replay_linked(noted, deaf).notes == noted.notes


def test_replay_linked_uses_the_shipped_settings_when_given_none(tracked):
    linked = replay.link_chunk(tracked.folder, 0, tracked.pipeline.config)
    seen = []

    def spy(ball, players, calibration, audio, events_config):
        """Records the event settings the rules were given."""
        seen.append(events_config)
        from tracking import events

        return events.detect_events(ball, players, calibration, audio, events_config)

    replay.replay_linked(linked, event_detector=spy)
    assert seen == [EventConfig()]


def test_an_unchanged_replay_as_a_checkpoint_is_the_checkpoint(tracked):
    store = tp.CheckpointStore(tracked.folder)
    for index in replay.sidecar_indexes(tracked.folder):
        checkpoint = store.load_chunk(index)
        rebuilt = replay.replayed_checkpoint(
            replay.replay_chunk(tracked.folder, index, tracked.pipeline.config)
        )
        assert rebuilt.hits == checkpoint.hits and rebuilt.bounces == checkpoint.bounces
        assert rebuilt.nets == checkpoint.nets and rebuilt.discards == checkpoint.discards
        assert rebuilt.discarded_kinks == checkpoint.discarded_kinks
        for name in ("frame_numbers", "frame_pts", "state", "confidence", "image_xy", "segment"):
            assert np.array_equal(
                getattr(rebuilt.ball, name), getattr(checkpoint.ball, name), equal_nan=True
            ), name
        # What was decided before the events is kept as it was.
        assert rebuilt.near == checkpoint.near and rebuilt.poses == checkpoint.poses
        assert rebuilt.window == checkpoint.window


def test_a_replay_with_other_settings_replaces_the_checkpoints_events(tracked):
    config = tracked.pipeline.config
    blind = replace(config, events=replace(config.events, min_kink_mps=1e6))
    result = replay.replay_chunk(tracked.folder, 0, blind)
    rebuilt = replay.replayed_checkpoint(result)
    assert rebuilt.hits == result.hits != result.checkpoint.hits
    assert rebuilt.bounces == result.bounces


def test_a_replay_whose_discards_were_capped_keeps_their_count(tracked):
    result = replay.replay_chunk(tracked.folder, 0, tracked.pipeline.config)
    capped = replace(result, events=replace(result.events, discarded_kinks=10_000))
    assert replay.replayed_checkpoint(capped).discarded_kinks == 10_000
