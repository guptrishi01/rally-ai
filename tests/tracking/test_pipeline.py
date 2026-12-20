"""Tests for the tracker pipeline: one video in, one staged match out.

No test loads a model, calls an API or decodes the real recording. Video
is either synthetic (`SyntheticVideo` hands out tiny frames and a PTS
index without ffmpeg) or a tiny lavfi clip; people, the ball, events and
strokes are injected fakes that replay a scripted set (`test_assemble`'s
6-4 set), so what the pipeline stages can be compared exactly with what
`assemble` makes of the same events in one pass.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from swingvision_import import footage, review
from swingvision_import.config import ImportConfig
from swingvision_import.load import UnresolvedReviewError
from swingvision_import.pipeline import SwingVisionImportPipeline
from tracking import assemble, conditions, court, events, models, players, stitch
from tracking import ball as ball_stage
from tracking import pipeline as tp
from tracking.assemble import MatchSetup, TrackingBlock
from tracking.calibrate import CalibrationResult
from tracking.config import (
    BallConfig,
    DeadTimeConfig,
    PipelineConfig,
    PlayerConfig,
    RetrainingConfig,
    TrackerConfig,
)
from tracking.events import EventTrack
from tracking.players import PersonDetection
from tracking.provenance import Provenance, Tagged
from tracking.strokes import Pose, StrokeLabel
from tracking.video import PtsIndex, VideoFrame, VideoInfo, VideoSource

from . import points as P
from .conftest import SIZE, exact_calibration, ground_homography, make_camera
from .test_assemble import a_set

SETUP = MatchSetup.from_start_end("Host", "Guest", "near")
REFERENCE = (70, 110, 140)


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------


class SyntheticVideo:
    """A recording with no file behind it: a PTS index and tiny frames.

    Attributes:
        reads: (start, end) of every stretch decoded.
        loads: How many times the video was opened.
    """

    def __init__(
        self, duration=1200.0, fps=5.0, colour=REFERENCE, size=SIZE, vfr=False, shape=(9, 16)
    ):
        self.times = np.arange(0.0, duration + 1e-9, 1.0 / fps)
        self.fps, self.size, self.vfr = fps, size, vfr
        image = np.empty((*shape, 3), dtype=np.uint8)
        image[:] = colour
        image.setflags(write=False)
        self.image = image
        self.reads: list[tuple[float, float]] = []
        self.loads = 0

    def load(self, path):
        """Stands in for `video.load_video`."""
        self.loads += 1
        index = PtsIndex(self.times)
        info = VideoInfo(
            path=Path(path),
            width=self.size[0],
            height=self.size[1],
            rotation=0,
            codec="fake",
            nominal_fps=self.fps,
            average_fps=self.fps,
            duration=float(self.times[-1]),
            start_time=0.0,
            frame_count=len(self.times),
            is_vfr=self.vfr,
        )
        return VideoSource(info, index, index.stats(), "c0ffee" * 10)

    def frames(self, _path, start, end, index):
        """Stands in for `video.iter_frames`."""
        self.reads.append((start, end))
        for number in range(len(self.times)):
            pts = float(self.times[number])
            if start - 1e-9 <= pts <= end + 1e-9:
                yield VideoFrame(pts, self.image, number if index is not None else None)


class StandingPlayers:
    """A person detector that sees both players standing still at their ends."""

    name = "standing-v1"

    def __init__(self, calibration, near=(1.0, -0.5), far=(-1.0, 24.3)):
        left, top, _, _ = players.player_region(calibration)
        self.boxes = []
        for spot in (near, far):
            foot = calibration.to_image(np.array(spot, dtype=float))
            box = (foot[0] - 20, foot[1] - 80, foot[0] + 20, foot[1])
            self.boxes.append((box[0] - left, box[1] - top, box[2] - left, box[3] - top))
        self.calls = 0

    def detect(self, _image):
        """Both players, every time."""
        self.calls += 1
        return [PersonDetection(tuple(float(v) for v in box), 0.9) for box in self.boxes]


class NoBall:
    """A ball detector that never finds anything."""

    name = "no-ball-v1"
    span = 1

    def prepare(self, _image):
        """Nothing to prepare."""
        return None

    def detect(self, _before, _current, _after):
        """No candidates."""
        return []


class ScriptedEvents:
    """Replays a scripted event track, seen through each chunk's window.

    Attributes:
        windows: (first, last) frame time of every stretch it was asked
            about - one per chunk tracked.
    """

    def __init__(self, track: EventTrack, jitter=None):
        self.track = track
        self.jitter = jitter or (lambda pts, low, high: 0.0)
        self.windows: list[tuple[float, float]] = []

    def __call__(self, ball, _players, _calibration, _audio, config):
        """Gives the scripted events inside the ball track's stretch."""
        low, high = float(ball.frame_pts[0]), float(ball.frame_pts[-1])
        self.windows.append((low, high))
        hits = [
            replace(h, pts=h.pts + self.jitter(h.pts, low, high))
            for h in self.track.hits
            if low <= h.pts <= high
        ]
        bounces = [b for b in self.track.bounces if low <= b.pts <= high]
        nets = [n for n in self.track.nets if low <= n.pts <= high]
        shots, kept = events.join_shots(hits, bounces, nets, config)
        return EventTrack(tuple(hits), tuple(kept), tuple(nets), tuple(shots), ball, config)


class ScriptedStrokes:
    """A stroke classifier that names each hit as the script did."""

    name = "scripted-strokes-v1"

    def __init__(self, track, labels):
        self.by_time = [(h.pts, label.stroke.value) for h, label in zip(track.hits, labels)]
        self.contexts = []

    def classify(self, context):
        """The scripted stroke of the nearest scripted hit."""
        self.contexts.append(context)
        _, stroke = min(self.by_time, key=lambda pair: abs(pair[0] - context.hit.pts))
        sure = None if stroke == "unknown" else 0.7
        return StrokeLabel(
            context.index, Tagged(stroke, Provenance.MEASURED, sure, "test"), None, "scripted"
        )


class FixedPose:
    """A pose estimator that always finds the same keypoints."""

    name = "fixed-pose-v1"

    def __init__(self):
        self.calls = 0

    def estimate(self, _image, box):
        """Seventeen keypoints inside the box."""
        self.calls += 1
        points = np.tile([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], (17, 1))
        return Pose(keypoints=points, confidence=np.full(17, 0.9))


def _ok(calibration):
    """A calibrator that always succeeds with `calibration`."""
    calls = []

    def calibrator(_video, at):
        calls.append(at)
        return CalibrationResult(calibration, None, calibration.quality)

    calibrator.calls = calls
    return calibrator


@pytest.fixture
def scripted():
    """The 6-4 set, as events and their stroke labels."""
    return P.build(*a_set())


@pytest.fixture
def import_config(tmp_path):
    """Staging into a scratch folder, never the real pending folder."""
    return ImportConfig(
        pending_dir=tmp_path / "pending",
        db_path=tmp_path / "rally.db",
    )


def make_pipeline(
    calibration,
    scripted,
    import_config,
    video=None,
    config=None,
    jitter=None,
    **stages,
):
    """A pipeline wired to fakes; returns it with its fakes."""
    video = video or SyntheticVideo()
    track, labels = scripted
    fakes = SimpleNamespace(
        video=video,
        people=StandingPlayers(calibration),
        events=ScriptedEvents(track, jitter),
        strokes=ScriptedStrokes(track, labels),
        calibrator=_ok(calibration),
    )
    parts = dict(
        person_detector=fakes.people,
        use_pose=False,
        ball_detector=lambda _cal, _fps: NoBall(),
        stroke_classifier=fakes.strokes,
        event_detector=fakes.events,
        audio_reader=lambda *_: None,
        frame_reader=video.frames,
        video_loader=video.load,
        calibrator=fakes.calibrator,
    )
    parts.update(stages)
    config = config or TrackerConfig(pipeline=PipelineConfig(chunk_seconds=300.0))
    return tp.TrackerPipeline(config, import_config, tp.TrackerStages(**parts)), fakes


def ingest(pipeline, tmp_path, **kwargs):
    """Stages the scripted match from the synthetic video."""
    arguments = dict(date="2026-08-21", opponent="Guest", result="W")
    arguments.update(kwargs)
    return pipeline.ingest(tmp_path / "match.mp4", SETUP, **arguments)


def one_pass_rows(scripted):
    """What `assemble` makes of the scripted events directly, as dicts."""
    track, labels = scripted
    match = assemble.assemble(track, labels, SETUP, tracking_start=0.0)
    return [asdict(row) for row in match.export.shots]


# --------------------------------------------------------------------------
# Staging, end to end
# --------------------------------------------------------------------------


def test_a_tracked_video_is_staged_exactly_like_an_import(
    calibration, scripted, import_config, tmp_path
):
    pipeline, fakes = make_pipeline(calibration, scripted, import_config)
    path = ingest(pipeline, tmp_path, energy_rating=4)

    record = review.load_pending(path)
    assert path.parent == import_config.pending_dir
    assert record.source_file == str((tmp_path / "match.mp4").resolve())
    assert record.energy_rating == 4
    points = [p for s in record.sets for p in s.points]
    assert len(points) == 40
    (the_set,) = record.sets
    # No score was entered, so the tally counts only the games whose winner
    # the tracker knows - not the first and last, which may be cut short -
    # and says so.
    assert (the_set.games_won, the_set.games_lost) == (4, 4)
    score = record.tracking["score"]["sets"][0]
    assert (score["source"], score["games"], score["unknown_games"]) == ("known_winners", 10, 2)
    assert score["game_winners"][0] is None and score["game_winners"][1] == "guest"
    assert record.import_notes[1].startswith("UNDETERMINED - the set score")
    assert "counts ONLY the games whose winner is known" in record.import_notes[1]
    assert all(p.point_won is not None and p.point_end_type for p in points)  # all seen
    assert record.shot_pattern_summary["points_with_known_winner"] == 40.0
    assert all(p.needs_review for p in points)
    assert len(review.unresolved_flags(record)) == 40
    # The rows staged are the rows a single pass of assemble emits.
    assert record.tracking["shots"] == one_pass_rows(scripted)
    assert record.tracking["producer"] == "independent-tracker"
    assert record.tracking["clock"]["offset_seconds"] == 0.0
    assert record.tracking["models"]["strokes"] == "scripted-strokes-v1"
    assert len(fakes.events.windows) == 4  # 1200s in 300s chunks
    # Every point carries its own attempt's trace.
    assert all(p.tracking["number"] == p.source_point_number for p in points)
    assert all(p.tracking["shots"] for p in points)
    # The notes say where the match came from and how much was tracked.
    assert record.import_notes[0].startswith("Staged by the independent tracker")
    notes = record.import_notes
    assert any(n.startswith("Tracked ") and "with confidence" in n for n in notes)
    assert any("4 chunks" in note for note in record.import_notes)


def test_the_tracking_block_loads_back_and_round_trips(
    calibration, scripted, import_config, tmp_path
):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    record = review.load_pending(ingest(pipeline, tmp_path))
    block = TrackingBlock.from_dict(record.tracking)
    assert block.source == assemble.SOURCE
    assert block.extra["producer"] == "independent-tracker"
    assert len(block.attempts) == 40
    first = block.attempts[0]
    assert first.shots[0].fields["video_time"].provenance is Provenance.MEASURED
    assert isinstance(first.shots[0].fields["hit_xy"].value, tuple)
    assert json.loads(json.dumps(block.to_dict())) == record.tracking
    # A point's block reads back the same way.
    point = record.sets[0].points[0]
    assert assemble.AttemptBlock.from_dict(point.tracking).number == point.source_point_number


def test_chunking_changes_nothing_the_reviewer_sees(calibration, scripted, import_config, tmp_path):
    whole, _ = make_pipeline(
        calibration,
        scripted,
        import_config,
        config=TrackerConfig(pipeline=PipelineConfig(chunk_seconds=5000.0)),
    )
    small, fakes = make_pipeline(
        calibration,
        scripted,
        replace(import_config, pending_dir=tmp_path / "other"),
        config=TrackerConfig(pipeline=PipelineConfig(chunk_seconds=97.0)),
    )
    one = review.load_pending(ingest(whole, tmp_path))
    many = review.load_pending(ingest(small, tmp_path))
    assert len(fakes.events.windows) == 13
    assert many.tracking["shots"] == one.tracking["shots"]
    assert [asdict(s) for s in many.sets] == [asdict(s) for s in one.sets]


def _edge_case(scripted):
    """A chunk length that puts a chunk edge exactly on a scripted hit."""
    track, _ = scripted
    hit = track.hits[25].pts
    return hit, PipelineConfig(chunk_seconds=hit)


@pytest.mark.parametrize(
    "left, right",
    [(-0.01, 0.01), (0.01, -0.01), (0.0, 0.0)],
    ids=["neither-chunk-owns-its-copy", "both-chunks-own-a-copy", "both-agree"],
)
def test_a_hit_on_a_chunk_edge_is_kept_exactly_once(
    calibration, scripted, import_config, tmp_path, left, right
):
    edge, config = _edge_case(scripted)

    def jitter(pts, low, high):
        """The chunk ending at the edge times the hit `left`, the next `right`."""
        if abs(pts - edge) > 1e-9:
            return 0.0
        return left if high < edge + 30 else right

    pipeline, fakes = make_pipeline(
        calibration, scripted, import_config, config=TrackerConfig(pipeline=config), jitter=jitter
    )
    record = review.load_pending(ingest(pipeline, tmp_path))
    times = [row["video_time"] for row in record.tracking["shots"]]
    near_edge = [t for t in times if abs(t - edge) < 0.1]
    assert len(near_edge) == 1
    assert len(times) == len(one_pass_rows(scripted))
    assert record.tracking["run"]["stitch"]["matched"] >= 1


def test_a_killed_run_resumes_without_redoing_finished_chunks(
    calibration, scripted, import_config, tmp_path
):
    pipeline, fakes = make_pipeline(calibration, scripted, import_config)

    class Killed(Exception):
        """Stands in for the OS killing the process."""

    def kill_after_two(progress):
        if progress.stage == "tracking" and progress.chunks_done == 2:
            raise Killed

    with pytest.raises(Killed):
        ingest(pipeline, tmp_path, progress=kill_after_two)
    assert len(fakes.events.windows) == 2
    assert not import_config.pending_dir.joinpath("2026-08-21_Guest.json").exists()

    seen = []
    resumed, again = make_pipeline(calibration, scripted, import_config)
    path = ingest(resumed, tmp_path, progress=seen.append)
    # Only the two unfinished chunks were tracked again.
    assert [round(low) for low, _ in again.events.windows] == [592, 892]
    assert seen[-1].stage == "staged" and seen[-1].chunks_resumed == 2
    record = review.load_pending(path)
    assert record.tracking["shots"] == one_pass_rows(scripted)
    chunks = record.tracking["run"]["chunks"]
    assert [c["resumed"] for c in chunks] == [True, True, False, False]


def test_progress_reports_chunks_and_an_eta(calibration, scripted, import_config, tmp_path):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    seen = []
    ingest(pipeline, tmp_path, progress=seen.append)
    stages = [p.stage for p in seen]
    assert stages[:2] == ["opening", "calibrating"]
    assert stages[-2:] == ["assembling", "staged"]
    tracked = [p for p in seen if p.stage == "tracking"]
    assert tracked[0].eta_seconds is None
    after_one = next(p for p in tracked if p.chunks_done == 1)
    assert after_one.eta_seconds is not None and after_one.seconds_per_video_minute > 0
    assert after_one.video_seconds_done == pytest.approx(300.0)
    assert tracked[-1].chunks_done == tracked[-1].chunks_total == 4


def test_where_a_match_will_be_staged_is_known_before_tracking(
    calibration, scripted, import_config, tmp_path
):
    pipeline, fakes = make_pipeline(calibration, scripted, import_config)
    video = tmp_path / "match.mp4"
    where = pipeline.staged_path(video, date="2026-08-21", opponent="Guest", result="W")
    status = pipeline.progress_path(where)
    assert not where.exists() and fakes.video.loads == 0
    assert ingest(pipeline, tmp_path) == where
    final = json.loads(status.read_text())
    assert final["stage"] == "staged" and final["chunks_done"] == 4
    # Another match against the same opponent that day gets its own file.
    other = pipeline.staged_path(tmp_path / "other.mp4", date="2026-08-21", opponent="Guest",
                                 result="W")
    assert other != where and other.name == "2026-08-21_Guest_2.json"


def test_a_progress_file_that_cannot_be_written_is_only_logged(tmp_path, monkeypatch, caplog):
    tp._write_progress(tmp_path / "status" / "x.json", tp.TrackingProgress("opening"))
    assert json.loads((tmp_path / "status" / "x.json").read_text())["stage"] == "opening"

    def refuse(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(tp, "_atomic_write", refuse)
    tp._write_progress(tmp_path / "y.json", tp.TrackingProgress("opening"))
    assert "disk full" in caplog.text and not (tmp_path / "y.json").exists()


def test_a_staged_video_is_skipped_unless_forced(calibration, scripted, import_config, tmp_path):
    pipeline, fakes = make_pipeline(calibration, scripted, import_config)
    first = ingest(pipeline, tmp_path)
    seen = []
    assert ingest(pipeline, tmp_path, progress=seen.append) == first
    assert fakes.video.loads == 1  # not even opened again
    assert seen[0].stage == "skipped" and "force" in seen[0].message

    forced = ingest(pipeline, tmp_path, force=True)
    assert forced == first
    assert fakes.video.loads == 2
    assert len(fakes.events.windows) == 8  # every chunk tracked again


def test_checkpoints_from_other_settings_are_refused_until_forced(
    calibration, scripted, import_config, tmp_path
):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)

    def kill(progress):
        if progress.stage == "tracking" and progress.chunks_done == 1:
            raise RuntimeError("killed")

    with pytest.raises(RuntimeError):
        ingest(pipeline, tmp_path, progress=kill)
    other = TrackerConfig(
        players=PlayerConfig(stride=6), pipeline=PipelineConfig(chunk_seconds=300.0)
    )
    changed, _ = make_pipeline(calibration, scripted, import_config, config=other)
    with pytest.raises(tp.CheckpointMismatchError, match="fingerprint.*--force"):
        ingest(changed, tmp_path)
    assert review.load_pending(ingest(changed, tmp_path, force=True)).sets


@pytest.mark.parametrize(
    "other_name",
    [
        "ball-heatmap-v1@test [512x288 frame]",
        "ball-heatmap-v1@test [512x288 far(6m) stride 4 dense 0.5s]",
        "motion-ball-v1+ball-heatmap-v1@test [512x288 far(6m)]",
    ],
)
def test_checkpoints_from_another_ball_detector_or_its_settings_are_refused(
    calibration, scripted, import_config, tmp_path, other_name
):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)

    def kill(progress):
        if progress.stage == "tracking" and progress.chunks_done == 1:
            raise RuntimeError("killed")

    with pytest.raises(RuntimeError):
        ingest(pipeline, tmp_path, progress=kill)

    class Other(NoBall):
        name = other_name

    changed, _ = make_pipeline(
        calibration, scripted, import_config, ball_detector=lambda _cal, _fps: Other()
    )
    with pytest.raises(tp.CheckpointMismatchError, match="fingerprint"):
        ingest(changed, tmp_path)
    extended = TrackerConfig(
        ball=BallConfig(extend_backward=True), pipeline=PipelineConfig(chunk_seconds=300.0)
    )
    linked_differently, _ = make_pipeline(calibration, scripted, import_config, config=extended)
    with pytest.raises(tp.CheckpointMismatchError, match="fingerprint"):
        ingest(linked_differently, tmp_path)


def test_a_stale_manifest_with_no_chunks_is_simply_replaced(
    calibration, scripted, import_config, tmp_path
):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    source = SyntheticVideo().load(tmp_path / "match.mp4")
    folder = pipeline.work_folder(source, 0.0, 1200.0)
    tp.CheckpointStore(folder).write_manifest({"fingerprint": "something else"})
    assert ingest(pipeline, tmp_path).exists()


def test_checkpoints_can_be_discarded_once_staged(calibration, scripted, import_config, tmp_path):
    config = TrackerConfig(pipeline=PipelineConfig(chunk_seconds=300.0, keep_checkpoints=False))
    pipeline, _ = make_pipeline(calibration, scripted, import_config, config=config)
    record = review.load_pending(ingest(pipeline, tmp_path))
    assert not Path(record.tracking["run"]["work_folder"]).exists()
    kept, _ = make_pipeline(
        calibration, scripted, replace(import_config, pending_dir=tmp_path / "kept")
    )
    record = review.load_pending(ingest(kept, tmp_path))
    folder = Path(record.tracking["run"]["work_folder"])
    assert folder.parent == tmp_path / "kept" / "tracking_work"
    # Each chunk also leaves its candidate sidecar and timing record, and the run
    # its timing totals (tracking.replay, tracking.timing).
    assert sorted(p.name for p in folder.iterdir()) == [
        "calibration.json",
        *(
            name
            for index in range(4)
            for name in (
                f"chunk_{index:04d}.pkl",
                f"chunk_{index:04d}_candidates.npz",
                f"chunk_{index:04d}_timing.json",
            )
        ),
        "manifest.json",
        "timing_summary.json",
    ]


def test_finalize_refuses_while_any_flag_remains(calibration, scripted, import_config, tmp_path):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    path = ingest(pipeline, tmp_path)
    importer = SwingVisionImportPipeline(import_config)
    with pytest.raises(UnresolvedReviewError):
        importer.finalize(path)
    record = review.load_pending(path)
    points = [(s, p) for s in record.sets for p in s.points]
    for set_record, point in points[:-1]:
        review.confirm_point(
            record,
            set_number=set_record.set_number,
            game_number=point.game_number,
            point_number=point.point_number,
            point_end_type=point.point_end_type,
            point_won=point.point_won,
            net_approach=point.net_approach,
        )
    review.save_pending(record, import_config.pending_dir)
    with pytest.raises(UnresolvedReviewError):
        importer.finalize(path)
    set_record, point = points[-1]
    review.confirm_point(
        record,
        set_number=set_record.set_number,
        game_number=point.game_number,
        point_number=point.point_number,
        point_end_type=point.point_end_type,
        point_won=point.point_won,
        net_approach=point.net_approach,
    )
    review.save_pending(record, import_config.pending_dir)
    assert importer.finalize(path) >= 1


# --------------------------------------------------------------------------
# Calibration: abstain, or the user's own keypoints
# --------------------------------------------------------------------------


def test_an_abstaining_calibration_stops_the_run_and_says_what_to_do(
    calibration, scripted, import_config, tmp_path
):
    refuse = lambda _video, _at: CalibrationResult(None, "The far baseline was not found.")  # noqa: E731
    pipeline, fakes = make_pipeline(calibration, scripted, import_config, calibrator=refuse)
    with pytest.raises(tp.CalibrationFailedError) as caught:
        ingest(pipeline, tmp_path, start=100.0)
    message = str(caught.value)
    assert "at 100.0s" in message and "The far baseline was not found." in message
    assert "Re-aim the camera" in message and "--keypoints" in message
    assert "near_baseline:" in message
    assert fakes.events.windows == []  # nothing tracked
    staged = import_config.pending_dir
    assert not staged.exists() or not list(staged.glob("*.json"))


def _keypoints(camera, size=SIZE):
    """Every doubles keypoint, as a person would mark it."""
    template = court.court_template("doubles")
    names = list(template.keypoints)
    marks = np.array([template.keypoints[name] for name in names], dtype=float)
    pixels = court.project(ground_homography(camera), marks)
    return {name: (float(x), float(y)) for name, (x, y) in zip(names, pixels)}


def test_marked_keypoints_calibrate_instead_of_detection(
    camera, calibration, scripted, import_config, tmp_path
):
    config = TrackerConfig(pipeline=PipelineConfig(chunk_seconds=300.0, check_drift=False))
    never = lambda *_: pytest.fail("automatic calibration was not wanted")  # noqa: E731
    pipeline, _ = make_pipeline(
        calibration, scripted, import_config, config=config, calibrator=never
    )
    marked = tp.ManualKeypoints(_keypoints(camera))
    record = review.load_pending(ingest(pipeline, tmp_path, keypoints=marked))
    assert record.tracking["calibration"]["provenance"] == "user_entered"
    assert record.tracking["shots"] == one_pass_rows(scripted)


@pytest.mark.parametrize(
    "marked, message",
    [
        (lambda kp: tp.ManualKeypoints(kp, image_size=(640, 360)), "640x360 frame"),
        (lambda kp: tp.ManualKeypoints({"nowhere": (1.0, 2.0)}), "Unknown court keypoint"),
        (
            lambda kp: tp.ManualKeypoints(dict(list(kp.items())[:3])),
            "did not give a usable calibration",
        ),
    ],
    ids=["wrong-frame-size", "unknown-name", "too-few-points"],
)
def test_unusable_keypoints_are_refused_with_the_reason(
    camera, calibration, scripted, import_config, tmp_path, marked, message
):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    with pytest.raises(tp.CalibrationFailedError, match=message):
        ingest(pipeline, tmp_path, keypoints=marked(_keypoints(camera)))


def test_keypoints_read_from_either_json_shape(tmp_path):
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({"near_baseline:left_singles": [10, 20]}))
    loaded = tp.ManualKeypoints.from_file(bare)
    assert loaded.points == {"near_baseline:left_singles": (10.0, 20.0)}
    assert loaded.image_size is None and loaded.template_kind == "doubles"
    full = tmp_path / "full.json"
    full.write_text(
        json.dumps({"points": {"far_service:center": [1, 2]}, "image_size": [960, 540],
                    "template": "singles"})
    )
    loaded = tp.ManualKeypoints.from_file(full)
    assert loaded.image_size == (960, 540) and loaded.template_kind == "singles"
    assert loaded.identity().startswith("manual:") and loaded.identity() != tp.ManualKeypoints(
        loaded.points
    ).identity()


@pytest.mark.parametrize(
    "text, message",
    [
        ("{not json", "not valid JSON"),
        ("[1, 2]", "expected a JSON object"),
        ('{"a": [1]}', "must be an \\[x, y\\] pair"),
        ('{"points": {"a": [1, 2]}, "image_size": [3]}', "image_size must be"),
    ],
)
def test_malformed_keypoint_files_are_refused(tmp_path, text, message):
    path = tmp_path / "keypoints.json"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        tp.ManualKeypoints.from_file(path)


# --------------------------------------------------------------------------
# Models: injected, loaded, or fallen back from
# --------------------------------------------------------------------------


def test_without_loadable_models_the_classic_detector_is_used_and_noted(
    calibration, scripted, import_config, tmp_path, monkeypatch
):
    def missing(_config=None):
        raise models.BackendMissingError("no ultralytics here")

    monkeypatch.setattr(models, "load_person_model", missing)
    monkeypatch.setattr(models, "load_pose_model", missing)
    full_size = SyntheticVideo(shape=(SIZE[1], SIZE[0]))
    pipeline, _ = make_pipeline(
        calibration, scripted, import_config, video=full_size, person_detector=None, use_pose=True
    )
    record = review.load_pending(ingest(pipeline, tmp_path))
    assert record.tracking["models"]["person"] == "motion-person-v1"
    assert record.tracking["models"]["pose"] is None
    notes = " ".join(record.import_notes)
    assert "classic motion detector" in notes and "no ultralytics here" in notes
    assert "named from the ball alone" in notes


class _Boxes:
    """Ultralytics-shaped detection output."""

    def __init__(self, boxes=(), scores=()):
        self.xyxy = np.array(boxes, dtype=float).reshape(-1, 4)
        self.conf = np.array(scores, dtype=float)


class _Yolo:
    """An ultralytics-shaped model that finds nobody."""

    def predict(self, *_args, **_kwargs):
        return [SimpleNamespace(boxes=_Boxes(), keypoints=None)]


def test_the_pinned_models_are_loaded_when_none_are_injected(
    calibration, scripted, import_config, tmp_path, monkeypatch
):
    def loaded(name):
        return lambda _config=None: SimpleNamespace(model=_Yolo(), source=f"{name}@fake-1")

    monkeypatch.setattr(models, "load_person_model", loaded("yolo11n"))
    monkeypatch.setattr(models, "load_pose_model", loaded("yolo11n-pose"))
    pipeline, _ = make_pipeline(
        calibration, scripted, import_config, person_detector=None, use_pose=True
    )
    record = review.load_pending(ingest(pipeline, tmp_path))
    assert record.tracking["models"]["person"] == "yolo11n@fake-1"
    assert record.tracking["models"]["pose"] == "yolo11n-pose@fake-1"


def test_poses_are_taken_only_around_kept_hits_and_reach_the_classifier(
    calibration, scripted, import_config, tmp_path
):
    config = TrackerConfig(
        players=PlayerConfig(stride=1), pipeline=PipelineConfig(chunk_seconds=300.0)
    )
    pose = FixedPose()
    pipeline, fakes = make_pipeline(
        calibration, scripted, import_config, config=config, pose_estimator=pose, use_pose=True
    )
    record = review.load_pending(ingest(pipeline, tmp_path))
    assert pose.calls > 0
    assert any(context.poses for context in fakes.strokes.contexts)
    # Pose decoding read short stretches around hits, not whole chunks.
    extra = [(low, high) for low, high in fakes.video.reads if high - low < 60]
    assert extra and all(high - low < 20 for low, high in extra)
    assert record.tracking["models"]["pose"] == "fixed-pose-v1"


def test_hits_close_together_share_one_decoded_stretch(calibration, import_config, tmp_path):
    quick = P.build(P.rally(P.NEAR, "deuce", 5, gap=0.8), start=20.0)
    config = TrackerConfig(
        players=PlayerConfig(stride=1), pipeline=PipelineConfig(chunk_seconds=300.0)
    )
    video = SyntheticVideo(duration=60.0)
    pipeline, _ = make_pipeline(
        calibration, quick, import_config, video=video, config=config,
        pose_estimator=FixedPose(), use_pose=True,
    )
    ingest(pipeline, tmp_path)
    # One read for the chunk, one stretch covering all five hits.
    assert len(video.reads) == 2
    low, high = video.reads[1]
    assert low == pytest.approx(20.0 - 0.35) and high == pytest.approx(23.2 + 0.15)


def test_a_video_without_a_checksum_is_identified_by_size_and_time(
    calibration, scripted, import_config, tmp_path
):
    pipeline, fakes = make_pipeline(calibration, scripted, import_config)
    video = tmp_path / "match.mp4"
    video.write_bytes(b"x")
    source = replace(fakes.video.load(video), checksum=None)
    folder = pipeline.work_folder(source, 0.0, 10.0)
    assert folder.name.startswith("match_") and folder.name.endswith("_0.00-10.00")
    video.write_bytes(b"xy")
    assert pipeline.work_folder(source, 0.0, 10.0) != folder


def test_a_scripted_model_that_never_sees_a_hit_needs_no_pose(
    calibration, scripted, import_config, tmp_path
):
    track, labels = scripted
    empty = (replace(track, hits=(), bounces=(), nets=(), shots=()), labels)
    pose = FixedPose()
    pipeline, _ = make_pipeline(
        calibration, empty, import_config, pose_estimator=pose, use_pose=True
    )
    record = review.load_pending(ingest(pipeline, tmp_path))
    assert pose.calls == 0
    assert record.sets == [] and record.tracking["shots"] == []


# --------------------------------------------------------------------------
# "Retraining recommended"
# --------------------------------------------------------------------------


def _ball(states, confidence=0.6, fps=10.0):
    """A compact ball track from a per-frame state string ("M", "B", ".")."""
    count = len(states)
    code = {"M": stitch.MEASURED_STATE, "B": stitch.BRIDGED_STATE, ".": stitch.UNKNOWN_STATE}
    state = np.array([code[c] for c in states], dtype=np.int8)
    return stitch.CompactBallTrack(
        frame_numbers=np.arange(count),
        frame_pts=np.arange(count) / fps,
        state=state,
        confidence=np.where(state > 0, confidence, 0.0),
        image_xy=np.zeros((count, 2)),
        segment=np.where(state > 0, 0, -1),
        image_size=SIZE,
        source="test",
    )


def _quality(shots=10, unknown=0):
    """An event quality with `unknown` of `shots` results unknown."""
    track = EventTrack((), (), (), (), stitch.CompactBallTrack.concatenate([_ball("M")]))
    found = track.quality()
    results = dict(found.results, unknown=unknown)
    return replace(found, shots=shots, results=results)


def _scene(brightness=120.0, rgb=REFERENCE):
    """A scene summary."""
    return ball_stage.SceneStats(30, brightness, 20.0, tuple(float(v) for v in rgb), -40.0)


def _reference(low=105.0, high=125.0, rgb=(80.0, 120.0, 170.0), tracking=True):
    """A conditions reference measured on daylight footage like the real one."""
    samples = [
        conditions.ConditionSample(float(k), b, 20.0, tuple(v * b / 115.0 for v in rgb), -90.0)
        for k, b in enumerate(np.linspace(low, high, 21))
    ]
    baseline = {"rally_coverage": 0.88, "rally_mean_confidence": 0.43} if tracking else None
    return conditions.build_reference(
        samples,
        video={"name": "reference.mp4", "sha256": "ab" * 32},
        detector="motion-ball",
        measured="2026-11-25",
        method="test",
        tracking=baseline,
    )


def test_good_tracking_in_reference_conditions_recommends_nothing():
    advice = tp.retraining_advice(
        _ball("M" * 100),
        [(0.0, 9.9)],
        _quality(),
        _scene(115.0, (80, 120, 170)),
        None,
        _reference(),
    )
    assert not advice.recommended and advice.note is None
    assert advice.measures["rally_coverage"] == 1.0
    assert not advice.provisional and advice.compared
    assert advice.measures["coverage_floor"] == pytest.approx(0.6 * 0.88, abs=1e-3)


def test_weak_tracking_at_night_recommends_retraining_and_says_why():
    advice = tp.retraining_advice(
        _ball("M" * 20 + "." * 80, confidence=0.2),
        [(0.0, 9.9)],
        _quality(),
        _scene(40.0, (28, 42, 59)),
        None,
        _reference(),
    )
    assert advice.recommended and advice.weak_tracking
    assert advice.note.startswith(
        "Retraining the ball model is suggested: footage much darker than the conditions the "
        "ball detector was tuned on: court brightness 40 against 105-125 on the reference "
        "recording (35% of its median)"
    )
    assert "Ball tracking was also weak here (a ball position in 20% of rally frames" in advice.note
    assert "against 88% and 0.43 on the reference recording" in advice.note
    assert advice.note.endswith(
        "This is informational: nothing is blocked, and every point is reviewed as usual."
    )
    assert advice.conditions and "court colour" not in advice.note


def test_weak_tracking_in_reference_conditions_is_still_flagged():
    advice = tp.retraining_advice(
        _ball("M" * 30 + "." * 70), [(0.0, 9.9)], _quality(), _scene(115.0, (80, 120, 170)),
        None, _reference(),
    )
    assert advice.recommended and advice.conditions == ()
    assert "within the range the ball detector was tuned on" in advice.note


def test_unfamiliar_conditions_alone_recommend_retraining():
    advice = tp.retraining_advice(
        _ball("M" * 100), [(0.0, 9.9)], _quality(), _scene(200.0, (200, 60, 60)), None,
        _reference(),
    )
    assert advice.recommended and not advice.weak_tracking
    assert len(advice.conditions) == 2
    assert "much brighter than the conditions" in advice.note
    assert "court colour unlike the reference's" in advice.note
    assert "has not been tried in these conditions before" in advice.note


def test_unfamiliar_conditions_with_no_rally_found_never_claim_tracking_held_up():
    # The robustness bench's clay-coloured clip: no hit at all, and the note
    # used to say "Ball tracking held up on this match".
    advice = tp.retraining_advice(
        _ball("." * 100), [], _quality(shots=0), _scene(136.0, (171, 130, 73)), None,
        _reference(),
    )
    assert advice.recommended and advice.measures["rally_frames"] == 0
    assert "held up on this match" not in advice.note
    assert "could not be checked: no rally was found" in advice.note


def test_without_a_reference_conditions_are_not_compared_and_thresholds_are_fallbacks():
    advice = tp.retraining_advice(
        _ball("M" * 20 + "." * 80), [(0.0, 9.9)], _quality(), _scene(40.0), None, None
    )
    assert advice.recommended and advice.provisional and not advice.compared
    assert advice.conditions == ()
    assert "coverage thresholds are provisional fallbacks" in advice.note
    assert "could not be compared: no conditions reference is installed" in advice.note
    untracked = tp.retraining_advice(
        _ball("M" * 20 + "." * 80), [(0.0, 9.9)], _quality(), _scene(), None,
        _reference(tracking=False),
    )
    assert untracked.provisional and untracked.compared


def test_many_weak_points_or_unknown_results_count_as_weak_tracking():
    patchy = _ball(("M" * 9 + ".") * 6 + "." * 40)
    stretches = [(k * 1.0, k * 1.0 + 0.9) for k in range(10)]
    advice = tp.retraining_advice(patchy, stretches, _quality(), _scene(), None, None)
    assert "weak on 4 of 10 points" not in (advice.note or "")
    assert advice.measures["weak_points"] == 4
    advice = tp.retraining_advice(_ball("M" * 100), [(0.0, 9.9)], _quality(10, 8), _scene())
    assert advice.recommended and "no result for 80% of shots" in advice.note
    loose = RetrainingConfig(weak_point_share=0.3)
    advice = tp.retraining_advice(patchy, stretches, _quality(), _scene(), loose)
    assert "weak on 4 of 10 points" in advice.note


def test_no_scene_and_no_points_give_no_advice():
    advice = tp.retraining_advice(_ball("."), [], _quality(0), None, None, _reference())
    assert not advice.recommended and advice.measures["scene"] is None
    assert not advice.compared
    assert json.loads(json.dumps(advice.to_dict()))["conditions"] == []


def test_the_shipped_reference_is_the_measured_one():
    reference = conditions.load_reference(RetrainingConfig().reference_path)
    assert reference is not None and reference.samples >= 100
    assert len(reference.video["sha256"]) == 64
    assert reference.tracking["rally_coverage"] > 0.5
    assert reference.brightness.minimum < reference.brightness.p50 < reference.brightness.maximum


def test_a_dark_weakly_tracked_match_carries_the_notice(
    calibration, scripted, import_config, tmp_path
):
    dark = SyntheticVideo(colour=(15, 20, 30))
    pipeline, _ = make_pipeline(calibration, scripted, import_config, video=dark)
    record = review.load_pending(ingest(pipeline, tmp_path))
    notice = record.import_notes[2]
    assert notice.startswith(
        "Retraining the ball model is suggested: footage much darker than the conditions"
    )
    assert record.tracking["retraining"]["recommended"] is True
    assert record.tracking["scene"]["brightness"] < 30


# --------------------------------------------------------------------------
# Notes, ranges and drift
# --------------------------------------------------------------------------


def test_a_partial_run_says_its_score_is_not_the_matchs(
    calibration, scripted, import_config, tmp_path
):
    pipeline, fakes = make_pipeline(calibration, scripted, import_config)
    record = review.load_pending(ingest(pipeline, tmp_path, start=100.0, end=700.0))
    assert record.tracking["range"] == [100.0, 700.0]
    assert any(n.startswith("Only 100-700s of the 1200s recording") for n in record.import_notes)
    assert fakes.events.windows[0][0] == pytest.approx(100.0)
    assert fakes.calibrator.calls[0] == pytest.approx(100.0)
    assert all(row["video_time"] >= 100.0 for row in record.tracking["shots"])


def test_an_empty_range_is_refused(calibration, scripted, import_config, tmp_path):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    with pytest.raises(ValueError, match="Nothing to track"):
        ingest(pipeline, tmp_path, start=1300.0)


def test_dropped_frames_are_noted(calibration, scripted, import_config, tmp_path):
    dropping = SyntheticVideo(vfr=True)
    pipeline, _ = make_pipeline(calibration, scripted, import_config, video=dropping)
    record = review.load_pending(ingest(pipeline, tmp_path))
    assert any("drops frames now and then" in note for note in record.import_notes)


def test_a_camera_that_moved_mid_match_is_noted(
    calibration, scripted, import_config, tmp_path
):
    moved = exact_calibration(make_camera(lateral=0.4))

    def calibrator(_video, at):
        if at < 1.0:
            return CalibrationResult(calibration, None)
        if at < 400:
            return CalibrationResult(None, "players in the way")
        if at < 700:
            raise tp.video_stage.VideoUnreadableError("decode failed")
        return CalibrationResult(moved, None)

    pipeline, _ = make_pipeline(calibration, scripted, import_config, calibrator=calibrator)
    record = review.load_pending(ingest(pipeline, tmp_path))
    chunks = record.tracking["run"]["chunks"]
    assert [c["drift_px"] is None for c in chunks] == [True, True, True, False]
    assert chunks[3]["drift_px"] > 6
    note = next(n for n in record.import_notes if n.startswith("The court moved"))
    assert "from about 900s" in note
    # The fake video has no file to judge the new fit on: it is not used.
    assert "could not be checked against the footage" in note


# --------------------------------------------------------------------------
# Checkpoints that cannot be read
# --------------------------------------------------------------------------


def test_unreadable_checkpoints_are_tracked_again(calibration, scripted, import_config, tmp_path):
    pipeline, fakes = make_pipeline(calibration, scripted, import_config)

    def kill(progress):
        if progress.stage == "tracking" and progress.chunks_done == 3:
            raise RuntimeError("killed")

    with pytest.raises(RuntimeError):
        ingest(pipeline, tmp_path, progress=kill)
    store = tp.CheckpointStore(
        pipeline.work_folder(fakes.video.load(tmp_path / "match.mp4"), 0.0, 1200.0)
    )
    store.chunk_path(0).write_bytes(b"not a pickle")
    store.chunk_path(1).write_bytes(pickle.dumps({"format": 999, "result": None}))
    store.chunk_path(2).write_bytes(pickle.dumps({"format": tp.CHECKPOINT_FORMAT, "result": 1}))
    again, fresh = make_pipeline(calibration, scripted, import_config)
    record = review.load_pending(ingest(again, tmp_path))
    assert len(fresh.events.windows) == 4
    assert record.tracking["shots"] == one_pass_rows(scripted)


def test_a_store_without_files_reads_as_empty(tmp_path):
    store = tp.CheckpointStore(tmp_path / "nothing")
    assert store.read_manifest() is None
    assert store.load_calibration() is None
    assert store.load_chunk(0) is None and not store.has_chunk(0)
    store.folder.mkdir()
    store.calibration_path.write_text("{}")
    assert store.load_calibration() is None
    store.clear()
    assert not store.folder.exists()


def test_a_chunk_lost_before_assembly_stops_the_run(
    calibration, scripted, import_config, tmp_path
):
    pipeline, fakes = make_pipeline(calibration, scripted, import_config)
    folder = pipeline.work_folder(fakes.video.load(tmp_path / "match.mp4"), 0.0, 1200.0)

    def lose(progress):
        if progress.stage == "assembling":
            tp.CheckpointStore(folder).chunk_path(1).unlink()

    with pytest.raises(tp.TrackingError, match=r"\[1\]"):
        ingest(pipeline, tmp_path, progress=lose)


# --------------------------------------------------------------------------
# The existing footage check, on a tracked match
# --------------------------------------------------------------------------


class _Verdicts:
    """A vision client that reports every point read clearly, server seen."""

    def __init__(self):
        self.calls = 0
        outer = self

        class _Messages:
            def create(self, **_kwargs):
                outer.calls += 1
                body = {
                    "footage_usable": True,
                    "server_seen": "tracked",
                    "winner": "tracked",
                    "point_end_type": "ace",
                    "tracked_at_net": "unclear",
                    "confidence": "high",
                    "reasoning": "scripted",
                }
                text = SimpleNamespace(type="text", text=json.dumps(body))
                usage = SimpleNamespace(input_tokens=100, output_tokens=10)
                return SimpleNamespace(content=[text], usage=usage, stop_reason="end_turn")

        self.beta = SimpleNamespace(messages=_Messages())


def test_the_footage_check_runs_on_a_tracked_match_on_the_videos_own_clock(
    calibration, scripted, import_config, tmp_path, monkeypatch
):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    path = ingest(pipeline, tmp_path)
    record = review.load_pending(path)
    windows = []

    def frames(_video, window):
        windows.append(window)
        return [footage.Frame("finish", 0.0, b"\xff\xd8jpeg")]

    monkeypatch.setattr(footage, "ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(footage, "probe_duration", lambda *a, **k: 1200.0)
    client = _Verdicts()
    summary = SwingVisionImportPipeline(import_config).verify_footage(
        client,
        path,
        [Path(record.source_file)],
        footage_config=footage.FootageConfig(corroborate=False),
        frame_source=frames,
        clock_offset=assemble.video_clock_offset,
    )
    assert summary.points_played == 40
    assert client.calls == 40
    # The zero offset is trusted: no "could not confirm a shared clock" note.
    assert not any("share a clock" in note for note in summary.notes)
    first_times = sorted(w.first_shot for w in windows)
    serves = sorted(
        row["video_time"] for row in record.tracking["shots"] if row["shot_number"] == 1
    )
    assert first_times == pytest.approx(serves)
    # The clean holds - an unreturned serve by the host - are read as aces and confirmed.
    after = review.load_pending(path)
    confirmed = [p for s in after.sets for p in s.points if p.confirmed_by == "footage"]
    assert confirmed and all(p.point_end_type == "ace" and p.is_serving for p in confirmed)


def test_a_tracked_matchs_video_is_never_archived(calibration, scripted, import_config, tmp_path):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    path = ingest(pipeline, tmp_path)
    video = tmp_path / "match.mp4"
    video.write_bytes(b"pretend footage")
    assert SwingVisionImportPipeline(import_config).archive_sources(path) is None
    assert video.read_bytes() == b"pretend footage"


# --------------------------------------------------------------------------
# A real (tiny) video, real decoding
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_clip(tmp_path_factory):
    """Forty seconds of testsrc at 10fps, 640x360, with no audio."""
    import subprocess

    path = tmp_path_factory.mktemp("clip") / "small.mp4"
    subprocess.run(
        [
            footage.ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-f", "lavfi",
            "-i", "testsrc=size=640x360:rate=10:duration=40", "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def test_a_real_clip_is_decoded_chunk_by_chunk_and_staged(small_clip, import_config):
    size = (640, 360)
    camera = make_camera(size=size)
    calibration = exact_calibration(camera, size)
    script = P.build(
        P.rally(P.NEAR, "deuce", 4), P.serve(P.FAR, "ad"), P.serve(P.FAR, "deuce"),
        start=5.0, between=9.0,
    )
    config = TrackerConfig(pipeline=PipelineConfig(chunk_seconds=15.0, overlap_seconds=3.0))
    stages = tp.TrackerStages(
        person_detector=StandingPlayers(calibration),
        use_pose=False,
        ball_detector=lambda _cal, _fps: NoBall(),
        stroke_classifier=ScriptedStrokes(*script),
        event_detector=ScriptedEvents(script[0]),
    )
    pipeline = tp.TrackerPipeline(config, import_config, stages)
    # The real detector abstains on a test pattern - and says what to do.
    with pytest.raises(tp.CalibrationFailedError, match="--keypoints"):
        pipeline.ingest(small_clip, SETUP, date="2026-01-01", opponent="Guest", result="L")
    marked = tp.ManualKeypoints(_keypoints(camera, size))
    path = pipeline.ingest(
        small_clip, SETUP, date="2026-01-01", opponent="Guest", result="L", keypoints=marked
    )
    record = review.load_pending(path)
    assert record.tracking["video"]["width"] == 640 and record.tracking["video"]["checksum"]
    assert len(record.tracking["run"]["chunks"]) == 3
    assert len(stages.event_detector.windows) == 3
    track, labels = script
    direct = assemble.assemble(track, labels, SETUP, tracking_start=0.0)
    assert record.tracking["shots"] == [asdict(row) for row in direct.export.shots]
    assert record.tracking["scene"]["frames_sampled"] > 0


# --------------------------------------------------------------------------
# A camera that moves: re-calibrating per chunk
# --------------------------------------------------------------------------


def _moving_calibrator(calibration, moved, from_at=600.0):
    """The court where it was until `from_at`, moved after."""

    def calibrator(_video, at):
        return CalibrationResult(moved if at >= from_at else calibration, None)

    return calibrator


class RecordingEvents(ScriptedEvents):
    """Scripted events that also note which calibration each chunk used."""

    def __init__(self, track):
        super().__init__(track)
        self.calibrations = []

    def __call__(self, ball, players_, calibration, audio, config):
        self.calibrations.append(calibration)
        return super().__call__(ball, players_, calibration, audio, config)


def test_a_moved_camera_is_recalibrated_when_the_new_fit_lies_closer(
    calibration, scripted, import_config, tmp_path
):
    moved = exact_calibration(make_camera(lateral=0.4))
    judged = []

    def judge(_video, current, candidate, start, end):
        judged.append((current, candidate, start, end))
        return 2.5, 0.4

    recorder = RecordingEvents(scripted[0])
    pipeline, _ = make_pipeline(
        calibration,
        scripted,
        import_config,
        calibrator=_moving_calibrator(calibration, moved),
        alignment_judge=judge,
        event_detector=recorder,
    )
    record = review.load_pending(ingest(pipeline, tmp_path))
    chunks = record.tracking["run"]["chunks"]
    assert [c["recalibrated"] for c in chunks] == [False, False, True, False]
    assert chunks[2]["alignment_px"] == [2.5, 0.4]
    # Judged once: after adopting, the next chunk's court has not moved again.
    assert len(judged) == 1 and judged[0][1] is moved and judged[0][2] == 600.0
    assert recorder.calibrations[0] is calibration and recorder.calibrations[3] is moved
    note = next(n for n in record.import_notes if n.startswith("The court moved"))
    assert "re-calibrated at 1 chunk start(s)" in note and "600s (2.50px -> 0.40px)" in note
    assert "not replaced" not in note


def test_a_recalibration_that_fits_worse_is_not_used(
    calibration, scripted, import_config, tmp_path
):
    moved = exact_calibration(make_camera(lateral=0.4))
    recorder = RecordingEvents(scripted[0])
    pipeline, _ = make_pipeline(
        calibration,
        scripted,
        import_config,
        calibrator=_moving_calibrator(calibration, moved),
        alignment_judge=lambda *_: (0.3, 2.0),
        event_detector=recorder,
    )
    record = review.load_pending(ingest(pipeline, tmp_path))
    assert all(c is calibration for c in recorder.calibrations)
    note = next(n for n in record.import_notes if n.startswith("The court moved"))
    assert "At 2 chunk start(s) a fresh calibration fitted no better" in note
    assert "no fresh calibration was shown to fit better" in note


def test_recalibration_can_be_turned_off_or_held_back_by_its_threshold(
    calibration, scripted, import_config, tmp_path
):
    moved = exact_calibration(make_camera(lateral=0.4))
    off = TrackerConfig(pipeline=PipelineConfig(chunk_seconds=300.0, recalibrate=False))
    pipeline, _ = make_pipeline(
        calibration, scripted, import_config, config=off,
        calibrator=_moving_calibrator(calibration, moved),
    )
    record = review.load_pending(ingest(pipeline, tmp_path))
    note = next(n for n in record.import_notes if n.startswith("The court moved"))
    assert "re-calibration is turned off" in note

    held = TrackerConfig(
        pipeline=PipelineConfig(chunk_seconds=300.0, drift_warn_px=0.5, recalibrate_px=500.0)
    )
    pipeline, _ = make_pipeline(
        calibration, scripted, import_config, config=held,
        calibrator=_moving_calibrator(calibration, moved),
    )
    record = review.load_pending(ingest(pipeline, tmp_path / "held", force=True))
    note = next(n for n in record.import_notes if n.startswith("The court moved"))
    assert "within the 500px re-calibration threshold" in note


def test_an_adopted_calibration_is_carried_into_a_resumed_run(
    calibration, scripted, import_config, tmp_path
):
    moved = exact_calibration(make_camera(lateral=0.4))
    stages = dict(
        calibrator=_moving_calibrator(calibration, moved), alignment_judge=lambda *_: (2.0, 0.5)
    )
    pipeline, _ = make_pipeline(calibration, scripted, import_config, **stages)

    class Killed(Exception):
        """Stands in for the OS killing the process."""

    def kill_after_three(progress):
        if progress.stage == "tracking" and progress.chunks_done == 3:
            raise Killed

    with pytest.raises(Killed):
        ingest(pipeline, tmp_path, progress=kill_after_three)
    recorder = RecordingEvents(scripted[0])
    resumed, _ = make_pipeline(
        calibration, scripted, import_config, event_detector=recorder, **stages
    )
    ingest(resumed, tmp_path)
    # The checkpoint's copy of the adopted calibration, not the run's first one.
    assert len(recorder.calibrations) == 1
    assert np.allclose(recorder.calibrations[0].homography, moved.homography)


def test_a_checkpoint_from_before_chunks_carried_a_calibration_means_the_runs(
    calibration, scripted, import_config, tmp_path
):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)

    class Killed(Exception):
        """Stands in for the OS killing the process."""

    def kill_after_one(progress):
        if progress.stage == "tracking" and progress.chunks_done == 1:
            raise Killed

    with pytest.raises(Killed):
        ingest(pipeline, tmp_path, progress=kill_after_one)
    work = import_config.pending_dir / "tracking_work"
    store = tp.CheckpointStore(next(p for p in work.iterdir() if p.is_dir()))
    store.save_chunk(replace(store.load_chunk(0), calibration=None))
    recorder = RecordingEvents(scripted[0])
    resumed, _ = make_pipeline(calibration, scripted, import_config, event_detector=recorder)
    ingest(resumed, tmp_path)
    assert len(recorder.calibrations) == 3
    assert all(np.allclose(c.homography, calibration.homography) for c in recorder.calibrations)


def test_the_real_alignment_judge_compares_both_fits_on_the_chunks_own_frames(
    calibration, scripted, import_config, tmp_path, monkeypatch
):
    asked = []

    def frames_at(_video, times, config=None):
        asked.extend(times)
        image = np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8)
        return [VideoFrame(t, image) for t in times]

    monkeypatch.setattr(tp.video_stage, "frames_at", frames_at)
    monkeypatch.setattr(tp.calibrate, "line_alignment_px", lambda cal, image, config: 1.0)
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    result = pipeline._judge_alignment(tmp_path / "v.mp4", calibration, calibration, 0.0, 60.0)
    assert result == (1.0, 1.0)
    assert asked == [10.0, 20.0, 30.0, 40.0, 50.0]


# --------------------------------------------------------------------------
# A damaged, cut-short or frame-dropping file
# --------------------------------------------------------------------------


class DamagedVideo(SyntheticVideo):
    """A recording whose index lists frames decoding never produces."""

    def __init__(self, hole=(100.0, 110.0), header_extra=0.0, **kwargs):
        super().__init__(**kwargs)
        self.hole, self.header_extra = hole, header_extra

    def load(self, path):
        source = super().load(path)
        info = replace(source.info, duration=source.info.duration + self.header_extra)
        return replace(source, info=info)

    def frames(self, path, start, end, index):
        for frame in super().frames(path, start, end, index):
            if not self.hole[0] <= frame.pts <= self.hole[1]:
                yield frame


def test_frames_that_cannot_be_decoded_are_reported_never_guessed(
    calibration, scripted, import_config, tmp_path
):
    damaged = DamagedVideo(hole=(100.0, 110.0))
    pipeline, _ = make_pipeline(calibration, scripted, import_config, video=damaged)
    record = review.load_pending(ingest(pipeline, tmp_path))
    chunk = record.tracking["run"]["chunks"][0]
    assert chunk["decode_holes"] == [[100.0, 110.0, 51]]
    assert chunk["expected_frames"] - chunk["decoded_frames"] == 51
    note = next(n for n in record.import_notes if "could not be decoded" in n)
    assert note.startswith("51 frame(s) in 1 stretch(es) could not be decoded (100.0-110.0s)")


def test_a_file_cut_short_says_so(calibration, scripted, import_config, tmp_path):
    cut = DamagedVideo(hole=(-2.0, -1.0), header_extra=300.0)
    pipeline, _ = make_pipeline(calibration, scripted, import_config, video=cut)
    record = review.load_pending(ingest(pipeline, tmp_path))
    note = next(n for n in record.import_notes if "cut short" in n)
    assert "header says it runs 1500s but its frames stop at 1200s" in note


def test_dropped_frames_inside_a_point_name_the_point(
    calibration, scripted, import_config, tmp_path
):
    gappy = SyntheticVideo(fps=10.0, vfr=True)
    hit = scripted[0].hits[1].pts
    gappy.times = gappy.times[(gappy.times < hit - 0.1) | (gappy.times > hit + 0.6)]
    pipeline, _ = make_pipeline(calibration, scripted, import_config, video=gappy)
    record = review.load_pending(ingest(pipeline, tmp_path))
    note = next(n for n in record.import_notes if n.startswith("The recording drops frames"))
    assert "1 gap(s) longer than 0.20s" in note and "the play of 1 point(s)" in note
    assert len(record.tracking["frame_gaps"]) == 1
    assert not any("drops frames now and then" in n for n in record.import_notes)


# --------------------------------------------------------------------------
# The setup score
# --------------------------------------------------------------------------


def test_the_setup_advice_is_a_note_and_replaces_the_far_end_warnings(
    calibration, scripted, import_config, tmp_path
):
    warning = "The far baseline was not located (behind the net); its position is extrapolated."
    quality = replace(
        calibration.quality,
        far_baseline_found=False,
        far_depth_m_per_px=0.28,
        setup_score=66.5,
        warnings=(warning,),
    )
    weak = replace(calibration, quality=quality)
    pipeline, _ = make_pipeline(weak, scripted, import_config, calibrator=_ok(weak))
    record = review.load_pending(ingest(pipeline, tmp_path))
    setup = next(n for n in record.import_notes if n.startswith("Camera setup score"))
    assert setup.startswith("Camera setup score 66/100 (fair): the far end is the weak part")
    assert "Re-shooting from higher up" in setup and "informational" in setup
    assert warning not in record.import_notes
    assert record.tracking["camera_setup"]["reshoot"] is True


# --------------------------------------------------------------------------
# The dead-time pre-pass
# --------------------------------------------------------------------------


def _strike_curve(times, length=1200.0):
    """An onset curve: quiet, with two sharp sounds at each of `times`."""
    steps = int(length * 100)
    curve = np.full(steps, 0.1, dtype=np.float32)
    curve[::50] = 1.0
    for moment in times:
        for k in (int(moment * 100), int((moment + 1.0) * 100)):
            curve[k] = 5.0
    return curve


def test_the_dead_time_pre_pass_skips_quiet_stretches_and_says_so(
    calibration, scripted, import_config, tmp_path
):
    track = scripted[0]
    curve = _strike_curve([h.pts for h in track.hits if h.pts < 600.0])
    config = TrackerConfig(
        pipeline=PipelineConfig(chunk_seconds=300.0),
        dead_time=DeadTimeConfig(enabled=True, min_strength=2.0),
    )
    read = []
    pipeline, _ = make_pipeline(
        calibration,
        scripted,
        import_config,
        config=config,
        audio_curve_reader=lambda video: read.append(video) or curve,
    )
    record = review.load_pending(ingest(pipeline, tmp_path))
    plan = record.tracking["dead_time"]
    assert len(read) == 1 and plan["skipped_share"] > 0.4
    assert plan["dead"][-1][1] == pytest.approx(1200.0)
    chunks = record.tracking["run"]["chunks"]
    assert chunks[0]["skipped_frames"] > 0 and chunks[3]["skipped_frames"] == 1500
    assert any(n.startswith("Dead-time pre-pass:") for n in record.import_notes)


def test_a_dead_time_pre_pass_with_no_audio_tracks_everything(
    calibration, scripted, import_config, tmp_path
):
    config = TrackerConfig(
        pipeline=PipelineConfig(chunk_seconds=300.0), dead_time=DeadTimeConfig(enabled=True)
    )
    pipeline, _ = make_pipeline(
        calibration, scripted, import_config, config=config, audio_curve_reader=lambda _v: None
    )
    record = review.load_pending(ingest(pipeline, tmp_path))
    assert record.tracking["dead_time"] is None
    assert any("audio gave it nothing to go on" in n for n in record.import_notes)
    assert all(c["skipped_frames"] == 0 for c in record.tracking["run"]["chunks"])


def test_the_real_dead_time_reader_is_used_when_none_is_injected(
    calibration, scripted, import_config, tmp_path, monkeypatch
):
    monkeypatch.setattr(tp.deadtime_stage, "read_onset_curve", lambda video: None)
    config = TrackerConfig(
        pipeline=PipelineConfig(chunk_seconds=300.0), dead_time=DeadTimeConfig(enabled=True)
    )
    pipeline, _ = make_pipeline(calibration, scripted, import_config, config=config)
    assert pipeline._dead_time(tmp_path / "v.mp4", 0.0, 10.0) is None


# --------------------------------------------------------------------------
# Staging again from checkpoints; the ends review; audio for segmentation
# --------------------------------------------------------------------------


def test_a_match_is_staged_again_from_its_checkpoints_without_tracking(
    calibration, scripted, import_config, tmp_path
):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    first = review.load_pending(ingest(pipeline, tmp_path))

    same, fakes = make_pipeline(calibration, scripted, import_config)
    again = review.load_pending(ingest(same, tmp_path, restage=True))
    assert fakes.events.windows == [] and fakes.people.calls == 0  # nothing was tracked
    assert again.tracking["shots"] == first.tracking["shots"]
    assert again.tracking["models"]["person"] == "standing-v1"
    assert not any("Staged again" in note for note in again.import_notes)

    # Checkpoints tracked under other settings are refused for tracking on...
    other = TrackerConfig(
        players=PlayerConfig(stride=6), pipeline=PipelineConfig(chunk_seconds=300.0)
    )
    changed, fakes = make_pipeline(calibration, scripted, import_config, config=other)
    with pytest.raises(tp.CheckpointMismatchError):
        ingest(changed, tmp_path, force=False, date="2026-08-22")
    # ...but may be staged again, and the notes say what that means.
    record = review.load_pending(ingest(changed, tmp_path, restage=True))
    assert fakes.events.windows == []
    assert record.tracking["shots"] == first.tracking["shots"]
    (note,) = [n for n in record.import_notes if n.startswith("Staged again from checkpoints")]
    assert "Track again to have all of it" in note


def test_staging_again_compares_the_pose_the_checkpoints_were_tracked_with(
    calibration, scripted, import_config, tmp_path
):
    # Tracked the way the CLI tracks: person and pose models from one backend.
    people = StandingPlayers(calibration)
    people.name = "yolo11n@ultralytics-9.9.9"
    pose = FixedPose()
    pose.name = "yolo11n-pose@ultralytics-9.9.9"
    pipeline, _ = make_pipeline(
        calibration, scripted, import_config, person_detector=people, pose_estimator=pose,
        use_pose=True,
    )
    ingest(pipeline, tmp_path)

    # A re-stage loads no pose model; the fingerprint is still the one tracked under.
    again, _ = make_pipeline(calibration, scripted, import_config, use_pose=True)
    record = review.load_pending(ingest(again, tmp_path, restage=True))
    assert not any("Staged again" in note for note in record.import_notes)
    assert record.tracking["models"]["pose"] == "yolo11n-pose@ultralytics-9.9.9"

    # An injected estimator's own name is tried too.
    other = replace(import_config, pending_dir=tmp_path / "other")
    tracked, _ = make_pipeline(
        calibration, scripted, other, pose_estimator=FixedPose(), use_pose=True
    )
    ingest(tracked, tmp_path)
    named, _ = make_pipeline(
        calibration, scripted, other, pose_estimator=FixedPose(), use_pose=True
    )
    record = review.load_pending(ingest(named, tmp_path, restage=True))
    assert not any("Staged again" in note for note in record.import_notes)
    assert record.tracking["models"]["pose"] == "fixed-pose-v1"

    # A name nothing can recover is not guessed: the note stays, and no pose is claimed.
    bare, _ = make_pipeline(calibration, scripted, other, use_pose=True)
    record = review.load_pending(ingest(bare, tmp_path, restage=True))
    assert any("Staged again from checkpoints" in note for note in record.import_notes)
    assert record.tracking["models"]["pose"] is None


def test_staging_again_needs_every_checkpoint(calibration, scripted, import_config, tmp_path):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    record = review.load_pending(ingest(pipeline, tmp_path))
    folder = Path(record.tracking["run"]["work_folder"])
    store = tp.CheckpointStore(folder)
    kept = store.calibration_path.read_bytes()
    store.calibration_path.unlink()
    with pytest.raises(tp.TrackingError, match="it is unreadable"):
        ingest(make_pipeline(calibration, scripted, import_config)[0], tmp_path, restage=True)
    store.calibration_path.write_bytes(kept)
    store.chunk_path(1).unlink()
    with pytest.raises(tp.TrackingError, match=r"chunk\(s\) \[1\] have no checkpoint"):
        ingest(make_pipeline(calibration, scripted, import_config)[0], tmp_path, restage=True)


def test_staging_again_records_the_checkpoints_ball_detector_and_builds_none(
    calibration, scripted, import_config, tmp_path
):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    ingest(pipeline, tmp_path)

    def never(_cal, _fps):
        raise AssertionError("a re-stage must not build a ball detector (or load its model)")

    never.detector_name = "ball-heatmap-v1@test [512x288 frame]"
    other, _ = make_pipeline(calibration, scripted, import_config, ball_detector=never)
    record = review.load_pending(ingest(other, tmp_path, restage=True))
    assert record.tracking["models"]["ball"] == "no-ball-v1"
    (note,) = [n for n in record.import_notes if "whose ball was found by" in n]
    assert "no-ball-v1" in note and never.detector_name in note and "--force" in note

    never.detector_name = "no-ball-v1"
    same, _ = make_pipeline(calibration, scripted, import_config, ball_detector=never)
    record = review.load_pending(ingest(same, tmp_path, restage=True))
    assert not any("whose ball was found by" in n for n in record.import_notes)

    # A detector nobody named (the CLI's default) is not worth the note.
    never.detector_name = "ball-heatmap-v1@test [512x288 frame]"
    unnamed, _ = make_pipeline(calibration, scripted, import_config, ball_detector=never)
    unnamed.stages.ball_detector_named = False
    record = review.load_pending(ingest(unnamed, tmp_path, restage=True))
    assert not any("whose ball was found by" in n for n in record.import_notes)


def test_the_runs_sounds_reach_segmentation_each_once(
    calibration, scripted, import_config, tmp_path, monkeypatch
):
    def reader(_video, start, end):
        if 500 < start < 700:
            return None  # one chunk's audio could not be read
        # One sound in the middle of the chunk, one in the overlap it shares.
        return events.AudioOnsets(np.array([(start + end) / 2, end - 0.5]), np.array([2.0, 1.5]))

    heard = []
    real = assemble.assemble

    def spy(*args, **kwargs):
        heard.append(kwargs["audio"])
        return real(*args, **kwargs)

    monkeypatch.setattr(tp.assemble_stage, "assemble", spy)
    pipeline, _ = make_pipeline(calibration, scripted, import_config, audio_reader=reader)
    ingest(pipeline, tmp_path)
    onsets = heard[-1]
    # Every onset is kept by the one chunk that owns its moment.
    assert len(onsets.times) == len(set(np.round(onsets.times, 3)))
    assert list(onsets.times) == sorted(onsets.times)
    assert len(onsets.times) == 4  # three chunks' middles, and the run's very last moment
    silent, _ = make_pipeline(calibration, scripted, import_config)
    heard.clear()
    ingest(silent, tmp_path, date="2026-08-23")
    assert heard[-1] is None


def test_a_recording_with_no_readable_sound_says_so(
    calibration, scripted, import_config, tmp_path
):
    silent, _ = make_pipeline(calibration, scripted, import_config)
    notes = review.load_pending(ingest(silent, tmp_path)).import_notes
    assert any("has no sound the tracker could read" in note for note in notes)
    heard = events.AudioOnsets(np.array([1.0]), np.array([2.0]))
    loud, _ = make_pipeline(
        calibration, scripted, import_config, audio_reader=lambda *_: heard
    )
    notes = review.load_pending(ingest(loud, tmp_path, date="2026-08-24")).import_notes
    assert not any("no sound" in note for note in notes)


def test_hits_with_no_point_among_them_are_reported_not_passed_over():
    assert tp.no_point_notes(3, 20) == [] and tp.no_point_notes(0, 0) == []
    (note,) = tp.no_point_notes(0, 6)
    assert note.startswith("No point was found although 6 hit(s) were")


def test_a_change_of_ends_the_review_adds_renames_everyone_after_it(
    calibration, scripted, import_config, tmp_path, monkeypatch
):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    plain = review.load_pending(ingest(pipeline, tmp_path))
    middle = plain.tracking["shots"][len(plain.tracking["shots"]) // 2]["video_time"]

    def reviewed(swaps, candidates, points, config):
        assert swaps == () and candidates == () and len(points) > 10
        added = players.EndSwap(middle - 5.0, -1, Provenance.INFERRED, 0.1, "by the rules", 0.0)
        return tp.ends_stage.EndsReview((added,), notes=("A change of ends was concluded.",),
                                        changed=True)

    monkeypatch.setattr(tp.ends_stage, "review_ends", reviewed)
    again, _ = make_pipeline(calibration, scripted, import_config)
    record = review.load_pending(ingest(again, tmp_path, restage=True))
    before = {r["video_time"]: r["player"] for r in plain.tracking["shots"]}
    for row in record.tracking["shots"]:
        was = before.get(row["video_time"])
        if was is not None and row["hit_x"] is not None:
            assert (row["player"] == was) == (row["video_time"] < middle - 5.0)
    assert record.import_notes[2] == "A change of ends was concluded."
    assert record.tracking["ends"]["swaps"][0]["reason"] == "by the rules"
    assert tp.CheckpointStore(Path(record.tracking["run"]["work_folder"])).load_chunk(
        0
    ).swap_candidates == ()


def test_discarded_kinks_are_summarised_and_listed_where_they_fell_in_a_point():
    def gone(pts, reason):
        return events.KinkDiscard(pts, "kink", reason, {"near": 0.4, "far": None}, 0.2)

    discards = (
        gone(11.0, events.TOO_SOFT),
        gone(12.5, events.TOO_SOON),
        gone(60.0, events.TOO_SOFT),
    )
    track = EventTrack((), (), (), (), P.EMPTY_BALL, discarded_kinks=5, discards=discards)
    block = tp.discards_block(track, [(10.0, 12.0)], PipelineConfig())
    assert (block["total"], block["recorded"], block["note"]) == (5, 3, None)
    assert block["by_reason"] == {events.TOO_SOFT: 2, events.TOO_SOON: 1}
    assert [d["pts"] for d in block["in_points"]] == [11.0, 12.5]  # within a second of the point
    capped = tp.discards_block(track, [(10.0, 12.0)], PipelineConfig(max_staged_discards=1))
    assert len(capped["in_points"]) == 1
    old = EventTrack((), (), (), (), P.EMPTY_BALL, discarded_kinks=5)
    note = tp.discards_block(old, [], PipelineConfig())["note"]
    assert "not recorded in these checkpoints" in note


# --------------------------------------------------------------------------
# The rules of the game, as far as staging is concerned
# --------------------------------------------------------------------------


def _folds(*kinds):
    """A point's tracking block with attempts of these kinds folded into it."""
    block = {"number": 9}
    inner = block
    for kind in kinds:
        inner["folded_fault"] = {"fault_kind": kind}
        inner = inner["folded_fault"]
    return block


@pytest.mark.parametrize(
    "block, unknown",
    [
        (None, False),
        (_folds(), False),
        (_folds("seen"), False),
        (_folds("rule"), False),
        (_folds("unclear"), True),
        (_folds("unclear", "unclear"), True),
        (_folds("unclear", "seen"), False),  # a let, then a clear fault
        (_folds(None), False),  # staged before folds said what they were
    ],
)
def test_a_points_first_serve_is_unknown_only_when_every_fold_is_unclear(block, unknown):
    assert tp.first_serve_unknown(block) is unknown


def test_a_point_folded_from_unclear_attempts_is_staged_with_no_first_serve_call(
    calibration, scripted, import_config, tmp_path, monkeypatch
):
    monkeypatch.setattr(tp, "first_serve_unknown", lambda block: block["number"] % 2 == 0)
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    record = review.load_pending(ingest(pipeline, tmp_path))
    points = [p for s in record.sets for p in s.points]
    assert {p.first_serve_in for p in points if p.source_point_number % 2 == 0} == {None}
    assert None not in {p.first_serve_in for p in points if p.source_point_number % 2}
    assert record.tracking["scoring"]["games_per_set"] == 6
    assert record.tracking["rules"]["games"]


def test_an_entered_score_is_said_to_fit_or_not_and_never_overrides(
    calibration, scripted, import_config, tmp_path
):
    from tracking import rules

    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    fits = replace(SETUP, score=rules.parse_score("6-4"))
    record = review.load_pending(
        pipeline.ingest(tmp_path / "match.mp4", fits, date="2026-08-21", opponent="G", result="W")
    )
    assert record.import_notes[1].startswith("The score shown (6-4) is the one you entered")
    assert "knows who won 10 of the 10 game(s)" in record.import_notes[1]
    assert [(s.games_won, s.games_lost) for s in record.sets] == [(6, 4)]
    assert record.tracking["score"]["sets"][0]["source"] == "entered"
    assert record.tracking["setup"]["score"] == [{"host": 6, "guest": 4, "tiebreak": None}]
    wrong = replace(SETUP, score=rules.parse_score("6-2"))
    record = review.load_pending(
        pipeline.ingest(
            tmp_path / "match.mp4", wrong, date="2026-08-21", opponent="G", result="W", force=True
        )
    )
    assert record.import_notes[1].startswith(
        "UNDETERMINED - how the score you entered (6-2) fits: it does not match"
    )
    assert record.import_notes[2].startswith("UNDETERMINED - the set score")
    assert [(s.games_won, s.games_lost) for s in record.sets] == [(4, 4)]  # known winners only
    nothing = tp.score_notes((), {"sets": []}, rules.Structure())
    assert "gives no game(s) per set" in nothing[0] and "(nothing)" in nothing[0]


def uncalled_match():
    """A hold, a five-point game with three unseen endings, a hold."""
    unseen = [P.rally("far", z, 3, end="unknown", person="B") for z in ("deuce", "ad", "deuce")]
    won = [P.rally("far", z, 2, end="net", person="B") for z in ("ad", "deuce")]
    hold = [P.serve("near", z, person="A") for z in ("deuce", "ad", "deuce", "ad")]
    events, labels = P.build(*hold, *unseen, *won, *hold)
    return assemble.assemble(events, labels, SETUP)


def test_a_point_the_tracker_cannot_call_is_staged_with_no_winner_at_all():
    from swingvision_import import reconstruct

    tracked = uncalled_match()
    rebuilt = reconstruct.reconstruct_all(
        tracked.export.shots, "Host", **assemble.RECONSTRUCTION
    )
    assert all(p.point_won is not None for s in rebuilt.sets for p in s.points)  # as ever
    sets, score = tp.stage_sets(rebuilt.sets, tracked, "A")
    (only,) = sets
    middle = [p for p in only.points if p.game_number == 2]
    assert [(p.point_won, p.point_end_type) for p in middle[:3]] == [(None, None)] * 3
    assert [p.point_won for p in middle[3:]] == [False, False]
    assert [p.point_number for p in middle] == [1, 2, 3, 4, 5]
    # The middle game's winner is known (the guest took it four-one) though
    # three of its points are not; the first and last may be cut short.
    assert score["sets"][0]["game_winners"] == [None, "guest", None]
    assert (only.games_won, only.games_lost) == (0, 1)
    assert score == {
        "sets": [
            {
                "set_number": 1,
                "games": 3,
                "games_won": 0,
                "games_lost": 1,
                "source": "known_winners",
                "complete": False,
                "tiebreak": False,
                "game_winners": [None, "guest", None],
                "unknown_games": 2,
            }
        ],
        "entered_used": False,
    }
    confident = {p.source_point_number for p in only.points if p.point_won is not None}
    by_point = reconstruct.group_shots_by_point(tracked.export.shots)
    patterns = tp.shot_patterns(rebuilt.points, by_point, confident)
    assert patterns["points_with_known_winner"] == 10.0
    assert patterns["avg_rally_length"] == 1.62
    assert tp.shot_patterns([], by_point, set()) is None
    # A point reconstruction does not have is left out, never made up.
    short = reconstruct.reconstruct_all(tracked.export.shots, "Host", **assemble.RECONSTRUCTION)
    short.sets[0].points.pop(4)
    fewer, _ = tp.stage_sets(short.sets, tracked, "A")
    assert len(fewer[0].points) == 12
    assert [p.point_number for p in fewer[0].points if p.game_number == 2] == [1, 2, 3, 4]
    nobody = tp.shot_patterns(rebuilt.points, by_point, set())
    assert nobody["rally_win_rate_short"] == 0.0 and nobody["points_with_known_winner"] == 0.0


def test_an_unknown_winner_blocks_finalize_until_a_person_chooses(import_config):
    from swingvision_import import reconstruct
    from swingvision_import.records import MatchRecord

    tracked = uncalled_match()
    rebuilt = reconstruct.reconstruct_all(
        tracked.export.shots, "Host", **assemble.RECONSTRUCTION
    )
    sets, score = tp.stage_sets(rebuilt.sets, tracked, "A")
    record = MatchRecord(date="2026-08-21", opponent="Guest", result="L", sets=sets)
    record.tracking = {"score": score}
    points = [p for s in record.sets for p in s.points]
    unknown = [p for p in points if p.point_won is None]
    assert len(unknown) == 3
    # Even with every flag cleared by hand, the unknown points hold it back.
    for point in points:
        point.needs_review = False
    flags = review.unresolved_flags(record)
    assert len(flags) == 3 and all("who won is not known" in flag for flag in flags)
    path = review.save_pending(record, import_config.pending_dir)
    importer = SwingVisionImportPipeline(import_config)
    with pytest.raises(UnresolvedReviewError):
        importer.finalize(path)
    assert review.load_pending(path).sets[0].points[4].point_won is None  # survives the JSON
    # A person chooses: two to the guest, one to the host.
    for point, (end_type, won) in zip(
        unknown, [("unforced_error", False), ("winner", True), ("unforced_error", False)]
    ):
        review.confirm_point(
            record,
            set_number=1,
            game_number=point.game_number,
            point_number=point.point_number,
            point_end_type=end_type,
            point_won=won,
            net_approach=False,
        )
    assert review.unresolved_flags(record) == []
    # The tally is counted again from the points: host, guest, host.
    review.retally_sets(record)
    assert (record.sets[0].games_won, record.sets[0].games_lost) == (2, 1)
    review.save_pending(record, import_config.pending_dir)
    assert importer.finalize(path) >= 1


# --------------------------------------------------------------------------
# Calibration: a later moment when the first abstains
# --------------------------------------------------------------------------


def _abstains_until(calibration, good_from, reasons=None):
    """A calibrator that abstains before `good_from` seconds and succeeds after."""
    calls = []

    def calibrator(_video, at):
        calls.append(at)
        if at < good_from:
            reason = (reasons or {}).get(round(at), "The lines found do not fit a tennis court.")
            return CalibrationResult(None, reason)
        return CalibrationResult(calibration, None, calibration.quality)

    calibrator.calls = calls
    return calibrator


def test_a_first_calibration_confirmed_at_the_next_moment_is_used_and_unremarked(
    calibration, scripted, import_config, tmp_path
):
    pipeline, fakes = make_pipeline(calibration, scripted, import_config)
    path = ingest(pipeline, tmp_path, start=100.0)
    record = review.load_pending(path)
    # The first moment, confirmed by the next; the later calls are the
    # per-chunk drift checks.
    assert fakes.calibrator.calls[:2] == pytest.approx([100.0, 110.0])
    assert 120.0 not in fakes.calibrator.calls
    assert record.tracking["run"]["calibration_source"] == "auto@100.000"
    assert not any("calibrated from" in note for note in record.import_notes)
    assert not any("could not be confirmed" in note for note in record.import_notes)
    manifest = tp.CheckpointStore(Path(record.tracking["run"]["work_folder"])).read_manifest()
    assert manifest["calibration_source"] == "auto@100.000"


def test_an_abstaining_first_moment_is_retried_later_and_noted(
    calibration, scripted, import_config, tmp_path
):
    calibrator = _abstains_until(
        calibration, 119.0, {100: "The far baseline was not found.", 110: "Too few lines."}
    )
    pipeline, fakes = make_pipeline(
        calibration, scripted, import_config, calibrator=calibrator
    )
    record = review.load_pending(ingest(pipeline, tmp_path, start=100.0))
    assert calibrator.calls[:3] == pytest.approx([100.0, 110.0, 120.0])
    assert record.tracking["run"]["calibration_source"] == "auto@120.000"
    note = next(n for n in record.import_notes if "calibrated from 120.0s" in n)
    assert "not 100.0s" in note
    assert "at 100.0s: The far baseline was not found." in note
    assert "at 110.0s: Too few lines." in note
    assert record.tracking["shots"]
    manifest = tp.CheckpointStore(Path(record.tracking["run"]["work_folder"])).read_manifest()
    assert manifest["calibration_source"] == "auto@120.000"


def test_every_abstention_is_given_when_all_moments_fail(
    calibration, scripted, import_config, tmp_path
):
    never = _abstains_until(calibration, float("inf"))
    pipeline, fakes = make_pipeline(calibration, scripted, import_config, calibrator=never)
    with pytest.raises(tp.CalibrationFailedError) as caught:
        ingest(pipeline, tmp_path, start=100.0)
    message = str(caught.value)
    assert never.calls == pytest.approx([100.0, 110.0, 120.0, 140.0, 180.0])
    assert "all 5 moments tried" in message
    for moment in ("100.0", "110.0", "120.0", "140.0", "180.0"):
        assert f"at {moment}s: The lines found do not fit a tennis court." in message
    assert "--keypoints" in message
    assert fakes.events.windows == []


def test_no_retry_runs_past_the_end_and_none_without_retries(
    calibration, scripted, import_config, tmp_path
):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    # The calibration samples 8s from each moment: 1150 + 40 + 8 is past 1195.
    assert pipeline.calibration_moments(1150.0, 1195.0) == [1150.0, 1160.0, 1170.0]
    assert pipeline.calibration_moments(1150.0, 1150.0) == [1150.0]
    config = TrackerConfig(
        pipeline=PipelineConfig(chunk_seconds=300.0, calibrate_retry_seconds=())
    )
    never = _abstains_until(calibration, float("inf"))
    alone, _ = make_pipeline(calibration, scripted, import_config, config=config, calibrator=never)
    assert alone.calibration_moments(100.0, 1200.0) == [100.0]
    with pytest.raises(tp.CalibrationFailedError, match=r"abstained at 100\.0s: The lines"):
        ingest(alone, tmp_path, start=100.0)
    assert never.calls == [100.0]


def test_a_decode_failure_at_a_later_moment_is_one_more_reason(
    calibration, scripted, import_config, tmp_path
):
    calls = []

    def calibrator(_video, at):
        calls.append(at)
        if at == 0.0:
            return CalibrationResult(None, "Players in the way.")
        if at == 10.0:
            raise tp.video_stage.VideoUnreadableError("decode failed")
        return CalibrationResult(calibration, None, calibration.quality)

    pipeline, _ = make_pipeline(calibration, scripted, import_config, calibrator=calibrator)
    record = review.load_pending(ingest(pipeline, tmp_path))
    assert calls[:3] == [0.0, 10.0, 20.0]
    note = next(n for n in record.import_notes if "calibrated from 20.0s" in n)
    assert "could not be decoded (decode failed)" in note

    # At the first moment a decode failure is raised, as it always was.
    def broken(_video, at):
        raise tp.video_stage.VideoUnreadableError("no frames")

    again, _ = make_pipeline(calibration, scripted, import_config, calibrator=broken)
    with pytest.raises(tp.video_stage.VideoUnreadableError):
        ingest(again, tmp_path, force=True)


def test_a_run_calibrated_at_a_later_moment_resumes_with_that_calibration(
    calibration, scripted, import_config, tmp_path
):
    calibrator = _abstains_until(calibration, 5.0)
    pipeline, fakes = make_pipeline(calibration, scripted, import_config, calibrator=calibrator)

    class Killed(Exception):
        """Stands in for the OS killing the process."""

    def kill_after_two(progress):
        if progress.stage == "tracking" and progress.chunks_done == 2:
            raise Killed

    with pytest.raises(Killed):
        ingest(pipeline, tmp_path, progress=kill_after_two)

    # The resumed run would now succeed at 0s, but the checkpoints were made
    # with the 10s calibration: that one is reused, and nothing is refused.
    resumed, again = make_pipeline(calibration, scripted, import_config)
    seen = []
    record = review.load_pending(ingest(resumed, tmp_path, progress=seen.append))
    assert seen[-1].chunks_resumed == 2
    assert 0.0 not in again.calibrator.calls
    assert record.tracking["run"]["calibration_source"] == "auto@10.000"
    note = next(n for n in record.import_notes if "calibrated from 10.0s" in n)
    assert "resumed run" not in note and "reasons were logged then" in note
    assert record.tracking["shots"] == one_pass_rows(scripted)


def test_the_moment_note_is_silent_for_the_first_moment_and_for_keypoints():
    assert tp.calibration_moment_note(5.0, "auto@5.000", []) is None
    assert tp.calibration_moment_note(5.0, "manual:abc", [(5.0, "x")]) is None
    note = tp.calibration_moment_note(5.0, "auto@15.000", [(5.0, "No lines.")])
    assert note.startswith("The court was calibrated from 15.0s, not 5.0s.")
    assert "at 5.0s: No lines." in note


# --------------------------------------------------------------------------
# Calibration: confirmed at two moments, and never jumping to another court
# --------------------------------------------------------------------------


def _placements(by_moment, default):
    """A calibrator giving `by_moment[round(at)]` (a calibration, or None to abstain)."""
    calls = []

    def calibrator(_video, at):
        calls.append(at)
        found = by_moment.get(round(at), default)
        if found is None:
            return CalibrationResult(None, "Too few lines.")
        return CalibrationResult(found, None, found.quality)

    calibrator.calls = calls
    return calibrator


@pytest.fixture
def elsewhere():
    """A placement far from the fixture's - well past the jump limit."""
    return exact_calibration(make_camera(lateral=-3.0, back=12.0, height=6.0, aim_y=14.0))


def test_a_placement_no_other_moment_confirms_is_passed_over(
    calibration, elsewhere, scripted, import_config, tmp_path
):
    assert tp.calibrate.drift_px(calibration, elsewhere) > 0.05 * np.hypot(*SIZE)
    calibrator = _placements({100: elsewhere}, calibration)
    pipeline, _ = make_pipeline(calibration, scripted, import_config, calibrator=calibrator)
    record = review.load_pending(ingest(pipeline, tmp_path, start=100.0))
    assert calibrator.calls[:3] == pytest.approx([100.0, 110.0, 120.0])
    # 110s and 120s agree; the earlier of them is used.
    assert record.tracking["run"]["calibration_source"] == "auto@110.000"
    note = next(n for n in record.import_notes if "calibrated from 110.0s" in n)
    assert "at 100.0s: its court placement was" in note and "so it was not used" in note
    assert not any(n.startswith("UNDETERMINED: the court calibration") for n in record.import_notes)


def test_a_calibration_never_confirmed_is_used_with_an_undetermined_note(
    calibration, elsewhere, scripted, import_config, tmp_path
):
    third = exact_calibration(make_camera(lateral=3.0, back=12.0, height=6.0, aim_y=14.0))
    calibrator = _placements({100: calibration, 110: elsewhere, 120: third}, None)
    pipeline, _ = make_pipeline(calibration, scripted, import_config, calibrator=calibrator)
    record = review.load_pending(ingest(pipeline, tmp_path, start=100.0))
    assert record.tracking["run"]["calibration_source"] == "auto@100.000"
    note = next(n for n in record.import_notes if "could not be confirmed" in n)
    assert note.startswith("UNDETERMINED: the court calibration from 100.0s")
    assert "110.0s (" in note and "120.0s (" in note and "px away" in note


def test_the_placement_found_most_often_wins_when_none_is_confirmed_in_time(
    calibration, elsewhere, scripted, import_config, tmp_path
):
    config = TrackerConfig(
        pipeline=PipelineConfig(chunk_seconds=300.0, calibration_confirmations=3)
    )
    calibrator = _placements({100: elsewhere, 110: calibration, 140: calibration}, None)
    pipeline, _ = make_pipeline(
        calibration, scripted, import_config, config=config, calibrator=calibrator
    )
    record = review.load_pending(ingest(pipeline, tmp_path, start=100.0))
    assert record.tracking["run"]["calibration_source"] == "auto@110.000"
    note = next(n for n in record.import_notes if "could not be confirmed" in n)
    assert "3 moment(s) finding the same placement" in note


def test_a_lone_calibration_among_abstentions_is_noted_unless_it_was_the_only_moment(
    calibration, scripted, import_config, tmp_path
):
    calibrator = _placements({100: calibration}, None)
    pipeline, _ = make_pipeline(calibration, scripted, import_config, calibrator=calibrator)
    record = review.load_pending(ingest(pipeline, tmp_path, start=100.0))
    note = next(n for n in record.import_notes if "could not be confirmed" in n)
    assert "every other moment tried abstained" in note

    config = TrackerConfig(
        pipeline=PipelineConfig(chunk_seconds=300.0, calibrate_retry_seconds=())
    )
    elsewhere_config = ImportConfig(
        pending_dir=tmp_path / "alone" / "pending", db_path=tmp_path / "alone" / "rally.db"
    )
    alone, _ = make_pipeline(
        calibration, scripted, elsewhere_config, config=config, calibrator=_ok(calibration)
    )
    record = review.load_pending(ingest(alone, tmp_path / "alone", start=100.0))
    assert not any("could not be confirmed" in n for n in record.import_notes)


def test_one_confirmation_trusts_the_first_calibration_as_before(
    calibration, scripted, import_config, tmp_path
):
    config = TrackerConfig(
        pipeline=PipelineConfig(chunk_seconds=300.0, calibration_confirmations=1)
    )
    pipeline, fakes = make_pipeline(calibration, scripted, import_config, config=config)
    ingest(pipeline, tmp_path, start=100.0)
    assert 110.0 not in fakes.calibrator.calls


def test_a_recalibration_that_jumps_to_another_placement_is_refused_and_named(
    calibration, elsewhere, scripted, import_config, tmp_path
):
    judged = []
    recorder = RecordingEvents(scripted[0])
    pipeline, _ = make_pipeline(
        calibration,
        scripted,
        import_config,
        calibrator=_moving_calibrator(calibration, elsewhere),
        alignment_judge=lambda *args: judged.append(args) or (2.0, 0.1),
        event_detector=recorder,
    )
    record = review.load_pending(ingest(pipeline, tmp_path))
    # Lining up better is not enough: it was never even judged.
    assert judged == []
    assert all(c is calibration for c in recorder.calibrations)
    chunks = record.tracking["run"]["chunks"]
    assert [c["recalibrated"] for c in chunks] == [False, False, False, False]
    assert chunks[2]["jump_px"] == pytest.approx(tp.calibrate.drift_px(calibration, elsewhere))
    assert chunks[0]["jump_px"] is None
    note = next(n for n in record.import_notes if "fresh calibration put the court far" in n)
    assert note.startswith("UNDETERMINED: at 2 chunk start(s)")
    assert "600s (" in note and "5% of the picture's diagonal" in note
    # A refused jump is not reported as the camera creeping.
    assert not any(n.startswith("The court moved") for n in record.import_notes)


def test_without_a_jump_limit_a_far_recalibration_is_judged_as_before(
    calibration, elsewhere, scripted, import_config, tmp_path
):
    config = TrackerConfig(
        pipeline=PipelineConfig(chunk_seconds=300.0, max_recalibrate_jump=None)
    )
    pipeline, _ = make_pipeline(
        calibration,
        scripted,
        import_config,
        config=config,
        calibrator=_moving_calibrator(calibration, elsewhere),
        alignment_judge=lambda *_: (2.0, 0.1),
    )
    record = review.load_pending(ingest(pipeline, tmp_path))
    assert [c["recalibrated"] for c in record.tracking["run"]["chunks"]] == [
        False, False, True, False
    ]
    assert pipeline._jump_limit(calibration) == float("inf")


def test_jump_notes_list_at_most_eight_moments_and_sit_beside_creep_notes():
    config = PipelineConfig()

    def chunk(start, jump=None, drift=None, recalibrated=False, alignment=None):
        return SimpleNamespace(
            window=SimpleNamespace(start=start),
            jump_px=jump,
            drift_px=drift,
            recalibrated=recalibrated,
            alignment_px=alignment,
        )

    jumps = [chunk(150.0 * k, jump=900.0, drift=900.0) for k in range(1, 11)]
    notes = tp._drift_notes(jumps, config)
    assert len(notes) == 1 and "and 2 more" in notes[0] and "at 10 chunk start(s)" in notes[0]
    creep = chunk(3000.0, drift=9.0, recalibrated=True, alignment=(2.0, 0.5))
    notes = tp._drift_notes([jumps[0], creep], config)
    assert len(notes) == 2 and notes[1].startswith("The court moved")
    assert "up to 9px" in notes[1]


def test_the_jump_limit_is_part_of_the_settings_fingerprint(
    calibration, scripted, import_config, tmp_path
):
    pipeline, _ = make_pipeline(calibration, scripted, import_config)
    loose = TrackerConfig(
        pipeline=PipelineConfig(chunk_seconds=300.0, max_recalibrate_jump=0.2)
    )
    other, _ = make_pipeline(calibration, scripted, import_config, config=loose)
    run = SimpleNamespace(
        person=SimpleNamespace(name="p"), ball_name="b", pose=None, dead_time=None
    )
    assert pipeline._fingerprint(run) != other._fingerprint(run)


def test_an_old_checkpoint_without_a_jump_field_reads_as_no_jump():
    assert stitch.ChunkResult.__dataclass_fields__["jump_px"].default is None


# --------------------------------------------------------------------------
# A run that found nothing, or was filmed upright, says so
# --------------------------------------------------------------------------


def test_an_upright_recording_is_named_with_what_to_do():
    assert tp.orientation_notes("m.mp4", 960, 540, 12) == []
    assert tp.orientation_notes("m.mp4", 720, 720, 12) == []
    (note,) = tp.orientation_notes("m.mp4", 540, 960, 12)
    assert note.startswith("m.mp4 is upright (portrait, 540x960)")
    assert "landscape" in note and "No point was found" not in note
    (empty,) = tp.orientation_notes("m.mp4", 540, 960, 0)
    assert "landscape" in empty and "No point was found in it." in empty


def test_a_run_with_no_hit_and_no_point_is_reported_not_passed_over():
    # Hits with no point among them have their own note (`no_point_notes`).
    assert tp.no_play_notes("m.mp4", 3, 20) == [] and tp.no_play_notes("m.mp4", 0, 6) == []
    (note,) = tp.no_play_notes("m.mp4", 0, 0)
    assert note.startswith("Nothing in m.mp4 was read as play: no hit and no point was found")
    assert "landscape" in note


def test_an_upright_video_stages_with_the_orientation_note_after_the_headline(
    calibration, scripted, import_config, tmp_path
):
    """A synthetic portrait clip was calibrated, tracked and staged with no
    word about its orientation. Detection is unchanged; the staged match says it."""
    upright, _ = make_pipeline(
        calibration, scripted, import_config, video=SyntheticVideo(size=(540, 960))
    )
    notes = review.load_pending(ingest(upright, tmp_path)).import_notes
    assert notes[0].startswith("Staged by the independent tracker")
    assert notes[1].startswith("match.mp4 is upright (portrait, 540x960)")
    usual, _ = make_pipeline(calibration, scripted, import_config)
    notes = review.load_pending(ingest(usual, tmp_path, date="2026-08-24")).import_notes
    assert not any("upright" in note for note in notes)


def test_a_run_that_found_nothing_stages_saying_so(calibration, import_config, tmp_path):
    nothing = (EventTrack((), (), (), (), P.EMPTY_BALL), [])
    pipeline, _ = make_pipeline(
        calibration, nothing, import_config, video=SyntheticVideo(size=(540, 960))
    )
    record = review.load_pending(ingest(pipeline, tmp_path))
    assert sum(len(s.points) for s in record.sets) == 0
    notes = record.import_notes
    assert "No point was found in it." in notes[1]
    assert any(note.startswith("Nothing in match.mp4 was read as play") for note in notes)
