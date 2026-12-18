"""Tests for the labelling tool's routes and event corrections in review.

No video is read: an injected frame reader makes frames, and an injected
view builder stands in for reading the run's checkpoints.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from swingvision_import import review
from swingvision_import.config import ImportConfig
from tests.swingvision_import.tracked_match import GUEST, tracked_record
from tests.tracking.benchmark_helpers import config as benchmark_config
from tests.tracking.benchmark_helpers import view
from webapp.app import create_app
from webapp.benchmark_api import FrameCache

FPS = 50.0


def fake_reader(calls=None, end_of_video=60.0):
    """Frames at 50 fps between start and end, each a flat grey image."""

    def read(video, start, end, width):
        if calls is not None:
            calls.append((start, end))
        k = int(np.ceil(start * FPS - 1e-9))
        while k / FPS <= min(end, end_of_video):
            yield SimpleNamespace(pts=k / FPS, image=np.full((36, 64, 3), 128, dtype=np.uint8))
            k += 1

    return read


@pytest.fixture
def setup(tmp_path):
    import_config = ImportConfig(pending_dir=tmp_path / "pending", db_path=tmp_path / "db.sqlite")
    from webapp.config import WebAppConfig

    webapp_config = WebAppConfig(
        uploads_dir=tmp_path / "uploads",
        media_dir=tmp_path / "media",
        submissions_dir=tmp_path / "submissions",
    )
    settings = benchmark_config(tmp_path)
    app = create_app(
        import_config,
        webapp_config,
        benchmark_config=settings,
        frame_reader=fake_reader(end_of_video=70.0),
        view_builder=view,
    )
    app.config["TESTING"] = True
    review.save_pending(tracked_record(), import_config.pending_dir)
    return SimpleNamespace(
        client=app.test_client(),
        settings=settings,
        pending=import_config.pending_dir,
        import_config=import_config,
        webapp_config=webapp_config,
    )


def _start(client):
    response = client.post("/api/label/m.json/start", json={"split": "test"})
    assert response.status_code == 200, response.get_json()
    return response.get_json()


def test_tracked_matches_are_listed_with_their_progress(setup):
    (setup.pending / "broken.json").write_text("{", encoding="utf-8")
    imported = tracked_record(pending_name="imported.json")
    imported.tracking = None
    review.save_pending(imported, setup.pending)
    [entry] = setup.client.get("/api/label").get_json()
    assert entry["json_filename"] == "m.json" and entry["started"] is False
    _start(setup.client)
    [entry] = setup.client.get("/api/label").get_json()
    assert entry["started"] is True and entry["split"] == "test"
    assert entry["progress"]["ball_frame"]["samples"] == 12


def test_starting_samples_the_match_once(setup):
    before = setup.client.get("/api/label/m.json").get_json()
    assert before["exists"] is False and before["samples"] == []
    state = _start(setup.client)
    assert {s["kind"] for s in state["samples"]} == {"ball_frame", "rally", "gap"}
    rally = next(s for s in state["samples"] if s["kind"] == "rally")
    assert rally["prefill"]["events"][0]["tracker_ref"] == "p1s1"
    assert state["split"] == "test"
    assert state["host_name"] == "Host"
    again = _start(setup.client)
    assert again["samples"] == state["samples"]
    assert setup.client.get("/api/label/m.json").get_json()["samples"] == state["samples"]
    stored = json.loads((setup.settings.labels_dir / "m.labels.json").read_text(encoding="utf-8"))
    assert stored["format"] == "rally-ai-benchmark-labels"


def test_a_match_cannot_change_split(setup):
    _start(setup.client)
    (setup.settings.labels_dir / "m.labels.json").unlink()
    response = setup.client.post("/api/label/m.json/start", json={"split": "train"})
    assert response.status_code == 400
    assert "never moves" in response.get_json()["error"]


def test_frames_are_served_by_timestamp_with_their_identity(setup):
    response = setup.client.get("/api/label/m.json/frame?t=10.1&width=640")
    assert response.status_code == 200
    assert response.mimetype == "image/jpeg"
    assert response.headers["X-Frame-Pts"] == "10.100000"
    assert response.headers["X-Frame-Index"] == "505"
    assert response.headers["X-Frame-Index-Exact"] == "1"
    assert response.headers["X-Source-Width"] == "1920"
    assert response.headers["X-Image-Width"] == "64"
    stepped = setup.client.get("/api/label/m.json/frame?t=10.1&step=-3")
    assert stepped.headers["X-Frame-Pts"] == "10.040000"
    far = setup.client.get("/api/label/m.json/frame?t=10.1&step=45")  # past the decoded window
    assert far.headers["X-Frame-Pts"] == "11.000000"
    off_track = setup.client.get("/api/label/m.json/frame?t=65.5")  # past the ball track
    assert off_track.headers["X-Frame-Index-Exact"] == "0"
    assert setup.client.get("/api/label/m.json/frame?t=soon").status_code == 400
    assert setup.client.get("/api/label/m.json/frame?t=500").status_code == 404


def test_frame_cache_steps_across_windows_and_stops_at_the_ends():
    calls = []
    cache = FrameCache(fake_reader(calls, end_of_video=2.0), half_window=0.2, max_windows=2)
    pts, jpeg, width, height = cache.frame("v.mp4", 1.0)
    assert (pts, width, height) == (1.0, 64, 36) and jpeg[:2] == b"\xff\xd8"
    assert cache.frame("v.mp4", 1.0, 2)[0] == pytest.approx(1.04)
    assert len(calls) == 1  # the same window, from the cache
    assert cache.frame("v.mp4", 1.0, 25)[0] == pytest.approx(1.5)
    assert cache.frame("v.mp4", 1.0, -25)[0] == pytest.approx(0.5)
    assert cache.frame("v.mp4", 0.05, -40)[0] == 0.0  # before the start: the first frame
    assert cache.frame("v.mp4", 1.9, 40)[0] == 2.0  # past the end: the last frame
    with pytest.raises(LookupError):
        cache.frame("v.mp4", 5.0)
    empty = FrameCache(lambda *a: iter(()), half_window=0.2)
    with pytest.raises(LookupError):
        empty.frame("v.mp4", 1.0)
    gappy = FrameCache(fake_reader(end_of_video=1.1), half_window=0.2)
    gappy.frame("v.mp4", 1.0)
    gappy._decode = lambda *a: SimpleNamespace(frames=[])
    assert gappy.frame("v.mp4", 1.0, 30)[0] == pytest.approx(1.1)  # nothing beyond: stays put


def test_a_decode_failure_is_reported_not_raised(tmp_path):
    def broken(*_args):
        raise RuntimeError("codec exploded")
        yield  # pragma: no cover

    app = create_app(
        ImportConfig(pending_dir=tmp_path / "p", db_path=tmp_path / "d.sqlite"),
        benchmark_config=benchmark_config(tmp_path),
        frame_reader=broken,
        view_builder=view,
    )
    review.save_pending(tracked_record(), tmp_path / "p")
    response = app.test_client().get("/api/label/m.json/frame?t=10")
    assert response.status_code == 502
    assert "codec exploded" in response.get_json()["error"]


def test_without_the_recording_frames_are_refused_with_a_reason(tmp_path):
    app = create_app(
        ImportConfig(pending_dir=tmp_path / "p", db_path=tmp_path / "d.sqlite"),
        benchmark_config=benchmark_config(tmp_path),
        view_builder=view,
    )
    review.save_pending(tracked_record(), tmp_path / "p")
    client = app.test_client()
    response = client.get("/api/label/m.json/frame?t=10")
    assert response.status_code == 404
    assert "not on disk" in response.get_json()["error"]
    state = client.get("/api/label/m.json").get_json()
    assert state["video"]["available"] is False


def test_ball_and_window_labels_are_saved_and_scored(setup):
    state = _start(setup.client)
    ball = next(s for s in state["samples"] if s["kind"] == "ball_frame" and s["prefill"]["ball"])
    response = setup.client.post(
        "/api/label/m.json/ball",
        json={
            "sample": ball["id"],
            "visibility": "visible",
            "x": 901,
            "y": 402,
            "pts": ball["pts"],
            "frame": ball["frame"],
            "by": "Labeller",
        },
    )
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["label"]["by"] == "Labeller"
    rally = next(s for s in state["samples"] if s["kind"] == "rally")
    events = [dict(e, real=True) for e in rally["prefill"]["events"]]
    response = setup.client.post(
        "/api/label/m.json/window",
        json={
            "sample": rally["id"],
            "events": events,
            "point": rally["prefill"]["point"],
            "complete": True,
        },
    )
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["window"]["complete"] is True
    state = setup.client.get("/api/label/m.json").get_json()
    labelled = {s["id"]: s["label"] for s in state["samples"]}
    assert labelled[ball["id"]]["visibility"] == "visible"
    assert labelled[rally["id"]]["window"]["complete"] is True
    report = setup.client.get("/api/label/m.json/report").get_json()
    assert any("Ball" in line for line in report["lines"])
    assert report["report"]["events"]["hit"]["true_positives"] == 4
    # Test-split labels never leave in a training format.
    refused = setup.client.get("/api/label/m.json/tracknet.csv")
    assert refused.status_code == 409 and "test-split" in refused.get_json()["error"]


def test_a_visibility_tier_is_passed_through_and_read_back(setup):
    state = _start(setup.client)
    first, second, third = [s for s in state["samples"] if s["kind"] == "ball_frame"][:3]
    saves = [
        (first, {"visibility": "visible", "visibility_tier": "partly_hidden", "x": 10, "y": 20}),
        (second, {"visibility": "not_visible", "visibility_tier": "hidden"}),
        (third, {"visibility": "not_visible"}),  # an older client sends no tier
    ]
    for sample, body in saves:
        response = setup.client.post(
            "/api/label/m.json/ball", json={"sample": sample["id"], "pts": sample["pts"], **body}
        )
        assert response.status_code == 200, response.get_json()
        assert response.get_json()["label"]["visibility_tier"] == body.get("visibility_tier")
    labelled = {
        s["id"]: s["label"] for s in setup.client.get("/api/label/m.json").get_json()["samples"]
    }
    assert labelled[first["id"]]["visibility_tier"] == "partly_hidden"
    assert labelled[first["id"]]["x"] == 10
    assert labelled[second["id"]]["visibility_tier"] == "hidden"
    assert labelled[third["id"]]["visibility_tier"] is None


def test_a_tier_that_contradicts_the_visibility_is_refused(setup):
    state = _start(setup.client)
    sample = next(s for s in state["samples"] if s["kind"] == "ball_frame")
    for body in (
        {"visibility": "not_visible", "visibility_tier": "partly_hidden"},
        {"visibility": "visible", "visibility_tier": "absent", "x": 1, "y": 1},
        {"visibility": "not_visible", "visibility_tier": "behind_net"},
    ):
        response = setup.client.post(
            "/api/label/m.json/ball", json={"sample": sample["id"], **body}
        )
        assert response.status_code == 400, body
        assert "visibility_tier" in response.get_json()["error"]
    labels = setup.client.get("/api/label/m.json").get_json()["samples"]
    assert next(s for s in labels if s["id"] == sample["id"])["label"] is None


def test_bad_labels_are_refused(setup):
    response = setup.client.post("/api/label/m.json/ball", json={"sample": "b0001"})
    assert response.status_code == 400  # not started yet
    _start(setup.client)
    assert (
        setup.client.post(
            "/api/label/m.json/ball", json={"sample": "b0001", "visibility": "maybe"}
        ).status_code
        == 400
    )
    assert (
        setup.client.post(
            "/api/label/m.json/window", json={"sample": "b0001", "events": []}
        ).status_code
        == 400
    )


def test_reports_need_labels_and_routes_need_a_tracked_match(setup):
    assert setup.client.get("/api/label/m.json/report").status_code == 404
    assert setup.client.get("/api/label/m.json/tracknet.csv").status_code == 404
    assert setup.client.get("/api/label/nope.json").status_code == 404
    imported = tracked_record(pending_name="imported.json")
    imported.tracking = None
    review.save_pending(imported, setup.pending)
    assert setup.client.get("/api/label/imported.json").status_code == 400
    assert setup.client.get("/api/label/..%2F..%2Fsecret.json").status_code == 404


def test_a_corrupt_label_file_is_reported(setup):
    setup.settings.labels_dir.mkdir(parents=True)
    (setup.settings.labels_dir / "m.labels.json").write_text('{"format": "x"}', encoding="utf-8")
    assert setup.client.get("/api/label/m.json").status_code == 409
    [entry] = setup.client.get("/api/label").get_json()
    assert entry["started"] is False


def test_tracked_points_in_review_carry_shot_ids(setup):
    detail = setup.client.get("/api/pending/m.json").get_json()
    point = detail["points"][0]
    assert point["source_point_number"] == 1
    assert point["corrections"] == 0
    assert [s["id"] for s in point["shots"]] == ["p1s1", "p1s2", "p1s3", "p1s4"]
    assert point["shots"][0]["trace_shot_number"] == 1
    assert point["shots"][0]["video_time"] == 10.0


def test_correcting_shots_regenerates_the_point_and_writes_benchmark_labels(setup):
    view_before = setup.client.get("/api/pending/m.json/shots/1").get_json()
    assert [s["status"] for s in view_before["shots"]] == ["tracker"] * 4
    response = setup.client.post(
        "/api/pending/m.json/shots/1",
        json={
            "operations": [
                {"op": "edit", "shot": "p1s4", "values": {"player": "Host"}},
                {"op": "delete", "shot": "p1s3", "kind": "bounce"},
            ],
            "reason": "watched it twice",
            "by": "Reviewer",
        },
    )
    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert body["winner_basis"] == "cleared"
    assert body["point_won"] is None and body["needs_review"] is True
    assert body["benchmark_labels"] == 2
    assert body["history"][0]["reason"] == "watched it twice"
    assert body["notes"]
    # The gate holds: the point is still flagged and finalize refuses.
    finalize = setup.client.post("/api/pending/m.json/finalize")
    assert finalize.status_code == 409
    labels = json.loads((setup.settings.labels_dir / "m.labels.json").read_text(encoding="utf-8"))
    assert {e["source"] for e in labels["events"]} == {"correction"}
    detail = setup.client.get("/api/pending/m.json").get_json()
    shots = detail["points"][0]["shots"]
    assert [s["id"] for s in shots] == ["p1s1", "p1s2", "p1s4"]
    assert shots[2]["status"] == "edited" and shots[2]["changed"]
    assert detail["points"][0]["corrections"] == 2
    # Labelling later keeps the correction labels.
    state = _start(setup.client)
    assert state["progress"]["from_corrections"] == 2


def test_bad_corrections_are_refused(setup):
    assert setup.client.get("/api/pending/m.json/shots/42").status_code == 404
    response = setup.client.post("/api/pending/m.json/shots/1", json={"operations": "all"})
    assert response.status_code == 400
    response = setup.client.post(
        "/api/pending/m.json/shots/1",
        json={"operations": [{"op": "edit", "shot": "p1s1", "values": {"player": "Umpire"}}]},
    )
    assert response.status_code == 400
    assert "player" in response.get_json()["error"]


def test_a_correction_survives_a_failed_benchmark_copy(setup, monkeypatch):
    setup.settings.labels_dir.mkdir(parents=True)
    (setup.settings.labels_dir / "m.labels.json").mkdir()  # unreadable as a file
    monkeypatch.setattr("getpass.getuser", lambda: "os-user")
    response = setup.client.post(
        "/api/pending/m.json/shots/1",
        json={"operations": [{"op": "edit", "shot": "p1s2", "values": {"player": GUEST}}]},
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body["history"][0]["by"] == "os-user"
    assert any("benchmark labels were not" in note for note in body["notes"])
    assert body["benchmark_labels"] is None


def test_without_a_user_name_corrections_are_by_the_reviewer(setup, monkeypatch):
    def no_user():
        raise OSError("no user")

    monkeypatch.setattr("getpass.getuser", no_user)
    response = setup.client.post(
        "/api/pending/m.json/shots/1",
        json={"operations": [{"op": "edit", "shot": "p1s2", "values": {"stroke": "Backhand"}}]},
    )
    assert response.get_json()["history"][0]["by"] == "reviewer"


def test_a_blind_task_shows_no_tracker_answer_and_is_not_scored_here(setup):
    from tracking import benchmark

    record = tracked_record()
    samples = [
        {
            "id": "b0001",
            "kind": "ball_frame",
            "pts": 10.2,
            "frame": 510,
            "point_number": None,
            "stratum": {"why": "disagree"},
        },
        {
            "id": "r0001",
            "kind": "rally",
            "start": 9.0,
            "end": 14.0,
            "point_number": 1,
            "stratum": {"end": "near"},
        },
    ]
    data = benchmark.new_label_file(
        record, view(record), samples, split="test", config=setup.settings
    )
    data["blind"] = True
    benchmark.save_labels(benchmark.label_path(setup.settings, record), data)
    state = setup.client.get("/api/label/m.json").get_json()
    assert state["blind"] is True and state["strata"] == {}
    ball, rally = state["samples"]
    assert ball["prefill"] == {"ball": None} and ball["stratum"] == {}
    assert rally["prefill"] == {"events": [], "point": None} and rally["stratum"] == {}
    response = setup.client.post(
        "/api/label/m.json/ball",
        json={"sample": "b0001", "visibility": "visible", "x": 900, "y": 400, "pts": 10.2},
    )
    assert response.status_code == 200
    assert response.get_json()["label"]["prefill"] is None
    refused = setup.client.get("/api/label/m.json/report")
    assert refused.status_code == 409 and "blind" in refused.get_json()["error"]


# -- label files are bound to the recording, not the staged name -----------

PART1 = "a" * 64  # a train recording
PART2 = "b" * 64  # a test recording staged under the same name


def _as_recording(setup, checksum, split=None):
    """Re-stages m.json as tracked from the recording with this SHA-256 (registered in split)."""
    from tracking import benchmark

    record = review.load_pending(setup.pending / "m.json")
    record.tracking["video"]["checksum"] = checksum
    review.save_pending(record, setup.pending)
    if split is not None:
        benchmark.register_video(setup.settings, checksum, split, "part 1")
    return record


def test_the_label_tool_records_a_new_match_only_as_test(setup):
    _as_recording(setup, PART1)
    refused = setup.client.post("/api/label/m.json/start", json={"split": "train"})
    assert refused.status_code == 400 and "register_split.py" in refused.get_json()["error"]
    assert not setup.settings.labels_dir.exists()  # nothing recorded or written
    assert _start(setup.client)["split"] == "test"


def _other_recordings_file(setup, name="m.labels.json", checksum=PART2, ball=False):
    """A label file at `name` that labels another recording."""
    from tracking import benchmark

    record = tracked_record()
    record.tracking["video"]["checksum"] = checksum
    data = benchmark.new_label_file(
        record, view(record), [], split="test", config=setup.settings
    )
    if ball:
        data["samples"] = [{"id": "b0001", "kind": "ball_frame", "pts": 10.2, "frame": 510}]
    path = setup.settings.labels_dir / name
    benchmark.save_labels(path, data)
    return path


def test_another_recordings_file_of_the_same_name_is_never_opened_or_written(setup):
    plain = _other_recordings_file(setup)
    before = plain.read_bytes()
    _as_recording(setup, PART1, "train")
    state = setup.client.get("/api/label/m.json").get_json()
    assert state["exists"] is False
    assert state["label_file"].endswith(f"m.{PART1[:12]}.labels.json")
    started = setup.client.post("/api/label/m.json/start", json={"split": "train"}).get_json()
    assert started["match"]["video"]["sha256"] == PART1 and started["recording_note"] is None
    response = setup.client.post(
        "/api/pending/m.json/shots/1",
        json={"operations": [{"op": "edit", "shot": "p1s4", "values": {"player": "Host"}}]},
    )
    assert response.status_code == 200 and response.get_json()["benchmark_labels"] == 1
    keyed = setup.settings.labels_dir / f"m.{PART1[:12]}.labels.json"
    assert json.loads(keyed.read_text(encoding="utf-8"))["events"]
    assert plain.read_bytes() == before  # part 2's file is untouched
    [entry] = setup.client.get("/api/label").get_json()
    assert entry["started"] is True and entry["split"] == "train"


def test_a_file_of_another_recording_under_this_matchs_name_is_refused(setup):
    _as_recording(setup, PART1)
    keyed = _other_recordings_file(setup, f"m.{PART1[:12]}.labels.json", ball=True)
    before = keyed.read_bytes()
    response = setup.client.get("/api/label/m.json")
    assert response.status_code == 409 and "another recording" in response.get_json()["error"]
    assert setup.client.post("/api/label/m.json/start", json={}).status_code == 400
    ball = setup.client.post(
        "/api/label/m.json/ball",
        json={"sample": "b0001", "visibility": "not_visible", "pts": 10.2, "frame": 510},
    )
    assert ball.status_code == 400 and "another recording" in ball.get_json()["error"]
    assert setup.client.get("/api/label/m.json/report").status_code == 409
    assert setup.client.get("/api/label/m.json/tracknet.csv").status_code == 409
    corrected = setup.client.post(
        "/api/pending/m.json/shots/1",
        json={"operations": [{"op": "edit", "shot": "p1s4", "values": {"player": "Host"}}]},
    ).get_json()
    assert corrected["benchmark_labels"] is None
    assert any("another recording" in note for note in corrected["notes"])
    assert keyed.read_bytes() == before
    [entry] = setup.client.get("/api/label").get_json()
    assert entry["started"] is False


def test_an_older_file_naming_no_recording_opens_with_a_note(setup):
    _as_recording(setup, PART1)
    _other_recordings_file(setup, checksum=None, ball=True)
    state = setup.client.get("/api/label/m.json").get_json()
    assert state["label_file"].endswith("m.labels.json")
    assert "does not say which recording" in state["recording_note"]
    corrected = setup.client.post(
        "/api/pending/m.json/shots/1",
        json={"operations": [{"op": "edit", "shot": "p1s4", "values": {"player": "Host"}}]},
    ).get_json()
    assert corrected["benchmark_labels"] == 1
    assert any("does not say which recording" in note for note in corrected["notes"])


def test_tracknet_csv_needs_the_manifest_to_hold_the_recording_outside_test(setup):
    from tracking import benchmark

    record = _as_recording(setup, PART1, "train")
    state = setup.client.post("/api/label/m.json/start", json={"split": "train"}).get_json()
    ball = next(s for s in state["samples"] if s["kind"] == "ball_frame")
    labelled = setup.client.post(
        "/api/label/m.json/ball",
        json={"sample": ball["id"], "visibility": "visible", "x": 901, "y": 402,
              "pts": ball["pts"], "frame": ball["frame"]},
    )
    assert labelled.status_code == 200, labelled.get_json()
    csv = setup.client.get("/api/label/m.json/tracknet.csv")
    assert csv.status_code == 200 and csv.mimetype == "text/csv"
    assert csv.get_data(as_text=True).splitlines()[1].endswith(",1,901.00,402.00")
    # A label file whose own split field says train, for a recording the
    # manifest does not hold in train, is refused.
    path = benchmark.label_path(setup.settings, record)
    data = benchmark.load_labels(path)
    manifest = json.loads(benchmark.manifest_path(setup.settings).read_text(encoding="utf-8"))
    manifest["matches"][PART1]["split"] = "test"
    benchmark.manifest_path(setup.settings).write_text(json.dumps(manifest), encoding="utf-8")
    refused = setup.client.get("/api/label/m.json/tracknet.csv")
    assert refused.status_code == 409 and "held out for testing" in refused.get_json()["error"]
    assert data["split"] == "train"


def test_a_loaded_match_takes_no_more_corrections(setup):
    path = setup.pending / "m.json"
    record = review.load_pending(path)
    record.loaded_match_id = 3
    review.save_pending(record, setup.pending)
    before = path.read_bytes()

    response = setup.client.post(
        "/api/pending/m.json/shots/1",
        json={"operations": [{"op": "delete", "shot": "p1s1"}]},
    )

    assert response.status_code == 409
    assert "already loaded" in response.get_json()["error"]
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "url",
    [
        "/api/pending/m.json/shots/1",
        "/api/label/m.json/start",
        "/api/label/m.json/ball",
        "/api/label/m.json/window",
    ],
)
def test_a_body_that_is_not_an_object_is_a_400(setup, url):
    response = setup.client.post(url, json=["operations"])
    assert response.status_code == 400
    assert "JSON object" in response.get_json()["error"]
