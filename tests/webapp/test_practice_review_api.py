"""Footage review routes for a practice session (experimental).

The review page plays the original recording and draws the skeleton, ball,
running statistics and wall impacts over it in the browser. These routes
serve what it reads - laptop only, like every other practice route - and
start the one heavy step (the skeleton) as a detached process that counts
as the laptop's one heavy job. No test starts a real process.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from outputs import practice_review as pr
from tests.outputs.practice_fixtures import PROCESSED, FakePose, FrameSource
from tests.outputs.practice_fixtures import build_session as fixture_session
from webapp import companion
from webapp.app import create_app
from webapp.practice import PracticeJobs
from webapp.practice_review import (
    SKELETON_SCRIPT,
    ReviewConflict,
    SkeletonJobs,
    register_practice_review_routes,
)

_LAN = {"REMOTE_ADDR": "192.168.1.50"}
SID = "2026-12-18_wall_0123abcd"
VIDEO = bytes(range(256)) * 40  # 10240 bytes


class FakeProcess:
    def __init__(self, pid: int):
        self.pid = pid
        self.returncode: int | None = None

    def poll(self):
        return self.returncode


class FakeLauncher:
    def __init__(self):
        self.launches: list[tuple[list[str], Path]] = []
        self.processes: list[FakeProcess] = []

    def launch(self, argv, log_path):
        self.launches.append((list(argv), log_path))
        process = FakeProcess(7000 + len(self.launches))
        self.processes.append(process)
        return process

    def is_alive(self, pid):
        return False


@pytest.fixture(autouse=True)
def fixed_addresses(monkeypatch):
    monkeypatch.setattr(companion, "lan_addresses", lambda: ["192.168.1.23"])


@pytest.fixture
def launcher():
    return FakeLauncher()


@pytest.fixture
def app(import_config, webapp_config, launcher):
    flask_app = create_app(
        import_config, webapp_config, tracking_launcher=FakeLauncher(), practice_launcher=launcher
    )
    flask_app.config["TESTING"] = True
    return flask_app


@pytest.fixture
def folder(webapp_config) -> Path:
    """A practice session received and tracked: item, video and staged session."""
    root = webapp_config.media_dir / "practice" / SID
    (root / "session").mkdir(parents=True)
    (root / "item.json").write_text(
        json.dumps({"session_id": SID, "video": "wall.mp4", "jobs": {}}), encoding="utf-8"
    )
    (root / "wall.mp4").write_bytes(VIDEO)
    session = fixture_session()
    (root / "session" / "wall_0.0-10.0.practice.json").write_text(
        json.dumps(session), encoding="utf-8"
    )
    return root


def _review(client, **headers):
    return client.get(f"/api/practice/{SID}/review", headers=headers)


# --- the document -------------------------------------------------------------


def test_the_review_document_for_a_tracked_session(client, folder):
    response = _review(client)
    assert response.status_code == 200
    doc = response.get_json()
    assert doc["schema"] == pr.SCHEMA and doc["experimental"] is True
    assert doc["video_url"] == f"/api/practice/{SID}/review/video"
    assert doc["frame_size"] == list(PROCESSED)
    assert doc["skeleton"] == {"available": False}
    assert doc["skeleton_job"]["state"] == "none"
    assert doc["wall"]["space"] == "image"
    assert doc["session_id"] == SID


def test_the_document_is_gzipped_when_the_browser_accepts_it(client, folder):
    plain = _review(client).get_json()
    zipped = _review(client, **{"Accept-Encoding": "gzip, deflate"})
    assert zipped.headers["Content-Encoding"] == "gzip"
    assert "Accept-Encoding" in zipped.headers["Vary"]
    assert json.loads(gzip.decompress(zipped.data)) == plain


def test_unknown_and_untracked_sessions(client, folder):
    assert client.get("/api/practice/2026-12-18_wall_ffffffff/review").status_code == 404
    assert client.get("/api/practice/..%2F..%2Fsecrets/review").status_code == 404
    for path in (folder / "session").iterdir():
        path.unlink()
    response = _review(client)
    assert response.status_code == 409
    assert "not been tracked" in response.get_json()["error"]


def test_a_damaged_session_file_is_reported_not_raised(client, folder):
    next((folder / "session").iterdir()).write_text("{not json", encoding="utf-8")
    response = _review(client)
    assert response.status_code == 409
    assert "could not be read" in response.get_json()["error"]


@pytest.mark.parametrize(
    "path",
    [
        f"/api/practice/{SID}/review",
        f"/api/practice/{SID}/review/window?start=0&end=5",
        f"/api/practice/{SID}/review/video",
    ],
)
def test_every_review_route_answers_only_the_laptop(client, folder, path):
    assert client.get(path, environ_base=_LAN).status_code == 401  # unpaired
    code = client.post("/api/companion/pairing").get_json()["code"]
    token = client.post(
        "/api/pair", json={"code": code, "device_name": "phone"}, environ_base=_LAN
    ).get_json()["token"]
    paired = client.get(path, environ_base=_LAN, headers={"Authorization": f"Bearer {token}"})
    assert paired.status_code == 403


# --- the video, with range requests ---------------------------------------------


def test_the_video_is_served_with_range_requests(client, folder):
    whole = client.get(f"/api/practice/{SID}/review/video")
    assert whole.status_code == 200
    assert whole.headers["Accept-Ranges"] == "bytes"
    assert whole.data == VIDEO
    part = client.get(f"/api/practice/{SID}/review/video", headers={"Range": "bytes=100-199"})
    assert part.status_code == 206
    assert part.headers["Content-Range"] == f"bytes 100-199/{len(VIDEO)}"
    assert part.data == VIDEO[100:200]
    tail = client.get(f"/api/practice/{SID}/review/video", headers={"Range": "bytes=10000-"})
    assert tail.status_code == 206 and tail.data == VIDEO[10000:]


def test_the_video_is_served_from_a_relative_media_folder(
    import_config, webapp_config, folder, monkeypatch
):
    # e2e_check starts the WebKit server with a relative --seed-dir; Flask's
    # send_file reads a relative path against the app's package, not the cwd.
    from dataclasses import replace

    monkeypatch.chdir(webapp_config.media_dir.parent)
    relative = replace(webapp_config, media_dir=Path(webapp_config.media_dir.name))
    app = create_app(
        import_config, relative, tracking_launcher=FakeLauncher(), practice_launcher=FakeLauncher()
    )
    response = app.test_client().get(
        f"/api/practice/{SID}/review/video", headers={"Range": "bytes=0-9"}
    )
    assert response.status_code == 206 and response.data == VIDEO[:10]


def test_a_missing_video_is_a_404(client, folder):
    (folder / "wall.mp4").unlink()
    assert client.get(f"/api/practice/{SID}/review/video").status_code == 404


# --- windows ------------------------------------------------------------------------


def test_a_window_of_ball_and_skeleton(client, folder):
    response = client.get(f"/api/practice/{SID}/review/window?start=2&end=3")
    assert response.status_code == 200
    window = response.get_json()
    assert window["ball"]["t"] and window["pose"] == {"t": [], "kp": [], "c": []}
    track = pr.build_pose_track(
        fixture_session(), FrameSource(fps=30.0, size=PROCESSED), FakePose(), "v", scope="all"
    )
    pr.save_pose_track(folder / "review" / "skeleton.npz", track)
    window = client.get(f"/api/practice/{SID}/review/window?start=2&end=3").get_json()
    assert window["pose"]["t"]


@pytest.mark.parametrize("query", ["", "?start=a&end=2", "?start=3&end=2", "?start=0&end=999"])
def test_a_bad_window_is_a_400(client, folder, query):
    response = client.get(f"/api/practice/{SID}/review/window{query}")
    assert response.status_code == 400
    assert response.get_json()["error"]


# --- the skeleton job ---------------------------------------------------------------


def test_computing_the_skeleton_starts_one_detached_process(client, folder, launcher):
    response = client.post(f"/api/practice/{SID}/review/skeleton", json={"scope": "all"})
    assert response.status_code == 202
    assert response.get_json()["state"] == "running"
    argv, log = launcher.launches[0]
    assert argv[0] == str(SKELETON_SCRIPT)
    assert argv[1].endswith(".practice.json") and argv[2].endswith("wall.mp4")
    assert argv[argv.index("--out") + 1] == str(folder / "review" / "skeleton.npz")
    assert argv[argv.index("--scope") + 1] == "all"
    assert argv[argv.index("--pose-hz") + 1] == "15"
    assert log == folder / "review" / "skeleton.log"
    again = client.post(f"/api/practice/{SID}/review/skeleton", json={})
    assert again.status_code == 409
    # The laptop's one heavy job: practice tracking waits too.
    track = client.post(f"/api/practice/{SID}/track", json={})
    assert track.status_code == 409
    assert "skeleton" in track.get_json()["error"]


def test_a_finished_skeleton_shows_in_the_document(client, folder, launcher):
    client.post(f"/api/practice/{SID}/review/skeleton", json={})
    log = folder / "review" / "skeleton.log"
    log.write_text(log.read_text() + "[pose 40%] 20 of about 50 pose frames\n", encoding="utf-8")
    running = _review(client).get_json()["skeleton_job"]
    assert running["state"] == "running"
    assert running["progress"] == {"stage": "pose", "percent": 40,
                                   "message": "20 of about 50 pose frames"}  # fmt: skip
    track = pr.build_pose_track(
        fixture_session(), FrameSource(fps=30.0, size=PROCESSED), FakePose(), "v"
    )
    pr.save_pose_track(folder / "review" / "skeleton.npz", track)
    launcher.processes[0].returncode = 0
    doc = _review(client).get_json()
    assert doc["skeleton_job"]["state"] == "done"
    assert doc["skeleton"]["available"] is True
    assert doc["skeleton"]["scope"] == "rallies"


def test_a_failed_skeleton_says_why(client, folder, launcher):
    client.post(f"/api/practice/{SID}/review/skeleton", json={})
    log = folder / "review" / "skeleton.log"
    log.write_text(log.read_text() + "error: the pose model could not be loaded: x\n")
    launcher.processes[0].returncode = 2
    job = _review(client).get_json()["skeleton_job"]
    assert job["state"] == "failed"
    assert job["error"] == "error: the pose model could not be loaded: x"


def test_a_process_that_vanished_is_reported_as_stopped(
    client, folder, launcher, import_config, webapp_config
):
    client.post(f"/api/practice/{SID}/review/skeleton", json={})
    # A restarted server: the process is not its own and the pid is not alive.
    restarted = create_app(import_config, webapp_config, practice_launcher=launcher)
    job = restarted.test_client().get(f"/api/practice/{SID}/review").get_json()["skeleton_job"]
    assert job["state"] == "failed"
    assert "stopped before it finished" in job["error"]


@pytest.mark.parametrize("body", [{"scope": "some"}, {"pose_hz": 0}, {"pose_hz": 61},
                                  {"pose_hz": "x"}])  # fmt: skip
def test_bad_skeleton_options_are_a_400(client, folder, body):
    response = client.post(f"/api/practice/{SID}/review/skeleton", json=body)
    assert response.status_code == 400


def test_a_session_without_tracks_cannot_get_a_skeleton(client, folder):
    path = next((folder / "session").iterdir())
    data = json.loads(path.read_text())
    del data["tracks"]
    path.write_text(json.dumps(data))
    response = client.post(f"/api/practice/{SID}/review/skeleton", json={})
    assert response.status_code == 400
    assert "Track again" in response.get_json()["error"]


def test_the_skeleton_waits_while_practice_tracking_runs(client, folder, launcher):
    assert client.post(f"/api/practice/{SID}/track", json={}).status_code == 202
    response = client.post(f"/api/practice/{SID}/review/skeleton", json={})
    assert response.status_code == 409


def test_match_tracking_and_practice_are_told_about_a_running_skeleton(tmp_path):
    from flask import Blueprint

    practice = PracticeJobs(tmp_path / "practice", FakeLauncher())
    tracking = SimpleNamespace(other_work=lambda: None)
    jobs = register_practice_review_routes(Blueprint("x", __name__), practice, tracking)
    assert isinstance(jobs, SkeletonJobs)
    assert tracking.other_work() is None and practice.other_work() is None
    jobs.busy = lambda: "A skeleton is being computed."
    assert tracking.other_work() == "A skeleton is being computed."
    assert practice.other_work() == "A skeleton is being computed."


# --- wall marks ---------------------------------------------------------------------


def _corners():
    return {"corners": [[200, 330], [440, 330], [440, 170], [200, 170]], "width_m": 3.0,
            "height_m": 2.0, "image_size": [640, 360]}  # fmt: skip


def test_wall_marks_turn_impacts_into_metres_and_can_be_removed(client, folder):
    response = client.put(f"/api/practice/{SID}/review/wall-marks", json=_corners())
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["wall"]["space"] == "metres"
    assert json.loads((folder / "review" / "wall-marks.json").read_text()) == _corners()
    assert _review(client).get_json()["wall"]["space"] == "metres"
    assert client.delete(f"/api/practice/{SID}/review/wall-marks").status_code == 200
    assert _review(client).get_json()["wall"]["space"] == "image"
    assert client.delete(f"/api/practice/{SID}/review/wall-marks").status_code == 200


@pytest.mark.parametrize(
    "body",
    [
        {"corners": [[0, 0]], "width_m": 1, "height_m": 1},
        {"corners": [[0, 0], [1, 0], [2, 0], [3, 0]], "width_m": 3, "height_m": 2},
        "not an object",
    ],
)
def test_bad_wall_marks_are_refused_and_not_saved(client, folder, body):
    response = client.put(f"/api/practice/{SID}/review/wall-marks", json=body)
    assert response.status_code == 400
    assert "Wall marks" in response.get_json()["error"]
    assert not (folder / "review" / "wall-marks.json").exists()


def test_a_damaged_wall_marks_file_is_reported_in_the_document(client, folder):
    (folder / "review").mkdir()
    (folder / "review" / "wall-marks.json").write_text("{broken", encoding="utf-8")
    doc = _review(client).get_json()
    assert doc["wall"]["space"] == "image"
    assert "could not be read" in doc["wall"]["marks_problem"]


# --- critic round 2: X20 stray folders, X21 the start race, X22 the cache ---------------


SID2 = "2026-12-18_wall_0123abce"
SID3 = "2026-12-18_wall_0123abcf"


def _copies(folder: Path, *ids: str) -> None:
    import shutil

    for other in ids:
        shutil.copytree(folder, folder.parent / other)


def _store(webapp_config, launcher) -> PracticeJobs:
    return PracticeJobs(webapp_config.media_dir / "practice", launcher)


def test_a_stray_folder_in_the_practice_root_is_not_a_session(webapp_config, folder, launcher):
    # The tracking branch can leave `.removing-<id>` behind while it deletes a session.
    practice = _store(webapp_config, launcher)
    stray = practice.root / f".removing-{SID}" / "review"
    stray.mkdir(parents=True)
    (stray / "skeleton-job.json").write_text(json.dumps({"pid": 1, "started_at": 0}), "utf-8")
    (practice.root / "notes.txt").write_text("not a folder", "utf-8")
    jobs = SkeletonJobs(practice)
    assert jobs.busy() is None
    # ...so asking whether other work runs (as match tracking does) never raises.
    from flask import Blueprint

    tracking = SimpleNamespace(other_work=lambda: None)
    register_practice_review_routes(Blueprint("y", __name__), practice, tracking)
    assert tracking.other_work() is None


class _SlowLauncher(FakeLauncher):
    """Launches slowly, recording whether the practice store's lock was held meanwhile."""

    def __init__(self):
        super().__init__()
        self.practice = None
        self.lock_free_during_launch: list[bool] = []

    def launch(self, argv, log_path):
        import threading
        import time

        seen: list[bool] = []
        probe = threading.Thread(target=lambda: seen.append(self._try(self.practice._changing)))
        probe.start()
        probe.join()
        self.lock_free_during_launch.extend(seen)
        time.sleep(0.2)
        return super().launch(argv, log_path)

    @staticmethod
    def _try(lock) -> bool:
        if lock.acquire(blocking=False):
            lock.release()
            return True
        return False


def test_starting_holds_the_store_lock_so_two_starts_cannot_both_launch(webapp_config, folder):
    import threading

    _copies(folder, SID2)
    launcher = _SlowLauncher()
    practice = _store(webapp_config, launcher)
    launcher.practice = practice
    jobs = SkeletonJobs(practice)
    outcomes: list[str] = []

    def start(session_id):
        try:
            jobs.start(session_id, "rallies", 15)
            outcomes.append("started")
        except ReviewConflict:
            outcomes.append("refused")

    threads = [threading.Thread(target=start, args=(s,)) for s in (SID, SID2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(outcomes) == ["refused", "started"]
    assert len(launcher.launches) == 1
    # The shared lock (practice and match tracking take it too) was held throughout.
    assert launcher.lock_free_during_launch == [False]


def test_without_a_shared_lock_starting_uses_its_own(webapp_config, folder, launcher):
    practice = _store(webapp_config, launcher)
    del practice._changing
    jobs = SkeletonJobs(practice)
    assert jobs.start(SID, "rallies", 15)["state"] == "running"
    assert len(launcher.launches) == 1


def test_the_document_cache_is_bounded_and_rebuilt_only_on_change(
    webapp_config, folder, launcher, monkeypatch
):
    _copies(folder, SID2, SID3)
    jobs = SkeletonJobs(_store(webapp_config, launcher))
    built = []
    real = pr.review_document
    monkeypatch.setattr(pr, "review_document", lambda *a, **k: built.append(1) or real(*a, **k))
    first = jobs.document(SID)
    again = jobs.document(SID)
    assert len(built) == 1 and again == first
    jobs.document(SID2)
    jobs.document(SID3)
    assert len(jobs._documents) <= SkeletonJobs.cache_size == 2
    # A changed session file is read again (its size and time are in the key).
    session_file = next((folder / "session").iterdir())
    session_file.write_text(session_file.read_text("utf-8") + "\n", "utf-8")
    before = len(built)
    jobs.document(SID)
    assert len(built) == before + 1
    # The skeleton job's state is never cached.
    assert jobs.document(SID)["skeleton_job"]["state"] == "none"
    jobs.start(SID, "rallies", 15)
    assert jobs.document(SID)["skeleton_job"]["state"] == "running"


# --- critic round 3 (R3-X8) -----------------------------------------------------


@pytest.mark.parametrize(
    "job",
    [
        {"pid": 4242},  # no started_at
        {"pid": "not a number", "started_at": 1.0},
        {"pid": 4242, "started_at": "yesterday"},
        {"pid": None, "started_at": None, "options": "x"},
    ],
)
def test_a_damaged_job_file_is_a_stopped_run_not_a_500(client, folder, job):
    (folder / "review").mkdir(exist_ok=True)
    (folder / "review" / "skeleton-job.json").write_text(json.dumps(job), encoding="utf-8")
    response = _review(client)
    assert response.status_code == 200
    state = response.get_json()["skeleton_job"]
    assert state["state"] == "failed" and "compute it again" in state["error"]


def test_two_requests_at_once_build_the_document_once(
    webapp_config, folder, launcher, monkeypatch
):
    import threading
    import time

    jobs = SkeletonJobs(_store(webapp_config, launcher))
    built = []
    real = pr.review_document

    def slow(*args, **kwargs):
        built.append(1)
        time.sleep(0.2)
        return real(*args, **kwargs)

    monkeypatch.setattr(pr, "review_document", slow)
    threads = [threading.Thread(target=jobs.document, args=(SID,)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(built) == 1
