"""Wall-practice sessions sent from the phone and tracked on the laptop.

The phone sends a practice video through the ordinary /api/submissions
flow with metadata kind "practice"; /complete keeps it as a practice
session (never a match). Tracking and rendering run as detached processes
started only from the laptop, one heavy job at a time across practice and
match tracking. No test starts a real process: both launchers are fakes.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path

import pytest

from webapp import companion
from webapp.app import create_app
from webapp.practice import (
    OVERLAY_NAME,
    PracticeError,
    PracticeJobs,
    is_practice_metadata,
    session_summary,
    validate_practice_metadata,
)
from webapp.tracking_jobs import TrackingJobConflict, TrackingJobs

_LAN = {"REMOTE_ADDR": "192.168.1.50"}
VIDEO = b"wall practice bytes, as the phone holds them " * 40
PRACTICE = {
    "kind": "practice",
    "date": "2026-12-18",
    "note": "forehands then backhands",
    "recording_consent": True,
}


class FakeProcess:
    def __init__(self, pid: int):
        self.pid = pid
        self.returncode: int | None = None

    def poll(self):
        return self.returncode


class FakeLauncher:
    """Starts nothing; remembers each launch. A launched process runs until
    its returncode is set."""

    def __init__(self, base: int = 6000):
        self.launches: list[tuple[list[str], Path]] = []
        self.processes: list[FakeProcess] = []
        self.base = base

    def launch(self, argv, log_path):
        self.launches.append((list(argv), log_path))
        process = FakeProcess(self.base + len(self.launches))
        self.processes.append(process)
        return process

    def is_alive(self, pid):
        return False


@pytest.fixture(autouse=True)
def fixed_addresses(monkeypatch):
    monkeypatch.setattr(companion, "lan_addresses", lambda: ["192.168.1.23"])


@pytest.fixture
def practice_launcher():
    return FakeLauncher()


@pytest.fixture
def match_launcher():
    return FakeLauncher(base=9000)


@pytest.fixture
def app(import_config, webapp_config, practice_launcher, match_launcher):
    flask_app = create_app(
        import_config,
        webapp_config,
        tracking_launcher=match_launcher,
        practice_launcher=practice_launcher,
    )
    flask_app.config["TESTING"] = True
    return flask_app


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def token(client) -> str:
    code = client.post("/api/companion/pairing").get_json()["code"]
    response = client.post(
        "/api/pair", json={"code": code, "device_name": "iPhone"}, environ_base=_LAN
    )
    assert response.status_code == 200
    return response.get_json()["token"]


def _create(client, token, metadata=None, key="practice-1"):
    return client.post(
        "/api/submissions",
        json={"idempotency_key": key, "metadata": metadata or PRACTICE},
        headers=_auth(token),
        environ_base=_LAN,
    )


def _send(client, token, submission_id, slot, payload, chunk=None):
    total = len(payload)
    step = chunk or total
    for start in range(0, total, step):
        end = min(total, start + step) - 1
        piece = payload[start : end + 1]
        response = client.put(
            f"/api/submissions/{submission_id}/files/{slot}",
            data=piece,
            headers={
                **_auth(token),
                "Content-Range": f"bytes {start}-{end}/{total}",
                "X-Chunk-SHA256": hashlib.sha256(piece).hexdigest(),
            },
            environ_base=_LAN,
        )
        assert response.status_code == 200, response.get_json()
    declared = client.post(
        f"/api/submissions/{submission_id}/files/{slot}/sha256",
        json={"sha256": hashlib.sha256(payload).hexdigest()},
        headers=_auth(token),
        environ_base=_LAN,
    )
    assert declared.status_code == 200, declared.get_json()


def _complete(client, token, submission_id):
    return client.post(
        f"/api/submissions/{submission_id}/complete", headers=_auth(token), environ_base=_LAN
    )


def _practice(client, token, key="practice-1", metadata=None, slot="wall.mov"):
    created = _create(client, token, metadata, key)
    assert created.status_code == 201, created.get_json()
    submission_id = created.get_json()["submission_id"]
    _send(client, token, submission_id, slot, VIDEO, chunk=500)
    done = _complete(client, token, submission_id)
    assert done.status_code == 200, done.get_json()
    return submission_id, done.get_json()


def _only_session(client) -> dict:
    sessions = client.get("/api/practice").get_json()["sessions"]
    assert len(sessions) == 1
    return sessions[0]


def _write_session(jobs_root: Path, session_id: str, **extra) -> Path:
    """What track_practice.py would have written: a staged practice session."""
    folder = jobs_root / session_id / "session"
    folder.mkdir(parents=True, exist_ok=True)
    session = {
        "kind": "practice_session",
        "format": 1,
        "video": {"name": "wall.mov", "duration": 3600.0, "range": [0.0, 600.0]},
        "calibration": {"plane": None},
        "ball": {"rally_coverage": 0.81, "max_speed_kmh": 99},
        "player": {"found": 0.97},
        "stats": {
            "hits": 212,
            "hits_by_provenance": {"measured": 200, "interpolated": 8, "inferred": 4},
            "hits_confirmed_by_sound": 150,
            "wall_rebounds": 190,
            "ground_bounces": 180,
            "rallies": 31,
            "hits_per_rally": {"mean": 6.8, "median": 6.0, "longest": 22, "lengths": [1, 22]},
            "tempo_seconds": {"n": 180, "median": 1.92, "mean": 1.95, "iqr": 0.3, "cv": 0.1},
            "hit_to_wall_seconds": {"n": 170, "median": 0.61, "mean": 0.6, "iqr": 0.1, "cv": 0.2},
            "strokes": {"Forehand": 120, "Backhand": 80, "unknown": 12},
            "sides": {"forehand": 120, "backhand": 80, "not told": 12},
            "ball_speed_kmh": {"median": 88},
        },
        "not_measured": ["Ball speed: not measured."],
        "notes": ["one note"],
        **extra,
    }
    path = folder / "wall_0.0-600.0.practice.json"
    path.write_text(json.dumps(session), encoding="utf-8")
    return path


# --- metadata ---------------------------------------------------------------


def test_practice_metadata_keeps_only_a_date_and_a_note():
    cleaned = validate_practice_metadata(
        {**PRACTICE, "opponent": "Alex", "result": "W", "note": "  ok  "}
    )
    # The recording-consent tick is kept too: /complete checks it.
    assert cleaned == {
        "kind": "practice", "date": "2026-12-18", "note": "ok", "recording_consent": True
    }
    assert is_practice_metadata(PRACTICE)
    assert not is_practice_metadata({"date": "2026-12-18"})
    assert not is_practice_metadata("practice")


@pytest.mark.parametrize(
    "bad",
    [
        {"kind": "practice"},
        {"kind": "practice", "date": "18/12/2026"},
        {"kind": "practice", "date": "2026-02-30"},
        {"kind": "practice", "date": "2026-12-18", "note": 5},
        {"kind": "practice", "date": "2026-12-18", "note": "x" * 2001},
        {"kind": "match", "date": "2026-12-18"},
    ],
)
def test_bad_practice_metadata_is_refused(bad):
    with pytest.raises(PracticeError):
        validate_practice_metadata(bad)


def test_a_bad_practice_date_is_refused_before_anything_is_written(client, token, webapp_config):
    response = _create(client, token, {"kind": "practice", "date": "tomorrow"})
    assert response.status_code == 400
    assert "date" in response.get_json()["error"]
    records = list(webapp_config.submissions_dir.glob("*/submission.json"))
    assert records == []


def test_practice_needs_no_opponent_result_or_score(client, token):
    response = _create(client, token, {"kind": "practice", "date": "2026-12-18"})
    assert response.status_code == 201
    assert response.get_json()["metadata"] == {"kind": "practice", "date": "2026-12-18"}


# --- the phone's /complete --------------------------------------------------


def test_a_practice_video_is_kept_as_a_session_not_staged_as_a_match(
    client, token, webapp_config, import_config, practice_launcher
):
    submission_id, body = _practice(client, token)

    session_id = f"2026-12-18_wall_{submission_id[:8]}"
    assert body["practice"]["session_id"] == session_id
    assert body["practice"]["state"] == "ready"
    assert body["state"] == "staged"
    assert body["json_filename"] == ""
    # The video moved, byte for byte, into the practice folder.
    folder = webapp_config.media_dir / "practice" / session_id
    assert (folder / "wall.mov").read_bytes() == VIDEO
    manifest = json.loads((folder / "upload-manifest.json").read_text(encoding="utf-8"))
    assert manifest["kind"] == "practice"
    assert manifest["files"][0]["phone_sha256"] == hashlib.sha256(VIDEO).hexdigest()
    assert manifest["files"][0]["server_sha256"] == hashlib.sha256(VIDEO).hexdigest()
    # The phone sees no laptop path.
    assert body["manifest"]["files"][0]["staged_as"] == "wall.mov"
    # No match: nothing in the pending folder, nothing launched.
    assert not list(import_config.pending_dir.glob("*.json"))
    assert practice_launcher.launches == []
    # The submission's own copy is gone.
    assert not (webapp_config.submissions_dir / submission_id / "wall.mov").exists()

    session = _only_session(client)
    assert session["session_id"] == session_id
    assert session["track"]["state"] == "ready"
    assert session["note"] == "forehands then backhands"
    assert session["video_url"] == f"/media/practice/{session_id}/wall.mov"
    assert client.get(session["video_url"]).data == VIDEO


def test_a_repeated_complete_answers_the_same_and_keeps_one_session(client, token):
    submission_id, first = _practice(client, token)
    again = _complete(client, token, submission_id)
    assert again.status_code == 200
    assert again.get_json()["practice"]["session_id"] == first["practice"]["session_id"]
    assert len(client.get("/api/practice").get_json()["sessions"]) == 1


def test_a_practice_session_never_reaches_the_match_statistics(client, token, practice_launcher):
    overview_before = client.get("/api/overview").get_json()
    matches_before = client.get("/api/matches").get_json()
    pending_before = client.get("/api/pending").get_json()

    _practice(client, token)
    session = _only_session(client)
    assert client.post(f"/api/practice/{session['session_id']}/track", json={}).status_code == 202
    root = Path(practice_launcher.launches[0][1]).parent.parent
    _write_session(root, session["session_id"])
    practice_launcher.processes[0].returncode = 0
    assert _only_session(client)["track"]["state"] == "done"

    assert client.get("/api/overview").get_json() == overview_before
    assert client.get("/api/matches").get_json() == matches_before
    assert client.get("/api/pending").get_json() == pending_before


def test_a_practice_submission_must_be_one_video(client, token):
    created = _create(client, token)
    submission_id = created.get_json()["submission_id"]
    _send(client, token, submission_id, "a.mov", VIDEO)
    _send(client, token, submission_id, "b.mov", VIDEO)
    response = _complete(client, token, submission_id)
    assert response.status_code == 409
    assert "one video" in response.get_json()["error"]
    assert client.get("/api/practice").get_json()["sessions"] == []


def test_an_undeclared_practice_video_is_not_kept(client, token):
    created = _create(client, token)
    submission_id = created.get_json()["submission_id"]
    client.put(
        f"/api/submissions/{submission_id}/files/wall.mov",
        data=VIDEO,
        headers={**_auth(token), "Content-Range": f"bytes 0-{len(VIDEO) - 1}/{len(VIDEO)}"},
        environ_base=_LAN,
    )
    response = _complete(client, token, submission_id)
    assert response.status_code == 409
    assert response.get_json()["integrity"] == "undeclared"


def test_an_incomplete_practice_video_is_not_kept(client, token):
    created = _create(client, token)
    submission_id = created.get_json()["submission_id"]
    client.put(
        f"/api/submissions/{submission_id}/files/wall.mov",
        data=VIDEO[:100],
        headers={**_auth(token), "Content-Range": f"bytes 0-99/{len(VIDEO)}"},
        environ_base=_LAN,
    )
    assert _complete(client, token, submission_id).status_code == 409


def test_the_laptop_inbox_marks_a_practice_upload(client, token):
    created = _create(client, token)
    submission_id = created.get_json()["submission_id"]
    _send(client, token, submission_id, "wall.mov", VIDEO)
    item = client.get("/api/companion").get_json()["submissions"][0]
    assert item["practice"] is True and item["ready"] is True
    staged = client.post(f"/api/companion/submissions/{submission_id}/stage")
    assert staged.status_code == 200
    item = client.get("/api/companion").get_json()["submissions"][0]
    assert item["practice_session"] == f"2026-12-18_wall_{submission_id[:8]}"


def test_a_phone_sees_only_its_own_practice_uploads(client, token, monkeypatch):
    _practice(client, token)
    code = client.post("/api/companion/pairing").get_json()["code"]
    other = client.post(
        "/api/pair", json={"code": code}, environ_base={"REMOTE_ADDR": "192.168.1.51"}
    ).get_json()["token"]
    seen = client.get(
        "/api/submissions", headers=_auth(other), environ_base={"REMOTE_ADDR": "192.168.1.51"}
    ).get_json()
    assert seen == []


# --- security ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("get", "/api/practice", None),
        ("get", "/api/practice/{id}", None),
        ("post", "/api/practice/{id}/track", {"minutes": 5}),
        ("post", "/api/practice/{id}/resume", {"kind": "track"}),
        ("post", "/api/practice/{id}/render", {"mode": "longest"}),
        ("delete", "/api/practice/{id}", None),
    ],
)
def test_practice_routes_answer_only_the_laptop(
    client, token, practice_launcher, method, path, body
):
    _practice(client, token)
    session_id = _only_session(client)["session_id"]
    url = path.format(id=session_id)
    kwargs = {"json": body} if body is not None else {}
    paired = getattr(client, method)(url, headers=_auth(token), environ_base=_LAN, **kwargs)
    unpaired = getattr(client, method)(url, environ_base=_LAN, **kwargs)
    assert paired.status_code == 403
    assert unpaired.status_code == 401
    assert practice_launcher.launches == []
    assert _only_session(client)["session_id"] == session_id


@pytest.mark.parametrize("bad", ["..%2F..%2Fsecret", "2026-12-18_wall_zzzzzzzz", "x"])
def test_an_unknown_or_hostile_session_id_is_not_found(client, bad):
    # An encoded slash never reaches a route at all (405); anything else is 404.
    assert client.get(f"/api/practice/{bad}").status_code == 404
    assert client.post(f"/api/practice/{bad}/track", json={}).status_code in (404, 405)


# --- tracking -----------------------------------------------------------------


def test_start_launches_track_practice_detached_with_the_first_minutes(
    client, token, practice_launcher, webapp_config
):
    _practice(client, token)
    session_id = _only_session(client)["session_id"]
    response = client.post(
        f"/api/practice/{session_id}/track", json={"minutes": 10, "hand": "left"}
    )
    assert response.status_code == 202, response.get_json()
    assert response.get_json()["track"]["state"] == "running"

    (argv, log_path), = practice_launcher.launches
    folder = webapp_config.media_dir / "practice" / session_id
    assert argv[0].endswith("track_practice.py")
    assert argv[1] == str(folder / "wall.mov")
    assert argv[argv.index("--out-dir") + 1] == str(folder / "session")
    assert argv[argv.index("--hand") + 1] == "left"
    assert argv[argv.index("--end") + 1] == "600"
    assert "--force" in argv
    assert log_path == folder / "track.log"


def test_start_without_minutes_tracks_the_whole_video(client, token, practice_launcher):
    _practice(client, token)
    session_id = _only_session(client)["session_id"]
    assert client.post(f"/api/practice/{session_id}/track", json={}).status_code == 202
    assert "--end" not in practice_launcher.launches[0][0]


@pytest.mark.parametrize(
    "body", [{"minutes": 0}, {"minutes": -3}, {"minutes": "ten"}, {"minutes": True},
             {"hand": "both"}, {"minutes": 10_000}]
)
def test_bad_track_options_are_refused_and_nothing_starts(client, token, practice_launcher, body):
    _practice(client, token)
    session_id = _only_session(client)["session_id"]
    assert client.post(f"/api/practice/{session_id}/track", json=body).status_code == 400
    assert practice_launcher.launches == []


def test_progress_is_read_from_the_trackers_own_lines(client, token, practice_launcher):
    _practice(client, token)
    session_id = _only_session(client)["session_id"]
    client.post(f"/api/practice/{session_id}/track", json={"minutes": 2})
    log_path = practice_launcher.launches[0][1]
    with open(log_path, "a", encoding="utf-8") as log:
        log.write("[opening 0%] Reading wall.mov's frame timestamps.\n")
        log.write("[tracking 42%] Frame 1200 of 2880\n")
    track = _only_session(client)["track"]
    assert track["progress"] == {"stage": "tracking", "percent": 42,
                                 "message": "Frame 1200 of 2880"}


def test_a_finished_run_shows_the_sessions_own_numbers_and_never_a_speed(
    client, token, practice_launcher
):
    _practice(client, token)
    session_id = _only_session(client)["session_id"]
    client.post(f"/api/practice/{session_id}/track", json={})
    _write_session(practice_launcher.launches[0][1].parent.parent, session_id)
    practice_launcher.processes[0].returncode = 0

    session = _only_session(client)
    assert session["track"]["state"] == "done"
    summary = session["summary"]
    assert summary["hits"] == 212 and summary["rallies"] == 31
    assert summary["strokes"]["unknown"] == 12
    assert summary["tempo_seconds"]["median"] == 1.92
    assert summary["positions"] == "image space"
    assert summary["rally_lengths"] == [1, 22]
    assert "speed" not in json.dumps(summary).lower().replace("ball speed: not measured", "")


@pytest.mark.parametrize(
    ("calibration", "expected"),
    [
        ({"mode": "none", "plane": None}, "image space"),
        ({"mode": "floor_marks", "plane": {"mode": "floor_marks"}},
         "metres on the floor, from your floor marks"),
        ({"mode": "court_auto", "plane": {"mode": "court_auto"}},
         "metres on the court, from automatic court calibration"),
    ],
)
def test_the_card_says_what_the_positions_are_in_and_from_what(calibration, expected):
    """The card and the overlay manifest share one statement
    (tracking.practice.positions); an automatic court fit is named as such."""
    summary = session_summary({"stats": {}, "calibration": calibration})
    assert summary["positions"] == expected
    assert summary["calibrated"] is (calibration["plane"] is not None)


def test_session_summary_drops_any_speed_key():
    summary = session_summary(
        {"stats": {"hits": 1, "hits_per_rally": {}, "speed_ms": 3}, "ball": {"speed": 1}}
    )
    assert "speed_ms" not in json.dumps(summary)


def test_a_failed_run_reports_its_error_and_resumes_with_the_same_arguments(
    client, token, practice_launcher
):
    _practice(client, token)
    session_id = _only_session(client)["session_id"]
    client.post(f"/api/practice/{session_id}/track", json={"minutes": 3})
    with open(practice_launcher.launches[0][1], "a", encoding="utf-8") as log:
        log.write("error: no such video: wall.mov\n")
    practice_launcher.processes[0].returncode = 2

    track = _only_session(client)["track"]
    assert track["state"] == "failed"
    assert track["error"] == "error: no such video: wall.mov"

    resumed = client.post(f"/api/practice/{session_id}/resume", json={"kind": "track"})
    assert resumed.status_code == 202
    assert practice_launcher.launches[1][0] == practice_launcher.launches[0][0]
    assert resumed.get_json()["track"]["launches"] == 2
    assert resumed.get_json()["track"]["error"] is None


def test_after_a_restart_a_dead_run_waits_for_resume(
    import_config, webapp_config, token, client, practice_launcher
):
    _practice(client, token)
    session_id = _only_session(client)["session_id"]
    client.post(f"/api/practice/{session_id}/track", json={})
    restarted = PracticeJobs(webapp_config.media_dir / "practice", FakeLauncher())
    assert restarted.status(session_id)["track"]["state"] == "interrupted"
    assert len(practice_launcher.launches) == 1  # never relaunched by itself


def test_resume_refuses_what_it_cannot_do(client, token, practice_launcher):
    _practice(client, token)
    session_id = _only_session(client)["session_id"]
    url = f"/api/practice/{session_id}/resume"
    assert client.post(url, json={"kind": "track"}).status_code == 400
    assert client.post(url, json={"kind": "x"}).status_code == 400
    client.post(f"/api/practice/{session_id}/track", json={})
    assert client.post(url, json={"kind": "track"}).status_code == 409


# --- one heavy job at a time --------------------------------------------------


def test_one_practice_job_at_a_time(client, token, practice_launcher):
    _practice(client, token, key="one")
    _practice(client, token, key="two", slot="other.mov")
    first, second = (s["session_id"] for s in client.get("/api/practice").get_json()["sessions"])
    assert client.post(f"/api/practice/{first}/track", json={}).status_code == 202
    refused = client.post(f"/api/practice/{second}/track", json={})
    assert refused.status_code == 409
    assert "one heavy job" in refused.get_json()["error"].lower()
    assert len(practice_launcher.launches) == 1
    assert client.get("/api/practice").get_json()["busy"]


def _track_form():
    return {
        "date": "2026-08-21", "opponent": "Alex", "result": "W", "host_name": "Tamsin",
        "host_starts": "near", "video_file": (io.BytesIO(b"match video"), "match.mp4"),
    }


def test_match_tracking_waits_while_practice_runs_and_writes_nothing(
    client, token, practice_launcher, match_launcher, webapp_config
):
    _practice(client, token)
    session_id = _only_session(client)["session_id"]
    client.post(f"/api/practice/{session_id}/track", json={})
    response = client.post("/api/track", data=_track_form(), content_type="multipart/form-data")
    assert response.status_code == 409
    assert "wall-practice" in response.get_json()["error"]
    assert match_launcher.launches == []
    assert not list(webapp_config.media_dir.glob("2026-08-21*/*"))


def test_practice_waits_while_a_match_is_tracked(client, token, practice_launcher, match_launcher):
    response = client.post("/api/track", data=_track_form(), content_type="multipart/form-data")
    assert response.status_code == 202, response.get_json()
    _practice(client, token)
    session_id = _only_session(client)["session_id"]
    refused = client.post(f"/api/practice/{session_id}/track", json={})
    assert refused.status_code == 409
    assert "match is being tracked" in refused.get_json()["error"]
    assert practice_launcher.launches == []


def test_practice_and_match_tracking_cannot_both_start_at_once(
    import_config, webapp_config, client, token, practice_launcher, match_launcher, app
):
    """Critic T9: each store asked the other while holding only its own lock, so a
    match started while a practice launch was under way saw nothing running."""
    import threading

    _practice(client, token)
    session_id = _only_session(client)["session_id"]
    entered, release = threading.Event(), threading.Event()
    plain_launch = practice_launcher.launch

    def slow_launch(argv, log_path):
        entered.set()
        release.wait(5)
        return plain_launch(argv, log_path)

    practice_launcher.launch = slow_launch
    answers = {}

    def start_practice():
        with app.test_client() as other:
            answers["practice"] = other.post(
                f"/api/practice/{session_id}/track", json={}
            ).status_code

    def start_match():
        with app.test_client() as other:
            answers["match"] = other.post(
                "/api/track", data=_track_form(), content_type="multipart/form-data"
            ).status_code

    practice = threading.Thread(target=start_practice)
    practice.start()
    assert entered.wait(5)
    match = threading.Thread(target=start_match)
    match.start()
    match.join(0.5)
    release.set()
    practice.join(5)
    match.join(5)
    assert answers == {"practice": 202, "match": 409}
    assert match_launcher.launches == []


def test_the_tracking_store_asks_other_work_before_every_start(import_config):
    jobs = TrackingJobs(import_config.pending_dir, FakeLauncher(),
                        other_work=lambda: "Practice is running.")
    with pytest.raises(TrackingJobConflict, match="Practice is running"):
        jobs.start("a.json", ["v.mp4"], date="2026-08-21", opponent="A", video="v.mp4")
    jobs.other_work = lambda: None
    jobs.prepare("b.json", ["v.mp4"], date="2026-08-21", opponent="B", video="v.mp4")
    jobs.other_work = lambda: "Practice is running."
    with pytest.raises(TrackingJobConflict):
        jobs.launch_ready("b.json", [])


# --- the skeleton overlay -------------------------------------------------------


def test_render_waits_for_tracking(client, token, practice_launcher):
    _practice(client, token)
    session_id = _only_session(client)["session_id"]
    response = client.post(f"/api/practice/{session_id}/render", json={"mode": "longest"})
    assert response.status_code == 409
    assert practice_launcher.launches == []


def _tracked(client, token, practice_launcher) -> str:
    _practice(client, token)
    session_id = _only_session(client)["session_id"]
    client.post(f"/api/practice/{session_id}/track", json={})
    _write_session(practice_launcher.launches[0][1].parent.parent, session_id)
    practice_launcher.processes[0].returncode = 0
    return session_id


def test_render_runs_the_overlay_script_detached_and_plays_the_result(
    client, token, practice_launcher, webapp_config
):
    session_id = _tracked(client, token, practice_launcher)
    response = client.post(
        f"/api/practice/{session_id}/render", json={"mode": "longest", "rallies": 3}
    )
    assert response.status_code == 202, response.get_json()
    argv, log_path = practice_launcher.launches[1]
    folder = webapp_config.media_dir / "practice" / session_id
    assert argv[0].endswith("render_practice.py")
    assert argv[1].endswith(".practice.json")
    assert argv[2] == str(folder / "wall.mov")
    assert argv[argv.index("--out") + 1] == str(folder / OVERLAY_NAME)
    assert argv[argv.index("--longest-rallies") + 1] == "3"
    assert log_path == folder / "render.log"
    assert _only_session(client)["render"]["state"] == "running"

    with open(log_path, "a", encoding="utf-8") as log:
        log.write("[pose 30%] estimating poses\n")
    assert _only_session(client)["render"]["progress"]["percent"] == 30

    (folder / OVERLAY_NAME).write_bytes(b"mp4")
    (folder / "skeleton-overlay.json").write_text(
        json.dumps({"frames": 10, "speed": 5}), encoding="utf-8"
    )
    practice_launcher.processes[1].returncode = 0
    session = _only_session(client)
    assert session["render"]["state"] == "done"
    assert session["overlay_url"].startswith(f"/media/practice/{session_id}/{OVERLAY_NAME}?v=")
    assert session["overlay_manifest"] == {"frames": 10}
    assert client.get(session["overlay_url"]).data == b"mp4"


def test_render_range_and_whole_options(client, token, practice_launcher):
    session_id = _tracked(client, token, practice_launcher)
    client.post(
        f"/api/practice/{session_id}/render",
        json={"mode": "range", "start_minutes": 1, "end_minutes": 2.5},
    )
    argv = practice_launcher.launches[1][0]
    assert argv[argv.index("--start") + 1] == "60" and argv[argv.index("--end") + 1] == "150"
    practice_launcher.processes[1].returncode = 1
    client.post(f"/api/practice/{session_id}/render", json={"mode": "all"})
    argv = practice_launcher.launches[2][0]
    assert "--start" not in argv and "--longest-rallies" not in argv


@pytest.mark.parametrize(
    "body",
    [
        {"mode": "longest", "rallies": 0},
        {"mode": "longest", "rallies": 2.5},
        {"mode": "range", "start_minutes": 3, "end_minutes": 1},
        {"mode": "range", "start_minutes": 3},
        {"mode": "sideways"},
    ],
)
def test_bad_render_options_are_refused(client, token, practice_launcher, body):
    session_id = _tracked(client, token, practice_launcher)
    assert client.post(f"/api/practice/{session_id}/render", json=body).status_code == 400
    assert len(practice_launcher.launches) == 1


def test_a_render_that_died_before_its_manifest_is_not_shown_as_done(
    client, token, practice_launcher, webapp_config, import_config
):
    """A render killed mid-way (machine slept, server restarted) leaves no manifest.

    The overlay file alone is not proof of a finished render: the renderer
    writes the manifest last, so an overlay without a manifest at least as
    new as the job is a render that stopped, never one to play.
    """
    session_id = _tracked(client, token, practice_launcher)
    client.post(f"/api/practice/{session_id}/render", json={"mode": "longest"})
    folder = webapp_config.media_dir / "practice" / session_id
    (folder / OVERLAY_NAME).write_bytes(b"half an mp4")
    restarted = PracticeJobs(webapp_config.media_dir / "practice", FakeLauncher())
    status = restarted.status(session_id)
    assert status["render"]["state"] == "interrupted"
    assert status["overlay_url"] is None


def test_an_old_manifest_does_not_vouch_for_a_new_render(
    client, token, practice_launcher, webapp_config
):
    session_id = _tracked(client, token, practice_launcher)
    folder = webapp_config.media_dir / "practice" / session_id
    manifest = folder / "skeleton-overlay.json"
    manifest.write_text(json.dumps({"frames": 1}), encoding="utf-8")
    old = time.time() - 3600
    os.utime(manifest, (old, old))
    client.post(f"/api/practice/{session_id}/render", json={"mode": "longest"})
    (folder / OVERLAY_NAME).write_bytes(b"half an mp4")
    restarted = PracticeJobs(webapp_config.media_dir / "practice", FakeLauncher())
    assert restarted.status(session_id)["render"]["state"] == "interrupted"


def _rendered(client, token, practice_launcher, webapp_config, manifest=None) -> str:
    session_id = _tracked(client, token, practice_launcher)
    client.post(f"/api/practice/{session_id}/render", json={"mode": "longest"})
    folder = webapp_config.media_dir / "practice" / session_id
    (folder / OVERLAY_NAME).write_bytes(b"mp4")
    (folder / "skeleton-overlay.json").write_text(
        json.dumps(manifest or {"decode_errors": []}), encoding="utf-8"
    )
    return session_id


def test_after_track_again_the_old_overlay_is_not_shown_as_rendered(
    client, token, practice_launcher, webapp_config
):
    """Critic T4: the overlay drawn from the previous tracking must not sit,
    marked Rendered, under the new tracking's numbers."""
    session_id = _rendered(client, token, practice_launcher, webapp_config)
    practice_launcher.processes[1].returncode = 0
    assert _only_session(client)["render"]["state"] == "done"

    client.post(f"/api/practice/{session_id}/track", json={"hand": "left"})
    later = time.time() + 5
    path = _write_session(webapp_config.media_dir / "practice", session_id)
    os.utime(path, (later, later))
    practice_launcher.processes[2].returncode = 0
    session = _only_session(client)
    assert session["track"]["state"] == "done"
    assert session["render"]["state"] == "none"
    assert session["overlay_url"] is None and session["overlay_manifest"] is None


def test_a_render_with_decode_errors_stays_failed_after_a_restart(
    client, token, practice_launcher, webapp_config
):
    """Critic T8: render_practice.py exits 1 with the overlay and manifest written
    when the output does not decode cleanly; a restarted server must not call
    that Rendered."""
    session_id = _rendered(
        client, token, practice_launcher, webapp_config,
        manifest={"decode_errors": ["frame 12: corrupt"]},
    )
    practice_launcher.processes[1].returncode = 1
    assert _only_session(client)["render"]["state"] == "failed"
    restarted = PracticeJobs(webapp_config.media_dir / "practice", FakeLauncher())
    status = restarted.status(session_id)
    assert status["render"]["state"] == "failed"
    assert "frame 12: corrupt" in status["render"]["error"]
    assert status["overlay_url"] is None


def test_a_failed_render_says_why_in_one_sentence(client, token, practice_launcher):
    session_id = _tracked(client, token, practice_launcher)
    client.post(f"/api/practice/{session_id}/render", json={"mode": "longest"})
    with open(practice_launcher.launches[1][1], "a", encoding="utf-8") as log:
        log.write("[pose 10%] estimating poses\n")
        log.write("The video could not be opened.\n")
    practice_launcher.processes[1].returncode = 1
    render = _only_session(client)["render"]
    assert render["state"] == "failed"
    assert render["error"] == "The video could not be opened."


# --- removing ---------------------------------------------------------------------


def test_remove_refuses_while_running_then_deletes_everything(
    client, token, practice_launcher, webapp_config
):
    _practice(client, token)
    session_id = _only_session(client)["session_id"]
    client.post(f"/api/practice/{session_id}/track", json={})
    assert client.delete(f"/api/practice/{session_id}").status_code == 409
    practice_launcher.processes[0].returncode = 1
    assert client.delete(f"/api/practice/{session_id}").status_code == 200
    assert not (webapp_config.media_dir / "practice" / session_id).exists()
    assert client.delete(f"/api/practice/{session_id}").status_code == 404


def test_a_session_with_a_file_held_open_is_not_half_removed(
    client, token, practice_launcher, webapp_config, monkeypatch
):
    """Critic T5: on Windows a file held open (the video playing, antivirus)
    stops a delete part-way. Nothing may go until everything can, and the
    answer says why - never a 500 with item.json gone and the rest orphaned."""
    import shutil

    _practice(client, token)
    session_id = _only_session(client)["session_id"]
    folder = webapp_config.media_dir / "practice" / session_id

    def held_open(src, dst):
        raise PermissionError(13, "The process cannot access the file", str(src))

    def half(path, *args, **kwargs):
        (Path(path) / "item.json").unlink()
        raise PermissionError(13, "in use", str(path))

    monkeypatch.setattr(os, "replace", held_open)
    monkeypatch.setattr(os, "rename", held_open)
    monkeypatch.setattr(shutil, "rmtree", half)
    response = client.delete(f"/api/practice/{session_id}")
    assert response.status_code == 409
    assert "open" in response.get_json()["error"]
    assert (folder / "item.json").exists()
    assert _only_session(client)["session_id"] == session_id


def test_a_removed_session_whose_leftovers_are_locked_is_gone_and_swept_later(
    client, token, practice_launcher, webapp_config, monkeypatch
):
    import shutil

    _practice(client, token, key="one")
    _practice(client, token, key="two", slot="other.mov")
    first, second = (s["session_id"] for s in client.get("/api/practice").get_json()["sessions"])
    real_rmtree = shutil.rmtree

    def locked(path, *args, **kwargs):
        raise PermissionError(13, "in use", str(path))

    monkeypatch.setattr(shutil, "rmtree", locked)
    assert client.delete(f"/api/practice/{first}").status_code == 200
    ids = [s["session_id"] for s in client.get("/api/practice").get_json()["sessions"]]
    assert ids == [second]
    monkeypatch.setattr(shutil, "rmtree", real_rmtree)
    assert client.delete(f"/api/practice/{second}").status_code == 200
    assert list((webapp_config.media_dir / "practice").iterdir()) == []


def test_a_lost_job_record_with_a_session_on_disk_still_shows_done(webapp_config):
    jobs = PracticeJobs(webapp_config.media_dir / "practice", FakeLauncher())
    session_id = "2026-12-18_wall_0123abcd"
    folder = jobs.folder(session_id)
    folder.mkdir(parents=True)
    (folder / "item.json").write_text(
        json.dumps({"session_id": session_id, "video": "wall.mov", "jobs": {}}),
        encoding="utf-8",
    )
    _write_session(jobs.root, session_id)
    status = jobs.status(session_id)
    assert status["track"]["state"] == "done"
    assert status["summary"]["hits"] == 212


def test_polling_does_not_re_read_unchanged_session_files(webapp_config, monkeypatch):
    """Critic T2: a tracked hour is ~11 MB of JSON; the laptop polls every few
    seconds. An unchanged session file is read once, not on every poll."""
    jobs = PracticeJobs(webapp_config.media_dir / "practice", FakeLauncher())
    paths = []
    for session_id in ("2026-12-18_wall_0123abcd", "2026-12-18_wall_4567cdef"):
        folder = jobs.folder(session_id)
        folder.mkdir(parents=True)
        (folder / "item.json").write_text(
            json.dumps({"session_id": session_id, "video": "wall.mov", "jobs": {}}),
            encoding="utf-8",
        )
        paths.append(_write_session(jobs.root, session_id))
    reads = []
    real = Path.read_text

    def counting(self, *args, **kwargs):
        if self.name.endswith(".practice.json"):
            reads.append(self.name)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting)
    first = jobs.list()
    assert len(reads) == 2 and all(s["summary"]["hits"] == 212 for s in first)
    reads.clear()
    assert jobs.list() == first
    assert reads == []
    session = json.loads(real(paths[0], encoding="utf-8"))
    session["stats"]["hits"] = 7
    paths[0].write_text(json.dumps(session) + " ", encoding="utf-8")
    hits = sorted(s["summary"]["hits"] for s in jobs.list())
    assert hits == [7, 212] and len(reads) == 1


def test_adopt_copies_and_rehashes_when_a_move_fails(tmp_path, monkeypatch):
    jobs = PracticeJobs(tmp_path / "practice", FakeLauncher())
    source = tmp_path / "slot.mov"
    source.write_bytes(VIDEO)

    real_replace = os.replace

    def no_move(src, dst):
        if str(src).endswith(".mov"):
            raise OSError("another disk")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", no_move)
    status = jobs.adopt(
        "2026-12-18_wall_0123abcd", source, filename="wall.mov",
        sha256=hashlib.sha256(VIDEO).hexdigest(), total_bytes=len(VIDEO),
        metadata=PRACTICE, submission_id="0" * 32,
    )
    assert status["received_how"] == "copied and verified again"
    assert (jobs.root / "2026-12-18_wall_0123abcd" / "wall.mov").read_bytes() == VIDEO
    assert not source.exists()


def test_adopt_refuses_a_copy_that_does_not_match(tmp_path, monkeypatch):
    jobs = PracticeJobs(tmp_path / "practice", FakeLauncher())
    source = tmp_path / "slot.mov"
    source.write_bytes(VIDEO)
    real_replace = os.replace

    def no_move(src, dst):
        if str(src).endswith(".mov"):
            raise OSError("another disk")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", no_move)
    with pytest.raises(PracticeError, match="did not match"):
        jobs.adopt(
            "2026-12-18_wall_0123abcd", source, filename="wall.mov",
            sha256="0" * 64, total_bytes=len(VIDEO), metadata=PRACTICE,
            submission_id="0" * 32,
        )
    assert source.exists()
    assert not (jobs.root / "2026-12-18_wall_0123abcd" / "wall.mov").exists()


def test_the_real_launcher_runs_the_script_detached(tmp_path, monkeypatch):
    import subprocess

    from webapp.practice import ScriptLauncher

    seen = {}

    def fake_popen(command, **options):
        seen["command"], seen["options"] = command, options
        return type("P", (), {"pid": 1, "poll": lambda self: None})()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    ScriptLauncher().launch(["scripts/track_practice.py", "v.mov"], tmp_path / "x.log")
    assert seen["command"][1:] == ["scripts/track_practice.py", "v.mov"]
    assert seen["options"]["stdin"] == subprocess.DEVNULL
    assert seen["options"]["env"]["PYTHONUNBUFFERED"] == "1"
    if os.name == "nt":
        flags = seen["options"]["creationflags"]
        # Detached by its own hidden console and process group, not DETACHED_PROCESS
        # (which made every ffmpeg child open a visible window).
        assert flags & subprocess.CREATE_NO_WINDOW and flags & subprocess.CREATE_NEW_PROCESS_GROUP
    assert time.time() > 0


@pytest.mark.parametrize("raw", ["[1, 2]", '"all"', "3", "null", "{not json"])
@pytest.mark.parametrize("action", ["track", "resume", "render"])
def test_a_practice_job_body_that_is_not_an_object_is_a_plain_400(
    client, token, practice_launcher, raw, action
):
    """Not a 500, and not silently read as {} - which started a default job."""
    _practice(client, token)
    session_id = _only_session(client)["session_id"]
    refused = client.post(
        f"/api/practice/{session_id}/{action}", data=raw, content_type="application/json"
    )
    assert refused.status_code == 400
    assert "JSON object" in refused.get_json()["error"]
    assert practice_launcher.launches == []


def test_adopt_finishes_a_move_the_laptop_stopped_in_the_middle_of(tmp_path):
    """The server stopped after the video was moved but before the session's
    record was written: the slot file is gone and the video sits in the
    session folder. Sending /complete again must keep that video (checked
    against the phone's SHA-256), not answer "a disk error" for ever."""
    jobs = PracticeJobs(tmp_path / "practice", FakeLauncher())
    session_id = "2026-12-18_wall_0123abcd"
    folder = jobs.root / session_id
    folder.mkdir(parents=True)
    (folder / "wall.mov").write_bytes(VIDEO)
    source = tmp_path / "slot.mov"  # already moved away

    status = jobs.adopt(
        session_id, source, filename="wall.mov",
        sha256=hashlib.sha256(VIDEO).hexdigest(), total_bytes=len(VIDEO),
        metadata=PRACTICE, submission_id="0" * 32,
    )

    assert status["track"]["state"] == "ready"
    assert status["video"] == "wall.mov"
    assert (folder / "wall.mov").read_bytes() == VIDEO


def test_adopt_does_not_keep_a_left_over_video_that_does_not_match(tmp_path):
    jobs = PracticeJobs(tmp_path / "practice", FakeLauncher())
    session_id = "2026-12-18_wall_0123abcd"
    folder = jobs.root / session_id
    folder.mkdir(parents=True)
    (folder / "wall.mov").write_bytes(VIDEO[:-1])

    with pytest.raises(PracticeError):
        jobs.adopt(
            session_id, tmp_path / "slot.mov", filename="wall.mov",
            sha256=hashlib.sha256(VIDEO).hexdigest(), total_bytes=len(VIDEO),
            metadata=PRACTICE, submission_id="0" * 32,
        )
    assert jobs.status(session_id) is None


def test_a_lost_slot_file_is_asked_for_again_rather_than_failing_for_ever(
    client, token, webapp_config
):
    """The verified video vanished from the submission before it was kept (a
    move cut short with nothing left to recover). /complete must reopen the
    file so the phone sends it again - the phone skips a file the laptop
    calls verified, so "a disk error" here could never be fixed from it."""
    created = _create(client, token)
    submission_id = created.get_json()["submission_id"]
    _send(client, token, submission_id, "wall.mov", VIDEO, chunk=500)
    (webapp_config.submissions_dir / submission_id / "wall.mov").unlink()

    refused = _complete(client, token, submission_id)

    assert refused.status_code == 409, refused.get_json()
    assert "wall.mov" in refused.get_json()["error"]
    listed = client.get("/api/submissions", headers=_auth(token), environ_base=_LAN).get_json()
    [slot] = [s for s in listed if s["submission_id"] == submission_id][0]["files"] or [None]
    assert slot is None or slot["missing_ranges"] == [[0, len(VIDEO) - 1]]
    assert [s for s in listed if s["submission_id"] == submission_id][0]["state"] != "failed"

    _send(client, token, submission_id, "wall.mov", VIDEO, chunk=500)
    done = _complete(client, token, submission_id)
    assert done.status_code == 200, done.get_json()
    session = _only_session(client)
    assert session["track"]["state"] == "ready"


def test_the_laptop_inbox_does_not_say_a_practice_video_went_to_tracking(client, token):
    """critic P10: a kept practice video is not a match sent to tracking."""
    submission_id, _ = _practice(client, token)

    [item] = [
        s for s in client.get("/api/companion").get_json()["submissions"]
        if s["submission_id"] == submission_id
    ]

    assert item["practice"] is True
    assert item["track_video"] is False
