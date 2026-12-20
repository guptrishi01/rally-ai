"""A match sent from the phone with a video and no SwingVision export.

It is registered for tracking through the same path as the dashboard's
"No export - track the video" form, and then waits for the laptop: tracking
takes hours of CPU, one run at a time, so it starts only when someone at the
laptop presses Start (`POST /api/tracking/<file>/start`, laptop only), where
the ball detector is chosen. No test starts a real tracking run.
"""

from __future__ import annotations

import hashlib
import io
import json

import pytest

from webapp import companion
from webapp.app import create_app
from webapp.tracking_jobs import TrackingJobConflict, TrackingJobs

_LAN = {"REMOTE_ADDR": "192.168.1.50"}
STAGED = "2026-08-21_Alex.json"
VIDEO = b"fake video bytes, the phone's own" * 50
TRACK_METADATA = {
    "recording_consent": True,
    "date": "2026-08-21",
    "opponent": "Alex",
    "result": "W",
    "host_name": "Tamsin",
    "host_starts": "far",
    "host_hand": "left",
    "guest_hand": "right",
    "player_appearance": "grey shirt",
}


class FakeProcess:
    def __init__(self, pid: int):
        self.pid = pid
        self.returncode: int | None = None

    def poll(self):
        return self.returncode


class FakeLauncher:
    def __init__(self):
        self.launches: list[list[str]] = []

    def launch(self, argv, log_path):
        self.launches.append(list(argv))
        return FakeProcess(5000 + len(self.launches))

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
    flask_app = create_app(import_config, webapp_config, tracking_launcher=launcher)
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


def _create(client, token, metadata=None, key="video-1"):
    return client.post(
        "/api/submissions",
        json={"idempotency_key": key, "metadata": metadata or TRACK_METADATA},
        headers=_auth(token),
        environ_base=_LAN,
    )


def _send(client, token, submission_id, slot, payload):
    total = len(payload)
    response = client.put(
        f"/api/submissions/{submission_id}/files/{slot}",
        data=payload,
        headers={**_auth(token), "Content-Range": f"bytes 0-{total - 1}/{total}"},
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


def _video_submission(client, token, metadata=None, key="video-1", slots=("clip.mp4",)):
    created = _create(client, token, metadata, key)
    assert created.status_code == 201, created.get_json()
    submission_id = created.get_json()["submission_id"]
    for slot in slots:
        _send(client, token, submission_id, slot, VIDEO)
    return submission_id


def _complete(client, token, submission_id):
    return client.post(
        f"/api/submissions/{submission_id}/complete", headers=_auth(token), environ_base=_LAN
    )


# --- The phone's video-only /complete ---------------------------------------


def test_a_video_only_submission_is_registered_for_tracking_and_waits_for_the_laptop(
    client, token, launcher, webapp_config, import_config
):
    submission_id = _video_submission(client, token)
    [inbox] = client.get("/api/companion").get_json()["submissions"]
    assert inbox["ready"] is True

    response = _complete(client, token, submission_id)

    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert body["state"] == "staged"
    assert body["json_filename"] == STAGED
    assert body["tracking"]["state"] == "ready"
    assert any("Start" in note for note in body["upload_notes"])
    # Nothing was launched: tracking waits for a press on the laptop.
    assert launcher.launches == []
    # The footage is where the dashboard's own track form saves it, byte for byte.
    saved = webapp_config.media_dir / "2026-08-21_Alex" / "clip.mp4"
    assert saved.read_bytes() == VIDEO
    # The audit record of what was verified, like an export upload's.
    manifest = json.loads(
        (webapp_config.media_dir / "2026-08-21_Alex.upload-manifest.json").read_text("utf-8")
    )
    assert manifest["files"][0]["kind"] == "video"
    assert manifest["files"][0]["phone_sha256"] == hashlib.sha256(VIDEO).hexdigest()
    # The job is listed for the Overview panel, ready to start.
    [job] = client.get("/api/tracking").get_json()
    assert job["json_filename"] == STAGED
    assert job["state"] == "ready" and job["alive"] is False
    assert job["video"] == "clip.mp4"
    # Not staged for review yet - the tracker stages it when it finishes.
    assert not (import_config.pending_dir / STAGED).exists()


def test_the_laptop_starts_a_ready_job_with_the_detector_it_chooses(
    client, token, launcher, webapp_config, import_config
):
    _complete(client, token, _video_submission(client, token))

    started = client.post(f"/api/tracking/{STAGED}/start", json={"ball_detector": "classic"})

    assert started.status_code == 202, started.get_json()
    assert started.get_json()["state"] == "running"
    [argv] = launcher.launches
    video = webapp_config.media_dir / "2026-08-21_Alex" / "clip.mp4"
    assert argv[0] == str(video)
    assert "--host=Tamsin" in argv and "--host-starts=far" in argv
    assert "--host-hand=left" in argv and "--guest=Alex" in argv
    assert "--player-appearance=grey shirt" in argv
    assert f"--pending-dir={import_config.pending_dir}" in argv
    assert argv[-1] == "--ball-detector=classic"
    # Started once: a second press is refused, not a second process.
    again = client.post(f"/api/tracking/{STAGED}/start", json={})
    assert again.status_code == 409
    assert len(launcher.launches) == 1


def test_start_with_no_detector_uses_the_default(client, token, launcher):
    _complete(client, token, _video_submission(client, token))
    assert client.post(f"/api/tracking/{STAGED}/start").status_code == 202
    assert not any(arg.startswith("--ball-detector") for arg in launcher.launches[0])


def test_an_unknown_detector_is_refused_and_nothing_starts(client, token, launcher):
    _complete(client, token, _video_submission(client, token))
    for value in ("learned", "classic --force", 3):
        refused = client.post(f"/api/tracking/{STAGED}/start", json={"ball_detector": value})
        assert refused.status_code == 400
    assert launcher.launches == []
    assert client.get(f"/api/tracking/{STAGED}").get_json()["state"] == "ready"


def test_only_the_laptop_can_start_tracking(client, token, launcher):
    _complete(client, token, _video_submission(client, token))
    response = client.post(
        f"/api/tracking/{STAGED}/start", headers=_auth(token), environ_base=_LAN
    )
    assert response.status_code == 403
    assert launcher.launches == []


def test_the_tracker_answers_are_checked_when_the_phone_creates_the_submission(client, token):
    for change, words in (
        ({"host_starts": "middle"}, "which end"),
        ({"host_hand": "both"}, "right or left"),
        ({"host_name": "Alex"}, "must differ"),
    ):
        metadata = {**TRACK_METADATA, **change}
        response = _create(client, token, metadata, key=f"bad-{change}")
        assert response.status_code == 400
        assert words in response.get_json()["error"]


def test_a_video_alone_without_the_tracker_answers_is_refused_in_words(
    client, token, launcher, webapp_config
):
    metadata = {"date": "2026-08-21", "opponent": "Alex", "result": "W", "recording_consent": True}
    submission_id = _video_submission(client, token, metadata)
    assert client.get("/api/companion").get_json()["submissions"][0]["ready"] is False

    response = _complete(client, token, submission_id)

    assert response.status_code == 400
    assert "your own name" in response.get_json()["error"].lower()
    assert launcher.launches == []
    assert not (webapp_config.media_dir / "2026-08-21_Alex").exists()


def test_two_videos_and_no_export_are_refused(client, token, launcher, webapp_config):
    submission_id = _video_submission(client, token, slots=("a.mp4", "b.mp4"))
    assert client.get("/api/companion").get_json()["submissions"][0]["ready"] is False
    response = _complete(client, token, submission_id)
    assert response.status_code == 409
    assert "one video" in response.get_json()["error"]
    assert launcher.launches == []


def test_the_score_format_and_ratings_reach_the_tracker(client, token, launcher):
    metadata = {
        **TRACK_METADATA,
        "final_score": "7-6(2), 6-2",
        "no_ad": True,
        "energy_rating": 4,
        "first_server_set1": "me",
    }
    _complete(client, token, _video_submission(client, token, metadata))
    client.post(f"/api/tracking/{STAGED}/start")
    argv = launcher.launches[0]
    assert "--score=7-6(2), 6-2" in argv
    assert "--no-ad" in argv
    assert "--energy-rating=4" in argv
    assert "--first-server=1=me" in argv


def test_a_repeated_complete_answers_with_the_jobs_current_state(client, token, launcher):
    submission_id = _video_submission(client, token)
    _complete(client, token, submission_id)
    assert _complete(client, token, submission_id).get_json()["tracking"]["state"] == "ready"
    client.post(f"/api/tracking/{STAGED}/start")
    again = _complete(client, token, submission_id).get_json()
    assert again["json_filename"] == STAGED
    assert again["tracking"]["state"] in ("running", "interrupted")
    assert len(launcher.launches) == 1


def test_the_same_video_registered_twice_is_refused(client, token, launcher):
    _complete(client, token, _video_submission(client, token))
    second = _video_submission(client, token, key="video-2")
    response = _complete(client, token, second)
    assert response.status_code == 409
    assert "already" in response.get_json()["error"]


def test_the_laptop_stage_button_registers_it_the_same_way(client, token, launcher):
    submission_id = _video_submission(client, token)
    response = client.post(f"/api/companion/submissions/{submission_id}/stage")
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["tracking"]["state"] == "ready"
    assert launcher.launches == []


def test_a_submission_with_an_export_still_stages_and_ignores_tracker_answers(
    client, token, launcher, xlsx_bytes, import_config
):
    metadata = {**TRACK_METADATA, "date": "2026-08-06"}
    created = _create(client, token, metadata, key="with-export")
    submission_id = created.get_json()["submission_id"]
    _send(client, token, submission_id, "match.xlsx", xlsx_bytes)
    response = _complete(client, token, submission_id)
    assert response.status_code == 200, response.get_json()
    assert "tracking" not in response.get_json()
    assert (import_config.pending_dir / response.get_json()["json_filename"]).exists()
    assert launcher.launches == []


# --- The ready state in the job store ---------------------------------------


def test_a_prepared_job_is_ready_never_running_and_never_launched_by_itself(
    import_config, launcher
):
    jobs = TrackingJobs(import_config.pending_dir, launcher)
    status = jobs.prepare("a.json", ["a.mp4"], date="d", opponent="A", video="a.mp4")
    assert status["state"] == "ready" and status["launches"] == 0
    assert jobs.running() == []
    assert launcher.launches == []
    with pytest.raises(TrackingJobConflict, match="Start"):
        jobs.resume("a.json")
    with pytest.raises(TrackingJobConflict, match="already"):
        jobs.prepare("a.json", ["a.mp4"], date="d", opponent="A", video="a.mp4")

    started = jobs.launch_ready("a.json", ["--ball-detector=classic"])
    assert started["state"] == "running" and started["launches"] == 1
    assert launcher.launches == [["a.mp4", "--ball-detector=classic"]]
    with pytest.raises(TrackingJobConflict):
        jobs.launch_ready("a.json", [])


def test_a_ready_job_waits_while_another_match_is_tracked(import_config):
    class AliveLauncher(FakeLauncher):
        def is_alive(self, pid):
            return True

    launcher = AliveLauncher()
    jobs = TrackingJobs(import_config.pending_dir, launcher)
    jobs.start("b.json", ["b.mp4"], date="d", opponent="B", video="b.mp4")
    jobs.prepare("a.json", ["a.mp4"], date="d", opponent="A", video="a.mp4")
    with pytest.raises(TrackingJobConflict, match="Another match"):
        jobs.launch_ready("a.json", [])


def test_a_ready_job_can_be_dismissed(client, token, launcher):
    _complete(client, token, _video_submission(client, token))
    assert client.delete(f"/api/tracking/{STAGED}").status_code == 200
    assert client.get("/api/tracking").get_json() == []


# --- The dashboard form's detector choice -----------------------------------


def _dashboard_form(**changes):
    form = {
        "date": "2026-08-21",
        "opponent": "Alex",
        "result": "W",
        "host_name": "Tamsin",
        "host_starts": "far",
        "video_file": (io.BytesIO(b"fake video bytes"), "Match Day.MP4"),
    }
    form.update(changes)
    return form


def test_the_dashboard_form_can_ask_for_the_classic_detector(client, launcher):
    response = client.post(
        "/api/track",
        data=_dashboard_form(ball_detector="classic"),
        content_type="multipart/form-data",
    )
    assert response.status_code == 202, response.get_json()
    assert launcher.launches[0][-1] == "--ball-detector=classic"


def test_the_dashboard_form_default_passes_no_detector(client, launcher):
    response = client.post(
        "/api/track", data=_dashboard_form(ball_detector="default"),
        content_type="multipart/form-data",
    )
    assert response.status_code == 202
    assert not any(arg.startswith("--ball-detector") for arg in launcher.launches[0])


def test_the_dashboard_form_refuses_an_unknown_detector_before_writing(
    client, launcher, webapp_config
):
    response = client.post(
        "/api/track",
        data=_dashboard_form(ball_detector="hybrid --force"),
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert "detector" in response.get_json()["error"].lower()
    assert launcher.launches == []
    assert not webapp_config.media_dir.exists() or not any(webapp_config.media_dir.rglob("*"))


# --- Pros, cons and notes typed for a match that is tracked -----------------

JOURNAL = {
    "pros": "Served well on the big points",
    "cons": "Too many backhand errors",
    "notes": "Windy, second set",
}


def _tracker_stages(import_config, **changes):
    """Writes what the tracker stages when it finishes (no journal of its own)."""
    from swingvision_import.review import save_pending
    from tests.webapp.test_tracking import _tracked_record

    record = _tracked_record("C:/nowhere/clip.mp4")
    for key, value in changes.items():
        setattr(record, key, value)
    save_pending(record, import_config.pending_dir)
    return import_config.pending_dir / STAGED


def _staged_journal(import_config) -> dict:
    data = json.loads((import_config.pending_dir / STAGED).read_text("utf-8"))
    return {key: data.get(key) for key in JOURNAL}


def _finalize(client):
    body = {"set_number": 1, "game_number": 1, "point_number": 1,
            "point_end_type": "ace", "point_won": True, "net_approach": False}
    assert client.post(f"/api/pending/{STAGED}/confirm-point", json=body).status_code == 200
    # Its one game is a single point, which does not finish it by the rules:
    # the reviewer decides it in Games & sets (tracked matches too).
    decision = {"action": "game_won", "point": 1, "winner": "host"}
    assert client.post(f"/api/pending/{STAGED}/games", json=decision).status_code == 200
    response = client.post(f"/api/pending/{STAGED}/finalize")
    assert response.status_code == 200, response.get_json()
    return response.get_json()["match_id"]


def _match_row_journal(import_config, match_id) -> dict:
    from swingvision_import.db import get_connection

    connection = get_connection(import_config.db_path, import_config.schema_path)
    try:
        row = connection.execute(
            "SELECT pros, cons, notes FROM match WHERE match_id = ?", (match_id,)
        ).fetchone()
    finally:
        connection.close()
    return dict(zip(("pros", "cons", "notes"), row))


def test_phone_journal_is_kept_with_the_job_and_the_upload_notes_no_longer_drop_it(
    client, token, launcher, import_config
):
    submission_id = _video_submission(client, token, {**TRACK_METADATA, **JOURNAL})
    body = _complete(client, token, submission_id).get_json()
    assert not any("not carried" in note for note in body["upload_notes"])
    assert any("pros, cons and notes" in note.lower() for note in body["upload_notes"])
    record = json.loads(
        (import_config.pending_dir / "tracking_work" / "2026-08-21_Alex.job.json").read_text(
            "utf-8"
        )
    )
    assert record["journal"] == JOURNAL
    # Never passed to the tracker: its command line has no such options.
    client.post(f"/api/tracking/{STAGED}/start")
    assert not any("Served well" in arg for arg in launcher.launches[0])


def test_phone_journal_is_written_onto_the_match_the_tracker_stages(
    client, token, launcher, import_config
):
    _complete(client, token, _video_submission(client, token, {**TRACK_METADATA, **JOURNAL}))
    _tracker_stages(import_config)
    assert _staged_journal(import_config) == {key: None for key in JOURNAL}

    [job] = client.get("/api/tracking").get_json()
    assert job["state"] == "staged"
    assert _staged_journal(import_config) == JOURNAL


def test_phone_journal_reaches_the_match_row_at_finalize_even_unpolled(
    client, token, launcher, import_config
):
    _complete(client, token, _video_submission(client, token, {**TRACK_METADATA, **JOURNAL}))
    _tracker_stages(import_config)
    # Nobody looked at the tracking list: finalize carries it itself.
    match_id = _finalize(client)
    assert _match_row_journal(import_config, match_id) == JOURNAL


def test_a_journal_typed_on_the_staged_match_is_not_overwritten(
    client, token, launcher, import_config
):
    _complete(client, token, _video_submission(client, token, {**TRACK_METADATA, **JOURNAL}))
    _tracker_stages(import_config, pros="Typed at the laptop")
    client.get("/api/tracking")
    assert _staged_journal(import_config) == {**JOURNAL, "pros": "Typed at the laptop"}


def test_a_loaded_match_is_left_alone(client, token, launcher, import_config):
    _complete(client, token, _video_submission(client, token, {**TRACK_METADATA, **JOURNAL}))
    _tracker_stages(import_config, loaded_match_id=3)
    client.get("/api/tracking")
    assert _staged_journal(import_config) == {key: None for key in JOURNAL}


def test_a_restaged_match_gets_the_journal_again(client, token, launcher, import_config):
    _complete(client, token, _video_submission(client, token, {**TRACK_METADATA, **JOURNAL}))
    _tracker_stages(import_config)
    client.get("/api/tracking")
    _tracker_stages(import_config)  # `--restage` writes the file afresh
    client.get(f"/api/tracking/{STAGED}")
    assert _staged_journal(import_config) == JOURNAL


def test_the_dashboard_track_form_carries_its_journal_too(client, launcher, import_config):
    response = client.post(
        "/api/track", data=_dashboard_form(**JOURNAL), content_type="multipart/form-data"
    )
    assert response.status_code == 202, response.get_json()
    assert not any("Served well" in arg for arg in launcher.launches[0])
    # The tracker stages the job's own video (the name is reserved for it).
    _tracker_stages(import_config, source_file="C:/nowhere/Match_Day.MP4")
    match_id = _finalize(client)
    assert _match_row_journal(import_config, match_id) == JOURNAL


def test_a_job_with_no_journal_leaves_the_staged_match_untouched(
    client, token, launcher, import_config
):
    _complete(client, token, _video_submission(client, token))
    path = _tracker_stages(import_config)
    before = path.read_bytes()
    client.get("/api/tracking")
    assert path.read_bytes() == before


def test_a_complete_whose_manifest_write_fails_can_be_sent_again(
    client, token, launcher, webapp_config, monkeypatch
):
    """The job was prepared and the video saved, then writing the upload
    manifest failed (a full disk). The submission was marked failed while the
    job waited, and every retry answered 409 "already waiting" - the phone
    could never finish it. The registration is now undone when anything
    after it fails, so the job and the submission never disagree, and a
    repeat /complete finishes it."""
    from webapp import api as api_module

    real_write = api_module.write_manifest
    failures = {"left": 1}

    def full_disk(path, manifest):
        if failures["left"]:
            failures["left"] -= 1
            raise OSError(28, "No space left on device")
        return real_write(path, manifest)

    monkeypatch.setattr(api_module, "write_manifest", full_disk)
    submission_id = _video_submission(client, token)

    failed = _complete(client, token, submission_id)

    assert failed.status_code == 400, failed.get_json()
    # Nothing is left waiting that the submission does not know about.
    assert client.get("/api/tracking").get_json() == []
    assert not (webapp_config.media_dir / "2026-08-21_Alex" / "clip.mp4").exists()

    again = _complete(client, token, submission_id)

    assert again.status_code == 200, again.get_json()
    body = again.get_json()
    assert body["state"] == "staged" and body["json_filename"] == STAGED
    assert body["tracking"]["state"] == "ready"
    assert (webapp_config.media_dir / "2026-08-21_Alex" / "clip.mp4").read_bytes() == VIDEO
    assert (webapp_config.media_dir / "2026-08-21_Alex.upload-manifest.json").exists()
    [job] = client.get("/api/tracking").get_json()
    assert job["json_filename"] == STAGED and job["state"] == "ready"
    assert launcher.launches == []


def test_a_complete_whose_staged_mark_fails_can_be_sent_again(
    client, token, launcher, webapp_config, monkeypatch
):
    """The same all-or-nothing rule one step later: if recording the
    submission as staged fails, the job, the saved copy and the manifest are
    removed, the submission keeps its verified files, and a repeat /complete
    finishes it."""
    from webapp.submissions import SubmissionStore

    real_mark = SubmissionStore.mark_staged
    failures = {"left": 1}

    def busy_record(self, *args, **kwargs):
        if failures["left"]:
            failures["left"] -= 1
            raise OSError(28, "No space left on device")
        return real_mark(self, *args, **kwargs)

    monkeypatch.setattr(SubmissionStore, "mark_staged", busy_record)
    submission_id = _video_submission(client, token)

    with pytest.raises(OSError):
        _complete(client, token, submission_id)

    assert client.get("/api/tracking").get_json() == []
    assert not (webapp_config.media_dir / "2026-08-21_Alex" / "clip.mp4").exists()
    assert not (webapp_config.media_dir / "2026-08-21_Alex.upload-manifest.json").exists()

    again = _complete(client, token, submission_id)

    assert again.status_code == 200, again.get_json()
    assert again.get_json()["tracking"]["state"] == "ready"
    assert (webapp_config.media_dir / "2026-08-21_Alex" / "clip.mp4").read_bytes() == VIDEO


# --- A second match against the same opponent that day (cross-review) -------

SECOND = "2026-08-21_Alex_2.json"


def _first_match_staged(import_config, webapp_config):
    """The day's first match, already staged, with its footage and manifest."""
    folder = webapp_config.media_dir / "2026-08-21_Alex"
    folder.mkdir(parents=True)
    morning = folder / "morning.mp4"
    morning.write_bytes(b"the first match")
    manifest = webapp_config.media_dir / "2026-08-21_Alex.upload-manifest.json"
    manifest.write_text('{"first": true}', "utf-8")
    _tracker_stages(import_config, source_file=str(morning))
    return morning, manifest


def test_a_second_match_that_day_keeps_its_video_and_manifest_apart(
    client, token, launcher, webapp_config, import_config
):
    """The phone's video-only path saved every video of a day and opponent
    into one "<date>_<opponent>" folder and wrote its audit manifest as
    "<date>_<opponent>.upload-manifest.json" - the first match's - while the
    second match is staged as "_2". The first match's manifest was
    overwritten (and, on a failed /complete, deleted by the undo), and its
    folder held two videos, so its footage check refused ("found 2") and its
    Film Review listed the other match's recording."""
    morning, first_manifest = _first_match_staged(import_config, webapp_config)

    body = _complete(
        client, token, _video_submission(client, token, slots=("evening.mp4",))
    ).get_json()

    assert body["json_filename"] == SECOND
    assert sorted(p.name for p in morning.parent.iterdir()) == ["morning.mp4"]
    assert (webapp_config.media_dir / "2026-08-21_Alex_2" / "evening.mp4").read_bytes() == VIDEO
    assert first_manifest.read_text("utf-8") == '{"first": true}'
    assert (webapp_config.media_dir / "2026-08-21_Alex_2.upload-manifest.json").exists()


def test_the_review_footage_check_reads_a_tracked_matchs_own_recording(
    client, import_config, webapp_config, monkeypatch
):
    """The review modal's footage status listed the staged stem's media
    folder. A tracked match's recording is the file its tracking block names
    (as Film Review now plays): for a second same-day match that folder
    did not exist ("No footage has been uploaded"), for the first it held
    both videos ("found 2")."""
    from swingvision_import import footage
    from swingvision_import.review import save_pending
    from tests.webapp.test_tracking import _tracked_record

    folder = webapp_config.media_dir / "2026-08-21_Alex"
    folder.mkdir(parents=True)
    for name in ("morning.mp4", "evening.mp4"):
        (folder / name).write_bytes(name.encode())
    for name, video in ((STAGED, "morning.mp4"), (SECOND, "evening.mp4")):
        record = _tracked_record(str(folder / video))
        record.tracking["video"] = {"path": str(folder / video), "name": video}
        record.pending_name = name
        save_pending(record, import_config.pending_dir)
    probed = []
    monkeypatch.setattr(footage, "ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(
        footage, "probe_duration", lambda video, exe: probed.append(video.name) or 10_000.0
    )

    for name in (STAGED, SECOND):
        status = client.get(f"/api/pending/{name}/footage").get_json()
        assert "No footage has been uploaded" not in str(status["reason"])
        assert "found 2" not in str(status["reason"])

    assert probed == ["morning.mp4", "evening.mp4"]


def test_an_import_that_day_never_takes_the_name_a_phone_job_reserved(
    client, token, launcher, import_config
):
    """A job is keyed on the staged name predicted when it is registered.
    An export of another match against that opponent that day, imported
    before the tracker finishes, used to take that name (and got the job's
    pros, cons and notes). The job now reserves the name until it stages
    (owner's decision, 2026-12-10), so the import gets the next suffix."""
    from swingvision_import.records import MatchRecord, PointRecord, SetRecord
    from swingvision_import.review import save_pending

    _complete(client, token, _video_submission(client, token, {**TRACK_METADATA, **JOURNAL}))
    imported = MatchRecord(
        date="2026-08-21", opponent="Alex", result="L", source_file="C:/x/export.xlsx",
        sets=[SetRecord(1, 6, 4, points=[PointRecord(1, 1, True, True, "ace")])],
    )

    assert save_pending(imported, import_config.pending_dir).name == SECOND
    client.get("/api/tracking")
    assert not (import_config.pending_dir / STAGED).exists()
    second = json.loads((import_config.pending_dir / SECOND).read_text("utf-8"))
    assert {key: second.get(key) for key in JOURNAL} == {key: None for key in JOURNAL}


def test_a_phone_journal_never_lands_on_an_imported_match_that_holds_its_name(
    client, token, launcher, import_config
):
    """Defence in depth for a match that holds the name anyway (staged under
    it before reservations existed): only the tracker's own staging gets the
    job's journal."""
    from swingvision_import.records import MatchRecord, PointRecord, SetRecord
    from swingvision_import.review import save_pending

    _complete(client, token, _video_submission(client, token, {**TRACK_METADATA, **JOURNAL}))
    imported = MatchRecord(
        date="2026-08-21", opponent="Alex", result="L", source_file="C:/x/export.xlsx",
        sets=[SetRecord(1, 6, 4, points=[PointRecord(1, 1, True, True, "ace")])],
        pending_name=STAGED,
    )
    save_pending(imported, import_config.pending_dir)

    client.get("/api/tracking")

    assert _staged_journal(import_config) == {key: None for key in JOURNAL}


def test_a_second_phone_video_that_day_is_a_distinct_match_while_the_first_waits(
    client, token, launcher, webapp_config
):
    """Two video-only uploads against one opponent on one day, the first
    still waiting for Start: the second is registered as its own match
    ("_2", its own folder), not refused."""
    first = _complete(client, token, _video_submission(client, token, slots=("morning.mp4",)))
    assert first.get_json()["json_filename"] == STAGED
    second = _complete(
        client, token, _video_submission(client, token, key="video-2", slots=("evening.mp4",))
    )
    assert second.status_code == 200, second.get_json()
    assert second.get_json()["json_filename"] == SECOND
    states = {s["json_filename"]: s["state"] for s in client.get("/api/tracking").get_json()}
    assert states == {STAGED: "ready", SECOND: "ready"}
    assert (webapp_config.media_dir / "2026-08-21_Alex" / "morning.mp4").read_bytes() == VIDEO
    assert (webapp_config.media_dir / "2026-08-21_Alex_2" / "evening.mp4").read_bytes() == VIDEO
    assert launcher.launches == []


def test_the_phone_cannot_resume_or_dismiss_its_waiting_job(client, token, launcher):
    _complete(client, token, _video_submission(client, token))
    for method, path in (("post", f"/api/tracking/{STAGED}/resume"),
                         ("delete", f"/api/tracking/{STAGED}")):
        response = getattr(client, method)(path, headers=_auth(token), environ_base=_LAN)
        assert response.status_code == 403
    assert client.get(f"/api/tracking/{STAGED}").get_json()["state"] == "ready"


@pytest.mark.parametrize("raw", ["[1, 2]", '"classic"', "3", "null", "{not json"])
def test_a_start_body_that_is_not_an_object_is_a_plain_400(client, token, launcher, raw):
    """A list, string, number or broken JSON used to reach `.get` (500)."""
    _complete(client, token, _video_submission(client, token))
    refused = client.post(
        f"/api/tracking/{STAGED}/start", data=raw, content_type="application/json"
    )
    assert refused.status_code == 400
    assert "JSON object" in refused.get_json()["error"]
    assert launcher.launches == []


class _Killed(BaseException):
    """The laptop's process dying mid-request: no except-Exception cleanup runs."""


def test_a_laptop_killed_mid_complete_lets_the_phone_finish_after_a_restart(
    client, token, launcher, import_config, webapp_config, monkeypatch
):
    """The web app died after the video was registered for tracking but
    before the submission was marked staged. After a restart the phone asks
    /complete again; it must end staged and waiting for Start, not refused
    for ever as 'already waiting'."""
    from webapp import submissions as submissions_module

    submission_id = _video_submission(client, token)

    def killed(*args, **kwargs):
        raise _Killed

    monkeypatch.setattr(submissions_module.SubmissionStore, "mark_staged", killed)
    with pytest.raises(_Killed):
        _complete(client, token, submission_id)
    monkeypatch.undo()
    monkeypatch.setattr(companion, "lan_addresses", lambda: ["192.168.1.23"])

    restarted = create_app(import_config, webapp_config, tracking_launcher=launcher)
    again = _complete(restarted.test_client(), token, submission_id)

    assert again.status_code == 200, again.get_json()
    assert again.get_json()["tracking"]["state"] == "ready"
    assert launcher.launches == []


def test_a_repeated_complete_before_tracking_does_not_warn_the_file_is_gone(
    client, token, launcher, caplog
):
    """A video waiting to be tracked has no staged file yet - the tracker
    writes it. A repeat /complete (a phone that timed out, the 12 GiB soak's
    retry) logged 'staged file ... is gone' as a WARNING for every one."""
    submission_id = _video_submission(client, token)
    assert _complete(client, token, submission_id).status_code == 200
    with caplog.at_level("WARNING"):
        again = _complete(client, token, submission_id)
    assert again.status_code == 200
    assert not [r for r in caplog.records if "is gone" in r.getMessage()]
