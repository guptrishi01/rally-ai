"""Tests for the "no export - track the video" intake, its jobs, and the
placement and provenance routes. No test ever starts a real tracking run:
the launcher is a fake that records what it was asked to start."""

from __future__ import annotations

import io
import json
import os
import subprocess
from pathlib import Path

import pytest

from swingvision_import.records import MatchRecord, PointRecord, SetRecord
from swingvision_import.review import save_pending
from tracking.assemble import ShotTrace
from tracking.pipeline import TrackerPipeline
from tracking.provenance import Provenance, Tagged
from webapp import tracking_jobs
from webapp.app import create_app
from webapp.tracking_jobs import SubprocessLauncher, TrackingJobs, pid_alive

STAGED = "2026-08-21_Alex.json"


class FakeProcess:
    def __init__(self, pid: int):
        self.pid = pid
        self.returncode: int | None = None

    def poll(self):
        return self.returncode


class FakeLauncher:
    """Starts nothing; remembers every launch and which pids are 'alive'."""

    def __init__(self):
        self.launches: list[tuple[list[str], Path]] = []
        self.processes: list[FakeProcess] = []
        self.alive_pids: set[int] = set()

    def launch(self, argv, log_path):
        self.launches.append((list(argv), log_path))
        process = FakeProcess(4000 + len(self.launches))
        self.processes.append(process)
        return process

    def is_alive(self, pid):
        return pid in self.alive_pids


@pytest.fixture
def launcher():
    return FakeLauncher()


@pytest.fixture
def app(import_config, webapp_config, launcher):
    flask_app = create_app(import_config, webapp_config, tracking_launcher=launcher)
    flask_app.config["TESTING"] = True
    return flask_app


def _form(**changes):
    form = {
        "date": "2026-08-21",
        "opponent": "Alex",
        "result": "W",
        "host_name": "Tamsin",
        "guest_name": "Alex B",
        "host_starts": "far",
        "host_hand": "left",
        "guest_hand": "right",
        "video_file": (io.BytesIO(b"fake video bytes"), "../../Match Day.MP4"),
    }
    form.update(changes)
    return {k: v for k, v in form.items() if v is not None}


def _start(client, **changes):
    return client.post("/api/track", data=_form(**changes), content_type="multipart/form-data")


def _media_files(webapp_config):
    root = webapp_config.media_dir
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()) \
        if root.exists() else []


def test_starting_saves_the_footage_and_launches_the_cli(client, launcher, webapp_config,
                                                         import_config):
    response = _start(
        client,
        player_appearance="grey shirt",
        energy_rating="4",
        reviewer_note="cut at 3-2",
        first_server_set2="opponent",
        first_server_set1="me",
        tracked_identity="ignored for tracking",
    )
    assert response.status_code == 202
    status = response.get_json()
    assert status["json_filename"] == STAGED
    assert status["state"] == "running" and status["alive"] is True
    assert status["video"] == "Match_Day.MP4"
    assert status["progress"] is None

    # Saved under data/media/<match>/ with a sanitised name, so Film Review
    # finds it - and nowhere else.
    assert _media_files(webapp_config) == ["2026-08-21_Alex/Match_Day.MP4"]
    argv, log_path = launcher.launches[0]
    video = webapp_config.media_dir / "2026-08-21_Alex" / "Match_Day.MP4"
    # --flag=value throughout, so a value starting with "-" stays a value.
    assert argv == [
        str(video),
        "--host=Tamsin", "--guest=Alex B", "--host-starts=far",
        "--host-hand=left", "--guest-hand=right", "--result=W",
        "--date=2026-08-21", "--opponent=Alex",
        f"--pending-dir={import_config.pending_dir}",
        "--player-appearance=grey shirt", "--energy-rating=4",
        "--reviewer-note=cut at 3-2",
        "--first-server=1=me", "--first-server=2=opponent",
    ]
    assert log_path == import_config.pending_dir / "tracking_work" / "2026-08-21_Alex.log"
    assert "tracking launch 1" in log_path.read_text("utf-8")
    assert client.get("/api/tracking").get_json()[0]["json_filename"] == STAGED


def test_the_final_score_and_the_scoring_format_reach_the_cli(client, launcher):
    assert _start(client, final_score=" 7-6(2), 6-2 ", no_ad="on").status_code == 202
    argv = launcher.launches[0][0]
    assert argv[-2:] == ["--score=7-6(2), 6-2", "--no-ad"]


def test_a_final_score_that_cannot_be_read_is_refused_before_anything_is_written(
    client, launcher, webapp_config
):
    response = _start(client, final_score="won easily")
    assert response.status_code == 400
    assert "Final score: cannot read the score" in response.get_json()["error"]
    assert launcher.launches == [] and _media_files(webapp_config) == []


@pytest.mark.parametrize(
    "result, score, says",
    [
        ("W", "6-4, 6-4, 6-4, 6-4", "has 4 sets, but a match here has at most 3"),
        ("W", "4-6, 3-6", "gives your opponent 2 set(s) to your 0"),
    ],
)
def test_a_final_score_the_tracker_could_never_use_is_refused_before_anything_is_written(
    client, launcher, webapp_config, result, score, says
):
    # Tracking runs for hours as its own process: a score that has too
    # many sets, or contradicts W/L, must be refused before the footage is
    # saved or the launcher is asked for anything.
    response = _start(client, result=result, final_score=score)
    assert response.status_code == 400
    error = response.get_json()["error"]
    assert error.startswith("Final score:")
    assert says in error
    assert launcher.launches == []
    assert _media_files(webapp_config) == []


def test_a_final_score_that_agrees_with_the_win_reaches_the_launcher(
    client, launcher, webapp_config
):
    response = _start(client, result="W", final_score="7-6(2), 6-2")
    assert response.status_code == 202
    assert len(launcher.launches) == 1
    argv = launcher.launches[0][0]
    assert "--result=W" in argv and "--score=7-6(2), 6-2" in argv
    assert _media_files(webapp_config) == ["2026-08-21_Alex/Match_Day.MP4"]


def test_the_guest_defaults_to_the_opponent(client, launcher):
    assert _start(client, guest_name="").status_code == 202
    argv = launcher.launches[0][0]
    assert "--guest=Alex" in argv


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"video_file": None}, "exactly one match video"),
        ({"date": "21/08/2026"}, "match date"),
        ({"opponent": " "}, "opponent's name"),
        ({"host_name": ""}, "your own name"),
        ({"guest_name": "tamsin"}, "must differ"),
        ({"result": "D"}, "won or lost"),
        ({"host_starts": "middle"}, "which end"),
        ({"guest_hand": "both"}, "guest hand must be right or left"),
        ({"energy_rating": "9"}, "energy_rating"),
        ({"first_server_set1": "nobody"}, "served first"),
        ({"video_file": (io.BytesIO(b"x"), "???")}, "nothing usable"),
    ],
)
def test_a_bad_answer_is_refused_before_anything_is_written(
    client, launcher, webapp_config, changes, message
):
    response = _start(client, **changes)
    assert response.status_code == 400
    assert message in response.get_json()["error"]
    assert launcher.launches == []
    assert _media_files(webapp_config) == []


def test_two_videos_are_refused(client, launcher):
    data = _form()
    data["video_file"] = [(io.BytesIO(b"a"), "a.mp4"), (io.BytesIO(b"b"), "b.mp4")]
    response = client.post("/api/track", data=data, content_type="multipart/form-data")
    assert response.status_code == 400
    assert launcher.launches == []


def test_one_run_at_a_time_and_the_refusal_writes_nothing(client, launcher, webapp_config):
    assert _start(client).status_code == 202
    again = _start(client)
    assert again.status_code == 409
    assert "already being tracked" in again.get_json()["error"]

    other = _start(client, opponent="Sam", video_file=(io.BytesIO(b"v"), "other.mp4"))
    assert other.status_code == 409
    assert "one runs at a time" in other.get_json()["error"]
    assert _media_files(webapp_config) == ["2026-08-21_Alex/Match_Day.MP4"]
    assert len(launcher.launches) == 1


def _tracked_record(source_file: str) -> MatchRecord:
    trace = ShotTrace(
        point_number=1,
        shot_number=1,
        event_index=0,
        pts=12.0,
        time_uncertainty=0.04,
        confidence=0.7,
        tracked=True,
        fields={
            "player": Tagged("Tamsin", Provenance.MEASURED, 0.9),
            "stroke": Tagged("Unclear", Provenance.INFERRED),
            "result": Tagged("In", Provenance.INFERRED, 0.3),
        },
        guesses=("stroke", "result"),
        notes=("stroke too low-confidence to name",),
    ).to_dict()
    attempt = {
        "number": 1, "kind": "served", "start": 12.0, "end": 12.0, "server_side": "near",
        "server": "Tamsin", "serve_zone": "deuce", "zone_source": "feet",
        "second_serve": False, "fault": False, "confidence": 0.5, "reasons": ["seen"],
        "shots": [trace],
    }
    point = PointRecord(1, 1, True, True, "ace", needs_review=True, source_point_number=1,
                        tracking=attempt)
    return MatchRecord(
        date="2026-08-21",
        opponent="Alex",
        result="W",
        source_file=source_file,
        sets=[SetRecord(1, 6, 4, points=[point])],
        import_notes=["Staged by the independent tracker."],
        tracking={
            "source": "assemble-v1",
            "summary": {"shots": 1, "tracked_shots": 1, "guesses": {"result": 1, "stroke": 1}},
            "notes": ["Tracked 1 of 1 shots with confidence."],
            "attempts": [attempt],
            "settings": {"host_name": "Tamsin", "guest_name": "Alex"},
            "shots": [
                {"point_number": 1, "shot_number": 1, "player": "Tamsin",
                 "shot_type": "first_serve", "stroke": "Unclear", "result": "In",
                 "hit_side": "near", "bounce_x": 1.0, "bounce_y": 17.0}
            ],
            "models": {"ball": "classic"},
            "video": {"name": "Match_Day.MP4"},
        },
    )


def test_a_finished_run_is_staged_and_listed_for_review(client, launcher, import_config,
                                                        webapp_config):
    _start(client)
    progress = {"stage": "tracking", "chunks_total": 8, "chunks_done": 3, "chunks_resumed": 1,
                "video_seconds": 4800.0, "video_seconds_done": 1800.0, "elapsed_seconds": 900.0,
                "eta_seconds": 1500.0, "seconds_per_video_minute": 30.0, "message": "Chunk 3/8."}
    work = import_config.pending_dir / "tracking_work"
    (work / "2026-08-21_Alex.progress.json").write_text(json.dumps(progress), "utf-8")
    assert client.get(f"/api/tracking/{STAGED}").get_json()["progress"] == progress

    video = webapp_config.media_dir / "2026-08-21_Alex" / "Match_Day.MP4"
    save_pending(_tracked_record(str(video)), import_config.pending_dir)
    # Staged while the process is still finishing up: not "staged" until
    # it exits, unless the tracker itself said so.
    assert client.get(f"/api/tracking/{STAGED}").get_json()["state"] == "running"
    launcher.processes[0].returncode = 0
    status = client.get(f"/api/tracking/{STAGED}").get_json()
    assert status["state"] == "staged" and status["alive"] is False

    listed = client.get("/api/pending").get_json()
    assert [(m["json_filename"], m["source"]) for m in listed] == [(STAGED, "tracker")]
    assert status["loaded_match_id"] is None


def test_polling_the_job_list_does_not_re_read_an_unchanged_staged_match(
    client, launcher, import_config, webapp_config, monkeypatch
):
    """A staged whole match is ~10-15 MB of JSON and Overview polls the job list
    every 5-15 s, for every staged job kept; each poll parsed it twice (the
    loaded id and the journal carry). Unchanged, it is read once."""
    assert _start(client, pros="Served well").status_code == 202
    launcher.processes[0].returncode = 0
    video = webapp_config.media_dir / "2026-08-21_Alex" / "Match_Day.MP4"
    save_pending(_tracked_record(str(video)), import_config.pending_dir)
    first = client.get("/api/tracking").get_json()
    assert first[0]["state"] == "staged"
    # The first look carries the journal into the staged file (a write); the
    # next one reads the file as it now is. From then on nothing changes.
    assert client.get("/api/tracking").get_json() == first
    assert json.loads((import_config.pending_dir / STAGED).read_text("utf-8"))["pros"]
    reads = []
    real = Path.read_text

    def counting(self, *args, **kwargs):
        if self.name == STAGED:
            reads.append(self.name)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting)
    assert client.get("/api/tracking").get_json() == first
    assert reads == []
    record = json.loads(real(import_config.pending_dir / STAGED, encoding="utf-8"))
    record["loaded_match_id"] = 3
    (import_config.pending_dir / STAGED).write_text(json.dumps(record), encoding="utf-8")
    assert client.get("/api/tracking").get_json()[0]["loaded_match_id"] == 3


def test_a_staged_job_says_when_its_match_is_already_loaded(client, launcher, import_config,
                                                            webapp_config):
    _start(client)
    launcher.processes[0].returncode = 0
    video = webapp_config.media_dir / "2026-08-21_Alex" / "Match_Day.MP4"
    record = _tracked_record(str(video))
    record.loaded_match_id = 7
    save_pending(record, import_config.pending_dir)
    status = client.get(f"/api/tracking/{STAGED}").get_json()
    assert status["state"] == "staged" and status["loaded_match_id"] == 7
    # Running jobs and unreadable staged files report none.
    (import_config.pending_dir / STAGED).write_text("{not json", "utf-8")
    assert client.get(f"/api/tracking/{STAGED}").get_json()["loaded_match_id"] is None


def test_a_failed_run_reports_its_error_and_resumes_with_the_same_arguments(
    client, launcher, import_config
):
    _start(client)
    log = import_config.pending_dir / "tracking_work" / "2026-08-21_Alex.log"
    with open(log, "a", encoding="utf-8") as handle:
        handle.write("[tracking] chunk 3 of 9\n")
        handle.write("error: [Errno 28] No space left on device\n")
    launcher.processes[0].returncode = 2
    status = client.get(f"/api/tracking/{STAGED}").get_json()
    assert status["state"] == "failed"
    assert status["error"].startswith("error: [Errno 28] No space left")
    assert status["resumable"] is True

    resumed = client.post(f"/api/tracking/{STAGED}/resume")
    assert resumed.status_code == 202
    assert resumed.get_json()["state"] == "running"
    assert resumed.get_json()["launches"] == 2
    assert launcher.launches[1][0] == launcher.launches[0][0]
    # The earlier attempt's error is not reported against this one.
    launcher.processes[1].returncode = None
    assert client.get(f"/api/tracking/{STAGED}").get_json()["error"] is None


def test_an_exit_with_no_message_is_still_a_failure(client, launcher):
    _start(client)
    launcher.processes[0].returncode = 1
    status = client.get(f"/api/tracking/{STAGED}").get_json()
    assert status["state"] == "failed"
    assert "exit code 1" in status["error"]


def test_a_traceback_names_the_exception(client, launcher, import_config):
    _start(client)
    log = import_config.pending_dir / "tracking_work" / "2026-08-21_Alex.log"
    with open(log, "a", encoding="utf-8") as handle:
        handle.write("Traceback (most recent call last):\n  File x\nMemoryError: out\n")
    launcher.processes[0].returncode = 1
    assert client.get(f"/api/tracking/{STAGED}").get_json()["error"] == "MemoryError: out"


@pytest.mark.parametrize("restarted", [False, True])
def test_a_run_that_staged_under_another_name_is_finished_and_points_there(
    client, launcher, import_config, webapp_config, restarted
):
    """The tracker allocates its staged name when it stages. A finished run that
    staged under another name is finished: its own state names the file, it is
    not 'failed' (which offers Resume - a re-stage of hours of checkpoints into
    yet another copy), resume refuses it, and the journal typed with the video
    reaches the file it actually staged as. (Critic T20.)"""
    assert _start(client, pros="Served well").status_code == 202
    log = import_config.pending_dir / "tracking_work" / "2026-08-21_Alex.log"
    elsewhere = import_config.pending_dir / "2026-08-21_Alex_2.json"
    video = webapp_config.media_dir / "2026-08-21_Alex" / "Match_Day.MP4"
    record = _tracked_record(str(video))
    record.pending_name = elsewhere.name
    save_pending(record, import_config.pending_dir)
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(f"[staged] Staged {elsewhere}.\nStaged: {elsewhere}\n")
    launcher.processes[0].returncode = 0
    reader = client
    if restarted:
        reader = create_app(import_config, webapp_config, tracking_launcher=launcher).test_client()
    status = reader.get(f"/api/tracking/{STAGED}").get_json()
    assert status["state"] == "staged_elsewhere"
    assert status["staged_as"] == elsewhere.name
    assert status["error"] is None
    assert reader.post(f"/api/tracking/{STAGED}/resume").status_code == 409
    assert len(launcher.launches) == 1
    assert json.loads(elsewhere.read_text("utf-8"))["pros"] == "Served well"
    assert not (import_config.pending_dir / STAGED).exists()


def test_a_staged_as_line_for_a_file_that_is_gone_is_not_trusted(
    client, launcher, import_config
):
    _start(client)
    log = import_config.pending_dir / "tracking_work" / "2026-08-21_Alex.log"
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(f"Staged: {import_config.pending_dir / '2026-08-21_Alex_2.json'}\n")
    launcher.processes[0].returncode = 0
    status = client.get(f"/api/tracking/{STAGED}").get_json()
    assert status["state"] == "interrupted" and status["staged_as"] is None


def test_after_a_server_restart_a_dead_run_waits_for_resume(
    client, launcher, import_config, webapp_config
):
    _start(client)
    pid = launcher.processes[0].pid
    # A new server process: no Popen handles, only the record on disk.
    restarted = create_app(import_config, webapp_config, tracking_launcher=launcher)
    other = restarted.test_client()
    launcher.alive_pids.add(pid)
    assert other.get(f"/api/tracking/{STAGED}").get_json()["state"] == "running"
    launcher.alive_pids.clear()
    status = other.get(f"/api/tracking/{STAGED}").get_json()
    assert status["state"] == "interrupted" and status["error"] is None
    # Never relaunched by itself.
    assert len(launcher.launches) == 1
    assert other.post(f"/api/tracking/{STAGED}/resume").status_code == 202
    assert len(launcher.launches) == 2


def test_resume_and_dismiss_refuse_what_they_cannot_do(client, launcher, import_config,
                                                       webapp_config):
    assert client.post("/api/tracking/nope.json/resume").status_code == 404
    assert client.delete("/api/tracking/nope.json").status_code == 404
    assert client.get("/api/tracking/nope.json").status_code == 404

    _start(client)
    assert client.post(f"/api/tracking/{STAGED}/resume").status_code == 409
    assert client.delete(f"/api/tracking/{STAGED}").status_code == 409

    launcher.processes[0].returncode = 0
    video = webapp_config.media_dir / "2026-08-21_Alex" / "Match_Day.MP4"
    save_pending(_tracked_record(str(video)), import_config.pending_dir)
    staged = client.post(f"/api/tracking/{STAGED}/resume")
    assert staged.status_code == 409 and "already staged" in staged.get_json()["error"]

    # Starting the same video again once staged points at the review instead.
    again = _start(client)
    assert again.status_code == 409 and again.get_json()["json_filename"] == STAGED

    assert client.delete(f"/api/tracking/{STAGED}").status_code == 200
    assert client.get(f"/api/tracking/{STAGED}").status_code == 404
    # The staged match itself is untouched.
    assert (import_config.pending_dir / STAGED).exists()


def test_resume_waits_while_another_match_is_tracked(import_config, launcher):
    jobs = TrackingJobs(import_config.pending_dir, launcher)
    jobs.start("a.json", ["a.mp4"], date="d", opponent="A", video="a.mp4")
    launcher.processes[0].returncode = 1
    jobs.start("b.json", ["b.mp4"], date="d", opponent="B", video="b.mp4")
    with pytest.raises(tracking_jobs.TrackingJobConflict, match="Another match"):
        jobs.resume("a.json")


def test_the_job_list_survives_a_damaged_file(import_config, launcher):
    jobs = TrackingJobs(import_config.pending_dir, launcher)
    assert jobs.list() == []
    jobs.start("a.json", ["a.mp4"], date="d", opponent="A", video="a.mp4")
    (jobs.work_dir / "broken.job.json").write_text("{", "utf-8")
    jobs.progress_path("a.json").write_text("{", "utf-8")
    assert [s["json_filename"] for s in jobs.list()] == ["a.json"]
    assert jobs.status("a.json")["progress"] is None


def test_progress_is_read_where_the_tracker_writes_it(import_config):
    staged = import_config.pending_dir / STAGED
    expected = TrackerPipeline(import_config=import_config).progress_path(staged)
    assert TrackingJobs(import_config.pending_dir).progress_path(STAGED) == expected


def test_the_subprocess_launcher_runs_the_cli_detached(tmp_path, monkeypatch):
    seen = {}

    def fake_popen(command, **options):
        seen["command"], seen["options"] = command, options
        return FakeProcess(1)

    monkeypatch.setattr(tracking_jobs.subprocess, "Popen", fake_popen)
    process = SubprocessLauncher().launch(["v.mp4", "--host", "R"], tmp_path / "w" / "x.log")
    assert process.pid == 1
    assert seen["command"][1:] == [str(tracking_jobs.TRACK_SCRIPT), "v.mp4", "--host", "R"]
    assert seen["options"]["env"]["PYTHONUNBUFFERED"] == "1"
    assert seen["options"]["stdin"] is subprocess.DEVNULL
    assert "creationflags" in seen["options"] or seen["options"].get("start_new_session")
    assert SubprocessLauncher().is_alive(os.getpid())


@pytest.mark.skipif(os.name != "nt", reason="Windows console flags")
@pytest.mark.parametrize("which", ["match", "practice"])
def test_a_launched_job_and_its_ffmpeg_children_open_no_console_window(
    tmp_path, monkeypatch, which
):
    """Measured on a real web-launched run: a DETACHED_PROCESS tracker has no
    console, so every ffmpeg it starts got a new, visible terminal window
    (closing one kills the decode). CREATE_NO_WINDOW gives the job a hidden
    console its children share; a new process group keeps the server's Ctrl+C
    away from it, so it still outlives the server."""
    from webapp.practice import ScriptLauncher

    seen = {}

    def fake_popen(command, **options):
        seen["options"] = options
        return FakeProcess(1)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    launcher = SubprocessLauncher() if which == "match" else ScriptLauncher()
    launcher.launch(["v.mp4"], tmp_path / "x.log")
    flags = seen["options"]["creationflags"]
    assert flags & subprocess.CREATE_NO_WINDOW
    assert flags & subprocess.CREATE_NEW_PROCESS_GROUP
    assert not flags & subprocess.DETACHED_PROCESS


def test_the_tracker_runs_with_quiet_threads_unless_told_otherwise(tmp_path, monkeypatch):
    seen = {}

    def fake_popen(command, **options):
        seen["env"] = options["env"]
        return FakeProcess(1)

    monkeypatch.setattr(tracking_jobs.subprocess, "Popen", fake_popen)
    monkeypatch.delenv("OMP_WAIT_POLICY", raising=False)
    monkeypatch.setenv("KMP_BLOCKTIME", "200")
    SubprocessLauncher().launch(["v.mp4"], tmp_path / "x.log")
    assert seen["env"]["OMP_WAIT_POLICY"] == "PASSIVE"
    assert seen["env"]["KMP_BLOCKTIME"] == "200"  # the server's own value wins
    assert seen["env"]["PYTHONUNBUFFERED"] == "1"


def test_tracker_env_fills_defaults_without_touching_its_base():
    base = {"PATH": "x", "PYTHONUNBUFFERED": "0"}
    env = tracking_jobs.tracker_env(base)
    assert env == {
        "PATH": "x",
        "PYTHONUNBUFFERED": "1",
        "OMP_WAIT_POLICY": "PASSIVE",
        "KMP_BLOCKTIME": "0",
    }
    assert base == {"PATH": "x", "PYTHONUNBUFFERED": "0"}


def test_pid_alive_knows_this_process_and_rejects_nonsense():
    assert pid_alive(os.getpid())
    assert not pid_alive(0)
    assert not pid_alive(-5)


def test_pending_detail_shows_tracker_provenance(client, import_config):
    save_pending(_tracked_record("C:/nowhere/Match_Day.MP4"), import_config.pending_dir)
    detail = client.get(f"/api/pending/{STAGED}").get_json()
    assert detail["source"] == "tracker"
    assert detail["tracking"]["notes"] == ["Tracked 1 of 1 shots with confidence."]
    assert detail["tracking"]["guessed_strokes"] == 1
    (point,) = detail["points"]
    assert point["shots"][0]["stroke"] == "Unclear"
    fields = {f["field"]: f for f in point["tracking"]["shots"][0]["fields"]}
    assert fields["player"]["provenance"] == "measured"
    assert fields["stroke"]["guess"] is True
    # Informational only: the point is still flagged.
    assert client.get("/api/pending").get_json()[0]["flags_remaining"] == 1


def test_pending_detail_for_an_export_has_no_tracker_block(client, xlsx_bytes):
    imported = client.post(
        "/api/import",
        data={"xlsx_files": (io.BytesIO(xlsx_bytes), "e.xlsx"), "date": "2026-08-06",
              "opponent": "Alex", "result": "W"},
        content_type="multipart/form-data",
    ).get_json()
    detail = client.get(f"/api/pending/{imported['json_filename']}").get_json()
    assert detail["source"] == "export" and detail["tracking"] is None
    assert all(p["tracking"] is None for p in detail["points"])


def test_placement_route(client, finalized_match_id, import_config):
    assert client.get("/api/matches/999/placement").status_code == 404
    body = client.get(f"/api/matches/{finalized_match_id}/placement").get_json()
    assert body["available"] is False and "no longer on disk" in body["reason"]


def test_placement_route_reads_a_tracked_match(client, finalized_match_id, import_config):
    record = _tracked_record("C:/nowhere/Match_Day.MP4")
    record.date, record.opponent = "2026-08-06", "Alex"
    save_pending(record, import_config.pending_dir)
    body = client.get(f"/api/matches/{finalized_match_id}/placement").get_json()
    assert body["available"] and body["source"] == "tracker"
    assert body["bounces"][0]["by"] == "me" and body["bounces"][0]["kind"] == "serve"


def test_a_point_with_no_winner_reaches_the_review_modal_with_its_suggestion(
    client, import_config
):
    record = _tracked_record("C:/nowhere/Match_Day.MP4")
    point = record.sets[0].points[0]
    point.point_won = None
    point.point_end_type = None
    point.needs_review = False  # even so: it cannot be finalized, so it is shown
    point.tracking["ending"] = {
        "known": "unseen",
        "note": "UNDETERMINED - who won: staged with no winner.",
        "call": "suggestion",
        "host_won": True,
        "basis": "readings",
        "reason": "Tamsin wins it in 3 of the 4 ways its game can legally have gone",
        "readings": 4,
    }
    save_pending(record, import_config.pending_dir)
    detail = client.get(f"/api/pending/{STAGED}").get_json()
    (shown,) = detail["points"]
    assert shown["point_won"] is None and shown["point_end_type"] is None
    assert shown["tracking"]["ending"]["call"] == "suggestion"
    assert shown["tracking"]["ending"]["host_won"] is True
    # Finalize is refused until a person chooses.
    refused = client.post(f"/api/pending/{STAGED}/finalize")
    assert refused.status_code >= 400
    body = {"set_number": 1, "game_number": point.game_number,
            "point_number": point.point_number, "point_end_type": "winner",
            "point_won": True, "net_approach": False}
    confirmed = client.post(f"/api/pending/{STAGED}/confirm-point", json=body)
    # Its one game is a single point: it does not finish by the rules, so
    # the Games & sets step (tracked matches too, 2026-12-10) still asks.
    assert confirmed.get_json() == {"flags_remaining": 0, "games_remaining": 1}


# --- Review fixes (2026-12-10): one launch per Start, busy files ------------


class _SlowLauncher(FakeLauncher):
    """A launcher whose start takes a moment, as a real process's does."""

    def launch(self, argv, log_path):
        import time

        time.sleep(0.3)
        return super().launch(argv, log_path)


def test_two_starts_at_once_launch_one_tracking_process(import_config):
    """Seen in review: Start pressed in two windows (or twice before the first
    answer) read "ready" twice and launched two 12-hour runs over the same
    checkpoints. One launch now; the other is told it is already started."""
    import threading

    launcher = _SlowLauncher()
    jobs = TrackingJobs(import_config.pending_dir, launcher)
    jobs.prepare("a.json", ["a.mp4"], date="d", opponent="A", video="a.mp4")
    gate = threading.Barrier(2)
    outcomes: list[str] = []

    def press_start():
        gate.wait(timeout=10)
        try:
            jobs.launch_ready("a.json", [])
            outcomes.append("launched")
        except tracking_jobs.TrackingJobConflict:
            outcomes.append("refused")

    workers = [threading.Thread(target=press_start) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=30)
    assert len(launcher.launches) == 1
    assert sorted(outcomes) == ["launched", "refused"]


def test_a_job_record_held_open_for_a_moment_is_still_written(import_config, monkeypatch):
    """Windows refuses to replace a file another thread is reading (a status
    poll). The launch used to fail with PermissionError after the process had
    started, leaving the job "ready" with a run going - and Start pressable
    again."""
    launcher = FakeLauncher()
    jobs = TrackingJobs(import_config.pending_dir, launcher)
    jobs.prepare("a.json", ["a.mp4"], date="d", opponent="A", video="a.mp4")
    real_replace = os.replace
    busy = {"left": 2}

    def sometimes_busy(source, target):
        if str(target).endswith(".job.json") and busy["left"]:
            busy["left"] -= 1
            raise PermissionError(5, "Access is denied")
        return real_replace(source, target)

    monkeypatch.setattr(tracking_jobs.os, "replace", sometimes_busy)
    status = jobs.launch_ready("a.json", [])
    assert status["state"] == "running" and status["launches"] == 1
    assert busy["left"] == 0


def test_a_job_record_being_replaced_is_not_read_as_missing(import_config, monkeypatch):
    """A read that meets the file mid-replace is retried, not taken as "no
    job" - which let prepare() overwrite a job, and Start answer 404."""
    jobs = TrackingJobs(import_config.pending_dir, FakeLauncher())
    jobs.prepare("a.json", ["a.mp4"], date="d", opponent="A", video="a.mp4")
    real_read = Path.read_text
    busy = {"left": 2}

    def sometimes_busy(self, *args, **kwargs):
        if self.name.endswith(".job.json") and busy["left"]:
            busy["left"] -= 1
            raise PermissionError(32, "The process cannot access the file")
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", sometimes_busy)
    with pytest.raises(tracking_jobs.TrackingJobConflict):
        jobs.prepare("a.json", ["other.mp4"], date="d", opponent="A", video="other.mp4")


def test_the_track_form_does_not_overwrite_a_video_waiting_from_the_phone(
    client, launcher, import_config, webapp_config
):
    """A video sent from the phone waits as "ready", its copy verified
    against the phone's SHA-256 and its pros/cons kept with the job. The
    dashboard's track form for the same match used to save over that copy
    and replace the job record, dropping the phone's journal; it now points
    at Start instead."""
    folder = webapp_config.media_dir / "2026-08-21_Alex"
    folder.mkdir(parents=True)
    video = folder / "Match_Day.MP4"
    video.write_bytes(b"the phone's verified bytes")
    TrackingJobs(import_config.pending_dir, launcher).prepare(
        STAGED, [str(video)], date="2026-08-21", opponent="Alex", video=video.name,
        prepared_by="phone", journal={"pros": "first serve"},
    )

    response = _start(client)

    assert response.status_code == 409, response.get_json()
    assert "Start" in response.get_json()["error"]
    assert response.get_json()["json_filename"] == STAGED
    assert launcher.launches == []
    assert video.read_bytes() == b"the phone's verified bytes"
    status = client.get(f"/api/tracking/{STAGED}").get_json()
    assert status["state"] == "ready" and status["prepared_by"] == "phone"
    assert TrackingJobs(import_config.pending_dir).journal(STAGED) == {"pros": "first serve"}


def test_a_registration_that_loses_a_race_never_deletes_the_winners_video(
    app, launcher, webapp_config, monkeypatch
):
    """Two /api/track registrations of one match within milliseconds: both
    passed the checks, both saved to the same path, and the loser's
    TrackingJobConflict branch unlinked that path - the winner's copy - leaving
    a running job with no video. The match is now claimed before anything is
    written, so the second registration is refused without saving or
    deleting a byte."""
    from webapp import api as api_module

    real_save = api_module.save_uploaded_videos
    other = app.test_client()
    second: dict[str, object] = {}

    def save_then_race(videos, **kwargs):
        saved = real_save(videos, **kwargs)
        if "started" not in second:
            second["started"] = True
            # The other request runs to the end between this request's save
            # and its start - the window the race needs.
            response = other.post(
                "/api/track",
                data=_form(video_file=(io.BytesIO(b"second request's bytes"), "Match Day.MP4")),
                content_type="multipart/form-data",
            )
            second["status"] = response.status_code
            second["body"] = response.get_json()
        return saved

    monkeypatch.setattr(api_module, "save_uploaded_videos", save_then_race)
    first = app.test_client().post(
        "/api/track",
        data=_form(video_file=(io.BytesIO(b"first request's bytes"), "Match Day.MP4")),
        content_type="multipart/form-data",
    )

    assert len(launcher.launches) == 1
    launched_video = Path(launcher.launches[0][0][0])
    assert launched_video.exists(), "the running job's video was deleted"
    statuses = sorted([first.status_code, second["status"]])
    assert statuses == [202, 409]
    winner_bytes = (
        b"first request's bytes" if first.status_code == 202 else b"second request's bytes"
    )
    assert launched_video.read_bytes() == winner_bytes
    assert _media_files(webapp_config) == ["2026-08-21_Alex/Match_Day.MP4"]


SECOND = "2026-08-21_Alex_2.json"


def test_another_video_that_day_is_a_distinct_match(client, launcher, webapp_config):
    """Owner's decision (2026-12-10): a second entry with the same date and
    opponent is a new match - its own staged name and media folder - not a
    409. The first job (here stopped: failed, or interrupted overnight)
    keeps its record, arguments and video."""
    first = _start(client, video_file=(io.BytesIO(b"morning"), "morning.mp4"))
    assert first.status_code == 202
    launcher.processes[0].returncode = 1  # the run stopped
    assert client.get(f"/api/tracking/{STAGED}").get_json()["state"] in ("failed", "interrupted")

    second = _start(client, video_file=(io.BytesIO(b"evening"), "evening.mp4"))

    assert second.status_code == 202, second.get_json()
    assert second.get_json()["json_filename"] == SECOND
    assert client.get(f"/api/tracking/{STAGED}").get_json()["video"] == "morning.mp4"
    assert client.get(f"/api/tracking/{SECOND}").get_json()["video"] == "evening.mp4"
    assert _media_files(webapp_config) == [
        "2026-08-21_Alex/morning.mp4", "2026-08-21_Alex_2/evening.mp4",
    ]
    assert Path(launcher.launches[1][0][0]) == (
        webapp_config.media_dir / "2026-08-21_Alex_2" / "evening.mp4"
    )
    # Resuming the first (once the second stops) runs the first video again.
    launcher.processes[1].returncode = 0
    assert client.post(f"/api/tracking/{STAGED}/resume").status_code == 202
    assert launcher.launches[2][0] == launcher.launches[0][0]


def test_another_video_beside_one_waiting_from_the_phone_is_a_distinct_match(
    client, launcher, import_config, webapp_config
):
    """Only the phone's own video is protected from the form; a different
    video that day is another match and leaves the waiting one alone."""
    folder = webapp_config.media_dir / "2026-08-21_Alex"
    folder.mkdir(parents=True)
    waiting = folder / "phone.mp4"
    waiting.write_bytes(b"the phone's verified bytes")
    TrackingJobs(import_config.pending_dir, launcher).prepare(
        STAGED, [str(waiting)], date="2026-08-21", opponent="Alex", video=waiting.name,
        prepared_by="phone",
    )

    response = _start(client)

    assert response.status_code == 202, response.get_json()
    assert response.get_json()["json_filename"] == SECOND
    assert waiting.read_bytes() == b"the phone's verified bytes"
    assert client.get(f"/api/tracking/{STAGED}").get_json()["state"] == "ready"


def test_the_same_video_sent_again_reuses_its_job_and_never_duplicates(
    client, launcher, webapp_config
):
    """What the form already did for an identical re-submission (same file
    name, date and opponent - match identity is the file name, as for
    exports): a running job is refused, a stopped one is run again from its
    checkpoints under the same name. No "_2" match is ever made of it."""
    assert _start(client).status_code == 202
    running = _start(client)
    assert running.status_code == 409
    launcher.processes[0].returncode = 1
    again = _start(client)
    assert again.status_code == 202 and again.get_json()["json_filename"] == STAGED
    assert [s["json_filename"] for s in client.get("/api/tracking").get_json()] == [STAGED]
    assert _media_files(webapp_config) == ["2026-08-21_Alex/Match_Day.MP4"]


def test_an_import_never_takes_the_name_a_tracking_job_reserved(
    client, launcher, import_config, webapp_config, xlsx_bytes
):
    """From registration until it stages, a job's staged name is its own: an
    export imported for the same date and opponent gets the next suffix,
    also after a server restart (the reservation is read from the job
    records on disk, nothing new is stored)."""
    assert _start(client).status_code == 202
    launcher.alive_pids.add(launcher.processes[0].pid)  # still tracking, seen anew
    restarted = create_app(import_config, webapp_config, tracking_launcher=launcher).test_client()

    imported = restarted.post(
        "/api/import",
        data={"xlsx_file": (io.BytesIO(xlsx_bytes), "export.xlsx"), "date": "2026-08-21",
              "opponent": "Alex", "result": "L"},
        content_type="multipart/form-data",
    )

    assert imported.status_code == 200, imported.get_json()
    assert imported.get_json()["json_filename"] == SECOND
    assert not (import_config.pending_dir / STAGED).exists()
    assert restarted.get(f"/api/tracking/{STAGED}").get_json()["state"] == "running"
    # The tracker, staging later, lands on the name its job reserved.
    video = webapp_config.media_dir / "2026-08-21_Alex" / "Match_Day.MP4"
    staged = TrackerPipeline(import_config=import_config).staged_path(
        video, date="2026-08-21", opponent="Alex", result="W"
    )
    assert staged.name == STAGED


def test_the_job_store_keeps_its_records_where_reservations_are_read(import_config):
    from swingvision_import.review import TRACKING_WORK_DIR

    assert TrackingJobs(import_config.pending_dir).work_dir == (
        import_config.pending_dir / TRACKING_WORK_DIR
    )


# --- Laptop only: nothing that commits or forgets a run answers a phone -------

_PHONE = {"REMOTE_ADDR": "192.168.1.50"}


@pytest.fixture
def phone_token(client, monkeypatch) -> str:
    from webapp import companion

    monkeypatch.setattr(companion, "lan_addresses", lambda: ["192.168.1.23"])
    code = client.post("/api/companion/pairing").get_json()["code"]
    response = client.post("/api/pair", json={"code": code}, environ_base=_PHONE)
    assert response.status_code == 200
    return response.get_json()["token"]


def test_the_track_form_answers_only_the_laptop(client, launcher, phone_token, webapp_config):
    response = client.post(
        "/api/track", data=_form(), content_type="multipart/form-data",
        headers={"Authorization": f"Bearer {phone_token}"}, environ_base=_PHONE,
    )
    assert response.status_code == 403
    assert launcher.launches == []
    assert _media_files(webapp_config) == []


def test_resume_and_dismiss_answer_only_the_laptop(client, launcher, phone_token):
    assert _start(client).status_code == 202
    launcher.processes[0].returncode = 1
    auth = {"Authorization": f"Bearer {phone_token}"}

    resumed = client.post(f"/api/tracking/{STAGED}/resume", headers=auth, environ_base=_PHONE)
    dismissed = client.delete(f"/api/tracking/{STAGED}", headers=auth, environ_base=_PHONE)

    assert resumed.status_code == 403 and dismissed.status_code == 403
    assert len(launcher.launches) == 1
    assert client.get(f"/api/tracking/{STAGED}").status_code == 200
    # The laptop itself still can.
    assert client.post(f"/api/tracking/{STAGED}/resume").status_code == 202


def test_finalizing_a_tracked_match_with_no_points_is_refused_plainly(client, import_config):
    record = _tracked_record("Match_Day.MP4")
    record.sets = []
    save_pending(record, import_config.pending_dir)
    response = client.post(f"/api/pending/{STAGED}/finalize")
    assert response.status_code == 409
    assert "tracker read no points" in response.get_json()["error"]
    assert not import_config.db_path.exists() or "loaded_match_id\": 1" not in (
        import_config.pending_dir / STAGED
    ).read_text("utf-8")


# --- a failure Resume cannot fix ---------------------------------------------

_NO_RESUME = (
    "Tracking again will not help: the court was not found in this video, and another run "
    "reads the same frames."
)


def _fail_without_resume(import_config, launcher):
    log = import_config.pending_dir / "tracking_work" / "2026-08-21_Alex.log"
    with open(log, "a", encoding="utf-8") as handle:
        handle.write("[calibrating] Calibrating the court.\n")
        handle.write(_NO_RESUME + "\n")
        handle.write("error: Court calibration abstained at 1.0s: no lines.\n")
    launcher.processes[0].returncode = 2


@pytest.mark.parametrize("restarted", [False, True])
def test_a_failure_resume_cannot_fix_says_so_and_is_not_resumed(
    client, launcher, import_config, webapp_config, restarted
):
    """The tracker's own log says when running again changes nothing (no court
    found, a model file missing). The job then carries that - it is read from
    the log, so it holds after a server restart, when the exit code is gone -
    and Resume is refused with what to do instead, starting nothing."""
    _start(client)
    _fail_without_resume(import_config, launcher)
    reader = client
    if restarted:
        reader = create_app(import_config, webapp_config, tracking_launcher=launcher).test_client()
    status = reader.get(f"/api/tracking/{STAGED}").get_json()
    assert status["state"] == "failed"
    assert status["error"].startswith("error: Court calibration abstained")
    assert status["resumable"] is False
    assert status["resume_advice"] == _NO_RESUME
    refused = reader.post(f"/api/tracking/{STAGED}/resume")
    assert refused.status_code == 409
    assert _NO_RESUME in refused.get_json()["error"]
    assert len(launcher.launches) == 1
    # It can still be dismissed.
    assert reader.delete(f"/api/tracking/{STAGED}").status_code == 200


def test_only_a_stopped_job_the_log_does_not_rule_out_is_resumable(
    client, launcher, import_config
):
    _start(client)
    running = client.get(f"/api/tracking/{STAGED}").get_json()
    assert running["state"] == "running"
    assert running["resumable"] is False and running["resume_advice"] is None
    launcher.processes[0].returncode = 1
    failed = client.get(f"/api/tracking/{STAGED}").get_json()
    assert failed["state"] == "failed"
    assert failed["resumable"] is True and failed["resume_advice"] is None
    launcher.processes[0].returncode = 0
    interrupted = client.get(f"/api/tracking/{STAGED}").get_json()
    assert interrupted["state"] == "interrupted"
    assert interrupted["resumable"] is True and interrupted["resume_advice"] is None


def test_an_earlier_launchs_verdict_is_not_held_against_the_current_one(
    client, launcher, import_config
):
    """A job that failed that way under an older server (which still resumed
    it) and then died with no message is interrupted, and resumable."""
    _start(client)
    _fail_without_resume(import_config, launcher)
    log = import_config.pending_dir / "tracking_work" / "2026-08-21_Alex.log"
    with open(log, "a", encoding="utf-8") as handle:
        handle.write("=== rally-ai: tracking launch 2 ===\n[tracking] chunk 1 of 9\n")
    launcher.processes[0].returncode = 0
    status = client.get(f"/api/tracking/{STAGED}").get_json()
    assert status["state"] == "interrupted"
    assert status["resumable"] is True and status["resume_advice"] is None


def test_the_job_store_and_the_tracker_agree_on_the_no_resume_line():
    """Restated in webapp/tracking_jobs.py so reading a status never imports
    the tracker; this holds the two together."""
    from scripts import track_match

    assert tracking_jobs.NO_RESUME_MARKER == track_match.NO_RESUME_MARKER
    assert _NO_RESUME.startswith(tracking_jobs.NO_RESUME_MARKER)
