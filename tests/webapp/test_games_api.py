"""The "Games & sets" review endpoints and the export intake's final score (C1)."""

from __future__ import annotations

import io
import os
from dataclasses import replace

from swingvision_import import footage
from swingvision_import.pipeline import SwingVisionImportPipeline
from swingvision_import.review import load_pending

PENDING = "2026-08-06_Alex.json"


def _upload(client, xlsx_bytes: bytes, **extra_form):
    data = {
        "xlsx_file": (io.BytesIO(xlsx_bytes), "export.xlsx"),
        "date": "2026-08-06",
        "opponent": "Alex",
        "result": "W",
    }
    data.update(extra_form)
    return client.post("/api/import", data=data, content_type="multipart/form-data")


def test_an_import_reports_the_games_left_and_the_step_lists_them(client, xlsx_bytes):
    body = _upload(client, xlsx_bytes).get_json()
    # One two-point game against the Sets sheet's 6-4.
    assert body["games_remaining"] == 2
    assert any("Games come from changes of server" in n for n in body["import_notes"])
    detail = client.get(f"/api/pending/{PENDING}").get_json()
    assert detail["games_review_applies"] is True and detail["games_remaining"] == 2
    listed = client.get("/api/pending").get_json()
    assert listed[0]["games_remaining"] == 2

    games = client.get(f"/api/pending/{PENDING}/games").get_json()
    assert games["applies"] and games["open"] == 2
    assert games["target"]["source"] == "sets_sheet"
    assert [d["kind"] for d in games["discrepancies"]] == ["unfinished_game", "set_score"]
    game = games["discrepancies"][0]["details"][0]
    assert game["last"] is True and game["points"][0]["needs_review"] is True
    assert games["footage"] == {
        "available": False,
        "reason": "No footage has been uploaded for this match.",
        "videos": [],
    }
    assert games["flags_remaining"] == 2


def test_decisions_are_recorded_with_an_audit_and_can_be_undone(client, xlsx_bytes):
    _upload(client, xlsx_bytes)
    games = client.get(f"/api/pending/{PENDING}/games").get_json()
    first = games["discrepancies"][0]["details"][0]["first"]

    after = client.post(
        f"/api/pending/{PENDING}/games",
        json={"action": "game_won", "point": first, "winner": "none"},
    ).get_json()
    assert after["open"] == 1 and after["audit"][0]["by"] == "human"
    undone = client.post(
        f"/api/pending/{PENDING}/games",
        json={"action": "undo", "decision": after["audit"][0]["id"]},
    ).get_json()
    assert undone["open"] == 2 and len(undone["audit"]) == 2


def test_a_bad_decision_is_a_400(client, xlsx_bytes):
    _upload(client, xlsx_bytes)
    bad = client.post(f"/api/pending/{PENDING}/games", json={"action": "fly"})
    assert bad.status_code == 400 and "action must be" in bad.get_json()["error"]
    not_json = client.post(f"/api/pending/{PENDING}/games", data="x")
    assert not_json.status_code == 400
    assert client.get("/api/pending/missing.json/games").status_code == 404
    assert client.post("/api/pending/missing.json/games", json={}).status_code == 404


def test_finalize_answers_409_while_the_games_do_not_add_up(client, xlsx_bytes, import_config):
    _upload(client, xlsx_bytes)
    record = load_pending(import_config.pending_dir / PENDING)
    for point in [p for s in record.sets for p in s.points]:
        client.post(
            f"/api/pending/{PENDING}/confirm-point",
            json={
                "set_number": 1,
                "game_number": point.game_number,
                "point_number": point.point_number,
                "point_end_type": "winner",
                "point_won": True,
                "net_approach": False,
            },
        )
    response = client.post(f"/api/pending/{PENDING}/finalize")
    assert response.status_code == 409
    assert len(response.get_json()["flags"]) == 2


def test_an_entered_final_score_is_what_the_games_are_checked_against(
    client, xlsx_bytes, import_config
):
    assert _upload(client, xlsx_bytes, final_score="7-6(2), 6-2").status_code == 200
    record = load_pending(import_config.pending_dir / PENDING)
    assert record.games_review["target"]["source"] == "entered"
    games = client.get(f"/api/pending/{PENDING}/games").get_json()
    messages = [d["message"] for d in games["discrepancies"]]
    assert any("you entered says 7-6 (13 games)" in m for m in messages)
    # A set the recording holds no game of is said, not dropped.
    assert any(m.startswith("Set 2 has 0 game(s)") for m in messages)


def test_an_unreadable_final_score_is_a_form_error_before_anything_is_written(
    client, xlsx_bytes, import_config
):
    response = _upload(client, xlsx_bytes, final_score="seven-six")
    assert response.status_code == 400
    assert response.get_json()["error"].startswith("Final score:")
    assert not list(import_config.pending_dir.glob("*.json"))


def test_game_footage_is_shown_only_from_a_full_length_recording(
    client, xlsx_bytes, monkeypatch, webapp_config
):
    _upload(client, xlsx_bytes, video_files=(io.BytesIO(b"video"), "clip.mp4"))
    video = webapp_config.media_dir / "2026-08-06_Alex" / "clip.mp4"

    def changed_on_disk():
        # The footage answer is cached on the files it is read from (path,
        # mtime, size); each step below stands for a different file, so it
        # is marked changed the way a new file would be.
        stamp = video.stat()
        os.utime(video, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000_000))

    monkeypatch.setattr(footage, "ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(footage, "probe_duration", lambda *a, **k: 120.0)  # a condensed cut
    # The synthetic export has no Video Time column: said so.
    no_times = client.get(f"/api/pending/{PENDING}/games").get_json()["footage"]
    assert no_times["available"] is False and "no per-shot video times" in no_times["reason"]

    real = SwingVisionImportPipeline.shots_by_point

    def timed(self, record):
        found = real(self, record) or {}
        return {
            number: [replace(shot, video_time=600.0 + number) for shot in shots]
            for number, shots in found.items()
        }

    monkeypatch.setattr(SwingVisionImportPipeline, "shots_by_point", timed)
    changed_on_disk()
    short = client.get(f"/api/pending/{PENDING}/games").get_json()["footage"]
    assert short["available"] is False and "only" in short["reason"]

    monkeypatch.setattr(footage, "probe_duration", lambda *a, **k: 10_000.0)
    changed_on_disk()
    games = client.get(f"/api/pending/{PENDING}/games").get_json()
    assert games["footage"] == {
        "available": True,
        "reason": None,
        "videos": ["/media/2026-08-06_Alex/clip.mp4"],
    }
    game = games["discrepancies"][0]["details"][0]
    assert game["start_time"] == 601.0 and game["part"] == 0


def test_a_tracked_match_has_no_games_step(client, import_config):
    from swingvision_import.records import MatchRecord, PointRecord, SetRecord
    from swingvision_import.review import save_pending

    record = MatchRecord(
        date="2026-08-06",
        opponent="Alex",
        result="W",
        tracking={"source": "assemble-v1"},
        sets=[SetRecord(1, 0, 0, False, [PointRecord(1, 1, True, True, "ace")])],
    )
    save_pending(record, import_config.pending_dir)
    games = client.get(f"/api/pending/{PENDING}/games").get_json()
    assert games["applies"] is False and games["open"] == 0
    assert games["footage"]["available"] is False


def test_a_point_marked_not_played_leaves_the_review_queue(client, xlsx_bytes):
    _upload(client, xlsx_bytes)
    detail = client.get(f"/api/pending/{PENDING}").get_json()
    before = len(detail["points"])
    number = detail["points"][0]["source_point_number"]

    after = client.post(
        f"/api/pending/{PENDING}/games", json={"action": "not_played", "point": number}
    ).get_json()
    assert after["flags_remaining"] == before - 1
    detail = client.get(f"/api/pending/{PENDING}").get_json()
    assert len(detail["points"]) == before - 1
    assert number not in [p["source_point_number"] for p in detail["points"]]

    undone = client.post(
        f"/api/pending/{PENDING}/games",
        json={"action": "undo", "decision": after["decisions"][-1]["id"]},
    ).get_json()
    assert undone["flags_remaining"] == before
