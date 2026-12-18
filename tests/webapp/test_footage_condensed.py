"""The footage check from the browser: a rallies-only video, both readings,
and a status poll that reads nothing unchanged.

Three things the review modal relies on:

- When the video is too short for the sheet's times (SwingVision's
  rallies-only export), the full-length check is still refused, and the
  status offers the rallies-only path with its own estimate. It is started
  only by name (`source: "condensed_rallies"`), and refused by name for a
  video that holds the whole recording.
- A point's stored second reading reaches the review payload unchanged.
- A poll with nothing changed does not even re-read the staged JSON; a
  review write does.

No test here calls a real API or the `claude` CLI: the run itself is
replaced by a recorder.
"""

from __future__ import annotations

import dataclasses
import io
import time

import pytest

import webapp.api as api_module
from swingvision_import import footage
from swingvision_import.pipeline import SwingVisionImportPipeline
from swingvision_import.review import load_pending, save_pending
from tests.webapp.test_app import _timed_xlsx_bytes, _upload


@pytest.fixture
def no_ffmpeg_needed(monkeypatch):
    monkeypatch.setattr(footage, "ffmpeg_exe", lambda: "ffmpeg")


def _staged(client) -> str:
    upload = _upload(
        client, _timed_xlsx_bytes(), video_files=(io.BytesIO(b"fake"), "clip.mp4")
    ).get_json()
    return upload["json_filename"]


def _short_video(monkeypatch):
    monkeypatch.setattr(footage, "probe_duration", lambda *a, **k: 5.0)


def _long_video(monkeypatch):
    monkeypatch.setattr(footage, "probe_duration", lambda *a, **k: 10_000.0)


@pytest.fixture
def recorded_runs(monkeypatch):
    """Replaces the run with a recorder: no frames, no model, no money."""
    runs = []

    def verify_footage(self, client, json_path, videos, footage_config=None, **kwargs):
        runs.append(footage_config)
        return footage.FootageRunSummary(points_played=0)

    monkeypatch.setattr(SwingVisionImportPipeline, "verify_footage", verify_footage)
    monkeypatch.setattr(api_module, "get_footage_client", lambda: object())
    return runs


def _wait_for(client, json_filename: str) -> dict:
    for _ in range(200):
        job = client.get(f"/api/pending/{json_filename}/footage").get_json()["job"]
        if job and job["state"] != "running":
            return job
        time.sleep(0.02)
    raise AssertionError("the footage job never finished")


# ---------------------------------------------------------------------------
# A rallies-only video
# ---------------------------------------------------------------------------


def test_a_rallies_only_video_is_refused_for_the_full_check_and_offered_the_other(
    client, no_ffmpeg_needed, monkeypatch
):
    json_filename = _staged(client)
    _short_video(monkeypatch)
    monkeypatch.setenv("RALLY_AI_FOOTAGE_BACKEND", "api")

    status = client.get(f"/api/pending/{json_filename}/footage").get_json()

    assert status["available"] is False
    assert "rally filter" in status["reason"]
    offer = status["condensed"]
    assert offer["available"] is True
    # Its own estimate: one search plus one judgement a point.
    remaining = status["eligible_points"] - status["already_checked"]
    expected = footage.estimate_cost(
        remaining, footage.FootageConfig(source="condensed_rallies")
    ).usd
    assert offer["estimate_usd"] == offer["list_price_usd"] == expected
    assert offer["estimate_minutes"] == round(remaining * 2 * 0.1, 1)


def test_on_the_subscription_the_rallies_only_offer_bills_nothing(
    client, no_ffmpeg_needed, monkeypatch
):
    json_filename = _staged(client)
    _short_video(monkeypatch)
    monkeypatch.setenv("RALLY_AI_FOOTAGE_BACKEND", "claude-code")

    offer = client.get(f"/api/pending/{json_filename}/footage").get_json()["condensed"]

    assert offer["estimate_usd"] == 0.0 and offer["list_price_usd"] > 0
    assert offer["estimate_minutes"] >= 4  # two readings at ~2 min each


def test_a_full_length_video_offers_no_rallies_only_path(client, no_ffmpeg_needed, monkeypatch):
    json_filename = _staged(client)
    _long_video(monkeypatch)

    status = client.get(f"/api/pending/{json_filename}/footage").get_json()

    assert status["available"] is True
    assert status["condensed"] is None


def test_no_timestamps_is_not_mistaken_for_a_rallies_only_video(
    client, no_ffmpeg_needed, monkeypatch
):
    json_filename = _staged(client)
    _short_video(monkeypatch)
    monkeypatch.setattr(footage, "plan_point", lambda shots, host: None)

    status = client.get(f"/api/pending/{json_filename}/footage").get_json()

    assert "no per-shot video timestamps" in status["reason"]
    assert status["condensed"] is None


def test_an_unreadable_video_offers_nothing(client, no_ffmpeg_needed, monkeypatch):
    json_filename = _staged(client)

    def unreadable(*args, **kwargs):
        raise footage.FootageError("clip.mp4: couldn't read a duration from this file.")

    monkeypatch.setattr(footage, "probe_duration", unreadable)

    status = client.get(f"/api/pending/{json_filename}/footage").get_json()

    assert "couldn't read a duration" in status["reason"]
    assert status["condensed"] is None


def test_the_rallies_only_path_starts_only_when_asked_for_by_name(
    client, no_ffmpeg_needed, monkeypatch, recorded_runs
):
    json_filename = _staged(client)
    _short_video(monkeypatch)

    response = client.post(
        f"/api/pending/{json_filename}/footage", json={"source": "condensed_rallies"}
    )

    assert response.status_code == 202
    assert _wait_for(client, json_filename)["state"] == "done"
    [config] = recorded_runs
    assert config.source == "condensed_rallies"


def test_a_start_without_a_body_is_still_the_full_length_check(
    client, no_ffmpeg_needed, monkeypatch, recorded_runs
):
    json_filename = _staged(client)
    _long_video(monkeypatch)

    response = client.post(f"/api/pending/{json_filename}/footage")

    assert response.status_code == 202
    _wait_for(client, json_filename)
    [config] = recorded_runs
    assert config.source == "full"


def test_a_full_recording_is_never_searched_as_a_rallies_only_video(
    client, no_ffmpeg_needed, monkeypatch, recorded_runs
):
    json_filename = _staged(client)
    _long_video(monkeypatch)

    response = client.post(
        f"/api/pending/{json_filename}/footage", json={"source": "condensed_rallies"}
    )

    assert response.status_code == 400
    assert "not a rallies-only cut" in response.get_json()["error"]
    assert recorded_runs == []


# ---------------------------------------------------------------------------
# Both readings reach the review payload
# ---------------------------------------------------------------------------


def test_the_review_payload_carries_the_second_reading(client, import_config):
    json_filename = _staged(client)
    json_path = import_config.pending_dir / json_filename
    record = load_pending(json_path)
    point = next(p for s in record.sets for p in s.points if p.needs_review)
    point.footage_check = {
        "verdict": "inconclusive",
        "point_end_type": "winner",
        "point_won": True,
        "winner": "tracked",
        "confidence": "medium",
        "reasoning": "with the path",
        "at_net": "no",
        "server_seen": "tracked",
        "evidence": "stills_and_ball_path",
        "second_reading": {
            "point_end_type": "unforced_error",
            "point_won": False,
            "winner": "opponent",
            "confidence": "medium",
            "reasoning": "stills only",
            "evidence": "stills",
        },
    }
    save_pending(record, json_path.parent)

    detail = client.get(f"/api/pending/{json_filename}").get_json()

    checks = [p["footage_check"] for p in detail["points"] if p["footage_check"]]
    assert checks and checks[0]["second_reading"]["reasoning"] == "stills only"
    assert checks[0]["evidence"] == "stills_and_ball_path"


# ---------------------------------------------------------------------------
# Polling reads nothing unchanged
# ---------------------------------------------------------------------------


@pytest.fixture
def counted_loads(monkeypatch):
    counts = {"loads": 0}
    real = api_module.load_pending

    def load(path):
        counts["loads"] += 1
        return real(path)

    monkeypatch.setattr(api_module, "load_pending", load)
    return counts


def test_a_poll_with_nothing_changed_does_not_reread_the_staged_file(
    client, no_ffmpeg_needed, monkeypatch, counted_loads
):
    json_filename = _staged(client)
    _long_video(monkeypatch)
    first = client.get(f"/api/pending/{json_filename}/footage").get_json()
    loads = counted_loads["loads"]

    second = client.get(f"/api/pending/{json_filename}/footage").get_json()

    assert second == first
    assert counted_loads["loads"] == loads


def test_a_review_write_is_seen_by_the_next_poll(
    client, no_ffmpeg_needed, monkeypatch, counted_loads, import_config
):
    json_filename = _staged(client)
    _long_video(monkeypatch)
    before = client.get(f"/api/pending/{json_filename}/footage").get_json()
    json_path = import_config.pending_dir / json_filename
    record = load_pending(json_path)
    point = next(p for s in record.sets for p in s.points if p.needs_review)
    point.footage_check = {"verdict": "inconclusive", "reasoning": "", "confidence": "low"}
    save_pending(record, json_path.parent)
    loads = counted_loads["loads"]

    after = client.get(f"/api/pending/{json_filename}/footage").get_json()

    assert counted_loads["loads"] == loads + 1
    assert after["already_checked"] == before["already_checked"] + 1


def test_a_changed_backend_is_estimated_again(client, no_ffmpeg_needed, monkeypatch):
    json_filename = _staged(client)
    _long_video(monkeypatch)
    monkeypatch.setenv("RALLY_AI_FOOTAGE_BACKEND", "api")
    billed = client.get(f"/api/pending/{json_filename}/footage").get_json()
    monkeypatch.setenv("RALLY_AI_FOOTAGE_BACKEND", "claude-code")

    free = client.get(f"/api/pending/{json_filename}/footage").get_json()

    assert billed["estimate_usd"] > 0 and free["estimate_usd"] == 0.0


def test_the_job_is_fresh_on_every_poll(client, no_ffmpeg_needed, monkeypatch, recorded_runs):
    """The cached part never includes the run's progress."""
    json_filename = _staged(client)
    _long_video(monkeypatch)
    assert client.get(f"/api/pending/{json_filename}/footage").get_json()["job"] is None

    client.post(f"/api/pending/{json_filename}/footage")

    assert _wait_for(client, json_filename)["state"] == "done"



def _mark_all(import_config, json_filename, check, *, clear_flag=False):
    json_path = import_config.pending_dir / json_filename
    record = load_pending(json_path)
    for set_record in record.sets:
        for point in set_record.points:
            point.footage_check = dict(check)
            if clear_flag:
                point.needs_review = False
                point.confirmed_by = "footage"
    save_pending(record, json_path.parent)


def test_points_missing_from_a_rallies_only_video_remain_for_the_full_recording(
    client, no_ffmpeg_needed, monkeypatch, import_config
):
    """Critic S1: not_in_footage says nothing about the full recording."""
    json_filename = _staged(client)
    _mark_all(import_config, json_filename, {"verdict": "not_in_footage", "reasoning": ""})
    _long_video(monkeypatch)

    status = client.get(f"/api/pending/{json_filename}/footage").get_json()

    assert status["eligible_points"] > 0
    assert status["already_checked"] == 0
    assert status["available"] is True


def test_the_rallies_only_offer_does_not_count_them_again(
    client, no_ffmpeg_needed, monkeypatch, import_config
):
    json_filename = _staged(client)
    _mark_all(import_config, json_filename, {"verdict": "not_in_footage", "reasoning": ""})
    _short_video(monkeypatch)

    status = client.get(f"/api/pending/{json_filename}/footage").get_json()

    assert status["already_checked"] == status["eligible_points"]
    assert status["condensed"]["available"] is False


def test_a_point_footage_already_cleared_is_not_subtracted_from_the_flagged_ones(
    client, no_ffmpeg_needed, monkeypatch, import_config
):
    """already_checked counts only flagged points: a cleared point is in neither."""
    json_filename = _staged(client)
    json_path = import_config.pending_dir / json_filename
    record = load_pending(json_path)
    first = record.sets[0].points[0]
    record.sets[0].points.append(dataclasses.replace(first, point_number=2, source_point_number=99))
    points = [p for s in record.sets for p in s.points]
    points[0].footage_check = {"verdict": "agrees", "reasoning": ""}
    points[0].needs_review = False
    points[0].confirmed_by = "footage"
    save_pending(record, json_path.parent)
    _long_video(monkeypatch)

    status = client.get(f"/api/pending/{json_filename}/footage").get_json()

    assert status["eligible_points"] == len(points) - 1
    assert status["already_checked"] == 0
    assert status["available"] is True
