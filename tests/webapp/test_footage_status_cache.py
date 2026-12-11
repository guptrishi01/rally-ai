"""The footage status endpoint answers a poll without re-reading anything
that has not changed.

While a footage check runs, the review modal polls
`GET /api/pending/<file>/footage` every 2 s. Each poll used to re-parse the
export (`pipeline.shots_by_point`) and probe every video before
`footage.check_alignment`, though neither had changed. The answer is now
cached per what it depends on - the export (or its zip) and the videos, by
path, modification time and size - so a poll with nothing changed reads
nothing, and a change to any of them reads again. What the endpoint
returns is unchanged.
"""

from __future__ import annotations

import io
import os

import pytest

from swingvision_import import footage
from swingvision_import.pipeline import SwingVisionImportPipeline
from tests.webapp.test_app import _timed_xlsx_bytes, _upload


@pytest.fixture
def counted(monkeypatch):
    """Counts export parses and video probes; probes say the video is long."""
    counts = {"parses": 0, "probes": 0}
    real_shots = SwingVisionImportPipeline.shots_by_point

    def shots_by_point(self, record):
        counts["parses"] += 1
        return real_shots(self, record)

    def probe_duration(*args, **kwargs):
        counts["probes"] += 1
        return 10_000.0

    monkeypatch.setattr(SwingVisionImportPipeline, "shots_by_point", shots_by_point)
    monkeypatch.setattr(footage, "ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(footage, "probe_duration", probe_duration)
    return counts


def _staged_with_video(client) -> str:
    upload = _upload(
        client, _timed_xlsx_bytes(), video_files=(io.BytesIO(b"fake"), "clip.mp4")
    ).get_json()
    return upload["json_filename"]


def test_two_polls_with_nothing_changed_parse_the_export_once(client, counted):
    json_filename = _staged_with_video(client)

    first = client.get(f"/api/pending/{json_filename}/footage").get_json()
    second = client.get(f"/api/pending/{json_filename}/footage").get_json()

    assert first == second
    assert first["available"] is True and first["reason"] is None
    assert counted == {"parses": 1, "probes": 1}


def test_a_changed_video_is_read_again(client, counted, webapp_config):
    json_filename = _staged_with_video(client)
    client.get(f"/api/pending/{json_filename}/footage")
    [video] = [p for p in webapp_config.media_dir.rglob("clip.mp4")]

    video.write_bytes(b"a longer recording")
    client.get(f"/api/pending/{json_filename}/footage")

    assert counted == {"parses": 2, "probes": 2}


def test_a_changed_export_is_read_again(client, counted, webapp_config):
    json_filename = _staged_with_video(client)
    client.get(f"/api/pending/{json_filename}/footage")
    # The web app archives a staged match's exports into one zip; touching
    # it stands for any change to the export it holds.
    [archive] = list(webapp_config.uploads_dir.glob("*_exports.zip"))
    stamp = archive.stat()
    os.utime(archive, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 5_000_000_000))

    client.get(f"/api/pending/{json_filename}/footage")

    assert counted["parses"] == 2


def test_a_refusal_is_cached_and_says_the_same_thing(client, counted, monkeypatch):
    """A video too short for the sheet's times is refused on every poll, in
    the same words, without reading anything again."""
    json_filename = _staged_with_video(client)
    monkeypatch.setattr(footage, "probe_duration", lambda *a, **k: 5.0)

    first = client.get(f"/api/pending/{json_filename}/footage").get_json()
    second = client.get(f"/api/pending/{json_filename}/footage").get_json()

    assert first["available"] is False and "rally filter" in first["reason"]
    assert second == first
    assert counted["parses"] == 1


def test_no_ffmpeg_is_reported_and_never_cached(client, counted, monkeypatch):
    json_filename = _staged_with_video(client)

    def missing():
        raise footage.FootageError("No ffmpeg found.")

    monkeypatch.setattr(footage, "ffmpeg_exe", missing)
    refused = client.get(f"/api/pending/{json_filename}/footage").get_json()
    monkeypatch.setattr(footage, "ffmpeg_exe", lambda: "ffmpeg")
    found = client.get(f"/api/pending/{json_filename}/footage").get_json()

    assert refused["reason"] == "No ffmpeg found."
    assert found["available"] is True
    assert counted["parses"] == 1


def test_the_games_step_footage_is_cached_too(client, counted, monkeypatch):
    """The Games & sets step's footage panel runs the same check; it is
    cached under its own key (it reads different times off the shots)."""
    json_filename = _staged_with_video(client)
    checks = {"n": 0}
    real_check = footage.check_alignment

    def check_alignment(latest, durations):
        checks["n"] += 1
        return real_check(latest, durations)

    monkeypatch.setattr(footage, "check_alignment", check_alignment)
    first = client.get(f"/api/pending/{json_filename}/games").get_json()
    second = client.get(f"/api/pending/{json_filename}/games").get_json()

    assert first["footage"] == second["footage"]
    if first["applies"]:
        assert first["footage"]["available"] is True
        assert checks["n"] == 1
    client.get(f"/api/pending/{json_filename}/footage")
    # The points check is its own key: one more check, never a stale reuse.
    assert checks["n"] == (2 if first["applies"] else 1)
