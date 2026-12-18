"""The export and highlight routes (webapp/output_routes.py)."""

from __future__ import annotations

import io
import json
import zipfile

import pytest

from outputs import highlights, raw_export
from outputs.schema_check import validate
from swingvision_import import games_review
from swingvision_import.db import get_connection
from swingvision_import.load import finalize_and_load
from swingvision_import.review import save_pending
from tests.outputs.conftest import build_record


@pytest.fixture
def staged(import_config):
    return save_pending(build_record(), import_config.pending_dir)


@pytest.fixture
def tracked_match_id(import_config):
    """The synthetic tracked match, reviewed and finalized, with its staged
    JSON (holding the same reviewed values) on disk."""
    record = build_record()
    for point in record.sets[0].points:
        if point.point_won is None:
            point.point_won, point.point_end_type = True, "winner"
            point.confirmed_by = "human"
        point.needs_review = False
    # Game 2 is one point: the reviewer decides it in Games & sets.
    games_review.apply_action(record, {"action": "game_won", "point": 7, "winner": "guest"})
    connection = get_connection(import_config.db_path, import_config.schema_path)
    match_id = finalize_and_load(connection, record)
    connection.close()
    save_pending(record, import_config.pending_dir)
    return match_id


def test_pending_export_downloads_json_and_csv(client, staged):
    response = client.get(f"/api/pending/{staged.name}/export")
    assert response.status_code == 200
    assert "attachment" in response.headers["Content-Disposition"]
    document = json.loads(response.data)
    assert validate(document, raw_export.load_schema()) == []
    zipped = client.get(f"/api/pending/{staged.name}/export?format=csv")
    assert zipped.mimetype == "application/zip"
    with zipfile.ZipFile(io.BytesIO(zipped.data)) as archive:
        files = {n: archive.read(n).decode("utf-8") for n in archive.namelist()}
    rebuilt = raw_export.read_csv_bundle(files)
    assert rebuilt["points"] == document["points"]
    assert client.get("/api/pending/nope.json/export").status_code == 404


def test_finalized_export(client, finalized_match_id, tracked_match_id):
    plain = json.loads(client.get(f"/api/matches/{finalized_match_id}/export").data)
    assert plain["source"]["kind"] == "finalized" and plain["shots"] == []
    tracked = json.loads(client.get(f"/api/matches/{tracked_match_id}/export").data)
    assert len(tracked["shots"]) == 12
    assert client.get("/api/matches/999/export").status_code == 404


def test_highlights_say_why_they_cannot_be_made(client, finalized_match_id, tracked_match_id):
    untracked = client.get(f"/api/matches/{finalized_match_id}/highlights").get_json()
    assert untracked["available"] is False and "staged match" in untracked["reason"]
    tracked = client.get(f"/api/matches/{tracked_match_id}/highlights").get_json()
    assert tracked["available"] is False and "recording" in tracked["reason"]
    assert tracked["renders"] == [] and tracked["job"] is None
    refused = client.post(f"/api/matches/{tracked_match_id}/highlights", json={})
    assert refused.status_code == 409
    assert client.get("/api/matches/999/highlights").status_code == 404
    assert client.post("/api/matches/999/highlights", json={}).status_code == 404


def test_highlights_start_a_job_and_list_renders(
    client, monkeypatch, webapp_config, tracked_match_id
):
    folder = webapp_config.media_dir / "2026-08-21_Opponent"
    folder.mkdir(parents=True)
    (folder / "rec.mp4").write_bytes(b"video")
    made = []

    def fake_reel(record, video, out, chosen, overlay=False, notes=(), progress=None):
        made.append((video.name, out, [v.point_id for v in chosen], overlay))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"reel")
        manifest = highlights.Manifest(
            kind="reel",
            output=out.name,
            overlay=overlay,
            resolution="640x360",
            duration_seconds=4.0,
            generated_at="2026-11-27T00:00:00",
        )
        manifest.write(out.with_suffix(".json"))
        return manifest

    monkeypatch.setattr(highlights, "render_reel", fake_reel)
    bad = client.post(f"/api/matches/{tracked_match_id}/highlights", json={"selection": "x"})
    assert bad.status_code == 400
    started = client.post(
        f"/api/matches/{tracked_match_id}/highlights",
        json={"selection": "picked", "points": ["s1g1p1"], "overlay": True},
    )
    assert started.status_code == 202 and started.get_json()["points"] == 1
    for _ in range(200):
        status = client.get(f"/api/matches/{tracked_match_id}/highlights").get_json()
        if status["job"] and status["job"]["state"] != "running":
            break
    assert status["job"]["state"] == "done"
    assert status["job"]["summary"]["resolution"] == "640x360"
    assert made[0][0] == "rec.mp4" and made[0][2] == ["s1g1p1"] and made[0][3] is True
    render = status["renders"][0]
    assert render["url"].startswith("/media/2026-08-21_Opponent/highlights/")
    assert render["duration_seconds"] == 4.0
    assert client.get(render["url"]).data == b"reel"


def test_an_unknown_export_format_is_refused_not_answered_as_json(
    client, staged, finalized_match_id
):
    for url in (
        f"/api/pending/{staged.name}/export?format=xml",
        f"/api/matches/{finalized_match_id}/export?format=CSV2",
    ):
        response = client.get(url)
        assert response.status_code == 400, url
        assert "json or csv" in response.get_json()["error"]


@pytest.mark.parametrize(
    "body",
    [
        ["picked"],
        {"selection": "picked", "points": "s1g1p1"},
        {"selection": "longest", "overlay": "false"},
        {"selection": "longest", "count": True},
    ],
)
def test_a_malformed_highlights_request_is_a_400_and_starts_nothing(
    client, monkeypatch, webapp_config, tracked_match_id, body
):
    folder = webapp_config.media_dir / "2026-08-21_Opponent"
    folder.mkdir(parents=True)
    (folder / "rec.mp4").write_bytes(b"video")

    def no_reel(*args, **kwargs):
        raise AssertionError("no reel for a malformed request")

    monkeypatch.setattr(highlights, "render_reel", no_reel)

    response = client.post(f"/api/matches/{tracked_match_id}/highlights", json=body)

    assert response.status_code == 400
