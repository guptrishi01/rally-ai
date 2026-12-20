"""Footage review routes for a staged, tracked match (experimental).

`GET /api/pending/<file>/footage-review` is the document the page reads
(`outputs.match_review`), gzipped when the browser accepts it, with whether
the recording can be played and, if not, why. `.../footage-review/video`
streams the recording with range requests. Both answer the laptop only, and
a match imported from SwingVision is refused, as the highlight reels refuse
it.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import replace
from pathlib import Path

import pytest

from outputs import match_review as mr
from swingvision_import.review import save_pending
from tests.outputs.conftest import build_record
from webapp import companion
from webapp.app import create_app

_LAN = {"REMOTE_ADDR": "192.168.1.50"}
VIDEO = bytes(range(256)) * 20  # 5120 bytes


@pytest.fixture(autouse=True)
def fixed_addresses(monkeypatch):
    monkeypatch.setattr(companion, "lan_addresses", lambda: ["192.168.1.23"])


@pytest.fixture
def staged(import_config, webapp_config) -> Path:
    path = save_pending(build_record(), import_config.pending_dir)
    folder = webapp_config.media_dir / "2026-08-21_Opponent"
    folder.mkdir(parents=True)
    (folder / "rec.mp4").write_bytes(VIDEO)
    return path


def _url(staged: Path, tail: str = "") -> str:
    return f"/api/pending/{staged.name}/footage-review{tail}"


def test_the_document_for_a_tracked_match(client, staged):
    response = client.get(_url(staged))
    assert response.status_code == 200
    doc = response.get_json()
    assert doc["schema"] == mr.SCHEMA and doc["experimental"] is True
    assert doc["video"]["url"] == _url(staged, "/video")
    assert doc["video_available"] is True and doc["video_problem"] is None
    assert doc["json_filename"] == staged.name
    assert doc["counts"]["points"] == 5


def test_the_document_is_gzipped_when_the_browser_accepts_it(client, staged):
    plain = client.get(_url(staged)).get_json()
    zipped = client.get(_url(staged), headers={"Accept-Encoding": "gzip"})
    assert zipped.headers["Content-Encoding"] == "gzip"
    assert json.loads(gzip.decompress(zipped.data)) == plain


def test_a_missing_recording_is_said_not_hidden(client, staged, webapp_config):
    (webapp_config.media_dir / "2026-08-21_Opponent" / "rec.mp4").unlink()
    doc = client.get(_url(staged)).get_json()
    assert doc["video_available"] is False
    assert "not on disk" in doc["video_problem"]
    # The figures and the court map still load: they do not need the picture.
    assert doc["summary"]["points_started"] == 5
    assert client.get(_url(staged, "/video")).status_code == 404


def test_a_swingvision_import_is_refused(client, import_config):
    record = build_record()
    record.tracking = None
    path = save_pending(record, import_config.pending_dir)
    response = client.get(_url(path))
    assert response.status_code == 409
    assert "own tracking" in response.get_json()["error"]
    assert client.get(_url(path, "/video")).status_code == 409


def test_an_unknown_or_hostile_file_is_a_404(client, staged):
    assert client.get("/api/pending/nope.json/footage-review").status_code == 404
    assert client.get("/api/pending/..%2F..%2Fsecrets.json/footage-review").status_code == 404


def test_the_video_is_served_with_range_requests(client, staged):
    part = client.get(_url(staged, "/video"), headers={"Range": "bytes=100-199"})
    assert part.status_code == 206 and part.data == VIDEO[100:200]
    assert part.headers["Content-Range"] == f"bytes 100-199/{len(VIDEO)}"
    assert part.mimetype == "video/mp4"


def test_the_video_is_served_from_a_relative_media_folder(
    import_config, webapp_config, staged, monkeypatch
):
    monkeypatch.chdir(webapp_config.media_dir.parent)
    relative = replace(webapp_config, media_dir=Path(webapp_config.media_dir.name))
    app = create_app(import_config, relative)
    response = app.test_client().get(_url(staged, "/video"), headers={"Range": "bytes=0-9"})
    assert response.status_code == 206 and response.data == VIDEO[:10]


@pytest.mark.parametrize("tail", ["", "/video"])
def test_the_routes_answer_only_the_laptop(client, staged, tail):
    assert client.get(_url(staged, tail), environ_base=_LAN).status_code == 401  # unpaired
    code = client.post("/api/companion/pairing").get_json()["code"]
    token = client.post(
        "/api/pair", json={"code": code, "device_name": "phone"}, environ_base=_LAN
    ).get_json()["token"]
    paired = client.get(
        _url(staged, tail), environ_base=_LAN, headers={"Authorization": f"Bearer {token}"}
    )
    assert paired.status_code == 403


@pytest.mark.parametrize("text", ["{not json", '{"date": 3}', "[]"])
@pytest.mark.parametrize("tail", ["", "/video"])
def test_a_corrupt_staged_file_is_said_not_a_500(client, staged, text, tail):
    """Critic round 3 (R3-X8): a damaged staged file answered 500."""
    staged.write_text(text, encoding="utf-8")
    response = client.get(_url(staged, tail))
    assert response.status_code == 422
    assert "could not be read" in response.get_json()["error"]
