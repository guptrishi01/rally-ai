"""Tests for POST /api/setup-check, on synthetic court pictures only."""

from __future__ import annotations

import base64
import io

import cv2
import numpy as np

from tests.tracking.conftest import make_camera, render_court


def _png(image: np.ndarray) -> io.BytesIO:
    ok, encoded = cv2.imencode(".png", image[:, :, ::-1])
    assert ok
    return io.BytesIO(encoded.tobytes())


def _post(client, data):
    return client.post("/api/setup-check", data=data, content_type="multipart/form-data")


def test_a_photo_comes_back_with_a_verdict_and_a_preview(client):
    court = render_court(make_camera(height=2.47, back=5.0, aim_y=6.0))

    response = _post(
        client, {"setup_file": (_png(court), "../../setup shot.png"), "record": "1080p60"}
    )

    assert response.status_code == 200
    body = response.get_json()
    assert body["ok"] is True and body["ready"] is False
    assert body["source"]["name"] == "setup_shot.png"  # secure_filename'd
    assert body["source"]["record_size"] == [1920, 1080]
    assert body["advice"][0]["kind"] == "height"
    assert body["far_baseline"]["found"] is False
    prefix = "data:image/jpeg;base64,"
    assert body["preview"].startswith(prefix)
    assert base64.b64decode(body["preview"][len(prefix) :])[:2] == b"\xff\xd8"


def test_no_court_abstains_but_still_answers_200(client):
    blank = np.full((540, 960, 3), 80, dtype=np.uint8)

    response = _post(client, {"setup_file": (_png(blank), "blank.png")})

    body = response.get_json()
    assert response.status_code == 200
    assert body["ok"] is False and body["pose"] is None
    assert body["hints"] and body["preview"]


def test_missing_wrong_and_unreadable_uploads_are_refused(client):
    assert _post(client, {}).status_code == 400
    wrong = _post(client, {"setup_file": (io.BytesIO(b"x"), "notes.txt")})
    assert wrong.status_code == 400 and "not a photo or video" in wrong.get_json()["error"]
    mode = _post(client, {"setup_file": (io.BytesIO(b"x"), "a.png"), "record": "8k120"})
    assert mode.status_code == 400 and "Unknown recording mode" in mode.get_json()["error"]
    broken = _post(client, {"setup_file": (io.BytesIO(b"not an image"), "a.jpg")})
    assert broken.status_code == 422 and "HEIC" in broken.get_json()["error"]
