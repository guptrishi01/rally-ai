"""Phone uploads of long recordings: an hour or more of iPhone footage.

Sizes used here are iPhone recording rates (Apple's own figures, Settings >
Camera > Record Video): 4K at 60 fps is about 400 MB a minute in HEVC and
440 MB in H.264 ("Most Compatible"), so 90 minutes is 36-40 GB.
"""

from __future__ import annotations

import hashlib
import shutil

import pytest

from webapp import submissions as submissions_module
from webapp.config import WebAppConfig
from webapp.pairing import PairingStore
from webapp.submissions import SubmissionError, SubmissionStore

_GB = 1_000_000_000
NINETY_MINUTES_4K60_H264 = 90 * 440 * 1_000_000  # 39.6 GB


@pytest.fixture(autouse=True)
def _roomy_disk(monkeypatch):
    def fake_disk_usage(path):
        return shutil._ntuple_diskusage(1000 * _GB, 100 * _GB, 900 * _GB)

    monkeypatch.setattr(submissions_module.shutil, "disk_usage", fake_disk_usage)


@pytest.fixture
def token(client, webapp_config) -> str:
    code = PairingStore(webapp_config.pairing_path).new_code()
    response = client.post("/api/pair", json={"code": code, "device_name": "iPhone"})
    return response.get_json()["token"]


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _first_chunk(client, token, submission_id, slot, total):
    data = b"\x00" * 1024
    return client.put(
        f"/api/submissions/{submission_id}/files/{slot}",
        data=data,
        headers={
            **_auth(token),
            "Content-Range": f"bytes 0-1023/{total}",
            "X-Chunk-SHA256": hashlib.sha256(data).hexdigest(),
        },
    )


@pytest.mark.parametrize(
    "metadata",
    [
        {"kind": "practice", "date": "2026-12-18"},
        {"date": "2026-12-18", "opponent": "Alex", "result": "W"},
    ],
    ids=["practice", "match"],
)
def test_a_ninety_minute_4k60_recording_is_accepted(client, token, metadata):
    created = client.post(
        "/api/submissions",
        json={"idempotency_key": "long-1", "metadata": metadata},
        headers=_auth(token),
    )
    submission_id = created.get_json()["submission_id"]

    response = _first_chunk(client, token, submission_id, "IMG_0001.MOV", NINETY_MINUTES_4K60_H264)

    assert response.status_code == 200, response.get_json()


def test_the_submission_cap_is_its_own_setting_not_the_request_cap():
    config = WebAppConfig()
    # Two hours of 4K60 H.264 must fit; the request cap (one 8 MB chunk per
    # request) is a different thing and stays as it was.
    assert config.max_submission_bytes >= 2 * 60 * 440 * 1_000_000
    assert config.max_content_length == 32 * 1024**3


def test_over_the_cap_is_said_in_gigabytes(tmp_path):
    store = SubmissionStore(tmp_path, max_submission_bytes=10 * _GB)
    submission, _ = store.create({}, "key")

    with pytest.raises(SubmissionError) as refused:
        store.write_chunk(submission.submission_id, "big.mov", 0, 2, 12 * _GB, b"abc")

    assert "12.0 GB" in str(refused.value)
    assert "10.0 GB" in str(refused.value)


def _free(monkeypatch, free_bytes):
    def fake_disk_usage(path):
        return shutil._ntuple_diskusage(1000 * _GB, 1000 * _GB - free_bytes, free_bytes)

    monkeypatch.setattr(submissions_module.shutil, "disk_usage", fake_disk_usage)


@pytest.mark.parametrize(
    ("metadata", "accepted"),
    [
        ({"kind": "practice", "date": "2026-12-18"}, True),
        ({"date": "2026-12-18", "opponent": "Alex", "result": "W"}, False),
    ],
    ids=["practice-is-moved", "match-is-copied"],
)
def test_a_practice_video_needs_its_size_free_once_not_twice(
    client, token, monkeypatch, metadata, accepted
):
    """A practice video is moved into its session, never copied, so the
    laptop needs its size free once (plus the margin); a match is still
    copied while staging and needs it twice."""
    size = 12 * _GB
    _free(monkeypatch, int(1.5 * size) + submissions_module.DISK_MARGIN_BYTES)
    created = client.post(
        "/api/submissions",
        json={"idempotency_key": "disk-1", "metadata": metadata},
        headers=_auth(token),
    )
    submission_id = created.get_json()["submission_id"]

    response = _first_chunk(client, token, submission_id, "IMG_0002.MOV", size)

    if accepted:
        assert response.status_code == 200, response.get_json()
    else:
        assert response.status_code == 409
        assert response.get_json()["disk"] == "insufficient"


def test_a_practice_video_still_needs_its_own_size_free(client, token, monkeypatch):
    size = 12 * _GB
    _free(monkeypatch, size)  # no margin left
    created = client.post(
        "/api/submissions",
        json={"idempotency_key": "disk-2", "metadata": {"kind": "practice", "date": "2026-12-18"}},
        headers=_auth(token),
    )
    response = _first_chunk(client, token, created.get_json()["submission_id"], "a.mov", size)
    assert response.status_code == 409
    assert "13.0 GB" in response.get_json()["error"]


# --- the laptop stays awake while a phone is sending --------------------


def test_stay_awake_resets_the_idle_timer_on_windows():
    import sys

    from webapp import awake

    assert awake.stay_awake() is (sys.platform == "win32")


def test_stay_awake_does_nothing_elsewhere(monkeypatch):
    from webapp import awake

    monkeypatch.setattr(awake.sys, "platform", "linux")
    assert awake.stay_awake() is False


@pytest.fixture
def awake_calls(monkeypatch) -> list:
    from webapp import awake

    calls: list = []
    monkeypatch.setattr(awake, "stay_awake", lambda: calls.append(1) or True)
    return calls


def test_every_chunk_keeps_the_laptop_awake(client, token, awake_calls):
    created = client.post(
        "/api/submissions",
        json={"idempotency_key": "awake-1", "metadata": {"kind": "practice", "date": "2026-12-18"}},
        headers=_auth(token),
    )
    submission_id = created.get_json()["submission_id"]
    payload = b"\x01" * 3000
    for start in range(0, 3000, 1000):
        piece = payload[start : start + 1000]
        response = client.put(
            f"/api/submissions/{submission_id}/files/a.mov",
            data=piece,
            headers={
                **_auth(token),
                "Content-Range": f"bytes {start}-{start + 999}/3000",
                "X-Chunk-SHA256": hashlib.sha256(piece).hexdigest(),
            },
        )
        assert response.status_code == 200
    assert len(awake_calls) >= 3
    before = len(awake_calls)

    declared = client.post(
        f"/api/submissions/{submission_id}/files/a.mov/sha256",
        json={"sha256": hashlib.sha256(payload).hexdigest()},
        headers=_auth(token),
    )
    assert declared.status_code == 200
    done = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))
    assert done.status_code == 200, done.get_json()
    assert len(awake_calls) >= before + 2


class _Killed(BaseException):
    """The laptop's process dying mid-request: no except-Exception cleanup runs."""


def test_a_laptop_killed_mid_staging_an_export_lets_the_phone_finish(
    client, token, xlsx_bytes, import_config, webapp_config, monkeypatch
):
    created = client.post(
        "/api/submissions",
        json={"idempotency_key": "kill-1",
              "metadata": {"date": "2026-08-06", "opponent": "Alex", "result": "W"}},
        headers=_auth(token),
    )
    submission_id = created.get_json()["submission_id"]
    video = b"video bytes " * 500
    for slot, payload in (("set1.xlsx", xlsx_bytes), ("set1.mp4", video)):
        put = client.put(
            f"/api/submissions/{submission_id}/files/{slot}",
            data=payload,
            headers={
                **_auth(token),
                "Content-Range": f"bytes 0-{len(payload) - 1}/{len(payload)}",
                "X-Chunk-SHA256": hashlib.sha256(payload).hexdigest(),
            },
        )
        assert put.status_code == 200
        client.post(
            f"/api/submissions/{submission_id}/files/{slot}/sha256",
            json={"sha256": hashlib.sha256(payload).hexdigest()},
            headers=_auth(token),
        )

    def killed(*args, **kwargs):
        raise _Killed

    monkeypatch.setattr(SubmissionStore, "mark_staged", killed)
    with pytest.raises(_Killed):
        client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))
    monkeypatch.undo()
    _free(monkeypatch, 900 * _GB)

    from webapp.app import create_app

    restarted = create_app(import_config, webapp_config).test_client()
    again = restarted.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))

    assert again.status_code == 200, again.get_json()
    assert again.get_json()["json_filename"]
