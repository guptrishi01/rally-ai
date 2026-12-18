"""Phone uploads of long recordings: an hour or more of iPhone footage.

Sizes used here are iPhone recording rates (Apple's own figures, Settings >
Camera > Record Video): 4K at 60 fps is about 400 MB a minute in HEVC and
440 MB in H.264 ("Most Compatible"), so 90 minutes is 36-40 GB.
"""

from __future__ import annotations

import hashlib
import io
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


# --- a refusal must reach a phone still sending the chunk ---------------
#
# Measured over a real socket (127.0.0.1, the body sent a second after the
# headers, as over Wi-Fi): when the laptop answered a chunk without reading
# its body, it closed the connection with the body unread and the client
# got "connection aborted" - never the answer. The phone treats that as the
# network dropping and waits for ever, so "not enough disk space", "over
# the limit" and "unpaired" never reached the person.


class _CountingStream(io.BytesIO):
    """A request body; how far the server read into it is its position."""

    def __init__(self, data: bytes):
        super().__init__(data)
        self.size = len(data)

    @property
    def consumed(self) -> int:
        return self.tell()


def _refused_chunk(client, token, submission_id, total, *, headers=None, environ=None):
    data = b"\x05" * (256 * 1024)
    stream = _CountingStream(data)
    response = client.put(
        f"/api/submissions/{submission_id}/files/a.mov",
        input_stream=stream,
        content_length=len(data),
        headers={
            **(headers if headers is not None else _auth(token)),
            "Content-Range": f"bytes 0-{len(data) - 1}/{total}",
            "Content-Length": str(len(data)),
            "X-Chunk-SHA256": hashlib.sha256(data).hexdigest(),
        },
        environ_base=environ or {},
    )
    return response, stream


def _practice_submission(client, token) -> str:
    created = client.post(
        "/api/submissions",
        json={"idempotency_key": "drain", "metadata": {"kind": "practice", "date": "2026-12-18"}},
        headers=_auth(token),
    )
    return created.get_json()["submission_id"]


def test_a_chunk_refused_for_disk_space_is_read_before_the_answer(client, token, monkeypatch):
    submission_id = _practice_submission(client, token)
    _free(monkeypatch, 1)
    response, stream = _refused_chunk(client, token, submission_id, 10 * _GB)
    assert response.status_code == 409
    assert stream.consumed == stream.size


def test_a_chunk_over_the_cap_is_read_before_the_answer(client, token):
    submission_id = _practice_submission(client, token)
    response, stream = _refused_chunk(client, token, submission_id, 300 * 1024**3)
    assert response.status_code == 400
    assert stream.consumed == stream.size


def test_a_chunk_from_an_unpaired_phone_is_read_before_the_answer(client, token):
    submission_id = _practice_submission(client, token)
    client.delete("/api/pair", json={"token": token})  # unpaired on the laptop
    response, stream = _refused_chunk(
        client, token, submission_id, 10 * _GB, environ={"REMOTE_ADDR": "192.168.1.50"}
    )
    assert response.status_code == 401
    assert stream.consumed == stream.size


def test_a_huge_body_is_not_read_just_to_refuse_it(client, token, webapp_config):
    """Draining is for a phone's own chunk; anything over the chunk cap is
    refused without reading it (the connection is closed instead)."""
    submission_id = _practice_submission(client, token)
    big = webapp_config.max_chunk_bytes + 1
    stream = _CountingStream(b"")
    response = client.put(
        f"/api/submissions/{submission_id}/files/a.mov",
        input_stream=stream,
        headers={
            **_auth(token),
            "Content-Range": f"bytes 0-{big - 1}/{big}",
            "Content-Length": str(big),
        },
    )
    assert response.status_code == 400


def test_an_unpaired_device_cannot_keep_the_laptop_awake(client, token, awake_calls):
    """Only a phone the laptop accepted holds off sleep: a refused request
    from the LAN (no token, a revoked one) must not."""
    for headers in ({}, {"Authorization": "Bearer not-a-token"}):
        response = client.put(
            "/api/submissions/abc/files/a.mov",
            data=b"x",
            headers={**headers, "Content-Range": "bytes 0-0/1"},
            environ_base={"REMOTE_ADDR": "192.168.1.50"},
        )
        assert response.status_code == 401
    assert awake_calls == []


def test_a_disk_that_fills_mid_upload_is_said_not_retried_for_ever(
    client, token, monkeypatch
):
    """The free-space check happens at a file's first chunk; something else
    (another upload, a tracking run) can fill the disk later. A chunk the
    disk cannot take must answer like the first-chunk check - 409, said in
    words - not a 500 the phone retries silently for ever. Nothing of it is
    recorded, so it is sent again once there is room."""
    import errno

    import webapp.submissions as submissions_module

    submission_id = _practice_submission(client, token)
    first = b"\x01" * 1000
    put = client.put(
        f"/api/submissions/{submission_id}/files/a.mov",
        data=first,
        headers={**_auth(token), "Content-Range": "bytes 0-999/2000",
                 "X-Chunk-SHA256": hashlib.sha256(first).hexdigest()},
    )
    assert put.status_code == 200

    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(submissions_module.shutil, "copyfileobj", full)
    second = b"\x02" * 1000
    refused = client.put(
        f"/api/submissions/{submission_id}/files/a.mov",
        data=second,
        headers={**_auth(token), "Content-Range": "bytes 1000-1999/2000",
                 "X-Chunk-SHA256": hashlib.sha256(second).hexdigest()},
    )
    assert refused.status_code == 409
    assert refused.get_json()["disk"] == "insufficient"
    assert "free" in refused.get_json()["error"]

    monkeypatch.undo()
    looked = client.get("/api/submissions", headers=_auth(token))
    assert looked.status_code == 200
    status = next(
        s for s in looked.get_json() if s["submission_id"] == submission_id
    )
    slot = next(f for f in status["files"] if f["slot"] == "a.mov")
    assert slot["missing_ranges"] == [[1000, 1999]]


def test_two_uploads_at_once_cannot_both_count_on_the_same_free_space(tmp_path, monkeypatch):
    """Two phones (or two sessions) each 30 GB, 45 GB free: one fits, the
    second does not - its first chunk must be refused then, not after
    both have filled the disk part-way. A submission's outstanding bytes
    are reserved for it until it is staged or dropped."""
    store = SubmissionStore(tmp_path)
    _free(monkeypatch, 45 * _GB)
    first, _ = store.create({"kind": "practice", "date": "2026-12-18"}, "one")
    second, _ = store.create({"kind": "practice", "date": "2026-12-18"}, "two")

    store.write_chunk(first.submission_id, "a.mov", 0, 2, 30 * _GB, b"abc")
    with pytest.raises(submissions_module.InsufficientSpace) as refused:
        store.write_chunk(second.submission_id, "b.mov", 0, 2, 30 * _GB, b"abc")
    assert "other uploads" in str(refused.value)

    # Once the first is dropped, its reservation goes with it.
    store.delete(first.submission_id)
    store.write_chunk(second.submission_id, "b.mov", 0, 2, 30 * _GB, b"abc")


def test_a_finished_upload_is_not_held_up_by_another_still_coming(tmp_path, monkeypatch):
    """At /complete the files are all here: staging needs this upload's own
    copy, and another upload that may never finish must not block it (if
    that one later runs out of room, it is told then)."""
    store = SubmissionStore(tmp_path)
    _free(monkeypatch, 45 * _GB)
    done, _ = store.create({"date": "2026-12-18", "opponent": "Alex", "result": "W"}, "done")
    coming, _ = store.create({"kind": "practice", "date": "2026-12-18"}, "coming")
    store.write_chunk(done.submission_id, "a.mov", 0, 2, 3, b"abc")
    store.write_chunk(coming.submission_id, "b.mov", 0, 2, 43 * _GB, b"abc")
    _free(monkeypatch, int(43.5 * _GB))  # something else used some since

    finished = store.get(done.submission_id)
    store.check_free_space(finished)  # /complete's check: passes
    with pytest.raises(submissions_module.InsufficientSpace):
        # A new file for it now would have to fit beside the other upload.
        store.check_free_space(finished, new_slot_bytes=1)



def test_a_chunk_cut_off_mid_body_is_not_an_error_after_the_answer(app, client, token, caplog):
    """Found by companion_soak --http: a request cut off mid-body was
    answered, and then the read-before-answering hook raised
    ClientDisconnected - an ERROR and two tracebacks for every dropped
    chunk. Nothing is left to read and nobody to answer; it must pass
    quietly. Over a real socket: the test client never disconnects."""
    import socket
    import threading
    import time

    from werkzeug.serving import make_server

    submission_id = _practice_submission(client, token)
    server = make_server("127.0.0.1", 0, app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with caplog.at_level("ERROR"):
            with socket.create_connection(("127.0.0.1", server.server_port), timeout=10) as sock:
                sock.sendall(
                    (
                        f"PUT /api/submissions/{submission_id}/files/a.mov HTTP/1.1\r\n"
                        f"Host: x\r\nAuthorization: Bearer {token}\r\n"
                        "Content-Range: bytes 0-4095/8192\r\nContent-Length: 4096\r\n\r\n"
                    ).encode()
                    + b"\x01" * 100  # then the phone loses the Wi-Fi
                )
                sock.shutdown(socket.SHUT_WR)
                sock.recv(4096)
            time.sleep(0.5)  # let the server finish with the request
    finally:
        server.shutdown()
    assert [r.getMessage() for r in caplog.records if r.levelname == "ERROR"] == []


def _backdate(store, submission_id, hours):
    import json
    from datetime import datetime, timedelta, timezone

    record = store.root / submission_id / "submission.json"
    data = json.loads(record.read_text(encoding="utf-8"))
    data["updated_at"] = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    record.write_text(json.dumps(data), encoding="utf-8")


def test_a_failed_upload_reserves_nothing(tmp_path, monkeypatch):
    """Critic P20: a failed submission is not coming; it must not hold space."""
    store = SubmissionStore(tmp_path)
    _free(monkeypatch, 45 * _GB)
    old, _ = store.create({"date": "2026-12-18", "opponent": "Alex", "result": "W"}, "old")
    store.write_chunk(old.submission_id, "a.mov", 0, 2, 20 * _GB, b"abc")
    store.mark_failed(old.submission_id, "staged copy did not verify")

    new, _ = store.create({"kind": "practice", "date": "2026-12-18"}, "new")
    store.write_chunk(new.submission_id, "b.mov", 0, 2, 30 * _GB, b"abc")


def test_an_upload_quiet_for_a_day_reserves_nothing(tmp_path, monkeypatch):
    """Critic P20: an abandoned upload must not hold its reservation for
    ever. After a day with no bytes it is no longer counted (if its phone
    comes back and the disk is full by then, it is told so at that chunk)."""
    store = SubmissionStore(tmp_path)
    _free(monkeypatch, 45 * _GB)
    old, _ = store.create({"date": "2026-12-18", "opponent": "Alex", "result": "W"}, "old")
    store.write_chunk(old.submission_id, "a.mov", 0, 2, 20 * _GB, b"abc")
    new, _ = store.create({"kind": "practice", "date": "2026-12-18"}, "new")

    _backdate(store, old.submission_id, hours=2)
    with pytest.raises(submissions_module.InsufficientSpace):
        store.write_chunk(new.submission_id, "b.mov", 0, 2, 30 * _GB, b"abc")

    _backdate(store, old.submission_id, hours=25)
    store.write_chunk(new.submission_id, "b.mov", 0, 2, 30 * _GB, b"abc")
