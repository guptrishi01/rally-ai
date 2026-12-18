"""Recording consent is checked by the laptop, not only by the phone's form.

The camera sees whoever is on court, so a phone upload is kept only with
the uploader's word that everyone filmed agreed (CLAUDE.md, Consent). The
tick rides in the submission's metadata (`recording_consent`, staged JSON
and submission record only - no schema change). /complete refuses without
it, in words the phone shows, and an upload made before the tick was sent
(already on the laptop, not yet completed) is not stranded: the phone
confirms with POST .../consent and completes, nothing sent again.
"""

from __future__ import annotations

import hashlib

import pytest

LAN = {"REMOTE_ADDR": "192.168.1.50"}
MATCH = {"date": "2026-08-21", "opponent": "Alex", "result": "W"}
PRACTICE = {"kind": "practice", "date": "2026-12-18"}
VIDEO = b"practice video bytes " * 64


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def phone(client):
    code = client.post("/api/companion/pairing").get_json()["code"]
    paired = client.post(
        "/api/pair", json={"code": code, "device_name": "iPhone"}, environ_base=LAN
    )
    return paired.get_json()["token"]


def _upload(client, token, metadata, slot, payload, key):
    created = client.post(
        "/api/submissions",
        json={"idempotency_key": key, "metadata": metadata},
        headers=_auth(token),
        environ_base=LAN,
    )
    assert created.status_code == 201, created.get_json()
    submission_id = created.get_json()["submission_id"]
    total = len(payload)
    put = client.put(
        f"/api/submissions/{submission_id}/files/{slot}",
        data=payload,
        headers={**_auth(token), "Content-Range": f"bytes 0-{total - 1}/{total}"},
        environ_base=LAN,
    )
    assert put.status_code == 200
    declared = client.post(
        f"/api/submissions/{submission_id}/files/{slot}/sha256",
        json={"sha256": hashlib.sha256(payload).hexdigest()},
        headers=_auth(token),
        environ_base=LAN,
    )
    assert declared.status_code == 200
    return submission_id


def _complete(client, token, submission_id):
    return client.post(
        f"/api/submissions/{submission_id}/complete", headers=_auth(token), environ_base=LAN
    )


@pytest.mark.parametrize(
    ("metadata", "words"),
    [(MATCH, "other player agreed"), (PRACTICE, "only you")],
    ids=["match", "practice"],
)
def test_complete_without_the_consent_tick_is_refused_in_words(
    client, phone, xlsx_bytes, metadata, words
):
    slot, payload = ("match.xlsx", xlsx_bytes) if "opponent" in metadata else ("wall.mov", VIDEO)
    submission_id = _upload(client, phone, metadata, slot, payload, "no-tick")

    refused = _complete(client, phone, submission_id)

    assert refused.status_code == 409
    body = refused.get_json()
    assert body["consent"] == "missing"
    assert words in body["error"]
    assert "nothing" in body["error"].lower()  # says nothing has to be sent again
    # Nothing was kept: no practice session, no staged match.
    assert client.get("/api/practice").get_json()["sessions"] == []
    assert client.get("/api/pending").get_json() == [] or all(
        "Alex" not in str(item) for item in client.get("/api/pending").get_json()
    )


def test_an_upload_made_before_the_tick_existed_can_be_confirmed_then_completed(
    client, phone, xlsx_bytes
):
    submission_id = _upload(client, phone, MATCH, "match.xlsx", xlsx_bytes, "old-upload")
    assert _complete(client, phone, submission_id).status_code == 409

    confirmed = client.post(
        f"/api/submissions/{submission_id}/consent",
        json={"recording_consent": True},
        headers=_auth(phone),
        environ_base=LAN,
    )
    assert confirmed.status_code == 200, confirmed.get_json()

    done = _complete(client, phone, submission_id)
    assert done.status_code == 200, done.get_json()
    assert done.get_json()["json_filename"]


def test_consent_must_be_a_yes(client, phone, xlsx_bytes):
    submission_id = _upload(client, phone, MATCH, "match.xlsx", xlsx_bytes, "no-yes")
    answer = client.post(
        f"/api/submissions/{submission_id}/consent",
        json={"recording_consent": False},
        headers=_auth(phone),
        environ_base=LAN,
    )
    assert answer.status_code == 400
    assert _complete(client, phone, submission_id).status_code == 409


def test_another_phone_cannot_confirm_for_this_one(client, phone, xlsx_bytes):
    submission_id = _upload(client, phone, MATCH, "match.xlsx", xlsx_bytes, "theirs")
    code = client.post("/api/companion/pairing").get_json()["code"]
    other = client.post(
        "/api/pair", json={"code": code, "device_name": "Other"}, environ_base=LAN
    ).get_json()["token"]
    answer = client.post(
        f"/api/submissions/{submission_id}/consent",
        json={"recording_consent": True},
        headers=_auth(other),
        environ_base=LAN,
    )
    assert answer.status_code == 404


@pytest.mark.parametrize("metadata", [MATCH, PRACTICE], ids=["match", "practice"])
def test_the_tick_sent_with_the_details_is_kept_and_completes(
    client, phone, xlsx_bytes, metadata
):
    slot, payload = ("match.xlsx", xlsx_bytes) if "opponent" in metadata else ("wall.mov", VIDEO)
    submission_id = _upload(
        client, phone, {**metadata, "recording_consent": True}, slot, payload, "ticked"
    )
    done = _complete(client, phone, submission_id)
    assert done.status_code == 200, done.get_json()


def test_the_laptop_stage_button_is_refused_the_same_way(client, phone, xlsx_bytes):
    submission_id = _upload(client, phone, MATCH, "match.xlsx", xlsx_bytes, "laptop")
    staged = client.post(f"/api/companion/submissions/{submission_id}/stage")
    assert staged.status_code == 409
    assert staged.get_json()["consent"] == "missing"
