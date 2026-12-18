"""API tests for the phone companion's submissions surface (Phase 1).

Everything here goes through the real Flask app built by create_app() with
injected test config, exactly like tests/webapp/test_app.py - no route
logic is exercised in isolation, and no test touches the real Anthropic
API (the submissions path never constructs a client at all).
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import threading
from pathlib import Path

import pytest
from openpyxl import load_workbook

from swingvision_import.pipeline import SwingVisionImportPipeline
from swingvision_import.review import load_pending, unresolved_flags
from webapp import submissions as submissions_module
from webapp.api import STAGING_OS_ERROR, _staging_failure_reason
from webapp.app import create_app
from webapp.pairing import PairingStore
from webapp.submissions import (
    DISK_MARGIN_BYTES,
    InsufficientSpace,
    Submission,
    SubmissionError,
    SubmissionStore,
)

_METADATA = {
    "recording_consent": True,
    "date": "2026-08-06",
    "opponent": "Alex",
    "result": "W",
    "location": "Riverside",
    "energy_rating": 4,
    "mental_rating": 3,
    "pros": "Served well",
    "cons": "Second serve",
    "notes": "Windy",
    "reviewer_note": "part 2 restarts mid-game",
}


def _mint_code(webapp_config) -> str:
    """Mints a pairing code the way the laptop's own UI will."""
    return PairingStore(
        webapp_config.pairing_path, code_ttl_seconds=webapp_config.pairing_code_ttl_seconds
    ).new_code()


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _create(client, token: str, *, key: str = "key-1", **overrides):
    body = dict(_METADATA)
    body.update(overrides)
    return client.post(
        "/api/submissions",
        json={"idempotency_key": key, "metadata": body},
        headers=_auth(token),
    )


def _put_chunk(client, token, submission_id, slot, data, start, total, *, sha256=True):
    """Sends one chunk; `sha256` adds its X-Chunk-SHA256 (True = the right one)."""
    end = start + len(data) - 1
    headers = {**_auth(token), "Content-Range": f"bytes {start}-{end}/{total}"}
    if sha256:
        headers["X-Chunk-SHA256"] = (
            hashlib.sha256(data).hexdigest() if sha256 is True else str(sha256)
        )
    return client.put(
        f"/api/submissions/{submission_id}/files/{slot}", data=data, headers=headers
    )


def _declare(client, token, submission_id, slot, payload_or_digest):
    """Declares a file's whole-file SHA-256, as the phone does after sending it."""
    digest = (
        hashlib.sha256(payload_or_digest).hexdigest()
        if isinstance(payload_or_digest, bytes)
        else payload_or_digest
    )
    return client.post(
        f"/api/submissions/{submission_id}/files/{slot}/sha256",
        json={"sha256": digest},
        headers=_auth(token),
    )


def _upload_whole(client, token, submission_id, slot, payload, *, chunk_size=4096, declare=True):
    """Pushes a whole file as consecutive chunks and declares its SHA-256, like the PWA."""
    total = len(payload)
    for start in range(0, total, chunk_size):
        response = _put_chunk(
            client, token, submission_id, slot, payload[start : start + chunk_size], start, total
        )
        assert response.status_code == 200, response.get_json()
    if declare:
        declared = _declare(client, token, submission_id, slot, payload)
        assert declared.status_code == 200, declared.get_json()
        assert declared.get_json()["verified"] is True
    return response


@pytest.fixture
def token(client, webapp_config) -> str:
    response = client.post(
        "/api/pair", json={"code": _mint_code(webapp_config), "device_name": "iPhone"}
    )
    assert response.status_code == 200
    return response.get_json()["token"]


# --- Pairing ---------------------------------------------------------------


def test_pairing_exchanges_a_code_for_a_device_token(client, webapp_config):
    response = client.post(
        "/api/pair", json={"code": _mint_code(webapp_config), "device_name": "iPhone"}
    )

    assert response.status_code == 200
    body = response.get_json()
    assert body["token"]
    assert body["device_name"] == "iPhone"


def test_pairing_rejects_an_unknown_code(client):
    response = client.post("/api/pair", json={"code": "000000", "device_name": "iPhone"})

    assert response.status_code == 401
    assert "code" in response.get_json()["error"].lower()


def test_a_pairing_code_can_only_be_redeemed_once(client, webapp_config):
    code = _mint_code(webapp_config)
    assert client.post("/api/pair", json={"code": code}).status_code == 200

    second = client.post("/api/pair", json={"code": code})

    assert second.status_code == 401


def test_pairing_rejects_an_expired_code(client, webapp_config):
    store = PairingStore(webapp_config.pairing_path, code_ttl_seconds=-1)
    code = store.new_code()

    response = client.post("/api/pair", json={"code": code})

    assert response.status_code == 401


# --- Token auth ------------------------------------------------------------


def test_submissions_reject_an_unpaired_request(client):
    assert client.get("/api/submissions").status_code == 401
    assert client.post("/api/submissions", json={}).status_code == 401
    assert client.put("/api/submissions/abc/files/x.xlsx", data=b"x").status_code == 401
    assert client.post("/api/submissions/abc/complete").status_code == 401
    assert client.delete("/api/submissions/abc").status_code == 401


def test_submissions_reject_a_bogus_token(client):
    response = client.get("/api/submissions", headers=_auth("not-a-real-token"))

    assert response.status_code == 401


def test_a_revoked_token_stops_working(client, webapp_config, token):
    assert client.get("/api/submissions", headers=_auth(token)).status_code == 200
    store = PairingStore(webapp_config.pairing_path)
    assert store.revoke(token) is True

    assert client.get("/api/submissions", headers=_auth(token)).status_code == 401


# --- Create / list / validate ---------------------------------------------


def test_create_submission_lands_in_awaiting_files(client, token):
    response = _create(client, token)

    assert response.status_code == 201
    body = response.get_json()
    assert body["state"] == "awaiting_files"
    assert body["submission_id"]
    assert body["metadata"]["opponent"] == "Alex"
    assert body["metadata"]["reviewer_note"] == "part 2 restarts mid-game"


def test_create_submission_requires_valid_metadata(client, token):
    assert _create(client, token, date="06/08/2026").status_code == 400
    assert _create(client, token, opponent="").status_code == 400
    assert _create(client, token, result="draw").status_code == 400
    assert _create(client, token, energy_rating=9).status_code == 400
    assert _create(client, token, first_server_set1="nobody").status_code == 400


def test_an_unreadable_final_score_is_a_plain_english_400(client, token):
    response = _create(client, token, final_score="won easily")

    assert response.status_code == 400
    error = response.get_json()["error"]
    assert error.startswith("Final score: cannot read the score")
    assert "6-4" in error
    assert client.get("/api/submissions", headers=_auth(token)).get_json() == []


@pytest.mark.parametrize("score", ["6-4, 4-6, 6-4, 6-4", "6-4 6-4 6-4 6-4 6-4"])
def test_a_final_score_of_more_than_three_sets_is_refused(client, token, score):
    response = _create(client, token, final_score=score)

    assert response.status_code == 400
    error = response.get_json()["error"]
    assert error.startswith("Final score:")
    assert "at most 3" in error
    assert client.get("/api/submissions", headers=_auth(token)).get_json() == []


@pytest.mark.parametrize(
    ("result", "score"),
    [("L", "6-4, 6-3"), ("W", "4-6, 3-6"), ("W", "6-4, 3-6, 7-10"), ("l", "7-6(2), 6-2")],
)
def test_a_result_the_score_contradicts_is_refused(client, token, result, score):
    response = _create(client, token, result=result, final_score=score)

    assert response.status_code == 400
    error = response.get_json()["error"]
    assert error.startswith("Final score:")
    assert "your games first" in error
    assert "retired or stopped early, leave the final score blank" in error
    assert client.get("/api/submissions", headers=_auth(token)).get_json() == []


@pytest.mark.parametrize(
    ("result", "score"),
    # Lost while ahead on finished sets; won by the opponent's retirement
    # while behind. Both are refused with a score, and both go through blank.
    [("L", "6-4, 3-2"), ("W", "4-6, 2-1")],
)
def test_a_retired_or_stopped_match_is_told_to_leave_the_score_blank(client, token, result, score):
    refused = _create(client, token, key="with-score", result=result, final_score=score)

    assert refused.status_code == 400
    error = refused.get_json()["error"]
    assert error.startswith("Final score:")
    assert "retired or stopped early, leave the final score blank" in error

    accepted = _create(client, token, key="blank-score", result=result, final_score="")

    assert accepted.status_code == 201, accepted.get_json()
    assert "final_score" not in accepted.get_json()["metadata"]


@pytest.mark.parametrize(
    ("result", "score"),
    [
        ("L", "4-6, 6-3, 4-6"),
        ("W", "7-6(2), 6-2"),
        ("W", "6-4, 4-6, 10-8"),
        # Sets level (a match stopped early) and an unfinished set count
        # for nobody, so neither result is contradicted.
        ("L", "6-4, 4-6"),
        ("W", "6-4, 4-6, 2-1"),
        ("L", "3-2"),
    ],
)
def test_a_result_the_score_agrees_with_is_accepted(client, token, result, score):
    response = _create(client, token, result=result, final_score=score)

    assert response.status_code == 201, response.get_json()
    assert response.get_json()["metadata"]["final_score"] == score


def test_the_web_form_refuses_a_score_that_contradicts_the_result(
    client, xlsx_bytes, import_config
):
    response = client.post(
        "/api/import",
        data={
            "xlsx_file": (io.BytesIO(xlsx_bytes), "export.xlsx"),
            "date": "2026-08-06",
            "opponent": "Alex",
            "result": "L",
            "final_score": "6-4, 6-3",
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    error = response.get_json()["error"]
    assert error.startswith("Final score:")
    assert "retired or stopped early, leave the final score blank" in error
    assert not list(import_config.pending_dir.glob("*.json"))


def test_the_web_form_refuses_a_score_of_more_than_three_sets(client, xlsx_bytes, import_config):
    response = client.post(
        "/api/import",
        data={
            "xlsx_file": (io.BytesIO(xlsx_bytes), "export.xlsx"),
            "date": "2026-08-06",
            "opponent": "Alex",
            "result": "W",
            "final_score": "6-4, 4-6, 6-4, 6-4",
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    assert response.get_json()["error"].startswith("Final score:")
    assert not list(import_config.pending_dir.glob("*.json"))


def test_a_final_score_that_is_not_text_is_refused(client, token):
    response = _create(client, token, final_score=64)

    assert response.status_code == 400
    assert response.get_json()["error"].startswith("Final score must be written as text")


def test_final_score_and_no_ad_are_kept_in_the_metadata(client, token):
    body = _create(client, token, final_score="  6-4, 6-3 ", no_ad=True).get_json()

    assert body["metadata"]["final_score"] == "6-4, 6-3"
    assert body["metadata"]["no_ad"] is True


@pytest.mark.parametrize("value", [None, "", False, "false", "off", "0"])
def test_an_unticked_no_ad_box_is_left_out(client, token, value):
    body = _create(client, token, no_ad=value, final_score="   ").get_json()

    assert "no_ad" not in body["metadata"]
    assert "final_score" not in body["metadata"]


@pytest.mark.parametrize("value", ["on", "TRUE", "1"])
def test_a_ticked_no_ad_box_may_arrive_as_form_text(client, token, value):
    assert _create(client, token, no_ad=value).get_json()["metadata"]["no_ad"] is True


@pytest.mark.parametrize("value", ["maybe", 1, ["on"]])
def test_no_ad_must_be_a_yes_or_no_answer(client, token, value):
    response = _create(client, token, no_ad=value)

    assert response.status_code == 400
    assert response.get_json()["error"] == "no_ad must be true or false."


def test_create_submission_requires_an_idempotency_key(client, token):
    response = client.post("/api/submissions", json={"metadata": _METADATA}, headers=_auth(token))

    assert response.status_code == 400


def test_a_repeated_idempotency_key_returns_the_existing_submission(client, token):
    first = _create(client, token, key="same-key")
    assert first.status_code == 201

    second = _create(client, token, key="same-key", opponent="Someone Else")

    assert second.status_code == 200
    assert second.get_json()["submission_id"] == first.get_json()["submission_id"]
    # The original metadata wins - a retry must not rewrite what was accepted.
    assert second.get_json()["metadata"]["opponent"] == "Alex"
    assert len(client.get("/api/submissions", headers=_auth(token)).get_json()) == 1


def test_list_submissions_reports_state_and_per_slot_progress(client, token, xlsx_bytes):
    submission_id = _create(client, token).get_json()["submission_id"]
    _put_chunk(client, token, submission_id, "export.xlsx", xlsx_bytes[:10], 0, len(xlsx_bytes))

    listed = client.get("/api/submissions", headers=_auth(token)).get_json()

    assert len(listed) == 1
    assert listed[0]["state"] == "uploading"
    slot = listed[0]["files"][0]
    assert slot["slot"] == "export.xlsx"
    assert slot["received_bytes"] == 10
    assert slot["total_bytes"] == len(xlsx_bytes)
    assert slot["complete"] is False
    assert slot["next_offset"] == 10


# --- Chunked upload --------------------------------------------------------


def test_chunks_may_arrive_out_of_order(client, token):
    submission_id = _create(client, token).get_json()["submission_id"]
    payload = b"0123456789"

    _put_chunk(client, token, submission_id, "clip.mp4", payload[5:], 5, 10)
    _put_chunk(client, token, submission_id, "clip.mp4", payload[:5], 0, 10)

    slot = client.get("/api/submissions", headers=_auth(token)).get_json()[0]["files"][0]
    assert slot["complete"] is True
    assert slot["received_bytes"] == 10


def test_resending_an_identical_chunk_is_a_no_op(client, token):
    submission_id = _create(client, token).get_json()["submission_id"]

    _put_chunk(client, token, submission_id, "clip.mp4", b"abcde", 0, 10)
    repeat = _put_chunk(client, token, submission_id, "clip.mp4", b"abcde", 0, 10)

    assert repeat.status_code == 200
    assert repeat.get_json()["received_bytes"] == 5  # not 10
    assert repeat.get_json()["duplicate"] is True


def test_an_interrupted_upload_resumes_from_the_reported_offset(client, token, xlsx_bytes):
    """The phone's recovery path: it lost the connection part-way, asks the
    server what it already has, and sends only the rest."""
    submission_id = _create(client, token).get_json()["submission_id"]
    total = len(xlsx_bytes)
    _put_chunk(client, token, submission_id, "export.xlsx", xlsx_bytes[:1000], 0, total)

    slot = client.get("/api/submissions", headers=_auth(token)).get_json()[0]["files"][0]
    resume_at = slot["next_offset"]
    assert resume_at == 1000
    rest = xlsx_bytes[resume_at:]
    _put_chunk(client, token, submission_id, "export.xlsx", rest, resume_at, total)

    done = client.get("/api/submissions", headers=_auth(token)).get_json()[0]["files"][0]
    assert done["complete"] is True
    assert done["received_bytes"] == total


def test_a_malformed_content_range_is_rejected(client, token):
    submission_id = _create(client, token).get_json()["submission_id"]

    missing = client.put(
        f"/api/submissions/{submission_id}/files/clip.mp4", data=b"abc", headers=_auth(token)
    )
    assert missing.status_code == 400

    nonsense = client.put(
        f"/api/submissions/{submission_id}/files/clip.mp4",
        data=b"abc",
        headers={**_auth(token), "Content-Range": "bytes lots"},
    )
    assert nonsense.status_code == 400


def test_a_chunk_whose_length_disagrees_with_its_range_is_rejected(client, token):
    submission_id = _create(client, token).get_json()["submission_id"]

    response = client.put(
        f"/api/submissions/{submission_id}/files/clip.mp4",
        data=b"abc",
        headers={**_auth(token), "Content-Range": "bytes 0-9/10"},
    )

    assert response.status_code == 400


def test_a_chunk_changing_a_slots_total_size_is_rejected(client, token):
    submission_id = _create(client, token).get_json()["submission_id"]
    _put_chunk(client, token, submission_id, "clip.mp4", b"abcde", 0, 10)

    response = _put_chunk(client, token, submission_id, "clip.mp4", b"fghij", 5, 99)

    assert response.status_code == 409


def test_a_chunk_for_an_unknown_submission_404s(client, token):
    response = _put_chunk(client, token, "0" * 32, "clip.mp4", b"abc", 0, 3)

    assert response.status_code == 404


def test_a_hostile_slot_name_cannot_escape_the_submissions_directory(
    client, token, webapp_config, tmp_path
):
    submission_id = _create(client, token).get_json()["submission_id"]

    # A Windows-style traversal survives URL routing as one path segment,
    # so it reaches the handler and has to be refused there.
    backslashed = client.put(
        f"/api/submissions/{submission_id}/files/..%5C..%5Cevil.xlsx",
        data=b"abc",
        headers={**_auth(token), "Content-Range": "bytes 0-2/3"},
    )
    assert backslashed.status_code == 400

    # A POSIX-style one is collapsed by URL normalisation before it ever
    # matches this route - so it can't reach the handler, and doesn't.
    slashed = client.put(
        f"/api/submissions/{submission_id}/files/..%2F..%2Fevil.xlsx",
        data=b"abc",
        headers={**_auth(token), "Content-Range": "bytes 0-2/3"},
    )
    assert slashed.status_code != 200

    assert not (tmp_path / "evil.xlsx").exists()
    assert not (webapp_config.submissions_dir / "evil.xlsx").exists()
    assert [p.name for p in (webapp_config.submissions_dir / submission_id).iterdir()] == [
        "submission.json"
    ]


# --- Complete --------------------------------------------------------------


def test_complete_refuses_while_a_slot_is_incomplete(client, token, xlsx_bytes):
    submission_id = _create(client, token).get_json()["submission_id"]
    _put_chunk(client, token, submission_id, "export.xlsx", xlsx_bytes[:50], 0, len(xlsx_bytes))

    response = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))

    assert response.status_code == 409
    assert "export.xlsx" in response.get_json()["error"]


def test_complete_without_an_export_asks_for_the_trackers_answers(client, token):
    """No export means "track the video" (tests/webapp/test_video_only.py),
    which needs the player's name and starting end - asked for in words."""
    submission_id = _create(client, token).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "clip.mp4", b"fake video bytes")

    response = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))

    assert response.status_code == 400
    assert "your own name" in response.get_json()["error"]


def test_the_full_lifecycle_stages_a_pending_json(
    client, token, xlsx_bytes, import_config, webapp_config
):
    submission_id = _create(client, token).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "export.xlsx", xlsx_bytes, chunk_size=2048)
    _upload_whole(client, token, submission_id, "clip.mp4", b"fake video bytes")

    response = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))

    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert body["state"] == "staged"
    assert body["json_filename"] == "2026-08-06_Alex.json"
    assert body["flags"]

    json_path = import_config.pending_dir / "2026-08-06_Alex.json"
    assert json_path.exists()
    record = load_pending(json_path)
    assert record.location == "Riverside"
    assert record.energy_rating == 4
    assert record.reviewer_note == "part 2 restarts mid-game"
    # The same archiving and media rules the browser upload path uses.
    assert sorted(p.name for p in webapp_config.uploads_dir.iterdir()) == [
        "2026-08-06_Alex_exports.zip"
    ]
    clip = webapp_config.media_dir / "2026-08-06_Alex" / "clip.mp4"
    assert clip.read_bytes() == b"fake video bytes"
    # The staging area is emptied once the files have moved.
    assert not any((webapp_config.submissions_dir / submission_id).glob("*.xlsx"))


def test_a_phone_submission_carries_its_score_and_format_into_staging(
    client, token, xlsx_bytes, import_config
):
    created = _create(client, token, final_score="6-4, 6-3", no_ad=True)
    submission_id = created.get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "export.xlsx", xlsx_bytes)

    response = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))

    assert response.status_code == 200, response.get_json()
    record = load_pending(import_config.pending_dir / response.get_json()["json_filename"])
    assert record.ad_scoring is False
    target = record.games_review["target"]
    assert target["source"] == "entered"
    assert [(s["games_won"], s["games_lost"]) for s in target["sets"]] == [(6, 4), (6, 3)]


def test_a_phone_submission_without_a_score_keeps_advantage_scoring(
    client, token, xlsx_bytes, import_config
):
    submission_id = _create(client, token).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "export.xlsx", xlsx_bytes)

    response = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))

    assert response.status_code == 200, response.get_json()
    record = load_pending(import_config.pending_dir / response.get_json()["json_filename"])
    assert record.ad_scoring is True
    assert (record.games_review.get("target") or {}).get("source") != "entered"


def test_complete_does_not_weaken_the_review_gate(client, token, xlsx_bytes):
    submission_id = _create(client, token).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "export.xlsx", xlsx_bytes)
    completed = client.post(
        f"/api/submissions/{submission_id}/complete", headers=_auth(token)
    ).get_json()

    finalize = client.post(f"/api/pending/{completed['json_filename']}/finalize")

    assert finalize.status_code == 409
    assert finalize.get_json()["flags"]


def test_completing_twice_returns_the_same_staged_submission(client, token, xlsx_bytes):
    submission_id = _create(client, token).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "export.xlsx", xlsx_bytes)

    first = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))
    second = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.get_json()["json_filename"] == first.get_json()["json_filename"]


def test_a_repeated_complete_reports_the_same_flags_and_notes(client, token, xlsx_bytes):
    """The phone retries /complete when iOS suspended the page during a long
    staging; the retry must still say how many points need review."""
    submission_id = _create(client, token).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "export.xlsx", xlsx_bytes)

    first = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))
    second = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))

    first_body, second_body = first.get_json(), second.get_json()
    assert first_body["flags"]
    for key in (
        "flags", "import_notes", "games_remaining", "parts", "upload_notes", "staged_label",
    ):
        assert second_body[key] == first_body[key], key
    # Stored on the record, so it survives a server restart too.
    listed = client.get("/api/submissions", headers=_auth(token)).get_json()
    assert listed[0]["staged_summary"]["parts"] == first_body["parts"]


def test_a_repeated_complete_shows_what_is_still_open(
    client, token, xlsx_bytes, import_config
):
    """Flags are re-read from the staged file, so points confirmed between
    the two calls are no longer reported as needing review."""
    submission_id = _create(client, token).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "export.xlsx", xlsx_bytes)
    first = client.post(
        f"/api/submissions/{submission_id}/complete", headers=_auth(token)
    ).get_json()
    record = load_pending(import_config.pending_dir / first["json_filename"])
    the_set = next(s for s in record.sets if any(p.needs_review for p in s.points))
    point = next(p for p in the_set.points if p.needs_review)
    confirmed = client.post(
        f"/api/pending/{first['json_filename']}/confirm-point",
        json={
            "set_number": the_set.set_number,
            "game_number": point.game_number,
            "point_number": point.point_number,
            "point_end_type": "winner",
            "point_won": True,
            "net_approach": False,
        },
    )
    assert confirmed.status_code == 200, confirmed.get_json()

    second = client.post(
        f"/api/submissions/{submission_id}/complete", headers=_auth(token)
    ).get_json()

    assert len(second["flags"]) == len(first["flags"]) - 1


def test_a_repeated_complete_leaves_flags_out_when_the_staged_file_is_gone(
    client, token, xlsx_bytes, import_config
):
    """No staged file means unknown, never 'no flags'."""
    submission_id = _create(client, token).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "export.xlsx", xlsx_bytes)
    first = client.post(
        f"/api/submissions/{submission_id}/complete", headers=_auth(token)
    ).get_json()
    (import_config.pending_dir / first["json_filename"]).unlink()

    second = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))

    assert second.status_code == 200
    assert "flags" not in second.get_json()
    assert second.get_json()["parts"] == first["parts"]


def test_a_repeated_complete_leaves_flags_out_when_the_staged_file_is_unreadable(
    client, token, xlsx_bytes, import_config
):
    submission_id = _create(client, token).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "export.xlsx", xlsx_bytes)
    first = client.post(
        f"/api/submissions/{submission_id}/complete", headers=_auth(token)
    ).get_json()
    (import_config.pending_dir / first["json_filename"]).write_text("not json", encoding="utf-8")

    second = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))

    assert second.status_code == 200
    assert "flags" not in second.get_json()


def test_a_legacy_submission_without_a_staged_summary_still_retries(
    client, token, xlsx_bytes, webapp_config
):
    """A submission.json saved before staged_summary existed has no such
    key; a retried /complete re-reads the flags and simply has no parts."""
    submission_id = _create(client, token).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "export.xlsx", xlsx_bytes)
    first = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))
    assert first.status_code == 200, first.get_json()
    record_path = webapp_config.submissions_dir / submission_id / "submission.json"
    saved = json.loads(record_path.read_text(encoding="utf-8"))
    del saved["staged_summary"]
    record_path.write_text(json.dumps(saved), encoding="utf-8")

    again = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))

    assert again.status_code == 200, again.get_json()
    body = again.get_json()
    assert body["flags"] == first.get_json()["flags"]
    assert "parts" not in body


def test_a_complete_sent_while_staging_runs_is_a_409_marked_in_progress(
    app, token, xlsx_bytes, monkeypatch
):
    """The phone tells this 409 apart by its 'staging' field, not its words."""
    submission_id = _create(app.test_client(), token).get_json()["submission_id"]
    _upload_whole(app.test_client(), token, submission_id, "export.xlsx", xlsx_bytes)
    inside, release = threading.Event(), threading.Event()
    original_check = SubmissionStore.check_free_space

    def held_check(self, submission, new_slot_bytes=0):
        inside.set()
        release.wait(timeout=30)
        return original_check(self, submission, new_slot_bytes)

    monkeypatch.setattr(SubmissionStore, "check_free_space", held_check)
    first: dict[str, object] = {}
    worker = threading.Thread(
        target=lambda: first.setdefault(
            "response",
            app.test_client().post(
                f"/api/submissions/{submission_id}/complete", headers=_auth(token)
            ),
        )
    )
    worker.start()
    try:
        assert inside.wait(timeout=30)
        second = app.test_client().post(
            f"/api/submissions/{submission_id}/complete", headers=_auth(token)
        )
    finally:
        release.set()
        worker.join(timeout=60)

    assert second.status_code == 409
    assert second.get_json()["staging"] == "in_progress"
    assert "disk" not in second.get_json()
    assert first["response"].status_code == 200


def _no_os_detail(text: str, tmp_path) -> None:
    """Asserts a message carries no OS error code and no laptop path."""
    for fragment in ("Errno", "WinError", str(tmp_path), str(tmp_path).replace("\\", "\\\\")):
        assert fragment not in text, text


def _ready_submission(app, token, key: str, xlsx_bytes: bytes) -> str:
    """A fully uploaded submission with the shared metadata; returns its id."""
    submission_id = _create(app.test_client(), token, key=key).get_json()["submission_id"]
    _upload_whole(app.test_client(), token, submission_id, "export.xlsx", xlsx_bytes)
    return submission_id


def test_two_submissions_for_one_match_never_stage_over_each_other(
    app, token, xlsx_bytes, monkeypatch, tmp_path
):
    """Seen live: two /complete calls for the same match at once both wrote
    data/uploads/<stem>_export.xlsx, and the loser answered with
    "[Errno 13] Permission denied: C:\\Users\\...". The second is now a
    plain 409 marked in progress while the first is inside ingest()."""
    first_id = _ready_submission(app, token, "key-a", xlsx_bytes)
    second_id = _ready_submission(app, token, "key-b", xlsx_bytes)
    assert first_id != second_id
    inside, release = threading.Event(), threading.Event()
    original_ingest = SwingVisionImportPipeline.ingest

    def held_ingest(self, *args, **kwargs):
        inside.set()
        release.wait(timeout=30)
        return original_ingest(self, *args, **kwargs)

    monkeypatch.setattr(SwingVisionImportPipeline, "ingest", held_ingest)
    first: dict[str, object] = {}
    worker = threading.Thread(
        target=lambda: first.setdefault(
            "response",
            app.test_client().post(f"/api/submissions/{first_id}/complete", headers=_auth(token)),
        )
    )
    worker.start()
    try:
        assert inside.wait(timeout=30)
        second = app.test_client().post(
            f"/api/submissions/{second_id}/complete", headers=_auth(token)
        )
        web_form = app.test_client().post(
            "/api/import",
            data={
                "xlsx_file": (io.BytesIO(xlsx_bytes), "export.xlsx"),
                "date": _METADATA["date"],
                "opponent": _METADATA["opponent"],
                "result": "W",
            },
            content_type="multipart/form-data",
        )
    finally:
        release.set()
        worker.join(timeout=60)

    first_response = first["response"]
    assert first_response.status_code == 200, first_response.get_json()
    assert first_response.get_json()["state"] == "staged"
    for refused in (second, web_form):
        assert refused.status_code == 409, refused.get_json()
        assert refused.get_json()["staging"] == "in_progress"
        _no_os_detail(refused.get_data(as_text=True), tmp_path)
    # Refused, not failed: the phone just sends /complete again.
    listed = {
        item["submission_id"]: item
        for item in app.test_client().get("/api/submissions", headers=_auth(token)).get_json()
    }
    assert listed[second_id]["state"] != "failed"
    for item in listed.values():
        _no_os_detail(json.dumps(item["error"]), tmp_path)

    # Once the first is done, the second stages cleanly.
    again = app.test_client().post(f"/api/submissions/{second_id}/complete", headers=_auth(token))
    assert again.status_code == 200, again.get_json()
    assert again.get_json()["state"] == "staged"


def test_an_os_error_while_staging_is_a_plain_sentence_with_no_path(
    app, token, xlsx_bytes, monkeypatch, tmp_path
):
    submission_id = _ready_submission(app, token, "key-1", xlsx_bytes)
    locked = tmp_path / "uploads" / "2026-08-06_Alex_export.xlsx"

    def failing_ingest(self, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(locked))

    monkeypatch.setattr(SwingVisionImportPipeline, "ingest", failing_ingest)

    response = app.test_client().post(
        f"/api/submissions/{submission_id}/complete", headers=_auth(token)
    )

    assert response.status_code == 400
    error = response.get_json()["error"]
    assert error == STAGING_OS_ERROR
    _no_os_detail(response.get_data(as_text=True), tmp_path)
    listed = app.test_client().get("/api/submissions", headers=_auth(token)).get_json()
    (item,) = [entry for entry in listed if entry["submission_id"] == submission_id]
    assert item["state"] == "failed"
    assert item["error"] == STAGING_OS_ERROR


def test_a_staging_error_that_is_not_an_os_error_keeps_its_own_words():
    assert _staging_failure_reason(ValueError("The export has no Shots sheet.")) == (
        "The export has no Shots sheet."
    )
    assert _staging_failure_reason(KeyError()) == "KeyError"
    assert _staging_failure_reason(FileNotFoundError("x")) == STAGING_OS_ERROR


def test_the_missing_bytes_409_has_no_staging_field(client, token, xlsx_bytes):
    submission_id = _create(client, token).get_json()["submission_id"]
    _put_chunk(client, token, submission_id, "export.xlsx", xlsx_bytes[:50], 0, len(xlsx_bytes))

    response = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))

    assert response.status_code == 409
    assert "staging" not in response.get_json()
    assert "disk" not in response.get_json()


def test_a_multi_part_submission_preserves_part_order(
    client, token, xlsx_bytes, import_config, webapp_config
):
    """Two exports and two clips - a real match that was recorded in two
    files. Order and pairing come from the filenames, same rule as the
    browser upload path, and part2 must sort before part10."""
    submission_id = _create(client, token).get_json()["submission_id"]
    for slot in ("part10.xlsx", "part2.xlsx"):
        _upload_whole(client, token, submission_id, slot, xlsx_bytes, chunk_size=4096)
    for slot in ("part10.mp4", "part2.mp4"):
        _upload_whole(client, token, submission_id, slot, b"clip " + slot.encode())

    response = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))

    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert [part["export"] for part in body["parts"]] == ["part2.xlsx", "part10.xlsx"]
    assert body["parts"][0]["videos"] == ["part2.mp4"]
    assert body["parts"][1]["videos"] == ["part10.mp4"]

    record = load_pending(import_config.pending_dir / "2026-08-06_Alex.json")
    assert record.source_files is not None and len(record.source_files) == 2

    saved = sorted(p.name for p in (webapp_config.media_dir / "2026-08-06_Alex").iterdir())
    assert saved == ["part01__part2.mp4", "part02__part10.mp4"]


def _stage(client, token, key: str, export: bytes, **metadata) -> dict:
    """Creates, uploads and completes one phone submission; returns /complete's body."""
    submission_id = _create(client, token, key=key, **metadata).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "export.xlsx", export)
    response = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))
    assert response.status_code == 200, response.get_json()
    return response.get_json()


def _other_export(xlsx_bytes: bytes) -> bytes:
    """A different, still valid export: the same workbook with another set score."""
    workbook = load_workbook(io.BytesIO(xlsx_bytes))
    workbook["Sets"]["C2"] = 3
    buffer = io.BytesIO()
    workbook.save(buffer)
    assert buffer.getvalue() != xlsx_bytes
    return buffer.getvalue()


def _same_export_notes(body: dict) -> list[str]:
    return [note for note in body["upload_notes"] if "same export" in note]


@pytest.mark.parametrize(
    "metadata",
    [{"date": "2026-09-20", "opponent": "Morgan"}, {"opponent": "Morgan"}, {"date": "2026-09-20"}],
)
def test_the_same_export_staged_again_under_another_name_gets_a_note(
    client, token, xlsx_bytes, import_config, metadata
):
    """A typo on the phone must not make a silent duplicate - but it is
    informational, so the second upload still stages."""
    first = _stage(client, token, "key-1", xlsx_bytes)
    second = _stage(client, token, "key-2", xlsx_bytes, **metadata)

    assert second["json_filename"] != first["json_filename"]
    assert (import_config.pending_dir / second["json_filename"]).exists()
    assert _same_export_notes(first) == []
    assert _same_export_notes(second) == [
        "export.xlsx is the same export, byte for byte, as the one already staged as "
        f"{first['json_filename']}. If both are meant to be the same match, the date or "
        "opponent may have been mistyped on the phone - check before finalizing either one."
    ]


def test_the_note_names_the_earlier_file_when_the_later_one_is_morgan(
    client, token, xlsx_bytes
):
    """The note names whichever match was staged first."""
    _stage(client, token, "key-1", xlsx_bytes, date="2026-09-20", opponent="Morgan")
    second = _stage(client, token, "key-2", xlsx_bytes)

    (note,) = _same_export_notes(second)
    assert "already staged as 2026-09-20_Morgan.json" in note


def test_three_uploads_of_one_export_get_one_note_naming_both_earlier_files(
    client, token, xlsx_bytes
):
    """The same export uploaded again and again must not pile up one repeated
    note per earlier match: the third upload gets one note naming both."""
    first = _stage(client, token, "key-1", xlsx_bytes, opponent="Morgan")
    second = _stage(client, token, "key-2", xlsx_bytes, opponent="Riley")
    third = _stage(client, token, "key-3", xlsx_bytes, opponent="Sam")

    advice = "the date or opponent may have been mistyped on the phone"
    (note,) = _same_export_notes(third)
    assert note == (
        "export.xlsx is the same export, byte for byte, as the 2 already staged as "
        f"{first['json_filename']} and {second['json_filename']}. That is 2 earlier "
        "matches. If they are all meant to be the same match, the date or opponent may "
        "have been mistyped on the phone - check before finalizing any of them."
    )
    assert sum(n.count(advice) for n in third["upload_notes"]) == 1
    assert len(_same_export_notes(second)) == 1


def test_one_note_names_each_export_slot_against_its_own_earlier_match(
    client, token, xlsx_bytes
):
    """A two-part upload whose parts match two different earlier matches
    still gets one note, saying which part matches which."""
    other = _other_export(xlsx_bytes)
    first = _stage(client, token, "key-1", xlsx_bytes, opponent="Morgan")
    second = _stage(client, token, "key-2", other, opponent="Riley")
    submission_id = _create(client, token, key="key-3", opponent="Sam").get_json()[
        "submission_id"
    ]
    _upload_whole(client, token, submission_id, "part1.xlsx", xlsx_bytes)
    _upload_whole(client, token, submission_id, "part2.xlsx", other)
    response = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))
    assert response.status_code == 200, response.get_json()

    (note,) = _same_export_notes(response.get_json())
    assert note == (
        "part1.xlsx is the same export, byte for byte, as the one already staged as "
        f"{first['json_filename']}; part2.xlsx is the same export, byte for byte, as the "
        f"one already staged as {second['json_filename']}. That is 2 earlier matches. If "
        "they are all meant to be the same match, the date or opponent may have been "
        "mistyped on the phone - check before finalizing any of them."
    )


def test_a_repeated_complete_keeps_the_same_export_note(client, token, xlsx_bytes):
    _stage(client, token, "key-1", xlsx_bytes)
    second = _stage(client, token, "key-2", xlsx_bytes, opponent="Morgan")
    submission_id = second["submission_id"]

    again = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))

    assert again.get_json()["upload_notes"] == second["upload_notes"]
    assert _same_export_notes(again.get_json())


def test_a_different_export_gets_no_same_export_note(client, token, xlsx_bytes):
    _stage(client, token, "key-1", xlsx_bytes)
    second = _stage(client, token, "key-2", _other_export(xlsx_bytes), opponent="Morgan")

    assert _same_export_notes(second) == []


def test_an_earlier_match_no_longer_staged_is_not_named(
    client, token, xlsx_bytes, import_config
):
    first = _stage(client, token, "key-1", xlsx_bytes)
    (import_config.pending_dir / first["json_filename"]).unlink()

    second = _stage(client, token, "key-2", xlsx_bytes, opponent="Morgan")

    assert _same_export_notes(second) == []


def test_an_unreadable_upload_manifest_is_skipped(client, token, xlsx_bytes, webapp_config):
    _stage(client, token, "key-1", xlsx_bytes)
    (webapp_config.media_dir / "broken.upload-manifest.json").write_text("{not json")
    (webapp_config.media_dir / "odd.upload-manifest.json").write_text("[]")

    second = _stage(client, token, "key-2", xlsx_bytes, opponent="Morgan")

    assert len(_same_export_notes(second)) == 1


def test_the_browser_upload_path_gets_no_same_export_note(client, token, xlsx_bytes):
    """Only phone uploads keep a manifest of digests to compare against."""
    _stage(client, token, "key-1", xlsx_bytes)

    response = client.post(
        "/api/import",
        data={
            "date": "2026-09-20",
            "opponent": "Morgan",
            "result": "W",
            "xlsx_file": (io.BytesIO(xlsx_bytes), "export.xlsx"),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200, response.get_json()
    assert not any("same export" in note for note in response.get_json()["upload_notes"])


def test_a_staged_submission_refuses_further_chunks(client, token, xlsx_bytes):
    """Its files have moved into data/uploads/ and someone may be reviewing
    the pending JSON - a late chunk must not quietly rewrite either."""
    submission_id = _create(client, token).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "export.xlsx", xlsx_bytes)
    assert (
        client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token)).status_code
        == 200
    )

    late = _put_chunk(client, token, submission_id, "extra.mp4", b"abc", 0, 3)

    assert late.status_code == 409


def test_complete_on_an_unknown_submission_404s(client, token):
    assert (
        client.post(f"/api/submissions/{'0' * 32}/complete", headers=_auth(token)).status_code
        == 404
    )


# --- Free disk space ------------------------------------------------------

_GB = 1_000_000_000


def _free_space(monkeypatch, free_bytes: int) -> list:
    """Makes the laptop's disk report `free_bytes` free; returns the paths asked about."""
    asked: list = []

    def fake_disk_usage(path):
        asked.append(path)
        return shutil._ntuple_diskusage(100 * _GB, 100 * _GB - free_bytes, free_bytes)

    monkeypatch.setattr(submissions_module.shutil, "disk_usage", fake_disk_usage)
    return asked


@pytest.fixture(autouse=True)
def _plenty_of_free_space(monkeypatch):
    """Every test sees a roomy disk unless it says otherwise, so none of
    them depends on the free space of the machine running it."""
    _free_space(monkeypatch, 90 * _GB)


def test_a_first_chunk_is_refused_before_any_bytes_are_written_when_the_disk_is_short(
    client, token, webapp_config, monkeypatch
):
    """A 9 GB match needs twice its size at the peak of staging, plus the
    margin; refused at its first chunk, not twenty minutes in."""
    submission_id = _create(client, token).get_json()["submission_id"]
    asked = _free_space(monkeypatch, 4 * _GB)
    total = 9 * _GB

    response = _put_chunk(client, token, submission_id, "match.mp4", b"abc", 0, total)

    # 409, not 507: the phone retries any 5xx silently as a network wait,
    # and shows a 409's words.
    assert response.status_code == 409
    body = response.get_json()
    assert body["error"].startswith("The laptop needs about 19.0 GB free; it has 4.0 GB")
    assert body["disk"] == "insufficient"
    assert asked
    # Nothing was written: no slot file, no spooled chunk, no slot on the record.
    written = [
        path.relative_to(webapp_config.submissions_dir).as_posix()
        for path in webapp_config.submissions_dir.rglob("*")
        if path.is_file()
    ]
    assert sorted(written) == sorted(["pairing.json", f"{submission_id}/submission.json"])
    listed = client.get("/api/submissions", headers=_auth(token)).get_json()
    assert listed[0]["files"] == []
    assert listed[0]["state"] == "awaiting_files"


def test_a_first_chunk_is_accepted_when_twice_the_files_and_the_margin_fit(
    client, token, monkeypatch
):
    submission_id = _create(client, token).get_json()["submission_id"]
    _free_space(monkeypatch, 2 * 3 + DISK_MARGIN_BYTES)

    response = _put_chunk(client, token, submission_id, "clip.mp4", b"abc", 0, 3)

    assert response.status_code == 200, response.get_json()


def test_the_space_check_counts_every_file_of_the_submission(client, token, monkeypatch):
    """The second file's check covers the first's bytes too: those already
    here are off the free space, but staging will copy them once more."""
    submission_id = _create(client, token).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "first.mp4", b"x" * 10)
    # Still needed: 2 * (10 + 5) + margin - 10 bytes already here.
    _free_space(monkeypatch, 2 * 15 + DISK_MARGIN_BYTES - 10 - 1)

    refused = _put_chunk(client, token, submission_id, "second.mp4", b"y" * 5, 0, 5)

    assert refused.status_code == 409


def test_later_chunks_of_a_slot_are_not_rechecked(client, token, monkeypatch):
    submission_id = _create(client, token).get_json()["submission_id"]
    assert _put_chunk(client, token, submission_id, "clip.mp4", b"ab", 0, 4).status_code == 200
    asked = _free_space(monkeypatch, 0)

    response = _put_chunk(client, token, submission_id, "clip.mp4", b"cd", 2, 4)

    assert response.status_code == 200, response.get_json()
    assert asked == []


def test_complete_is_refused_in_plain_words_when_staging_would_fill_the_disk(
    client, token, xlsx_bytes, import_config, monkeypatch
):
    submission_id = _create(client, token).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "export.xlsx", xlsx_bytes)
    _free_space(monkeypatch, DISK_MARGIN_BYTES // 2)

    response = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))

    assert response.status_code == 409
    assert response.get_json()["error"].startswith(
        "The laptop needs about 1.1 GB free; it has 0.5 GB"
    )
    assert not import_config.pending_dir.exists() or not any(
        import_config.pending_dir.glob("*.json")
    )
    listed = client.get("/api/submissions", headers=_auth(token)).get_json()
    # Not marked failed: once space is freed, /complete is just sent again.
    assert listed[0]["state"] == "uploading"

    _free_space(monkeypatch, 90 * _GB)
    again = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))
    assert again.status_code == 200, again.get_json()


def test_two_first_chunks_at_once_cannot_both_pass_on_the_same_free_space(
    app, token, monkeypatch, webapp_config
):
    """Each first chunk alone fits; both together do not. Both are held
    until each has passed the early check, so only the check under the
    store's lock can tell them apart - exactly one is refused."""
    submission_id = _create(app.test_client(), token).get_json()["submission_id"]
    # Alone: 2 * 10 + margin. The second, after the first is saved:
    # 2 * 20 + margin - 10 already here = 30 + margin.
    _free_space(monkeypatch, 25 + DISK_MARGIN_BYTES)
    both_spooling = threading.Barrier(2, timeout=10)
    original_spool = submissions_module._spool_chunk

    def spool_together(data, spool, length):
        both_spooling.wait()
        return original_spool(data, spool, length)

    monkeypatch.setattr(submissions_module, "_spool_chunk", spool_together)
    responses: dict[str, object] = {}

    def send(slot: str) -> None:
        responses[slot] = _put_chunk(
            app.test_client(), token, submission_id, slot, b"z" * 10, 0, 10
        )

    threads = [threading.Thread(target=send, args=(slot,)) for slot in ("a.mp4", "b.mp4")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    statuses = sorted(response.status_code for response in responses.values())
    assert statuses == [200, 409]
    refused = next(r for r in responses.values() if r.status_code == 409).get_json()
    assert refused["disk"] == "insufficient"
    assert "staging" not in refused
    listed = app.test_client().get("/api/submissions", headers=_auth(token)).get_json()
    assert len(listed[0]["files"]) == 1


def test_the_disk_space_409_says_disk_and_not_staging(client, token, xlsx_bytes, monkeypatch):
    submission_id = _create(client, token).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "export.xlsx", xlsx_bytes)
    _free_space(monkeypatch, 0)

    response = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))

    assert response.status_code == 409
    assert response.get_json()["disk"] == "insufficient"
    assert "staging" not in response.get_json()


def test_the_space_check_measures_the_nearest_existing_folder(tmp_path, monkeypatch):
    store = SubmissionStore(tmp_path / "not" / "yet" / "made", disk_margin_bytes=0)
    asked = _free_space(monkeypatch, 10)
    submission = Submission(submission_id="0" * 32, idempotency_key="k", metadata={})

    store.check_free_space(submission, new_slot_bytes=5)
    with pytest.raises(InsufficientSpace):
        store.check_free_space(submission, new_slot_bytes=6)

    assert asked[0] == tmp_path


# --- Delete ----------------------------------------------------------------


def test_delete_removes_the_submission_and_its_chunks(client, token, webapp_config):
    submission_id = _create(client, token).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "clip.mp4", b"abc")

    response = client.delete(f"/api/submissions/{submission_id}", headers=_auth(token))

    assert response.status_code == 200
    assert client.get("/api/submissions", headers=_auth(token)).get_json() == []
    assert not (webapp_config.submissions_dir / submission_id).exists()


def test_deleting_an_unknown_submission_404s(client, token):
    assert client.delete(f"/api/submissions/{'0' * 32}", headers=_auth(token)).status_code == 404


# --- Persistence -----------------------------------------------------------


def test_a_submission_and_its_token_survive_a_restart(
    client, token, xlsx_bytes, import_config, webapp_config
):
    """jobs.py keeps its state in memory because a restart genuinely ends a
    footage check. A half-uploaded 11 GB recording is the opposite: losing
    it to a restart would mean re-sending everything."""
    submission_id = _create(client, token).get_json()["submission_id"]
    _put_chunk(client, token, submission_id, "export.xlsx", xlsx_bytes[:1000], 0, len(xlsx_bytes))

    restarted = create_app(import_config, webapp_config).test_client()

    listed = restarted.get("/api/submissions", headers=_auth(token)).get_json()
    assert [s["submission_id"] for s in listed] == [submission_id]
    assert listed[0]["files"][0]["next_offset"] == 1000

    _put_chunk(
        restarted, token, submission_id, "export.xlsx", xlsx_bytes[1000:], 1000, len(xlsx_bytes)
    )
    # The whole-file check runs on the bytes as reassembled across the restart.
    declared = _declare(restarted, token, submission_id, "export.xlsx", xlsx_bytes)
    assert declared.status_code == 200 and declared.get_json()["verified"] is True
    completed = restarted.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))
    assert completed.status_code == 200
    record = load_pending(import_config.pending_dir / "2026-08-06_Alex.json")
    assert unresolved_flags(record)


# --- Failure reporting -----------------------------------------------------


def test_an_unparseable_export_marks_the_submission_failed(client, token):
    submission_id = _create(client, token).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "export.xlsx", b"not really a spreadsheet")

    response = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))

    assert response.status_code == 400
    listed = client.get("/api/submissions", headers=_auth(token)).get_json()
    assert listed[0]["state"] == "failed"
    assert listed[0]["error"]


def test_the_browser_upload_path_is_unchanged_by_submissions(client, xlsx_bytes):
    """The existing intake form carries no token and must keep working."""
    response = client.post(
        "/api/import",
        data={
            "xlsx_file": (io.BytesIO(xlsx_bytes), "export.xlsx"),
            "date": "2026-08-06",
            "opponent": "Alex",
            "result": "W",
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200


def test_the_message_rounds_the_need_up_and_the_free_space_down(tmp_path, monkeypatch):
    """A real shortfall never reads as "needs about 1.0 GB; it has 1.0 GB"."""
    store = SubmissionStore(tmp_path, disk_margin_bytes=0)
    _free_space(monkeypatch, 1_040_000_000)
    submission = Submission(submission_id="0" * 32, idempotency_key="k", metadata={})

    with pytest.raises(InsufficientSpace) as refused:
        store.check_free_space(submission, new_slot_bytes=525_000_000)

    assert str(refused.value).startswith("The laptop needs about 1.1 GB free; it has 1.0 GB")


def test_a_submission_over_the_cap_is_told_so_before_the_disk_is_checked(tmp_path, monkeypatch):
    store = SubmissionStore(tmp_path, max_submission_bytes=10)
    asked = _free_space(monkeypatch, 0)
    submission, _ = store.create({}, "key")

    with pytest.raises(SubmissionError) as refused:
        store.write_chunk(submission.submission_id, "big.mp4", 0, 2, 11, b"abc")

    assert not isinstance(refused.value, InsufficientSpace)
    assert "the limit is 10" in str(refused.value)
    assert asked == []


def test_a_junk_export_from_the_phone_is_refused_in_the_same_plain_words(
    client, token, import_config, webapp_config
):
    submission_id = _create(client, token).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "junk.xlsx", b"not a workbook")
    _upload_whole(client, token, submission_id, "clip.mp4", b"fake video bytes")

    response = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))

    assert response.status_code == 400
    body = response.get_json()
    expected = (
        "junk.xlsx isn't a SwingVision .xlsx export: it could not be opened as a spreadsheet."
    )
    assert body["error"] == expected
    # Sending the same bytes again cannot help: the phone offers to start over.
    assert body["export"] == "unreadable"
    listed = client.get("/api/submissions", headers=_auth(token)).get_json()
    assert listed[0]["state"] == "failed"
    assert listed[0]["error"] == expected
    # Nothing staged, nothing copied into uploads or media.
    assert not import_config.pending_dir.exists() or not list(import_config.pending_dir.iterdir())
    uploads = webapp_config.uploads_dir
    assert not uploads.exists() or not list(uploads.iterdir())
    assert not (webapp_config.media_dir / "2026-08-06_Alex").exists()


# --- No laptop paths in phone-facing replies ------------------------------


def _assert_no_laptop_path(body: object, tmp_path) -> None:
    """Asserts a JSON body names no laptop folder: no tmp_path, drive or user folder."""
    text = json.dumps(body)
    for fragment in (
        str(tmp_path),
        str(tmp_path).replace("\\", "\\\\"),
        str(tmp_path).replace("\\", "/"),
        ":\\\\",
        "\\\\Users\\\\",
    ):
        assert fragment not in text, (fragment, text)


def _assert_phone_manifest(manifest: dict, slots: set[str]) -> None:
    """The phone's manifest keeps every digest and the verdict, and no path."""
    assert manifest["all_verified"] is True
    assert "path" not in manifest
    assert {entry["slot"] for entry in manifest["files"]} == slots
    for entry in manifest["files"]:
        assert entry["phone_sha256"] and entry["staged_sha256"]
        assert entry["phone_sha256"] == entry["staged_sha256"]
        staged_as = entry.get("staged_as")
        if staged_as is not None:
            assert "/" not in staged_as and "\\" not in staged_as and "::" not in staged_as


def test_phone_replies_carry_no_laptop_paths_but_the_laptop_keeps_them(
    client, token, xlsx_bytes, webapp_config, tmp_path
):
    """Seen live: /complete and GET /api/submissions sent the manifest's own
    path and each file's absolute staged_as over plain HTTP to the phone."""
    submission_id = _create(client, token).get_json()["submission_id"]
    _upload_whole(client, token, submission_id, "export.xlsx", xlsx_bytes)
    _upload_whole(client, token, submission_id, "clip.mp4", b"fake video bytes")
    slots = {"export.xlsx", "clip.mp4"}

    first = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))
    second = client.post(f"/api/submissions/{submission_id}/complete", headers=_auth(token))
    listed = client.get("/api/submissions", headers=_auth(token))
    again = _create(client, token)  # the same idempotency key: the staged record again

    for response in (first, second, listed, again):
        assert response.status_code in (200, 201), response.get_json()
        _assert_no_laptop_path(response.get_json(), tmp_path)
    for body in (first.get_json(), second.get_json(), again.get_json()):
        _assert_phone_manifest(body["manifest"], slots)
    (item,) = [s for s in listed.get_json() if s["submission_id"] == submission_id]
    _assert_phone_manifest(item["manifest"], slots)
    names = {e["slot"]: e["staged_as"] for e in first.get_json()["manifest"]["files"]}
    assert names == {"export.xlsx": "2026-08-06_Alex_export.xlsx", "clip.mp4": "clip.mp4"}

    # The manifest on disk keeps the full locations.
    on_disk = json.loads(
        (webapp_config.media_dir / "2026-08-06_Alex.upload-manifest.json").read_text("utf-8")
    )
    full = {e["slot"]: e["staged_as"] for e in on_disk["files"]}
    assert full["clip.mp4"] == str(webapp_config.media_dir / "2026-08-06_Alex" / "clip.mp4")
    assert full["export.xlsx"] == (
        f"{webapp_config.uploads_dir / '2026-08-06_Alex_exports.zip'}::2026-08-06_Alex_export.xlsx"
    )

    # The loopback-only laptop inbox still shows the full manifest.
    inbox = client.get("/api/companion")
    assert inbox.status_code == 200
    (entry,) = [
        s for s in inbox.get_json()["submissions"] if s["submission_id"] == submission_id
    ]
    assert entry["manifest"]["path"] == str(
        webapp_config.media_dir / "2026-08-06_Alex.upload-manifest.json"
    )
    assert {e["slot"]: e["staged_as"] for e in entry["manifest"]["files"]} == full


def test_a_missing_staged_copy_is_reported_to_the_phone_without_a_path(
    app, token, xlsx_bytes, monkeypatch, tmp_path
):
    """UploadIntegrityError's text is sent to the phone and stored as the
    submission's reason, so it must not name the laptop folder it looked in."""
    submission_id = _ready_submission(app, token, "key-1", xlsx_bytes)
    original_archive = SwingVisionImportPipeline.archive_sources

    def archive_then_lose_it(self, json_path, *args, **kwargs):
        result = original_archive(self, json_path, *args, **kwargs)
        archive = load_pending(json_path).source_archive
        assert archive
        Path(archive).unlink()
        return result

    monkeypatch.setattr(SwingVisionImportPipeline, "archive_sources", archive_then_lose_it)

    response = app.test_client().post(
        f"/api/submissions/{submission_id}/complete", headers=_auth(token)
    )

    assert response.status_code == 422, response.get_json()
    body = response.get_json()
    assert body["integrity"] == "staged_copy_mismatch"
    assert "staged copy is missing" in body["error"]
    _assert_no_laptop_path(body, tmp_path)
    listed = app.test_client().get("/api/submissions", headers=_auth(token)).get_json()
    (item,) = [entry for entry in listed if entry["submission_id"] == submission_id]
    assert item["state"] == "failed"
    _assert_no_laptop_path(item, tmp_path)


def test_a_phone_safe_manifest_keeps_digests_and_drops_folders():
    manifest = {
        "all_verified": True,
        "path": r"C:\Users\someone\media\m.upload-manifest.json",
        "files": [
            {"slot": "a.xlsx", "phone_sha256": "x", "staged_as": r"C:\u\m_exports.zip::a.xlsx"},
            {"slot": "b.mp4", "phone_sha256": "y", "staged_as": "/home/u/media/m/b.mp4"},
            {"slot": "c.mp4", "phone_sha256": "z"},
            "not a dict",
        ],
    }

    safe = submissions_module.phone_safe_manifest(manifest)

    assert safe == {
        "all_verified": True,
        "files": [
            {"slot": "a.xlsx", "phone_sha256": "x", "staged_as": "a.xlsx"},
            {"slot": "b.mp4", "phone_sha256": "y", "staged_as": "b.mp4"},
            {"slot": "c.mp4", "phone_sha256": "z"},
            "not a dict",
        ],
    }
    # The stored manifest is not changed.
    assert manifest["path"].endswith(".upload-manifest.json")
    assert manifest["files"][0]["staged_as"].startswith("C:\\")
    assert submissions_module.phone_safe_manifest(None) is None
    assert submissions_module.phone_safe_manifest({"all_verified": False}) == {
        "all_verified": False
    }


# --- Review fix (2026-12-10): nothing changes a submission while it stages --


def test_a_submission_cannot_be_dropped_or_changed_while_it_stages(
    app, token, xlsx_bytes, monkeypatch, webapp_config
):
    """Pause, then Start over, on the phone while the laptop still stages
    sends DELETE mid-staging. It used to remove the record under the
    running staging (on Windows, part of the folder, then a 500), and the
    staging then failed to mark it staged. Every change is now refused with
    the same 409 the phone already reads as "still staging"."""
    submission_id = _ready_submission(app, token, "key-a", xlsx_bytes)
    inside, release = threading.Event(), threading.Event()
    original_ingest = SwingVisionImportPipeline.ingest

    def held_ingest(self, *args, **kwargs):
        inside.set()
        release.wait(timeout=30)
        return original_ingest(self, *args, **kwargs)

    monkeypatch.setattr(SwingVisionImportPipeline, "ingest", held_ingest)
    first: dict[str, object] = {}
    worker = threading.Thread(
        target=lambda: first.setdefault(
            "response",
            app.test_client().post(
                f"/api/submissions/{submission_id}/complete", headers=_auth(token)
            ),
        )
    )
    worker.start()
    client = app.test_client()
    try:
        assert inside.wait(timeout=30)
        refused = [
            client.delete(f"/api/submissions/{submission_id}", headers=_auth(token)),
            client.delete(f"/api/companion/submissions/{submission_id}"),
            client.delete(
                f"/api/submissions/{submission_id}/files/export.xlsx", headers=_auth(token)
            ),
            _declare(client, token, submission_id, "export.xlsx", "0" * 64),
            _put_chunk(client, token, submission_id, "other.mp4", b"abc", 0, 3),
        ]
    finally:
        release.set()
        worker.join(timeout=60)

    for response in refused:
        assert response.status_code == 409, response.get_json()
        assert response.get_json()["staging"] == "in_progress"
    staged = first["response"]
    assert staged.status_code == 200, staged.get_json()
    assert staged.get_json()["state"] == "staged"
    [listed] = client.get("/api/submissions", headers=_auth(token)).get_json()
    assert listed["state"] == "staged"
    assert [f["slot"] for f in listed["files"]] == ["export.xlsx"]
    # Once staged, dropping it from the list works as before.
    dropped = client.delete(f"/api/submissions/{submission_id}", headers=_auth(token))
    assert dropped.status_code == 200
