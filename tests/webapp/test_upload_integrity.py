"""End-to-end integrity of phone uploads: per-chunk, whole-file, staged copy.

The requirement is that a recording sent from the phone arrives with not
one byte lost or altered. Byte *positions* were already tracked (received
ranges); these tests cover the content checks layered on top
(webapp/integrity.py): a damaged chunk is refused and resent, /complete
stages nothing unless every file's SHA-256 matches the phone's, the staged
copies are re-verified, and the result is written down in a manifest.
"""

from __future__ import annotations

import hashlib
import io
import json
import types
import zipfile

import pytest

import webapp.integrity as integrity
from webapp.integrity import (
    UploadIntegrityError,
    VerifiedUpload,
    normalise_sha256,
    verify_zip_member,
)
from webapp.pairing import PairingStore
from webapp.submissions import IntegrityMismatch, SubmissionError, SubmissionStore

_METADATA = {"date": "2026-08-06", "opponent": "Alex", "result": "W", "recording_consent": True}
_VIDEO = bytes(range(256)) * 64  # 16 KB of "footage"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def token(client, webapp_config) -> str:
    code = PairingStore(webapp_config.pairing_path).new_code()
    response = client.post("/api/pair", json={"code": code, "device_name": "iPhone"})
    return response.get_json()["token"]


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _create(client, token) -> str:
    response = client.post(
        "/api/submissions",
        json={"idempotency_key": "integrity-1", "metadata": _METADATA},
        headers=_auth(token),
    )
    return response.get_json()["submission_id"]


def _put(client, token, sid, slot, data, start, total, chunk_sha=None):
    end = start + len(data) - 1
    headers = {**_auth(token), "Content-Range": f"bytes {start}-{end}/{total}"}
    if chunk_sha is not None:
        headers["X-Chunk-SHA256"] = chunk_sha
    return client.put(f"/api/submissions/{sid}/files/{slot}", data=data, headers=headers)


def _send(client, token, sid, slot, payload, chunk=4096):
    for start in range(0, len(payload), chunk):
        piece = payload[start : start + chunk]
        response = _put(client, token, sid, slot, piece, start, len(payload), _sha(piece))
        assert response.status_code == 200, response.get_json()


def _declare(client, token, sid, slot, digest):
    return client.post(
        f"/api/submissions/{sid}/files/{slot}/sha256", json={"sha256": digest}, headers=_auth(token)
    )


def _complete(client, token, sid):
    return client.post(f"/api/submissions/{sid}/complete", headers=_auth(token))


def _slot(client, token, sid, slot) -> dict:
    [submission] = [
        s
        for s in client.get("/api/submissions", headers=_auth(token)).get_json()
        if s["submission_id"] == sid
    ]
    return next(f for f in submission["files"] if f["slot"] == slot)


# --- Per-chunk check ---------------------------------------------------------


def test_a_chunk_whose_hash_does_not_match_is_refused_and_not_recorded(
    client, token, webapp_config
):
    sid = _create(client, token)
    good = _VIDEO[:4096]
    damaged = bytes([good[0] ^ 0xFF]) + good[1:]

    refused = _put(client, token, sid, "clip.mp4", damaged, 0, len(_VIDEO), _sha(good))

    assert refused.status_code == 422
    assert refused.get_json()["integrity"] == "chunk_mismatch"
    assert "clip.mp4" in refused.get_json()["error"]
    slot = _slot(client, token, sid, "clip.mp4")
    assert slot["received_bytes"] == 0
    assert slot["chunks_rejected"] == 1
    # Nothing of the damaged chunk reached the slot's file.
    path = webapp_config.submissions_dir / sid / "clip.mp4"
    assert not path.exists() or path.read_bytes()[:1] != damaged[:1]

    resent = _put(client, token, sid, "clip.mp4", good, 0, len(_VIDEO), _sha(good))
    assert resent.status_code == 200
    assert resent.get_json()["received_bytes"] == 4096
    assert resent.get_json()["chunks_hashed"] == 1


def test_a_damaged_chunk_never_overwrites_bytes_already_received(client, token, webapp_config):
    sid = _create(client, token)
    first = _VIDEO[:8192]
    accepted = _put(client, token, sid, "clip.mp4", first, 0, len(_VIDEO), _sha(first))
    assert accepted.status_code == 200

    # A resend overlapping received bytes, damaged in transit.
    overlap = bytearray(_VIDEO[4096:12288])
    overlap[10] ^= 0xFF
    refused = _put(
        client, token, sid, "clip.mp4", bytes(overlap), 4096, len(_VIDEO), _sha(_VIDEO[4096:12288])
    )

    assert refused.status_code == 422
    stored = (webapp_config.submissions_dir / sid / "clip.mp4").read_bytes()
    assert stored[:8192] == first


def test_a_malformed_chunk_hash_is_a_bad_request(client, token):
    sid = _create(client, token)
    response = _put(client, token, sid, "clip.mp4", b"abc", 0, 3, "not-a-hash")
    assert response.status_code == 400


def test_a_chunk_without_a_hash_is_accepted_for_the_whole_file_check_to_catch(client, token):
    """Older phone pages send no X-Chunk-SHA256. The chunk is stored; the
    gate that guarantees integrity is the whole-file check before staging."""
    sid = _create(client, token)
    response = _put(client, token, sid, "clip.mp4", b"abc", 0, 3)
    assert response.status_code == 200
    assert response.get_json()["chunks_hashed"] == 0


# --- Whole-file check and the /complete gate ---------------------------------


def test_complete_refuses_a_file_with_no_declared_hash(client, token, xlsx_bytes, import_config):
    sid = _create(client, token)
    _send(client, token, sid, "export.xlsx", xlsx_bytes)

    response = _complete(client, token, sid)

    assert response.status_code == 409
    assert response.get_json()["integrity"] == "undeclared"
    assert "export.xlsx" in response.get_json()["error"]
    assert not list(import_config.pending_dir.glob("*.json"))


def test_a_whole_file_mismatch_blocks_complete_until_the_right_hash_is_declared(
    client, token, xlsx_bytes, import_config
):
    sid = _create(client, token)
    _send(client, token, sid, "export.xlsx", xlsx_bytes)

    wrong = _declare(client, token, sid, "export.xlsx", "0" * 64)
    assert wrong.status_code == 422
    body = wrong.get_json()
    assert body["integrity"] == "file_mismatch"
    assert "export.xlsx" in body["error"]
    assert body["verified"] is False
    assert body["server_sha256"] == _sha(xlsx_bytes)

    blocked = _complete(client, token, sid)
    assert blocked.status_code == 422
    assert "export.xlsx" in blocked.get_json()["error"]
    assert not list(import_config.pending_dir.glob("*.json"))

    right = _declare(client, token, sid, "export.xlsx", _sha(xlsx_bytes))
    assert right.status_code == 200
    assert right.get_json()["verified"] is True
    assert _complete(client, token, sid).status_code == 200


def test_bytes_corrupted_on_the_server_are_caught_by_the_whole_file_check(
    client, token, xlsx_bytes, webapp_config
):
    """Every chunk matched in transit, but the assembled file differs - an
    offset bug or a disk fault. Only the whole-file hash can see this."""
    sid = _create(client, token)
    _send(client, token, sid, "export.xlsx", xlsx_bytes)
    path = webapp_config.submissions_dir / sid / "export.xlsx"
    data = bytearray(path.read_bytes())
    data[100] ^= 0xFF
    path.write_bytes(bytes(data))

    response = _declare(client, token, sid, "export.xlsx", _sha(xlsx_bytes))

    assert response.status_code == 422
    assert "did not verify" in response.get_json()["error"]


def test_a_hash_declared_early_is_checked_once_the_last_byte_arrives(client, token, xlsx_bytes):
    sid = _create(client, token)
    half = len(xlsx_bytes) // 2
    _put(client, token, sid, "export.xlsx", xlsx_bytes[:half], 0, len(xlsx_bytes))

    early = _declare(client, token, sid, "export.xlsx", _sha(xlsx_bytes))
    assert early.status_code == 202
    assert early.get_json()["verified"] is False

    _put(client, token, sid, "export.xlsx", xlsx_bytes[half:], half, len(xlsx_bytes))
    # /complete runs the check itself for a declared, unchecked file.
    assert _complete(client, token, sid).status_code == 200


def test_a_new_chunk_voids_an_earlier_verification(tmp_path):
    store = SubmissionStore(tmp_path / "s")
    submission, _ = store.create(_METADATA, "k")
    sid = submission.submission_id
    store.write_chunk(sid, "clip.mp4", 0, 9, 10, b"0123456789")
    assert store.declare_sha256(sid, "clip.mp4", _sha(b"0123456789")).verified

    store.reset_slot(sid, "clip.mp4")
    store.write_chunk(sid, "clip.mp4", 0, 9, 10, b"abcdefghij")

    state = store.get(sid).slots["clip.mp4"]
    assert state.client_sha256 is None
    assert not state.verified


def test_resume_after_a_restart_still_ends_verified(
    client, token, xlsx_bytes, import_config, webapp_config
):
    """Half sent, server restarted, the phone carries on: the whole-file
    check runs on the bytes as reassembled across both runs."""
    from webapp.app import create_app

    sid = _create(client, token)
    half = len(xlsx_bytes) // 2
    first = xlsx_bytes[:half]
    _put(client, token, sid, "export.xlsx", first, 0, len(xlsx_bytes), _sha(first))

    restarted = create_app(import_config, webapp_config).test_client()
    rest = xlsx_bytes[half:]
    _put(restarted, token, sid, "export.xlsx", rest, half, len(xlsx_bytes), _sha(rest))
    declared = _declare(restarted, token, sid, "export.xlsx", _sha(xlsx_bytes))

    assert declared.status_code == 200
    assert declared.get_json()["verified"] is True
    assert _complete(restarted, token, sid).status_code == 200


def test_declaring_for_an_unknown_slot_or_with_a_bad_hash_is_refused(client, token):
    sid = _create(client, token)
    assert _declare(client, token, sid, "nothing.mp4", "0" * 64).status_code == 400
    _put(client, token, sid, "clip.mp4", b"abc", 0, 3)
    assert _declare(client, token, sid, "clip.mp4", "xyz").status_code == 400
    assert _declare(client, token, "0" * 32, "clip.mp4", "0" * 64).status_code == 404


def test_reset_drops_one_file_so_it_can_be_sent_again(client, token, webapp_config):
    sid = _create(client, token)
    _put(client, token, sid, "clip.mp4", b"abc", 0, 3)

    response = client.delete(f"/api/submissions/{sid}/files/clip.mp4", headers=_auth(token))

    assert response.status_code == 200
    assert not (webapp_config.submissions_dir / sid / "clip.mp4").exists()
    listed = client.get("/api/submissions", headers=_auth(token)).get_json()
    assert listed[0]["files"] == []
    again = client.delete(f"/api/submissions/{sid}/files/clip.mp4", headers=_auth(token))
    assert again.status_code == 404


# --- The staged copy and the manifest ----------------------------------------


def test_staging_writes_a_manifest_proving_every_copy(
    client, token, xlsx_bytes, webapp_config, import_config
):
    sid = _create(client, token)
    _send(client, token, sid, "export.xlsx", xlsx_bytes)
    _send(client, token, sid, "clip.mp4", _VIDEO)
    assert _declare(client, token, sid, "export.xlsx", _sha(xlsx_bytes)).status_code == 200
    assert _declare(client, token, sid, "clip.mp4", _sha(_VIDEO)).status_code == 200

    response = _complete(client, token, sid)

    assert response.status_code == 200, response.get_json()
    manifest_path = webapp_config.media_dir / "2026-08-06_Alex.upload-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["format"] == "rally-ai/upload-manifest"
    assert manifest["all_verified"] is True
    assert manifest["json_filename"] == "2026-08-06_Alex.json"
    by_slot = {entry["slot"]: entry for entry in manifest["files"]}

    video = by_slot["clip.mp4"]
    assert video["bytes"] == len(_VIDEO)
    assert video["phone_sha256"] == video["server_sha256"] == video["staged_sha256"] == _sha(_VIDEO)
    assert video["chunks_hashed"] == len(_VIDEO) // 4096
    assert video["chunks_rejected"] == 0
    staged_clip = webapp_config.media_dir / "2026-08-06_Alex" / "clip.mp4"
    assert video["staged_as"] == str(staged_clip)
    assert staged_clip.read_bytes() == _VIDEO

    export = by_slot["export.xlsx"]
    assert export["archived_sha256"] == export["phone_sha256"] == _sha(xlsx_bytes)
    assert export["staged_as"].endswith("::2026-08-06_Alex_export.xlsx")

    # The same record stays on the submission after its files are cleared,
    # and the manifest file is outside the clip folder Film Review lists.
    # The laptop's inbox shows it in full; the phone gets it without laptop
    # paths (only bare staged names).
    (inboxed,) = client.get("/api/companion").get_json()["submissions"]
    assert inboxed["manifest"]["files"] == manifest["files"]
    assert inboxed["manifest"]["path"] == str(manifest_path)
    staged = response.get_json()
    assert "path" not in staged["manifest"]
    bare = {"export.xlsx": "2026-08-06_Alex_export.xlsx", "clip.mp4": "clip.mp4"}
    assert staged["manifest"]["files"] == [
        {**entry, "staged_as": bare[entry["slot"]]} for entry in manifest["files"]
    ]
    assert sorted(p.name for p in staged_clip.parent.iterdir()) == ["clip.mp4"]


def test_a_staged_copy_that_differs_is_refused_and_nothing_is_staged(
    client, token, xlsx_bytes, import_config, monkeypatch
):
    sid = _create(client, token)
    _send(client, token, sid, "export.xlsx", xlsx_bytes)
    assert _declare(client, token, sid, "export.xlsx", _sha(xlsx_bytes)).status_code == 200

    original = VerifiedUpload.save

    def damaging_save(self, dst, buffer_size=1 << 20):
        # A copy that goes wrong between reading the verified file and the
        # disk: what the staged-copy check exists for.
        self.stream = io.BytesIO(b"X" + self.stream.read()[1:])
        return original(self, dst, buffer_size)

    monkeypatch.setattr(VerifiedUpload, "save", damaging_save)

    response = _complete(client, token, sid)

    assert response.status_code == 422
    assert response.get_json()["integrity"] == "staged_copy_mismatch"
    assert "export.xlsx" in response.get_json()["error"]
    assert not list(import_config.pending_dir.glob("*.json"))
    listed = client.get("/api/submissions", headers=_auth(token)).get_json()
    assert listed[0]["state"] == "failed"


def test_an_unreadable_archive_never_sends_the_laptops_path_to_the_phone(
    client, token, xlsx_bytes, tmp_path, monkeypatch, caplog
):
    """A zip read-back failure names the file, never where it sits on the laptop."""
    sid = _create(client, token)
    _send(client, token, sid, "export.xlsx", xlsx_bytes)
    assert _declare(client, token, sid, "export.xlsx", _sha(xlsx_bytes)).status_code == 200

    secret = str(tmp_path / "private" / "uploads" / "2026-08-06_Alex_exports.zip")

    failure = OSError(f"[Errno 13] Permission denied: {secret}")

    def unreadable(*args, **kwargs):
        raise failure

    # Only the read-back in integrity.py fails: staging (openpyxl) and
    # archive_sources still use the real zipfile module.
    monkeypatch.setattr(
        integrity,
        "zipfile",
        types.SimpleNamespace(ZipFile=unreadable, BadZipFile=zipfile.BadZipFile),
    )

    with caplog.at_level("ERROR", logger="webapp.integrity"):
        response = _complete(client, token, sid)

    assert response.status_code == 422
    body = response.get_json()
    assert body["integrity"] == "staged_copy_mismatch"
    [stored] = [
        s
        for s in client.get("/api/submissions", headers=_auth(token)).get_json()
        if s["submission_id"] == sid
    ]
    assert stored["state"] == "failed"
    for text in (body["error"], stored["error"]):
        assert "2026-08-06_Alex_export.xlsx" in text
        assert str(tmp_path) not in text
        assert ":\\" not in text
    # The laptop's own log keeps the full exception, path and all.
    logged = [r.getMessage() for r in caplog.records if r.name == "webapp.integrity"]
    assert str(tmp_path) in str(failure)  # the case being guarded against
    assert any(str(failure) in message for message in logged)


def test_the_laptop_inbox_shows_each_files_verified_status(client, xlsx_bytes):
    code = client.post("/api/companion/pairing").get_json()["code"]
    phone = client.post("/api/pair", json={"code": code}).get_json()["token"]
    sid = _create(client, phone)
    _send(client, phone, sid, "export.xlsx", xlsx_bytes)

    [undeclared] = client.get("/api/companion").get_json()["submissions"]
    assert undeclared["ready"] is False
    assert undeclared["files_verified"] == 0

    _declare(client, phone, sid, "export.xlsx", _sha(xlsx_bytes))
    [verified] = client.get("/api/companion").get_json()["submissions"]
    assert verified["ready"] is True
    assert verified["files_verified"] == 1
    assert verified["files"][0]["verified"] is True
    assert verified["files"][0]["server_sha256"] == _sha(xlsx_bytes)


# --- Pure helpers --------------------------------------------------------------


def test_verified_upload_deletes_a_copy_that_does_not_match(tmp_path):
    upload = VerifiedUpload(
        io.BytesIO(b"hello"), "a.mp4", expected_sha256=_sha(b"world"), expected_bytes=5
    )
    destination = tmp_path / "a.mp4"
    with pytest.raises(UploadIntegrityError, match="a.mp4"):
        upload.save(destination)
    assert not destination.exists()
    assert upload.saved_to is None


def test_verified_upload_records_a_matching_copy(tmp_path):
    upload = VerifiedUpload(
        io.BytesIO(b"hello"), "a.mp4", expected_sha256=_sha(b"hello"), expected_bytes=5
    )
    upload.save(tmp_path / "a.mp4")
    assert upload.saved_to == tmp_path / "a.mp4"
    assert upload.staged_sha256 == _sha(b"hello")
    with pytest.raises(TypeError):
        upload.save(io.BytesIO())


def test_verify_zip_member_checks_the_extracted_bytes(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("x.xlsx", b"sheet")
    assert verify_zip_member(archive, "x.xlsx", _sha(b"sheet")) == _sha(b"sheet")
    with pytest.raises(UploadIntegrityError):
        verify_zip_member(archive, "x.xlsx", _sha(b"other"))
    with pytest.raises(UploadIntegrityError):
        verify_zip_member(archive, "missing.xlsx", _sha(b"sheet"))


def test_normalise_sha256_lowercases_and_validates():
    assert normalise_sha256("A" * 64) == "a" * 64
    with pytest.raises(ValueError):
        normalise_sha256("a" * 63)


def test_store_level_chunk_mismatch_raises_and_counts(tmp_path):
    store = SubmissionStore(tmp_path / "s")
    submission, _ = store.create(_METADATA, "k")
    with pytest.raises(IntegrityMismatch):
        store.write_chunk(submission.submission_id, "c.mp4", 0, 2, 3, b"abc", _sha(b"abd"))
    state = store.get(submission.submission_id).slots["c.mp4"]
    assert state.chunks_rejected == 1
    assert state.received == []
    # Declared before any byte is held: recorded, not verified.
    assert not store.declare_sha256(submission.submission_id, "c.mp4", "0" * 64).verified
    with pytest.raises(SubmissionError):
        store.declare_sha256(submission.submission_id, "other.mp4", "0" * 64)
