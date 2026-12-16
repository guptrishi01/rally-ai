"""Review fixes (2026-12-10) to pairing: what the code promised and did not do.

1. A pairing file that stays busy through every retry must never be taken
   as empty. Every write re-reads first, so an empty read wrote an empty
   state back - unpairing every phone and dropping every submission's
   owner - and a busy read on a phone's request answered 401, which makes
   the phone throw its token away mid-upload.
2. A phone the laptop unpaired mid-upload is told "Pair it again - the
   upload will carry on." It sends its old token as `replaces`; ownership
   survived re-pairing only while that token was still paired, so after a
   laptop-side revoke the re-paired phone was refused its own upload (404).
   The behaviour suite never saw it: it runs from loopback, which sees
   every submission.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from webapp import companion, pairing
from webapp.pairing import PairingStore

_PHONE = {"REMOTE_ADDR": "192.168.1.50"}
_OTHER_PHONE = {"REMOTE_ADDR": "192.168.1.51"}
_METADATA = {"date": "2026-08-06", "opponent": "Alex", "result": "W"}


@pytest.fixture(autouse=True)
def fixed_addresses(monkeypatch):
    """The laptop's LAN address, fixed so no test depends on the machine."""
    monkeypatch.setattr(companion, "lan_addresses", lambda: ["192.168.1.23"])


# --- 1. A busy pairing file is never read as empty ---------------------------


def _always_busy(monkeypatch, path: Path) -> None:
    """Makes every read of one file fail as Windows does when it is held open."""
    real_read = Path.read_text

    def busy(self, *args, **kwargs):
        if self == path:
            raise PermissionError(32, "The process cannot access the file")
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", busy)
    monkeypatch.setattr(pairing, "_BUSY_WAIT_SECONDS", 0)


def test_a_write_never_replaces_a_busy_file_with_an_empty_state(tmp_path, monkeypatch):
    store = PairingStore(tmp_path / "pairing.json")
    device = store.redeem(store.new_code(), "iPhone")
    store.claim_submission("a" * 32, store.owner_of(device.token))

    with monkeypatch.context() as patch:
        _always_busy(patch, store.path)
        with pytest.raises(PermissionError):
            store.new_code()

    # Nothing was lost: the phone is still paired and still owns its upload.
    assert store.is_paired(device.token)
    assert store.submission_owner("a" * 32) == store.owner_of(device.token)


def test_a_busy_file_is_not_an_unpaired_phone(tmp_path, monkeypatch):
    """A 401 makes the phone forget its token; a busy file must not cause one."""
    store = PairingStore(tmp_path / "pairing.json")
    device = store.redeem(store.new_code(), "iPhone")
    with monkeypatch.context() as patch:
        _always_busy(patch, store.path)
        with pytest.raises(PermissionError):
            store.is_paired(device.token)
    assert store.is_paired(device.token)


def test_a_missing_or_damaged_file_still_reads_as_no_pairings(tmp_path):
    store = PairingStore(tmp_path / "pairing.json")
    assert store.devices() == []
    store.path.write_text("{ not json", encoding="utf-8")
    assert store.devices() == []
    store.path.write_text("[1, 2]", encoding="utf-8")
    assert store.devices() == []


# --- 2. Unpaired on the laptop, paired again: the upload is still its own ----


def _mint(client) -> str:
    return client.post("/api/companion/pairing").get_json()["code"]


def _pair(client, address=_PHONE, replaces: str | None = None) -> str:
    body = {"code": _mint(client), "device_name": "iPhone"}
    if replaces is not None:
        body["replaces"] = replaces
    response = client.post("/api/pair", json=body, environ_base=address)
    assert response.status_code == 200, response.get_json()
    return response.get_json()["token"]


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _listed(client, token, address=_PHONE) -> list[str]:
    response = client.get("/api/submissions", headers=_auth(token), environ_base=address)
    assert response.status_code == 200, response.get_json()
    return [s["submission_id"] for s in response.get_json()]


def _revoke_on_the_laptop(client, token: str) -> None:
    handle = companion.device_id(token)
    assert client.delete(f"/api/companion/devices/{handle}").status_code == 200


def test_a_phone_unpaired_on_the_laptop_keeps_its_upload_when_it_pairs_again(client):
    old = _pair(client)
    submission_id = client.post(
        "/api/submissions",
        json={"idempotency_key": "key-a", "metadata": _METADATA},
        headers=_auth(old),
        environ_base=_PHONE,
    ).get_json()["submission_id"]
    _revoke_on_the_laptop(client, old)
    refused = client.get("/api/submissions", headers=_auth(old), environ_base=_PHONE)
    assert refused.status_code == 401

    new = _pair(client, replaces=old)

    assert _listed(client, new) == [submission_id]
    chunk = client.put(
        f"/api/submissions/{submission_id}/files/match.mp4",
        data=b"abc",
        headers={**_auth(new), "Content-Range": "bytes 0-2/10"},
        environ_base=_PHONE,
    )
    assert chunk.status_code == 200, chunk.get_json()


def test_a_revoked_token_is_inherited_once_and_never_reopens_anything(client):
    old = _pair(client)
    client.post(
        "/api/submissions",
        json={"idempotency_key": "key-a", "metadata": _METADATA},
        headers=_auth(old),
        environ_base=_PHONE,
    )
    _revoke_on_the_laptop(client, old)
    first = _pair(client, replaces=old)
    # The old token itself stays revoked, and a second pairing naming it
    # gets a fresh owner: the uploads went with the first.
    stale = client.get("/api/submissions", headers=_auth(old), environ_base=_PHONE)
    assert stale.status_code == 401
    second = _pair(client, _OTHER_PHONE, replaces=old)
    assert len(_listed(client, first)) == 1
    assert _listed(client, second, _OTHER_PHONE) == []


def test_a_token_never_issued_inherits_nothing(client):
    owner = _pair(client)
    client.post(
        "/api/submissions",
        json={"idempotency_key": "key-a", "metadata": _METADATA},
        headers=_auth(owner),
        environ_base=_PHONE,
    )
    stranger = _pair(client, _OTHER_PHONE, replaces="made-up-token")
    assert _listed(client, stranger, _OTHER_PHONE) == []
    assert len(_listed(client, owner)) == 1


def test_only_recent_revocations_are_remembered(tmp_path, monkeypatch):
    monkeypatch.setattr(pairing, "_REVOKED_KEPT", 2)
    store = PairingStore(tmp_path / "pairing.json")
    tokens = [store.redeem(store.new_code(), f"phone {n}").token for n in range(3)]
    owners = [store.owner_of(token) for token in tokens]
    for token in tokens:
        assert store.revoke(token)
    # The oldest revocation fell off the end; the two newest still carry over.
    assert store.owner_of(store.redeem(store.new_code(), replaces=(tokens[0],)).token) != owners[0]
    assert store.owner_of(store.redeem(store.new_code(), replaces=(tokens[2],)).token) == owners[2]


# --- 3. The re-pair reclaim, reviewed as an attacker (2026-12-11) -------------


def _upload_one(client, token, address=_PHONE) -> str:
    return client.post(
        "/api/submissions",
        json={"idempotency_key": "key-a", "metadata": _METADATA},
        headers=_auth(token),
        environ_base=address,
    ).get_json()["submission_id"]


def test_a_phone_that_unpaired_itself_leaves_nothing_to_claim(client):
    """The person chose a fresh start; a copy of the old token (another app,
    a backup of the phone) must not bring the uploads back with a new code."""
    old = _pair(client)
    _upload_one(client, old)
    assert client.delete("/api/pair", headers=_auth(old), environ_base=_PHONE).status_code == 200

    again = _pair(client, _OTHER_PHONE, replaces=old)

    assert _listed(client, again, _OTHER_PHONE) == []


def test_the_laptop_revoking_by_token_keeps_the_phones_uploads_claimable(client):
    """DELETE /api/pair from the laptop with the token in the body is the
    laptop's revoke, the same as the Overview's: the phone can carry on."""
    old = _pair(client)
    submission_id = _upload_one(client, old)
    assert client.delete("/api/pair", json={"token": old}).status_code == 200

    assert _listed(client, _pair(client, replaces=old)) == [submission_id]


def test_a_wrong_or_spent_code_does_not_use_up_the_reclaim(client):
    old = _pair(client)
    submission_id = _upload_one(client, old)
    _revoke_on_the_laptop(client, old)
    refused = client.post(
        "/api/pair", json={"code": "00000000", "replaces": old}, environ_base=_OTHER_PHONE
    )
    assert refused.status_code == 401

    # The phone itself, with a real code, still gets its upload back.
    assert _listed(client, _pair(client, replaces=old)) == [submission_id]


def test_a_near_miss_of_the_old_token_claims_nothing(client):
    old = _pair(client)
    _upload_one(client, old)
    _revoke_on_the_laptop(client, old)
    near = old[:-1] + ("A" if old[-1] != "A" else "B")

    stranger = _pair(client, _OTHER_PHONE, replaces=near)

    assert _listed(client, stranger, _OTHER_PHONE) == []
    # And the real phone's claim is still there.
    assert len(_listed(client, _pair(client, replaces=old))) == 1


def test_the_old_token_is_dead_after_the_reclaim_and_never_stored(client, webapp_config):
    old = _pair(client)
    _upload_one(client, old)
    _revoke_on_the_laptop(client, old)
    new = _pair(client, replaces=old)

    stale = client.get("/api/submissions", headers=_auth(old), environ_base=_PHONE)
    assert stale.status_code == 401
    # Naming it as the Bearer header (not the body) changes nothing either.
    code = _mint(client)
    third = client.post(
        "/api/pair", json={"code": code}, headers=_auth(old), environ_base=_OTHER_PHONE
    ).get_json()["token"]
    assert _listed(client, third, _OTHER_PHONE) == []
    assert len(_listed(client, new)) == 1
    # Only digests of revoked tokens are kept on disk, never a token.
    state = webapp_config.pairing_path.read_text("utf-8")
    assert "revoked_owners" in state and old not in state
