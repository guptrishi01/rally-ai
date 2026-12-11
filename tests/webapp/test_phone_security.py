"""Hardening of the phone companion for shared networks.

Two separable rules, each with its own section:

1. Failed pairing-code guesses at POST /api/pair are limited per remote
   address and in total, with a lockout window - while a correct first try
   is never affected, the laptop itself is never limited, and minting a new
   code on the laptop lifts the network-wide lockout.
2. A paired phone sees and touches only its own submissions; the laptop
   (loopback) still sees all of them.

Through the real app built by create_app() with injected test config, as
in test_companion.py. The Flask test client's default address is
127.0.0.1 (the laptop), so every phone request here names a LAN address.
"""

from __future__ import annotations

import hashlib
import threading

import pytest

from webapp import companion, pairing
from webapp.app import create_app
from webapp.config import WebAppConfig
from webapp.pairing import PairingLimits, PairingLocked, PairingStore

_PHONE = {"REMOTE_ADDR": "192.168.1.50"}
_OTHER_PHONE = {"REMOTE_ADDR": "192.168.1.51"}
_METADATA = {"date": "2026-08-06", "opponent": "Alex", "result": "W"}


@pytest.fixture(autouse=True)
def fixed_addresses(monkeypatch):
    """The laptop's LAN address, fixed so no test depends on the machine."""
    monkeypatch.setattr(companion, "lan_addresses", lambda: ["192.168.1.23"])


class _Clock:
    """A monotonic clock the tests move by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(pairing, "_monotonic", fake)
    return fake


def _mint(client) -> str:
    return client.post("/api/companion/pairing").get_json()["code"]


def _wrong(code: str) -> str:
    """A code that is certainly not the live one."""
    return "00000000" if code != "00000000" else "00000001"


def _guess(client, code: str, address: dict[str, str] = _PHONE):
    return client.post(
        "/api/pair", json={"code": code, "device_name": "iPhone"}, environ_base=address
    )


def _addr(n: int) -> dict[str, str]:
    return {"REMOTE_ADDR": f"192.168.1.{100 + n}"}


# --- 1. Failed pairing guesses are limited ------------------------------


def test_a_correct_first_try_pairs(client, clock):
    response = _guess(client, _mint(client))
    assert response.status_code == 200
    assert response.get_json()["token"]


def test_five_wrong_codes_lock_that_address_out_even_for_the_right_code(client, clock):
    code = _mint(client)
    for _ in range(5):
        assert _guess(client, _wrong(code)).status_code == 401
    locked = _guess(client, code)
    assert locked.status_code == 429
    body = locked.get_json()
    assert body["pairing"] == "locked"
    assert isinstance(body["retry_after_seconds"], int) and body["retry_after_seconds"] > 0
    assert int(locked.headers["Retry-After"]) == body["retry_after_seconds"]
    assert "minute" in body["error"]
    # The code was not spent by the refused attempt: another phone still uses it.
    assert _guess(client, code, _OTHER_PHONE).status_code == 200


def test_one_locked_address_does_not_stop_another_phone(client, clock):
    code = _mint(client)
    for _ in range(6):
        _guess(client, _wrong(code))
    assert _guess(client, code, _OTHER_PHONE).status_code == 200


def test_the_address_lockout_ends_when_its_window_passes(client, clock):
    code = _mint(client)
    for _ in range(5):
        _guess(client, _wrong(code))
    wait = _guess(client, code).get_json()["retry_after_seconds"]
    clock.now += wait - 1
    assert _guess(client, code).status_code == 429
    clock.now += 1
    assert _guess(client, code).status_code == 200


def test_many_addresses_together_lock_pairing_until_the_laptop_mints_a_code(client, clock):
    code = _mint(client)
    for n in range(5):  # 5 addresses x 4 guesses = 20: none locked on its own
        for _ in range(4):
            assert _guess(client, _wrong(code), _addr(n)).status_code == 401
    refused = _guess(client, code, _OTHER_PHONE)
    assert refused.status_code == 429
    assert "new code" in refused.get_json()["error"]
    # The laptop can always get its owner paired: a new code lifts it.
    fresh = _mint(client)
    assert _guess(client, fresh, _OTHER_PHONE).status_code == 200


def test_minting_does_not_hand_a_locked_address_a_fresh_budget(client, clock):
    code = _mint(client)
    for _ in range(5):
        _guess(client, _wrong(code))
    fresh = _mint(client)
    assert _guess(client, fresh).status_code == 429


def test_one_device_alone_can_never_lock_everyone_out(client, clock):
    code = _mint(client)
    for _ in range(50):
        _guess(client, _wrong(code))
    assert _guess(client, code, _OTHER_PHONE).status_code == 200


def test_the_laptop_itself_is_never_limited(client, clock):
    code = _mint(client)
    for _ in range(30):
        assert client.post("/api/pair", json={"code": _wrong(code)}).status_code == 401
    assert client.post("/api/pair", json={"code": code}).status_code == 200


def test_a_successful_pairing_clears_that_address(client, clock):
    code = _mint(client)
    for _ in range(4):
        _guess(client, _wrong(code))
    assert _guess(client, code).status_code == 200
    second = _mint(client)
    for _ in range(4):
        assert _guess(client, _wrong(second)).status_code == 401
    assert _guess(client, second).status_code == 200


def test_ipv6_addresses_in_one_network_share_a_budget(client, clock):
    code = _mint(client)
    for n in range(5):
        _guess(client, _wrong(code), {"REMOTE_ADDR": f"2001:db8:1:2::{n + 1}"})
    assert _guess(client, code, {"REMOTE_ADDR": "2001:db8:1:2::99"}).status_code == 429
    assert _guess(client, code, {"REMOTE_ADDR": "2001:db8:1:3::1"}).status_code == 200


def test_concurrent_guesses_cannot_overrun_the_budget(tmp_path, clock):
    store = PairingStore(tmp_path / "pairing.json")
    store.new_code()
    answers: list[str] = []
    lock = threading.Lock()

    def guess() -> None:
        try:
            result = store.redeem("00000000", address="192.168.1.50")
            outcome = "paired" if result else "wrong"
        except PairingLocked:
            outcome = "locked"
        with lock:
            answers.append(outcome)

    threads = [threading.Thread(target=guess) for _ in range(40)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert answers.count("wrong") + answers.count("paired") <= 5
    assert answers.count("locked") >= 35


def test_redeem_without_an_address_is_not_limited(tmp_path, clock):
    store = PairingStore(tmp_path / "pairing.json")
    code = store.new_code()
    for _ in range(40):
        assert store.redeem("00000000") is None
    assert store.redeem(code) is not None


def test_limits_are_configurable(tmp_path, clock):
    limits = PairingLimits(per_address_failures=2, global_failures=3, window_seconds=60)
    store = PairingStore(tmp_path / "pairing.json", limits=limits)
    store.new_code()
    for _ in range(2):
        assert store.redeem("00000000", address="10.0.0.1") is None
    with pytest.raises(PairingLocked) as locked:
        store.redeem("00000000", address="10.0.0.1")
    assert not locked.value.everyone
    assert store.redeem("00000000", address="10.0.0.2") is None
    with pytest.raises(PairingLocked) as everyone:
        store.redeem("00000000", address="10.0.0.3")
    assert everyone.value.everyone


def test_the_window_is_never_shorter_than_a_code_lives(tmp_path, clock):
    store = PairingStore(
        tmp_path / "pairing.json",
        code_ttl_seconds=900,
        limits=PairingLimits(window_seconds=60),
    )
    store.new_code()
    for _ in range(5):
        store.redeem("00000000", address="10.0.0.1")
    with pytest.raises(PairingLocked) as locked:
        store.redeem("00000000", address="10.0.0.1")
    assert locked.value.retry_after_seconds == 900


def test_the_wrong_code_message_follows_the_configured_lifetime(import_config, tmp_path):
    config = WebAppConfig(
        uploads_dir=tmp_path / "uploads",
        media_dir=tmp_path / "media",
        submissions_dir=tmp_path / "submissions",
        pairing_code_ttl_seconds=600,
    )
    client = create_app(import_config, config).test_client()
    response = client.post("/api/pair", json={"code": "00000000"}, environ_base=_PHONE)
    assert response.status_code == 401
    body = response.get_json()
    assert "10 minutes" in body["error"]
    assert "five minutes" not in body["error"]
    assert body["code_ttl_seconds"] == 600


# --- 2. A phone sees only its own submissions ---------------------------


def _pair(client, address: dict[str, str] = _PHONE, replaces: str | None = None) -> str:
    body = {"code": _mint(client), "device_name": "iPhone"}
    if replaces is not None:
        body["replaces"] = replaces
    response = client.post("/api/pair", json=body, environ_base=address)
    assert response.status_code == 200
    return response.get_json()["token"]


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _create(client, token, key: str, address=_PHONE):
    return client.post(
        "/api/submissions",
        json={"idempotency_key": key, "metadata": _METADATA},
        headers=_auth(token),
        environ_base=address,
    )


def _listed(client, token, address=_PHONE) -> list[str]:
    response = client.get("/api/submissions", headers=_auth(token), environ_base=address)
    assert response.status_code == 200
    return [s["submission_id"] for s in response.get_json()]


def test_a_phone_lists_only_its_own_submissions_and_the_laptop_lists_all(client):
    mine, theirs = _pair(client), _pair(client, _OTHER_PHONE)
    a = _create(client, mine, "key-a").get_json()["submission_id"]
    b = _create(client, theirs, "key-b", _OTHER_PHONE).get_json()["submission_id"]
    assert _listed(client, mine) == [a]
    assert _listed(client, theirs, _OTHER_PHONE) == [b]
    # The laptop, with any paired token, still sees every submission.
    assert sorted(_listed(client, mine, {"REMOTE_ADDR": "127.0.0.1"})) == sorted([a, b])
    inbox = client.get("/api/companion").get_json()["submissions"]
    assert sorted(s["submission_id"] for s in inbox) == sorted([a, b])


def _foreign_requests(submission_id: str, xlsx: bytes):
    digest = hashlib.sha256(xlsx).hexdigest()
    total = len(xlsx)
    return [
        ("PUT", f"/api/submissions/{submission_id}/files/match.xlsx", {
            "data": xlsx, "headers": {"Content-Range": f"bytes 0-{total - 1}/{total}"}}),
        ("POST", f"/api/submissions/{submission_id}/files/match.xlsx/sha256", {
            "json": {"sha256": digest}}),
        ("DELETE", f"/api/submissions/{submission_id}/files/match.xlsx", {}),
        ("POST", f"/api/submissions/{submission_id}/complete", {}),
        ("DELETE", f"/api/submissions/{submission_id}", {}),
    ]


def test_another_phone_cannot_touch_a_submission_on_any_route(client, xlsx_bytes):
    mine, theirs = _pair(client), _pair(client, _OTHER_PHONE)
    submission_id = _create(client, mine, "key-a").get_json()["submission_id"]
    for method, path, extra in _foreign_requests(submission_id, xlsx_bytes):
        headers = {**_auth(theirs), **extra.pop("headers", {})}
        response = client.open(
            path, method=method, headers=headers, environ_base=_OTHER_PHONE, **extra
        )
        assert response.status_code == 404, (method, path, response.get_json())
        assert response.get_json()["error"] == "Unknown submission."
    # Nothing happened to it: still there, no file received.
    [listed] = client.get(
        "/api/submissions", headers=_auth(mine), environ_base=_PHONE
    ).get_json()
    assert listed["submission_id"] == submission_id
    assert listed["files"] == []


def test_the_owner_still_uses_every_route(client, xlsx_bytes):
    mine = _pair(client)
    submission_id = _create(client, mine, "key-a").get_json()["submission_id"]
    statuses = []
    for method, path, extra in _foreign_requests(submission_id, xlsx_bytes)[:2]:
        headers = {**_auth(mine), **extra.pop("headers", {})}
        response = client.open(path, method=method, headers=headers, environ_base=_PHONE, **extra)
        statuses.append(response.status_code)
    assert statuses == [200, 200]
    deleted = client.delete(
        f"/api/submissions/{submission_id}", headers=_auth(mine), environ_base=_PHONE
    )
    assert deleted.status_code == 200


def test_another_phone_cannot_take_a_submission_by_its_idempotency_key(client):
    mine, theirs = _pair(client), _pair(client, _OTHER_PHONE)
    original = _create(client, mine, "key-a")
    assert original.status_code == 201
    stolen = _create(client, theirs, "key-a", _OTHER_PHONE)
    assert stolen.status_code == 409
    assert "submission_id" not in stolen.get_json()
    retried = _create(client, mine, "key-a")
    assert retried.status_code == 200
    assert retried.get_json()["submission_id"] == original.get_json()["submission_id"]


def test_pairing_again_keeps_the_phones_submissions(client):
    old = _pair(client)
    submission_id = _create(client, old, "key-a").get_json()["submission_id"]
    new = _pair(client, replaces=old)
    assert _listed(client, new) == [submission_id]


def test_a_submission_from_before_ownership_is_claimed_by_its_key(client, webapp_config):
    mine, theirs = _pair(client), _pair(client, _OTHER_PHONE)
    submission_id = _create(client, mine, "key-a").get_json()["submission_id"]
    # As if made by a server older than this rule: no owner recorded.
    PairingStore(webapp_config.pairing_path).forget_submission(submission_id)
    assert _listed(client, mine) == []
    assert _listed(client, theirs, _OTHER_PHONE) == []
    # Only the phone that holds the key (its own UUID) can claim it back.
    assert _create(client, mine, "key-a").status_code == 200
    assert _listed(client, mine) == [submission_id]
    assert _create(client, theirs, "key-a", _OTHER_PHONE).status_code == 409


def test_deleting_a_submission_forgets_its_owner(client, webapp_config):
    mine = _pair(client)
    submission_id = _create(client, mine, "key-a").get_json()["submission_id"]
    store = PairingStore(webapp_config.pairing_path)
    assert store.submission_owner(submission_id) is not None
    client.delete(f"/api/submissions/{submission_id}", headers=_auth(mine), environ_base=_PHONE)
    assert store.submission_owner(submission_id) is None


def test_the_laptop_drop_forgets_the_owner_too(client, webapp_config):
    mine = _pair(client)
    submission_id = _create(client, mine, "key-a").get_json()["submission_id"]
    assert client.delete(f"/api/companion/submissions/{submission_id}").status_code == 200
    assert PairingStore(webapp_config.pairing_path).submission_owner(submission_id) is None
