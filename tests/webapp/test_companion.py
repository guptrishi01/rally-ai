"""API tests for the phone companion's laptop side and the phone page.

Through the real app built by create_app() with injected test config, as
in test_submissions.py. The laptop-only routes are exercised both from
loopback (the Flask test client's default address, i.e. the laptop) and
from a LAN address, which must be refused even when it holds a valid
device token.
"""

from __future__ import annotations

import hashlib

import pytest
from flask import Flask

from webapp import companion
from webapp.companion import (
    device_id,
    is_loopback,
    is_public_path,
    lan_addresses,
    pairing_url,
    register_mobile_route,
)
from webapp.config import WebAppConfig

_LAN = {"REMOTE_ADDR": "192.168.1.50"}
_METADATA = {"date": "2026-08-06", "opponent": "Alex", "result": "W"}


@pytest.fixture(autouse=True)
def fixed_addresses(monkeypatch):
    """The laptop's LAN address, fixed so no test depends on the machine."""
    monkeypatch.setattr(companion, "lan_addresses", lambda: ["192.168.1.23"])


def _pair(client) -> str:
    """Pairs a phone the way it really happens: laptop mints, phone redeems."""
    code = client.post("/api/companion/pairing").get_json()["code"]
    response = client.post(
        "/api/pair", json={"code": code, "device_name": "iPhone"}, environ_base=_LAN
    )
    assert response.status_code == 200
    return response.get_json()["token"]


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _submission_with_export(client, token, xlsx_bytes) -> str:
    created = client.post(
        "/api/submissions",
        json={"idempotency_key": "phone-1", "metadata": _METADATA},
        headers=_auth(token),
        environ_base=_LAN,
    )
    submission_id = created.get_json()["submission_id"]
    total = len(xlsx_bytes)
    response = client.put(
        f"/api/submissions/{submission_id}/files/match.xlsx",
        data=xlsx_bytes,
        headers={**_auth(token), "Content-Range": f"bytes 0-{total - 1}/{total}"},
        environ_base=_LAN,
    )
    assert response.status_code == 200
    declared = client.post(
        f"/api/submissions/{submission_id}/files/match.xlsx/sha256",
        json={"sha256": hashlib.sha256(xlsx_bytes).hexdigest()},
        headers=_auth(token),
        environ_base=_LAN,
    )
    assert declared.status_code == 200
    return submission_id


# --- pure helpers ------------------------------------------------------


@pytest.mark.parametrize(
    "path, public",
    [
        ("/api/pair", True),
        ("/mobile", True),
        ("/mobile/", True),
        ("/mobile/assets/index-abc.js", True),
        ("/mobile/../api/overview", False),
        ("/mobilex", False),
        ("/api/pair/extra", False),
        ("/api/submissions", False),
        ("/api/companion", False),
        ("/api/companion/pairing", False),
        ("/", False),
        ("/assets/index-abc.js", False),
        ("/media/x/match.mp4", False),
    ],
)
def test_only_pairing_and_the_phone_page_are_public(path, public):
    assert is_public_path(path) is public


@pytest.mark.parametrize(
    "address, loopback",
    [("127.0.0.1", True), ("::1", True), ("::ffff:127.0.0.1", True),
     ("192.168.1.50", False), (None, False), ("localhost", False)],
)
def test_loopback_means_this_computer_only(address, loopback):
    assert is_loopback(address) is loopback


def test_the_pairing_code_rides_in_the_fragment_never_sent_to_a_server():
    assert pairing_url("192.168.1.23", 5000, "48210937") == (
        "http://192.168.1.23:5000/mobile#code=48210937"
    )
    assert pairing_url("10.0.0.2", 80, "1") == "http://10.0.0.2/mobile#code=1"
    assert pairing_url("10.0.0.2", None, "1") == "http://10.0.0.2/mobile#code=1"


def test_device_ids_are_stable_and_do_not_reveal_the_token():
    token = "secret-token-value"
    assert device_id(token) == device_id(token)
    assert token not in device_id(token)
    assert len(device_id(token)) == 16


def test_lan_addresses_never_offers_an_address_a_phone_cannot_reach(monkeypatch):
    class FakeSocket:
        def __init__(self, *args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def connect(self, target):
            pass

        def getsockname(self):
            return ("192.168.1.23", 50000)

    monkeypatch.setattr(companion.socket, "socket", FakeSocket)
    monkeypatch.setattr(
        companion.socket,
        "getaddrinfo",
        lambda *a, **k: [
            (None, None, None, None, ("127.0.0.1", 0)),
            (None, None, None, None, ("169.254.3.4", 0)),
            (None, None, None, None, ("192.168.1.23", 0)),
            (None, None, None, None, ("172.20.0.1", 0)),
        ],
    )
    assert lan_addresses() == ["192.168.1.23", "172.20.0.1"]


def test_lan_addresses_survives_a_machine_with_no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("no network")

    monkeypatch.setattr(companion.socket, "socket", refuse)
    monkeypatch.setattr(companion.socket, "getaddrinfo", refuse)
    assert lan_addresses() == []


# --- laptop routes ----------------------------------------------------


def test_minting_returns_a_code_its_qr_url_and_the_lan_state(client):
    body = client.post("/api/companion/pairing").get_json()
    assert len(body["code"]) == 8 and body["code"].isdigit()
    assert body["ttl_seconds"] == 300
    assert body["lan_enabled"] is False  # the test app was not started with --lan
    [link] = body["links"]
    assert link["address"] == "192.168.1.23"
    assert link["url"] == f"http://192.168.1.23/mobile#code={body['code']}"
    assert link["qr"]["size"] > 21 and link["qr"]["path"].startswith("M")


def test_the_qr_shown_on_the_laptop_scans_to_a_code_that_pairs(client):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from webapp.qr import encode

    body = client.post("/api/companion/pairing").get_json()
    url = body["links"][0]["url"]
    modules = np.array(encode(url), dtype=np.uint8)
    image = np.pad(np.where(modules == 1, 0, 255).astype(np.uint8), 4, constant_values=255)
    image = cv2.resize(image, None, fx=10, fy=10, interpolation=cv2.INTER_NEAREST)
    scanned = cv2.QRCodeDetector().detectAndDecode(image)[0]
    code = scanned.split("#code=", 1)[1]
    response = client.post("/api/pair", json={"code": code}, environ_base=_LAN)
    assert response.status_code == 200
    assert response.get_json()["token"]


def test_the_lan_flag_reaches_the_panel(import_config, tmp_path):
    from webapp.app import create_app

    config = WebAppConfig(
        uploads_dir=tmp_path / "u", media_dir=tmp_path / "m",
        submissions_dir=tmp_path / "s", lan=True,
    )
    client = create_app(import_config, config).test_client()
    assert client.post("/api/companion/pairing").get_json()["lan_enabled"] is True
    assert client.get("/api/companion").get_json()["lan_enabled"] is True


def test_no_lan_address_means_no_qr_rather_than_a_wrong_one(client, monkeypatch):
    monkeypatch.setattr(companion, "lan_addresses", lambda: [])
    body = client.post("/api/companion/pairing").get_json()
    assert body["links"] == []
    assert body["code"]  # still shown: it can be typed on the phone


@pytest.mark.parametrize(
    "method, path",
    [
        ("post", "/api/companion/pairing"),
        ("get", "/api/companion"),
        ("delete", "/api/companion/devices/abc"),
        ("post", "/api/companion/submissions/" + "0" * 32 + "/stage"),
        ("delete", "/api/companion/submissions/" + "0" * 32),
    ],
)
def test_laptop_routes_refuse_the_lan_even_with_a_paired_token(client, method, path):
    token = _pair(client)
    response = getattr(client, method)(path, headers=_auth(token), environ_base=_LAN)
    assert response.status_code == 403


def test_an_unpaired_phone_reaches_only_the_phone_page_and_pairing(client):
    # The app-level gate (create_app) lets the phone page and its assets
    # through before pairing - nothing else.
    for path in ("/mobile", "/mobile/", "/mobile/assets/missing.js"):
        assert client.get(path, environ_base=_LAN).status_code != 401, path
    for method, path in [
        ("get", "/api/overview"),
        ("get", "/api/pending"),
        ("get", "/api/companion"),
        ("post", "/api/companion/pairing"),
        ("get", "/api/submissions"),
        ("get", "/"),
    ]:
        response = getattr(client, method)(path, environ_base=_LAN)
        assert response.status_code == 401, (method, path)
    # Unpairing is reachable, but revokes nothing without a paired token.
    assert client.delete("/api/pair", environ_base=_LAN).status_code == 404


def test_the_phone_unpairs_itself_with_delete_pair(client):
    token = _pair(client)
    listing = {"headers": _auth(token), "environ_base": _LAN}
    assert client.get("/api/submissions", **listing).status_code == 200
    response = client.delete("/api/pair", headers=_auth(token), environ_base=_LAN)
    assert response.status_code == 200
    assert client.get("/api/submissions", **listing).status_code == 401


def test_the_inbox_lists_devices_by_handle_never_by_token(client):
    token = _pair(client)
    response = client.get("/api/companion")
    assert token not in response.get_data(as_text=True)
    [device] = response.get_json()["devices"]
    assert device == {
        "id": device_id(token),
        "name": "iPhone",
        "paired_at": device["paired_at"],
    }


def test_the_inbox_reports_upload_progress_and_readiness(client, xlsx_bytes):
    token = _pair(client)
    created = client.post(
        "/api/submissions",
        json={"idempotency_key": "phone-1", "metadata": _METADATA},
        headers=_auth(token),
        environ_base=_LAN,
    ).get_json()
    [waiting] = client.get("/api/companion").get_json()["submissions"]
    assert waiting["state"] == "awaiting_files"
    assert waiting["ready"] is False
    assert waiting["bytes_total"] == 0

    half = len(xlsx_bytes) // 2
    client.put(
        f"/api/submissions/{created['submission_id']}/files/match.xlsx",
        data=xlsx_bytes[:half],
        headers={**_auth(token), "Content-Range": f"bytes 0-{half - 1}/{len(xlsx_bytes)}"},
        environ_base=_LAN,
    )
    [partial] = client.get("/api/companion").get_json()["submissions"]
    assert partial["state"] == "uploading"
    assert partial["bytes_received"] == half
    assert partial["bytes_total"] == len(xlsx_bytes)
    assert partial["ready"] is False


def test_a_video_alone_is_not_ready_to_stage(client):
    token = _pair(client)
    created = client.post(
        "/api/submissions",
        json={"idempotency_key": "phone-2", "metadata": _METADATA},
        headers=_auth(token),
        environ_base=_LAN,
    ).get_json()
    client.put(
        f"/api/submissions/{created['submission_id']}/files/clip.mp4",
        data=b"abc",
        headers={**_auth(token), "Content-Range": "bytes 0-2/3"},
        environ_base=_LAN,
    )
    [entry] = client.get("/api/companion").get_json()["submissions"]
    assert entry["ready"] is False
    stage = client.post(f"/api/companion/submissions/{created['submission_id']}/stage")
    assert stage.status_code == 409


def test_the_laptop_stages_a_complete_submission_through_the_same_path(
    client, xlsx_bytes, import_config
):
    token = _pair(client)
    submission_id = _submission_with_export(client, token, xlsx_bytes)
    [ready] = client.get("/api/companion").get_json()["submissions"]
    assert ready["ready"] is True

    staged = client.post(f"/api/companion/submissions/{submission_id}/stage")
    assert staged.status_code == 200, staged.get_json()
    json_filename = staged.get_json()["json_filename"]
    assert (import_config.pending_dir / json_filename).exists()

    [done] = client.get("/api/companion").get_json()["submissions"]
    assert done["state"] == "staged"
    assert done["ready"] is False
    # A second press must not re-run ingest over a match under review.
    again = client.post(f"/api/companion/submissions/{submission_id}/stage")
    assert again.get_json()["json_filename"] == json_filename


def test_revoking_from_the_laptop_cuts_the_phone_off(client):
    token = _pair(client)

    def listing_status() -> int:
        return client.get("/api/submissions", headers=_auth(token), environ_base=_LAN).status_code

    assert listing_status() == 200
    handle = device_id(token)
    assert client.delete(f"/api/companion/devices/{handle}").status_code == 200
    assert listing_status() == 401
    assert client.get("/api/companion").get_json()["devices"] == []
    assert client.delete(f"/api/companion/devices/{handle}").status_code == 404


def test_dropping_a_submission_from_the_laptop(client):
    token = _pair(client)
    created = client.post(
        "/api/submissions",
        json={"idempotency_key": "phone-3", "metadata": _METADATA},
        headers=_auth(token),
        environ_base=_LAN,
    ).get_json()
    sid = created["submission_id"]
    assert client.delete(f"/api/companion/submissions/{sid}").status_code == 200
    assert client.get("/api/companion").get_json()["submissions"] == []
    assert client.delete(f"/api/companion/submissions/{sid}").status_code == 404


# --- the phone page ---------------------------------------------------


def test_the_phone_page_says_how_to_build_it_when_missing(tmp_path):
    app = Flask(__name__)
    register_mobile_route(app, tmp_path / "dist")
    response = app.test_client().get("/mobile")
    assert response.status_code == 404
    assert "npm run build" in response.get_data(as_text=True)


def test_the_phone_page_is_served_uncached_at_both_spellings(tmp_path):
    (tmp_path / "dist" / "mobile").mkdir(parents=True)
    (tmp_path / "dist" / "mobile" / "index.html").write_text("<p>phone</p>", encoding="utf-8")
    app = Flask(__name__)
    register_mobile_route(app, tmp_path / "dist")
    for path in ("/mobile", "/mobile/"):
        response = app.test_client().get(path)
        assert response.status_code == 200
        assert response.get_data(as_text=True) == "<p>phone</p>"
        assert response.headers["Cache-Control"] == "no-store"
        assert response.headers["Referrer-Policy"] == "no-referrer"
