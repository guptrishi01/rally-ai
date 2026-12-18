"""A JSON body that is not an object gets a plain 400, never a 500.

The phone routes read `request.get_json(...) or {}` and then `.get(...)`:
a body of `[1]`, `"x"` or `3` is truthy, survives the `or {}`, and has no
`.get` - an AttributeError, so a 500 with no words. Every route a phone (or
anything else on the LAN) can post JSON to is checked here with each
non-object shape.
"""

from __future__ import annotations

import hashlib
import json

import pytest

LAN = {"REMOTE_ADDR": "192.168.1.50"}
SHAPES = ["[1, 2]", '"text"', "3", "true", "null"]
MATCH = {"date": "2026-08-21", "opponent": "Alex", "result": "W", "recording_consent": True}


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def phone(client):
    code = client.post("/api/companion/pairing").get_json()["code"]
    return client.post(
        "/api/pair", json={"code": code, "device_name": "iPhone"}, environ_base=LAN
    ).get_json()["token"]


@pytest.fixture
def submission_id(client, phone):
    created = client.post(
        "/api/submissions",
        json={"idempotency_key": "shapes", "metadata": MATCH},
        headers=_auth(phone),
        environ_base=LAN,
    )
    assert created.status_code == 201
    return created.get_json()["submission_id"]


def _post(client, path, raw, token=None, method="post"):
    return getattr(client, method)(
        path,
        data=raw,
        content_type="application/json",
        headers=_auth(token) if token else {},
        environ_base=LAN,
    )


@pytest.mark.parametrize("raw", SHAPES)
def test_creating_a_submission_with_a_non_object_body_is_a_400(client, phone, raw):
    response = _post(client, "/api/submissions", raw, phone)
    assert response.status_code == 400, response.data
    assert "error" in response.get_json()


@pytest.mark.parametrize("raw", SHAPES)
def test_confirming_consent_with_a_non_object_body_is_a_400(
    client, phone, submission_id, raw
):
    response = _post(client, f"/api/submissions/{submission_id}/consent", raw, phone)
    assert response.status_code == 400, response.data
    assert "error" in response.get_json()


@pytest.mark.parametrize("raw", SHAPES)
def test_declaring_a_hash_with_a_non_object_body_is_a_400(client, phone, submission_id, raw):
    payload = b"x" * 10
    client.put(
        f"/api/submissions/{submission_id}/files/a.xlsx",
        data=payload,
        headers={**_auth(phone), "Content-Range": "bytes 0-9/10"},
        environ_base=LAN,
    )
    response = _post(client, f"/api/submissions/{submission_id}/files/a.xlsx/sha256", raw, phone)
    assert response.status_code == 400, response.data
    # And a real declaration still works afterwards.
    good = _post(
        client,
        f"/api/submissions/{submission_id}/files/a.xlsx/sha256",
        json.dumps({"sha256": hashlib.sha256(payload).hexdigest()}),
        phone,
    )
    assert good.status_code == 200


@pytest.mark.parametrize("raw", SHAPES)
def test_pairing_with_a_non_object_body_is_a_400(client, raw):
    response = _post(client, "/api/pair", raw)
    assert response.status_code == 400, response.data


@pytest.mark.parametrize("raw", SHAPES)
def test_unpairing_with_a_non_object_body_is_not_a_500(client, phone, raw):
    response = _post(client, "/api/pair", raw, phone, method="delete")
    assert response.status_code < 500, response.data


@pytest.mark.parametrize("raw", SHAPES)
@pytest.mark.parametrize(
    "path",
    ["/api/matches/1/journal", "/api/matches/1/coach", "/api/tracking/x.json/start"],
)
def test_laptop_json_routes_answer_a_non_object_body_without_a_500(client, path, raw):
    method = "put" if path.endswith("journal") else "post"
    response = getattr(client, method)(path, data=raw, content_type="application/json")
    assert response.status_code < 500, (path, response.data)


@pytest.mark.parametrize("path", ["/api/tracking/x.json/start", "/api/matches/1/coach"])
def test_a_post_with_no_body_at_all_is_read_as_empty_as_before(client, path):
    response = client.post(path)
    assert response.status_code != 400 or "JSON object" not in response.get_json()["error"]


def test_pairing_with_no_body_is_still_a_refused_code(client):
    assert client.post("/api/pair", environ_base=LAN).status_code == 401


# --- the label, correction and highlight routes ------------------------------

# A body that is there and is not a JSON object - broken JSON and null included:
# read as {} they would start a labelling session or a render with defaults
# nobody asked for (the job routes' rule, `tracking_jobs.json_object_body`).
NOT_OBJECTS = [*SHAPES, "{not json"]
LABEL_ROUTES = [
    "/api/label/x.json/start",
    "/api/label/x.json/ball",
    "/api/label/x.json/window",
    "/api/pending/x.json/shots/1",
]


@pytest.mark.parametrize("raw", NOT_OBJECTS)
@pytest.mark.parametrize("path", LABEL_ROUTES)
def test_label_and_correction_routes_answer_a_non_object_body_with_a_plain_400(
    client, path, raw
):
    response = client.post(path, data=raw, content_type="application/json")
    assert response.status_code == 400, (path, raw, response.data)
    assert response.get_json() == {"error": "The request body must be a JSON object."}


@pytest.mark.parametrize("path", LABEL_ROUTES)
def test_label_and_correction_routes_still_read_no_body_as_empty(client, path):
    """No body at all is {} as before: the route goes on to look for the match."""
    response = client.post(path)
    assert response.status_code == 404, (path, response.data)


@pytest.fixture
def highlights_match(import_config, webapp_config):
    """A finalized tracked match with a recording, so the highlights route
    gets as far as reading its body."""
    from swingvision_import import games_review
    from swingvision_import.db import get_connection
    from swingvision_import.load import finalize_and_load
    from swingvision_import.review import save_pending
    from tests.outputs.conftest import build_record

    record = build_record()
    for point in record.sets[0].points:
        if point.point_won is None:
            point.point_won, point.point_end_type = True, "winner"
            point.confirmed_by = "human"
        point.needs_review = False
    games_review.apply_action(record, {"action": "game_won", "point": 7, "winner": "guest"})
    connection = get_connection(import_config.db_path, import_config.schema_path)
    match_id = finalize_and_load(connection, record)
    connection.close()
    save_pending(record, import_config.pending_dir)
    folder = webapp_config.media_dir / "2026-08-21_Opponent"
    folder.mkdir(parents=True)
    (folder / "rec.mp4").write_bytes(b"video")
    return match_id


@pytest.mark.parametrize("raw", NOT_OBJECTS)
def test_the_highlights_route_answers_a_non_object_body_with_a_plain_400_and_renders_nothing(
    client, monkeypatch, highlights_match, raw
):
    from outputs import highlights

    def no_reel(*args, **kwargs):
        raise AssertionError("no reel for a body that is not a JSON object")

    monkeypatch.setattr(highlights, "render_reel", no_reel)
    response = client.post(
        f"/api/matches/{highlights_match}/highlights", data=raw, content_type="application/json"
    )
    assert response.status_code == 400, (raw, response.data)
    assert response.get_json() == {"error": "The request body must be a JSON object."}
