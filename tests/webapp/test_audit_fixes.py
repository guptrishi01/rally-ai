"""Regression tests for the 2026-11-27 audit's web-app items (W2-W5, W8)."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from swingvision_import.review import load_pending


def _upload(client, xlsx_bytes, *, name="export.xlsx", video=None, **form):
    data = {
        "xlsx_files": (io.BytesIO(xlsx_bytes), name),
        "date": "2026-08-06",
        "opponent": "Alex",
        "result": "W",
    }
    data.update(form)
    if video:
        data["video_files"] = (io.BytesIO(b"vid"), video)
    return client.post("/api/import", data=data, content_type="multipart/form-data")


def _confirm_all(client, json_filename):
    detail = client.get(f"/api/pending/{json_filename}").get_json()
    for point in detail["points"]:
        response = client.post(
            f"/api/pending/{json_filename}/confirm-point",
            json={
                "set_number": point["set_number"],
                "game_number": point["game_number"],
                "point_number": point["point_number"],
                "point_end_type": "unforced_error",
                "point_won": False,
                "net_approach": False,
            },
        )
        assert response.status_code == 200, response.get_json()
    _settle_games(client, json_filename)


def _settle_games(client, json_filename):
    """Clears the Games & sets step through its own endpoint.

    The synthetic export is one unfinished game against a 6-4 Sets sheet:
    the match is marked as stopped in that game and the set kept as counted.
    """
    games = client.get(f"/api/pending/{json_filename}/games").get_json()
    for item in games["discrepancies"]:
        if item["kind"] == "unfinished_game":
            action = {"action": "game_won", "point": item["details"][0]["first"], "winner": "none"}
        else:
            action = {"action": "accept_set", "set_number": item["set_number"], "use": "counted"}
        response = client.post(f"/api/pending/{json_filename}/games", json=action)
        assert response.status_code == 200, response.get_json()
    assert client.get(f"/api/pending/{json_filename}/games").get_json()["open"] == 0


# --- W3: date and result validated before anything is written ------------


def test_a_date_with_a_path_in_it_is_refused_and_writes_nothing(
    client, xlsx_bytes, tmp_path, import_config, webapp_config
):
    response = _upload(client, xlsx_bytes, date="../ESCAPED", video="clip.mp4")

    assert response.status_code == 400
    assert "date" in response.get_json()["error"]
    assert not [p for p in tmp_path.rglob("*") if p.is_file() and "ESCAPED" in p.name]
    assert not list(import_config.pending_dir.glob("*.json"))


def test_a_result_that_is_not_w_or_l_is_refused_at_upload(client, xlsx_bytes, import_config):
    response = _upload(client, xlsx_bytes, result="X")

    assert response.status_code == 400
    assert not list(import_config.pending_dir.glob("*.json"))


def test_a_lowercase_result_is_accepted(client, xlsx_bytes):
    assert _upload(client, xlsx_bytes, result="w").status_code == 200


def test_the_media_slug_cannot_climb_out_of_its_folder():
    from webapp.uploads import match_slug

    assert "/" not in match_slug("../x", "a/b") and ".." not in match_slug("../x", "a")


def test_a_schema_refusal_at_finalize_is_a_400_not_a_500(client, xlsx_bytes, import_config):
    json_filename = _upload(client, xlsx_bytes).get_json()["json_filename"]
    _confirm_all(client, json_filename)
    path = import_config.pending_dir / json_filename
    record = load_pending(path)
    record.energy_rating = 9  # hand-edited past the form's own check
    path.write_text(__import__("json").dumps(record.to_dict()), encoding="utf-8")

    response = client.post(f"/api/pending/{json_filename}/finalize")

    assert response.status_code == 400
    assert "refused" in response.get_json()["error"]


# --- W2: re-uploading a match under review never resets it ---------------


def test_re_uploading_a_match_under_review_is_refused(client, xlsx_bytes, import_config):
    json_filename = _upload(client, xlsx_bytes).get_json()["json_filename"]
    _confirm_all(client, json_filename)

    response = _upload(client, xlsx_bytes)

    assert response.status_code == 409
    assert response.get_json()["review_in_progress"] is True
    points = [p for s in load_pending(import_config.pending_dir / json_filename).sets
              for p in s.points]
    assert all(p.confirmed_by == "human" for p in points)


def test_re_uploading_an_untouched_staged_match_still_replaces_it(client, xlsx_bytes):
    first = _upload(client, xlsx_bytes).get_json()["json_filename"]
    response = _upload(client, xlsx_bytes)

    assert response.status_code == 200
    assert response.get_json()["json_filename"] == first


def test_replacing_a_reviewed_match_needs_an_explicit_request(client, xlsx_bytes):
    json_filename = _upload(client, xlsx_bytes).get_json()["json_filename"]
    _confirm_all(client, json_filename)

    response = _upload(client, xlsx_bytes, replace_reviewed="true")

    assert response.status_code == 200


def test_a_loaded_match_can_never_be_staged_over(client, xlsx_bytes):
    json_filename = _upload(client, xlsx_bytes).get_json()["json_filename"]
    _confirm_all(client, json_filename)
    assert client.post(f"/api/pending/{json_filename}/finalize").status_code == 200

    response = _upload(client, xlsx_bytes, replace_reviewed="true")

    assert response.status_code == 409


# --- W4 / W5: two matches the same day; finalized matches leave the list --


def test_two_matches_on_the_same_day_both_finalize_with_their_own_footage(
    client, xlsx_bytes, import_config
):
    first = _upload(client, xlsx_bytes, name="morning.xlsx", video="morning.mp4").get_json()
    _confirm_all(client, first["json_filename"])
    first_id = client.post(f"/api/pending/{first['json_filename']}/finalize").get_json()[
        "match_id"
    ]
    second = _upload(client, xlsx_bytes, name="evening.xlsx", video="evening.mp4").get_json()
    assert second["json_filename"] != first["json_filename"]
    _confirm_all(client, second["json_filename"])

    response = client.post(f"/api/pending/{second['json_filename']}/finalize")

    assert response.status_code == 200, response.get_json()
    second_id = response.get_json()["match_id"]
    first_media = client.get(f"/api/matches/{first_id}/media").get_json()["videos"]
    second_media = client.get(f"/api/matches/{second_id}/media").get_json()["videos"]
    assert [v.rsplit("/", 1)[-1] for v in first_media] == ["morning.mp4"]
    assert [v.rsplit("/", 1)[-1] for v in second_media] == ["evening.mp4"]


def test_a_finalized_match_is_no_longer_listed_as_staged(client, xlsx_bytes):
    json_filename = _upload(client, xlsx_bytes).get_json()["json_filename"]
    _confirm_all(client, json_filename)
    listed = client.get("/api/pending").get_json()
    assert listed[0]["flags_remaining"] == 0
    client.post(f"/api/pending/{json_filename}/finalize")

    assert client.get("/api/pending").get_json() == []
    assert client.post(f"/api/pending/{json_filename}/finalize").status_code == 409


# --- W8: malformed input is a 400, never a 500 -----------------------------


@pytest.mark.parametrize(
    "patch",
    [
        {"set_number": "abc"},
        {"set_number": None},
        {"point_end_type": ["ace"]},
        {"point_won": "false"},
        {"net_approach": "false"},
    ],
)
def test_malformed_confirmations_are_refused(client, xlsx_bytes, import_config, patch):
    json_filename = _upload(client, xlsx_bytes).get_json()["json_filename"]
    point = client.get(f"/api/pending/{json_filename}").get_json()["points"][0]
    body = {
        "set_number": point["set_number"],
        "game_number": point["game_number"],
        "point_number": point["point_number"],
        "point_end_type": "unforced_error",
        "point_won": False,
        "net_approach": False,
        **patch,
    }

    response = client.post(f"/api/pending/{json_filename}/confirm-point", json=body)

    assert response.status_code == 400
    stored = load_pending(import_config.pending_dir / json_filename).sets[0].points[0]
    assert stored.confirmed_by is None


def test_a_list_body_is_refused(client, xlsx_bytes):
    json_filename = _upload(client, xlsx_bytes).get_json()["json_filename"]
    for route in ("confirm-point", "footage"):
        response = client.post(
            f"/api/pending/{json_filename}/{route}",
            data="[1, 2]",
            content_type="application/json",
        )
        assert response.status_code == 400


def test_non_record_and_corrupt_json_files_are_not_500s(client, xlsx_bytes, import_config):
    _upload(client, xlsx_bytes)
    work = import_config.pending_dir / "tracking_work"
    work.mkdir(parents=True, exist_ok=True)
    (work / "x.job.json").write_text('{"argv": [], "pid": 1}')
    (import_config.pending_dir / "broken.json").write_text("{")
    (import_config.pending_dir / "job.json").write_text('{"argv": []}')

    assert client.get("/api/pending/tracking_work/x.job.json").status_code == 404
    assert client.get("/api/pending/broken.json").status_code == 422
    assert client.get("/api/pending/job.json").status_code == 422
    assert client.post("/api/pending/job.json/finalize").status_code == 422
    assert client.get("/api/pending").status_code == 200


def test_bad_match_ids_are_a_400(client):
    assert client.get("/api/shots/embeddings?match_ids=abc").status_code == 400


def test_bad_footage_overrides_are_a_400():
    from webapp.api import _footage_overrides

    for bad in ({"workers": "8"}, {"workers": 0}, {"source": "other"}, {"model": ""}):
        with pytest.raises(ValueError):
            _footage_overrides(bad)
    assert _footage_overrides({"workers": 2, "ignored": 1}) == {"workers": 2}


# --- W6: off the laptop, every route needs a paired device ------------------


def _lan(client, method, path, token=None, **kwargs):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.open(
        path, method=method, headers=headers, environ_base={"REMOTE_ADDR": "192.168.1.20"},
        **kwargs,
    )


def test_a_lan_request_without_a_token_is_refused_on_every_route(client, xlsx_bytes):
    json_filename = _upload(client, xlsx_bytes).get_json()["json_filename"]
    for method, path in [
        ("GET", "/api/pending"),
        ("GET", f"/api/pending/{json_filename}"),
        ("POST", f"/api/pending/{json_filename}/finalize"),
        ("GET", "/api/overview"),
        ("GET", "/media/anything.mp4"),
        ("GET", "/"),
    ]:
        assert _lan(client, method, path).status_code == 401, path


def test_a_paired_device_and_the_laptop_itself_get_through(client, webapp_config):
    from webapp.pairing import PairingStore

    store = PairingStore(webapp_config.pairing_path)
    token = store.redeem(store.new_code()).token

    assert _lan(client, "GET", "/api/pending", token).status_code == 200
    assert client.get("/api/pending").status_code == 200
    # Pairing itself is how a device gets a token.
    assert _lan(client, "POST", "/api/pair", json={"code": "nope"}).status_code == 401


def test_the_debugger_is_only_on_for_loopback():
    text = (Path(__file__).resolve().parents[2] / "webapp" / "app.py").read_text("utf-8")
    assert 'debug=host == "127.0.0.1"' in text and "debug=True" not in text


# --- W7: submission uploads are bounded -------------------------------------


@pytest.fixture
def token(webapp_config):
    from webapp.pairing import PairingStore

    store = PairingStore(webapp_config.pairing_path)
    return store.redeem(store.new_code()).token


def _submission(client, token):
    return client.post(
        "/api/submissions",
        json={"metadata": {"date": "2026-08-06", "opponent": "A", "result": "W"},
              "idempotency_key": "k"},
        headers={"Authorization": f"Bearer {token}"},
    ).get_json()["submission_id"]


def test_a_declared_size_past_the_cap_is_refused_and_writes_nothing(
    client, token, webapp_config
):
    sid = _submission(client, token)
    offset = 64 * 1024 * 1024
    response = client.put(
        f"/api/submissions/{sid}/files/big.mp4",
        data=b"x",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Range": f"bytes {offset}-{offset}/{10**15}",
        },
    )

    assert response.status_code == 400
    assert not (webapp_config.submissions_dir / sid / "big.mp4").exists()


@pytest.mark.parametrize("slot", ["submission.json.tmp", "submission.json", "x.tmp"])
def test_the_stores_own_file_names_are_refused_as_slots(client, token, slot):
    sid = _submission(client, token)
    response = client.put(
        f"/api/submissions/{sid}/files/{slot}",
        data=b"x",
        headers={"Authorization": f"Bearer {token}", "Content-Range": "bytes 0-0/1"},
    )
    assert response.status_code == 400
    assert client.post(
        f"/api/submissions/{sid}/complete", headers={"Authorization": f"Bearer {token}"}
    ).status_code != 500


def test_a_chunk_is_streamed_to_disk_at_its_offset(client, token, webapp_config):
    sid = _submission(client, token)
    response = client.put(
        f"/api/submissions/{sid}/files/clip.mp4",
        data=b"world",
        headers={"Authorization": f"Bearer {token}", "Content-Range": "bytes 5-9/10"},
    )
    assert response.status_code == 200
    assert (webapp_config.submissions_dir / sid / "clip.mp4").read_bytes()[5:] == b"world"


def test_a_device_can_be_unpaired(client, token):
    headers = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/submissions", headers=headers).status_code == 200

    assert client.delete("/api/pair", headers=headers).status_code == 200

    assert client.get("/api/submissions", headers=headers).status_code == 401


# --- W12: the footage panel quotes what the chosen backend costs ------------


def test_the_subscription_backend_is_quoted_as_no_charge(monkeypatch):
    from webapp import api

    monkeypatch.setenv("RALLY_AI_FOOTAGE_BACKEND", "claude-code")
    assert api._backend_or_none() == "claude-code"
    monkeypatch.setenv("RALLY_AI_FOOTAGE_BACKEND", "nonsense")
    assert api._backend_or_none() is None


# --- W14: a recycled pid does not keep a dead job running ------------------


def test_a_pid_now_held_by_another_process_is_not_the_tracker(import_config):
    from webapp.tracking_jobs import TrackingJobs

    class _Launcher:
        def __init__(self, born):
            self.born = born

        def launch(self, argv, log):
            return type("P", (), {"pid": 4242, "poll": lambda self: None})()

        def is_alive(self, pid):
            return True  # an unrelated process now owns pid 4242

        def started_at(self, pid):
            return self.born

    TrackingJobs(import_config.pending_dir, _Launcher(1000.0)).start(
        "a.json", [], date="d", opponent="o", video="v"
    )
    # The server restarted; the tracker died; the pid went to another process.
    restarted = TrackingJobs(import_config.pending_dir, _Launcher(5000.0))

    assert restarted.status("a.json")["state"] == "interrupted"
    restarted.start("b.json", [], date="d", opponent="o", video="v")


def test_the_same_process_is_still_running(import_config):
    from webapp.tracking_jobs import TrackingJobs

    class _Launcher:
        def launch(self, argv, log):
            return type("P", (), {"pid": 4242, "poll": lambda self: None})()

        def is_alive(self, pid):
            return True

        def started_at(self, pid):
            return 1000.0

    TrackingJobs(import_config.pending_dir, _Launcher()).start(
        "a.json", [], date="d", opponent="o", video="v"
    )
    assert TrackingJobs(import_config.pending_dir, _Launcher()).status("a.json")["alive"]


# --- W15: footage jobs belong to their app and are forgotten ---------------


def test_finished_footage_jobs_are_forgotten_after_a_while():
    import time as clock

    from webapp.jobs import JobRegistry

    now = [0.0]
    jobs = JobRegistry(finished_ttl_seconds=10.0, clock=lambda: now[0])
    assert jobs.start("m.json", lambda: None)
    for _ in range(100):
        if (jobs.snapshot("m.json") or {}).get("state") == "done":
            break
        clock.sleep(0.01)
    assert jobs.snapshot("m.json")["state"] == "done"

    now[0] = 11.0

    assert jobs.snapshot("m.json") is None


def test_two_apps_do_not_share_footage_jobs():
    from webapp import api

    assert not hasattr(api, "_footage_jobs")
