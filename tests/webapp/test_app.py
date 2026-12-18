from __future__ import annotations

import io
import json
import sqlite3
import zipfile

import pytest
from openpyxl import Workbook

from swingvision_import import footage
from swingvision_import.review import load_pending, unresolved_flags
from tests.ai.conftest import FakeMessage, FakeTextBlock
from tests.swingvision_import.conftest import add_settings_and_shots_sheets, settle_games


def _upload(client, xlsx_bytes: bytes, *, filename: str = "export.xlsx", **extra_form):
    data = {
        "xlsx_file": (io.BytesIO(xlsx_bytes), filename),
        "date": "2026-08-06",
        "opponent": "Alex",
        "result": "W",
    }
    data.update(extra_form)
    return client.post("/api/import", data=data, content_type="multipart/form-data")


class _FakeSuggestionMessages:
    def create(self, **kwargs):
        payload = json.dumps(
            {"point_end_type": "forced_error", "reasoning": "Deep shot.", "confidence": "medium"}
        )
        return FakeMessage(content=[FakeTextBlock(text=payload)])


class _FakeSuggestionClient:
    def __init__(self):
        self.messages = _FakeSuggestionMessages()


class _FakeCoachMessages:
    def create(self, **kwargs):
        payload = json.dumps({"feedback": "Great serving today - keep it up."})
        return FakeMessage(content=[FakeTextBlock(text=payload)])


class _FakeCoachClient:
    def __init__(self):
        self.messages = _FakeCoachMessages()


def test_report_renders_a_finalized_match(client, finalized_match_id):
    response = client.get(f"/report/{finalized_match_id}")

    assert response.status_code == 200
    assert b"Alex" in response.data


def test_report_404s_for_an_unknown_match(client):
    response = client.get("/report/999")

    assert response.status_code == 404


def test_report_never_constructs_a_real_client(client, finalized_match_id, monkeypatch):
    def _fail_if_called():
        raise AssertionError("view_report must never construct a real Anthropic client")

    monkeypatch.setattr("scripts.client.get_anthropic_client", _fail_if_called)

    response = client.get(f"/report/{finalized_match_id}")

    assert response.status_code == 200


def test_import_stages_pending_json_and_returns_flags_as_json(
    client, xlsx_bytes, import_config
):
    response = _upload(client, xlsx_bytes)

    assert response.status_code == 200
    body = response.get_json()
    assert body["date"] == "2026-08-06"
    assert body["opponent"] == "Alex"
    assert body["staged_label"] == 1
    assert len(body["flags"]) > 0
    assert body["import_notes"]  # the fixture's gap point produces one

    json_path = import_config.pending_dir / "2026-08-06_Alex.json"
    assert json_path.exists()
    record = load_pending(json_path)
    assert len(unresolved_flags(record)) == len(body["flags"])


def test_import_missing_xlsx_returns_400_with_error(client):
    response = client.post(
        "/api/import",
        data={"date": "2026-08-06", "opponent": "Alex", "result": "W"},
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    assert "at least one SwingVision" in response.get_json()["error"]


def test_import_saves_uploaded_video_into_a_per_match_directory(
    client, xlsx_bytes, webapp_config
):
    response = _upload(
        client, xlsx_bytes, video_files=(io.BytesIO(b"fake video bytes"), "clip.mp4")
    )

    assert response.status_code == 200
    saved_video = webapp_config.media_dir / "2026-08-06_Alex" / "clip.mp4"
    assert saved_video.exists()
    assert saved_video.read_bytes() == b"fake video bytes"


def test_hostile_xlsx_filename_does_not_escape_uploads_dir(
    client, xlsx_bytes, webapp_config, tmp_path
):
    response = _upload(client, xlsx_bytes, filename="../../../evil.xlsx")

    assert response.status_code == 200
    assert not (tmp_path / "evil.xlsx").exists()
    assert list(webapp_config.uploads_dir.iterdir())  # something safe landed inside


def test_hostile_video_filename_does_not_escape_media_dir(client, xlsx_bytes, tmp_path):
    response = _upload(client, xlsx_bytes, video_files=(io.BytesIO(b"x"), "../../../evil.mp4"))

    assert response.status_code == 200
    assert not (tmp_path / "evil.mp4").exists()


def test_ingest_first_server_and_tracked_identity_feed_quality_check(client, xlsx_bytes):
    response = _upload(
        client,
        xlsx_bytes,
        first_server_set1="opponent",  # wrong on purpose - point 1 was really host serving
        tracked_identity="Someone Else",
    )

    assert response.status_code == 200
    notes = " | ".join(response.get_json()["import_notes"])
    assert "reversed" in notes
    assert "Someone Else" in notes


def test_pending_detail_rejects_path_traversal_in_json_filename(client):
    response = client.get("/api/pending/../../../../etc/passwd")

    assert response.status_code == 404


def test_pending_detail_returns_404_for_a_nonexistent_pending_file(client):
    response = client.get("/api/pending/does_not_exist.json")

    assert response.status_code == 404


def test_pending_detail_lists_only_flagged_points_with_shot_context(client, xlsx_bytes):
    _upload(client, xlsx_bytes)

    response = client.get("/api/pending/2026-08-06_Alex.json")

    assert response.status_code == 200
    body = response.get_json()
    assert body["date"] == "2026-08-06"
    assert len(body["points"]) > 0
    assert all(p["shots"] for p in body["points"])  # reconstructed points carry shot context


def test_suggest_runs_claude_assist_and_updates_pending_detail(client, xlsx_bytes, monkeypatch):
    _upload(client, xlsx_bytes)
    monkeypatch.setattr("webapp.api.get_anthropic_client", lambda: _FakeSuggestionClient())

    response = client.post("/api/pending/2026-08-06_Alex.json/suggest")

    assert response.status_code == 200
    body = response.get_json()
    assert all(p["ai_suggested_point_end_type"] == "forced_error" for p in body["points"])


def test_confirm_point_then_finalize_succeeds(client, xlsx_bytes, import_config):
    _upload(client, xlsx_bytes)
    record = load_pending(import_config.pending_dir / "2026-08-06_Alex.json")
    flagged_points = [p for s in record.sets for p in s.points if p.needs_review]

    for point in flagged_points:
        response = client.post(
            "/api/pending/2026-08-06_Alex.json/confirm-point",
            json={
                "set_number": record.sets[0].set_number,
                "game_number": point.game_number,
                "point_number": point.point_number,
                "point_end_type": "winner",
                "point_won": True,
                "net_approach": False,
            },
        )
        assert response.status_code == 200

    assert response.get_json()["flags_remaining"] == 0
    # The points are settled, the games not yet: finalize waits for both.
    assert response.get_json()["games_remaining"] == 2
    refused = client.post("/api/pending/2026-08-06_Alex.json/finalize")
    assert refused.status_code == 409 and "Games & sets" in refused.get_json()["error"]
    settle_games(import_config.pending_dir / "2026-08-06_Alex.json")

    finalize_response = client.post("/api/pending/2026-08-06_Alex.json/finalize")
    assert finalize_response.status_code == 200
    assert "match_id" in finalize_response.get_json()


def test_finalize_refuses_while_flags_remain(client, xlsx_bytes):
    _upload(client, xlsx_bytes)

    response = client.post("/api/pending/2026-08-06_Alex.json/finalize")

    assert response.status_code == 409
    assert response.get_json()["flags"]


def _untyped_export_bytes() -> bytes:
    """A non-Pro export whose Shots rows all have Type "none".

    The shape of a real export seen on 2026-12-01 (841 rows, all "none");
    the same workbook tests/swingvision_import/test_pipeline.py builds.
    """
    workbook = Workbook()
    sets_sheet = workbook.active
    sets_sheet.title = "Sets"
    sets_sheet.append(["Set", "Host Score", "Guest Score", "Set Winner"])
    sets_sheet.append([1, 0, 0, "draw"])
    workbook.create_sheet("Games").append(["Game", "Set", "Server", "Game Winner"])
    workbook.create_sheet("Points").append(
        ["Point", "Game", "Set", "Match Server", "Point Winner", "Detail"]
    )
    add_settings_and_shots_sheets(
        workbook,
        shot_rows=[
            [1, 1, "Test Player", "none", "Serve", "In"],
            [1, 2, "Test Opponent", "none", "Backhand", "Net"],
            [2, 1, "Test Opponent", "none", "Serve", "In"],
            [2, 2, "Test Player", "none", "Forehand", "Out"],
        ],
    )
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize("final_score", [None, "6-4, 6-3"])
def test_finalize_of_an_empty_reconstruction_names_the_empty_export(
    client, import_config, final_score
):
    """An all-"none" Type export is refused with the empty-export reason.

    The finalize route checks for an empty reconstruction before the review
    flags and the Games & sets step, so the empty-export reason comes first
    whatever those later checks would say. On this small workbook (no sets
    staged) the Games & sets step was not seen to report anything, with or
    without a score, so the "not a games message" assertions below cannot
    fail here: they guard the response wording, not the check order. What
    fails without the route's guard is the missing ``flags`` key.
    """
    extra = {"final_score": final_score} if final_score else {}
    staged = _upload(client, _untyped_export_bytes(), **extra)
    assert staged.status_code == 200, staged.get_json()
    pending = import_config.pending_dir / "2026-08-06_Alex.json"
    assert pending.exists()

    response = client.post("/api/pending/2026-08-06_Alex.json/finalize")

    assert response.status_code == 409
    body = response.get_json()
    assert "no points and cannot be loaded" in body["error"]
    assert "4 shot row(s)" in body["error"]
    assert "Re-export" in body["flags"][0]
    assert "Games & sets" not in body["error"]
    assert "games and sets" not in body["error"]
    connection = sqlite3.connect(import_config.db_path)
    try:
        assert connection.execute("SELECT COUNT(*) FROM match").fetchone() == (0,)
    finally:
        connection.close()
    assert load_pending(pending).loaded_match_id is None


def test_confirm_point_rejects_an_inconsistent_pair(client, xlsx_bytes, import_config):
    _upload(client, xlsx_bytes)
    record = load_pending(import_config.pending_dir / "2026-08-06_Alex.json")
    target = record.sets[0].points[0]

    response = client.post(
        "/api/pending/2026-08-06_Alex.json/confirm-point",
        json={
            "set_number": record.sets[0].set_number,
            "game_number": target.game_number,
            "point_number": target.point_number,
            "point_end_type": "ace",
            "point_won": False,
            "net_approach": False,
        },
    )

    assert response.status_code == 400


def test_overview_reflects_a_finalized_match(client, finalized_match_id):
    response = client.get("/api/overview")

    assert response.status_code == 200
    body = response.get_json()
    assert body["total_matches"] == 1
    assert body["wins"] == 1


def test_overview_zeroed_state_before_any_match_is_finalized(client):
    response = client.get("/api/overview")

    assert response.status_code == 200
    assert response.get_json()["total_matches"] == 0


def test_matches_lists_finalized_matches(client, finalized_match_id):
    response = client.get("/api/matches")

    assert response.status_code == 200
    body = response.get_json()
    assert len(body) == 1
    assert body[0]["match_id"] == finalized_match_id


def test_match_detail_404s_for_an_unknown_match(client):
    response = client.get("/api/matches/999")

    assert response.status_code == 404


def test_update_journal_persists_pros_cons_notes(client, finalized_match_id):
    response = client.put(
        f"/api/matches/{finalized_match_id}/journal",
        json={"pros": "Better footwork", "cons": "Second serve", "notes": "Windy day"},
    )

    assert response.status_code == 200
    body = response.get_json()
    assert body["self_assessment"]["pros"] == "Better footwork"
    assert body["self_assessment"]["notes"] == "Windy day"


def test_coach_generates_feedback_from_the_journal_entry(
    client, finalized_match_id, monkeypatch
):
    monkeypatch.setattr("webapp.api.get_anthropic_client", lambda: _FakeCoachClient())

    response = client.post(
        f"/api/matches/{finalized_match_id}/coach",
        json={"journal_text": "Served big today"},
    )

    assert response.status_code == 200
    assert response.get_json()["feedback"] == "Great serving today - keep it up."


def test_shot_embeddings_returns_points_for_a_finalized_reconstructed_match(
    client, xlsx_bytes, import_config
):
    _upload(client, xlsx_bytes)
    record = load_pending(import_config.pending_dir / "2026-08-06_Alex.json")
    for point in [p for s in record.sets for p in s.points if p.needs_review]:
        client.post(
            "/api/pending/2026-08-06_Alex.json/confirm-point",
            json={
                "set_number": record.sets[0].set_number,
                "game_number": point.game_number,
                "point_number": point.point_number,
                "point_end_type": "winner",
                "point_won": True,
                "net_approach": False,
            },
        )
    settle_games(import_config.pending_dir / "2026-08-06_Alex.json")
    match_id = client.post("/api/pending/2026-08-06_Alex.json/finalize").get_json()["match_id"]

    response = client.get("/api/shots/embeddings")

    assert response.status_code == 200
    points = response.get_json()
    assert len(points) > 0
    assert all(p["match_id"] == match_id for p in points)
    assert all("x" in p and "y" in p and "z" in p for p in points)


def test_shot_embeddings_empty_before_any_match_is_finalized(client):
    response = client.get("/api/shots/embeddings")

    assert response.status_code == 200
    assert response.get_json() == []


def test_media_returns_empty_list_when_no_video_was_uploaded(client, finalized_match_id):
    response = client.get(f"/api/matches/{finalized_match_id}/media")

    assert response.status_code == 200
    assert response.get_json()["videos"] == []


def test_media_lists_and_serves_an_uploaded_video(client, xlsx_bytes, import_config):
    _upload(client, xlsx_bytes, video_files=(io.BytesIO(b"fake video bytes"), "clip.mp4"))
    record = load_pending(import_config.pending_dir / "2026-08-06_Alex.json")
    for point in [p for s in record.sets for p in s.points if p.needs_review]:
        client.post(
            "/api/pending/2026-08-06_Alex.json/confirm-point",
            json={
                "set_number": record.sets[0].set_number,
                "game_number": point.game_number,
                "point_number": point.point_number,
                "point_end_type": "winner",
                "point_won": True,
                "net_approach": False,
            },
        )
    settle_games(import_config.pending_dir / "2026-08-06_Alex.json")
    match_id = client.post("/api/pending/2026-08-06_Alex.json/finalize").get_json()["match_id"]

    response = client.get(f"/api/matches/{match_id}/media")

    assert response.status_code == 200
    videos = response.get_json()["videos"]
    assert videos == ["/media/2026-08-06_Alex/clip.mp4"]

    video_response = client.get(videos[0])
    assert video_response.status_code == 200
    assert video_response.data == b"fake video bytes"


def _upload_parts(client, xlsx_bytes: bytes, *, exports: list[str], videos: list[str] = ()):
    """Posts a multi-part submission: several exports under the xlsx_files
    field, plus footage whose filenames are what pairs it to them."""
    data = {
        "xlsx_files": [(io.BytesIO(xlsx_bytes), name) for name in exports],
        "date": "2026-08-06",
        "opponent": "Alex",
        "result": "W",
    }
    if videos:
        data["video_files"] = [(io.BytesIO(b"clip bytes"), name) for name in videos]
    return client.post("/api/import", data=data, content_type="multipart/form-data")


def test_multiple_exports_are_merged_into_one_match(client, xlsx_bytes, import_config):
    response = _upload_parts(client, xlsx_bytes, exports=["set1.xlsx", "set2.xlsx"])

    assert response.status_code == 200
    body = response.get_json()
    assert [part["index"] for part in body["parts"]] == [1, 2]
    assert [part["export"] for part in body["parts"]] == ["set1.xlsx", "set2.xlsx"]

    record = load_pending(import_config.pending_dir / "2026-08-06_Alex.json")
    # ingest_multi_part records every source file; ingest() records one.
    assert record.source_files is not None
    assert len(record.source_files) == 2


def test_parts_are_ordered_naturally_not_lexicographically(client, xlsx_bytes):
    response = _upload_parts(client, xlsx_bytes, exports=["part10.xlsx", "part2.xlsx"])

    assert response.status_code == 200
    assert [p["export"] for p in response.get_json()["parts"]] == ["part2.xlsx", "part10.xlsx"]


def test_footage_is_paired_to_the_export_sharing_its_filename(
    client, xlsx_bytes, webapp_config
):
    response = _upload_parts(
        client,
        xlsx_bytes,
        exports=["set1.xlsx", "set2.xlsx"],
        videos=["set2.mp4", "set1.mp4"],
    )

    assert response.status_code == 200
    parts = response.get_json()["parts"]
    assert parts[0]["videos"] == ["set1.mp4"]
    assert parts[1]["videos"] == ["set2.mp4"]

    # Saved names carry the part order, so the media listing's plain
    # sorted() plays them back in the order they were recorded.
    saved = sorted(p.name for p in (webapp_config.media_dir / "2026-08-06_Alex").iterdir())
    assert saved == ["part01__set1.mp4", "part02__set2.mp4"]


def test_footage_matching_no_export_is_kept_and_reported(client, xlsx_bytes, webapp_config):
    response = _upload_parts(
        client, xlsx_bytes, exports=["set1.xlsx", "set2.xlsx"], videos=["set1.mp4", "random.mp4"]
    )

    assert response.status_code == 200
    body = response.get_json()
    saved = sorted(p.name for p in (webapp_config.media_dir / "2026-08-06_Alex").iterdir())
    assert saved == ["part01__set1.mp4", "unpaired__random.mp4"]
    notes = " ".join(body["upload_notes"])
    assert "random.mp4" in notes  # the clip that matched nothing
    assert "set2.xlsx" in notes  # the export left without footage


def test_single_export_keeps_its_footage_filename_unchanged(
    client, xlsx_bytes, webapp_config
):
    """A one-part match has no order to encode, so nothing is renamed and
    the clip's filename never has to match the export's."""
    response = _upload_parts(client, xlsx_bytes, exports=["export.xlsx"], videos=["anything.mp4"])

    assert response.status_code == 200
    body = response.get_json()
    assert body["parts"][0]["videos"] == ["anything.mp4"]
    assert body["upload_notes"] == []
    saved = [p.name for p in (webapp_config.media_dir / "2026-08-06_Alex").iterdir()]
    assert saved == ["anything.mp4"]


def test_uploaded_exports_are_archived_after_staging(client, xlsx_bytes, webapp_config):
    """The .xlsx copies in data/uploads/ have done their job once the match
    is staged, so they get packed into one zip (~40% smaller)."""
    response = _upload(client, xlsx_bytes)

    assert response.status_code == 200
    contents = sorted(p.name for p in webapp_config.uploads_dir.iterdir())
    assert contents == ["2026-08-06_Alex_exports.zip"]
    with zipfile.ZipFile(webapp_config.uploads_dir / contents[0]) as archive:
        assert archive.namelist() == ["2026-08-06_Alex_export.xlsx"]


def test_archiving_the_exports_leaves_the_footage_alone(
    client, xlsx_bytes, webapp_config
):
    """Footage is already entropy-coded - zipping it measured at -0.0% and
    would break Film Review, which streams the file straight off disk."""
    response = _upload(
        client, xlsx_bytes, video_files=(io.BytesIO(b"fake video bytes"), "clip.mp4")
    )

    assert response.status_code == 200
    clip = webapp_config.media_dir / "2026-08-06_Alex" / "clip.mp4"
    assert clip.exists()
    assert clip.read_bytes() == b"fake video bytes"  # byte-for-byte, playable


def test_review_still_works_against_an_archived_export(client, xlsx_bytes):
    """The flagged-point walk re-parses the export for shot context, so it
    has to keep working once that export lives inside a zip."""
    upload = _upload(client, xlsx_bytes).get_json()

    detail = client.get(f"/api/pending/{upload['json_filename']}").get_json()

    assert detail["points"], "no flagged points came back"
    assert any(p["shots"] for p in detail["points"]), "no shot context after archiving"


def test_an_over_cap_upload_returns_a_json_error_not_an_html_page(
    xlsx_bytes, import_config, tmp_path
):
    """Flask's stock 413 is HTML, which the frontend's fetch wrapper can't
    read a message out of - the user just saw the bare status line."""
    from webapp.app import create_app
    from webapp.config import WebAppConfig

    tiny_cap = WebAppConfig(
        uploads_dir=tmp_path / "uploads",
        media_dir=tmp_path / "media",
        max_content_length=1024,  # 1 KB, so the fixture export is over it
    )
    app = create_app(import_config=import_config, webapp_config=tiny_cap)
    with app.test_client() as client:
        response = _upload(client, xlsx_bytes)

    assert response.status_code == 413
    assert response.is_json
    error = response.get_json()["error"]
    assert "GB limit" in error
    assert "RALLYAI_MAX_UPLOAD_MB" in error  # tells them how to raise it


def test_the_upload_cap_can_be_raised_by_environment_variable(monkeypatch):
    from webapp.config import WebAppConfig

    monkeypatch.setenv("RALLYAI_MAX_UPLOAD_MB", "64")
    assert WebAppConfig().max_content_length == 64 * 1024 * 1024


def test_a_nonsense_upload_cap_falls_back_to_the_default(monkeypatch):
    """A typo in an env var must not silently shrink the limit to something
    that rejects every real upload."""
    from webapp.config import WebAppConfig

    monkeypatch.setenv("RALLYAI_MAX_UPLOAD_MB", "lots")
    assert WebAppConfig().max_content_length == 32 * 1024 * 1024 * 1024


def _timed_xlsx_bytes() -> bytes:
    """A non-Pro export whose shots carry footage timing."""
    from openpyxl import Workbook

    from tests.swingvision_import.conftest import add_settings_and_shots_sheets

    workbook = Workbook()
    sets_sheet = workbook.active
    sets_sheet.title = "Sets"
    sets_sheet.append(["Set", "Host Score", "Guest Score", "Set Winner"])
    sets_sheet.append([1, 6, 4, "host"])
    workbook.create_sheet("Games").append(["Game", "Set", "Server", "Game Winner"])
    workbook.create_sheet("Points").append(
        ["Point", "Game", "Set", "Match Server", "Point Winner", "Detail"]
    )
    add_settings_and_shots_sheets(
        workbook,
        shot_rows=[
            [1, 1, "Test Player", "first_serve", "Serve", "In", 30.0, "near"],
            [1, 2, "Test Opponent", "first_return", "Backhand", "Net", 31.4, "far"],
        ],
    )
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def test_footage_status_reports_no_footage_when_none_was_uploaded(client):
    upload = _upload(client, _timed_xlsx_bytes()).get_json()

    status = client.get(f"/api/pending/{upload['json_filename']}/footage").get_json()

    assert status["available"] is False
    assert "No footage" in status["reason"]
    assert status["eligible_points"] > 0


def test_footage_status_refuses_a_condensed_export(client, monkeypatch):
    """The real-world case: SwingVision's rallies-only video is a fraction
    of the recording its timestamps refer to, so the check must refuse it
    and say why rather than silently checking the wrong rallies."""
    upload = _upload(
        client,
        _timed_xlsx_bytes(),
        video_files=(io.BytesIO(b"fake"), "clip.mp4"),
    ).get_json()
    monkeypatch.setattr(footage, "ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(footage, "probe_duration", lambda *a, **k: 5.0)  # way too short

    status = client.get(f"/api/pending/{upload['json_filename']}/footage").get_json()

    assert status["available"] is False
    assert "rally filter" in status["reason"]


def test_footage_status_quotes_a_cost_before_anything_is_spent(client, monkeypatch):
    upload = _upload(
        client,
        _timed_xlsx_bytes(),
        video_files=(io.BytesIO(b"fake"), "clip.mp4"),
    ).get_json()
    monkeypatch.setattr(footage, "ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(footage, "probe_duration", lambda *a, **k: 10_000.0)

    monkeypatch.setenv("RALLY_AI_FOOTAGE_BACKEND", "api")
    status = client.get(f"/api/pending/{upload['json_filename']}/footage").get_json()

    assert status["available"] is True
    assert status["backend"] == "api"
    assert status["estimate_usd"] > 0 and status["estimate_usd"] == status["list_price_usd"]
    # On the subscription (the default) nothing is billed; the API price
    # stays only as a labelled reference, with the time it will take.
    monkeypatch.setenv("RALLY_AI_FOOTAGE_BACKEND", "claude-code")
    free = client.get(f"/api/pending/{upload['json_filename']}/footage").get_json()
    assert free["estimate_usd"] == 0.0 and free["list_price_usd"] > 0
    assert free["estimate_minutes"] >= 2
    assert status["model"] == "claude-opus-5"
    # The denominator the UI must show alongside every verdict count.
    # Set by the backend, not derived by the caller, so the two cannot
    # drift apart.
    assert status["points_played"] >= status["eligible_points"]
    assert status["not_in_footage"] == 0


def test_footage_status_exposes_coverage_denominator_before_the_run(client, monkeypatch):
    """Every surface that shows a verdict count must also show what it is a
    fraction of; the UI reads this once, so the field is non-optional."""
    upload = _upload(
        client,
        _timed_xlsx_bytes(),
        video_files=(io.BytesIO(b"fake"), "clip.mp4"),
    ).get_json()
    monkeypatch.setattr(footage, "ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(footage, "probe_duration", lambda *a, **k: 10_000.0)

    status = client.get(f"/api/pending/{upload['json_filename']}/footage").get_json()

    assert "points_played" in status
    assert status["points_played"] > 0
    assert "not_in_footage" in status


def test_source_override_round_trips_to_footage_config():
    """The user already knows their export is condensed, so they must be
    able to opt into the retrieval path without asking the alignment guard
    first. An override set that excludes `source` would leave the whole
    condensed_rallies mode unreachable from the UI - the gap discovered
    after the background fork landed the pipeline-side code. Guarded here
    so a future override-list cleanup cannot silently drop it."""
    from webapp.api import _FOOTAGE_OVERRIDES

    assert "source" in _FOOTAGE_OVERRIDES
    # And the value has to actually construct a FootageConfig - no point
    # routing through a key the config won't accept.
    assert footage.FootageConfig(source="condensed_rallies").source == "condensed_rallies"


def test_starting_a_check_without_footage_is_refused(client):
    upload = _upload(client, _timed_xlsx_bytes()).get_json()

    response = client.post(f"/api/pending/{upload['json_filename']}/footage")

    assert response.status_code == 400
    assert "No footage" in response.get_json()["error"]


def test_a_missing_pending_file_404s(client):
    assert client.get("/api/pending/nope.json/footage").status_code == 404


def test_import_carries_the_rally_count_to_every_footage_surface(client, monkeypatch):
    upload = _upload(
        client,
        _timed_xlsx_bytes(),
        video_files=(io.BytesIO(b"fake"), "clip.mp4"),
        footage_rally_count="2",
    )
    assert upload.status_code == 200
    body = upload.get_json()
    monkeypatch.setattr(footage, "ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(footage, "probe_duration", lambda *a, **k: 10_000.0)

    detail = client.get(f"/api/pending/{body['json_filename']}").get_json()
    status = client.get(f"/api/pending/{body['json_filename']}/footage").get_json()

    assert detail["footage_rally_count"] == 2
    assert status["footage_rally_count"] == 2
    assert any("rallies" in note for note in body["import_notes"])


def test_footage_status_reports_no_rally_count_when_none_was_given(client, monkeypatch):
    upload = _upload(
        client, _timed_xlsx_bytes(), video_files=(io.BytesIO(b"fake"), "clip.mp4")
    ).get_json()
    monkeypatch.setattr(footage, "ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(footage, "probe_duration", lambda *a, **k: 10_000.0)

    status = client.get(f"/api/pending/{upload['json_filename']}/footage").get_json()

    assert status["footage_rally_count"] is None


def test_import_rejects_a_bad_rally_count_before_writing_anything(
    client, xlsx_bytes, import_config, webapp_config
):
    """A bad number is a form error. Rejecting it only after the uploads
    were saved would strand files for a match that was never staged."""
    response = _upload(
        client,
        xlsx_bytes,
        video_files=(io.BytesIO(b"fake"), "clip.mp4"),
        footage_rally_count="lots",
    )

    assert response.status_code == 400
    assert "whole number of at least 1" in response.get_json()["error"]
    assert not list(import_config.pending_dir.glob("*.json"))
    for directory in (webapp_config.uploads_dir, webapp_config.media_dir):
        assert not [p for p in directory.rglob("*") if p.is_file()]


@pytest.mark.parametrize("bad", ["9", "0", "high"])
def test_import_rejects_an_out_of_range_rating_as_a_form_error(
    client, xlsx_bytes, import_config, bad
):
    """The schema's own CHECK allows 1-5. Letting a 9 through would stage
    a match that reviews fine and then cannot be finalized."""
    response = _upload(client, xlsx_bytes, energy_rating=bad)

    assert response.status_code == 400
    assert "energy_rating must be a whole number from 1 to 5" in response.get_json()["error"]
    assert not list(import_config.pending_dir.glob("*.json"))


def test_landscape_with_no_staged_data_is_empty_not_an_error(client):
    response = client.get("/api/landscape")

    assert response.status_code == 200
    body = response.get_json()
    assert body["counts"]["points"] == 0
    assert body["basis"] == "confirmed"
    assert "not coaching" in body["disclaimer"]


def test_landscape_rejects_an_unknown_side_and_match(client):
    assert client.get("/api/landscape?side=volley").status_code == 400
    assert client.get("/api/landscape?match=nope").status_code == 404


def test_landscape_reads_staged_points_and_is_cached(client, xlsx_bytes):
    _upload(client, xlsx_bytes)

    first = client.get("/api/landscape?provisional=1").get_json()
    assert first["basis"] == "provisional"
    assert first["counts"]["points"] > 0
    assert first["counts"]["confirmed"] == 0  # every reconstructed point is still flagged
    assert client.get("/api/landscape?provisional=1").get_json() == first
    confirmed = client.get("/api/landscape").get_json()
    assert confirmed["counts"]["basis_points"] == 0 and confirmed["overall"] is None


def test_data_dir_moves_every_data_folder_under_one_root(tmp_path):
    from swingvision_import.config import ImportConfig
    from webapp.app import configs_from_args, webapp_config_from_args
    from webapp.config import WebAppConfig

    chosen = configs_from_args(["--data-dir", str(tmp_path)])
    web = webapp_config_from_args(["--data-dir", str(tmp_path)])

    imp = chosen["import_config"]
    assert isinstance(imp, ImportConfig)
    for path in (imp.pending_dir, imp.db_path):
        assert tmp_path in path.parents
    assert isinstance(web, WebAppConfig)
    for path in (web.uploads_dir, web.media_dir, web.submissions_dir, web.pairing_path):
        assert tmp_path in path.parents
    # The schema is code, not data: it stays in the repo.
    assert imp.schema_path == ImportConfig().schema_path
    assert chosen["benchmark_config"] is None
    assert web.lan is False


def test_data_dir_leaves_the_defaults_alone_without_the_flag():
    from webapp.app import configs_from_args, webapp_config_from_args
    from webapp.config import WebAppConfig

    assert configs_from_args([]) == {"import_config": None, "benchmark_config": None}
    assert webapp_config_from_args([]) == WebAppConfig()
    assert webapp_config_from_args(["--lan"]) == WebAppConfig(lan=True)


def test_data_dir_with_pending_dir_lets_pending_dir_decide_staged_matches(tmp_path):
    from webapp.app import configs_from_args

    imp = configs_from_args(
        ["--data-dir", str(tmp_path / "d"), "--pending-dir", str(tmp_path / "p")]
    )["import_config"]
    assert imp.pending_dir == tmp_path / "p"
    assert imp.db_path == tmp_path / "d" / "rallyai.db"


def test_data_dir_keeps_lan(tmp_path):
    from webapp.app import webapp_config_from_args

    web = webapp_config_from_args(["--lan", "--data-dir", str(tmp_path)])
    assert web.lan is True
    assert tmp_path in web.pairing_path.parents


def test_data_dir_main_passes_the_moved_config_with_lan_to_create_app(tmp_path, monkeypatch):
    import runpy
    import sys
    from pathlib import Path

    import flask

    import webapp.app as app_module

    ran = {}

    def fake_run(self, **kwargs):
        ran["app"] = self
        ran.update(kwargs)

    monkeypatch.setattr(flask.Flask, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["app.py", "--lan", "--data-dir", str(tmp_path)])
    runpy.run_path(str(Path(app_module.__file__)), run_name="__main__")

    assert ran["host"] == "0.0.0.0" and ran["debug"] is False
    # The pairing code printed at start-up was minted into the data dir's
    # pairing file - the same file the app checks tokens against.
    assert (tmp_path / "submissions" / "pairing.json").exists()


# --- An export the laptop can't read is refused in plain words -------------


def _workbook_without_settings(xlsx_bytes: bytes) -> bytes:
    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(xlsx_bytes))
    del workbook["Settings"]
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def _assert_nothing_left(webapp_config, import_config) -> None:
    for folder in (webapp_config.uploads_dir, import_config.pending_dir):
        assert not folder.exists() or not list(folder.iterdir()), folder
    assert not (webapp_config.media_dir / "2026-08-06_Alex").exists()


@pytest.mark.parametrize("kind", ["not_a_workbook", "no_settings_sheet"])
def test_an_unreadable_export_is_refused_in_plain_words_and_leaves_nothing(
    client, xlsx_bytes, webapp_config, import_config, kind
):
    body = b"not a workbook" if kind == "not_a_workbook" else _workbook_without_settings(
        xlsx_bytes
    )

    response = _upload(
        client,
        body,
        filename="junk.xlsx",
        video_files=(io.BytesIO(b"fake video bytes"), "clip.mp4"),
    )

    assert response.status_code == 400
    assert response.is_json
    payload = response.get_json()
    error = payload["error"]
    assert error.startswith("junk.xlsx isn't a SwingVision .xlsx export: ")
    for word in ("zip", "Zip", "KeyError", "StopIteration", '"', "2026-08-06_Alex_junk"):
        assert word not in error
    assert payload["export"] == "unreadable"
    _assert_nothing_left(webapp_config, import_config)


def test_an_export_with_a_renamed_column_is_refused_as_unreadable(
    client, xlsx_bytes, webapp_config, import_config
):
    # A SwingVision header rename: retrying the same file fails the same way,
    # so the answer must say "unreadable" (no dead-end "Try again") in words
    # the person can act on, and keep no copy of anything uploaded.
    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(xlsx_bytes))
    header = workbook["Shots"][1]
    assert "Stroke" in [cell.value for cell in header]
    for cell in header:
        if cell.value == "Stroke":
            cell.value = "Stroke Type"
    buffer = io.BytesIO()
    workbook.save(buffer)

    response = _upload(
        client,
        buffer.getvalue(),
        filename="renamed.xlsx",
        video_files=(io.BytesIO(b"fake video bytes"), "clip.mp4"),
    )

    assert response.status_code == 400
    payload = response.get_json()
    assert payload["export"] == "unreadable"
    error = payload["error"]
    assert error.startswith("renamed.xlsx isn't a SwingVision .xlsx export: ")
    assert "'Shots' sheet" in error and "'Stroke' column" in error
    assert "ImportConfig" not in error
    _assert_nothing_left(webapp_config, import_config)


def test_a_refused_export_keeps_footage_and_exports_saved_before_it(
    client, xlsx_bytes, webapp_config
):
    first = _upload(
        client, xlsx_bytes, video_files=(io.BytesIO(b"earlier footage"), "clip.mp4")
    )
    assert first.status_code == 200
    match_media = webapp_config.media_dir / "2026-08-06_Alex"
    uploads_before = sorted(webapp_config.uploads_dir.iterdir())

    response = _upload(
        client,
        b"not a workbook",
        filename="junk.xlsx",
        video_files=(io.BytesIO(b"new footage"), "other.mp4"),
    )

    assert response.status_code == 400
    assert sorted(path.name for path in match_media.iterdir()) == ["clip.mp4"]
    assert (match_media / "clip.mp4").read_bytes() == b"earlier footage"
    assert sorted(webapp_config.uploads_dir.iterdir()) == uploads_before


def test_any_failed_staging_removes_the_files_it_saved(
    client, xlsx_bytes, webapp_config, import_config, monkeypatch
):
    # A ValueError from deeper in staging (here, a reconstruction refusal)
    # must not strand the copies either.
    from swingvision_import.pipeline import SwingVisionImportPipeline

    def refuse(self, *args, **kwargs):
        raise ValueError("Could not reconstruct this match.")

    monkeypatch.setattr(SwingVisionImportPipeline, "ingest", refuse)

    response = _upload(
        client, xlsx_bytes, video_files=(io.BytesIO(b"fake video bytes"), "clip.mp4")
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "Could not reconstruct this match."}
    _assert_nothing_left(webapp_config, import_config)


def test_an_unreadable_part_of_a_multi_part_upload_is_named_as_uploaded(
    client, xlsx_bytes, webapp_config, import_config
):
    data = {
        "xlsx_files": [
            (io.BytesIO(xlsx_bytes), "set1.xlsx"),
            (io.BytesIO(b"not a workbook"), "set2.xlsx"),
        ],
        "video_files": [(io.BytesIO(b"a"), "set1.mp4"), (io.BytesIO(b"b"), "set2.mp4")],
        "date": "2026-08-06",
        "opponent": "Alex",
        "result": "W",
    }

    response = client.post("/api/import", data=data, content_type="multipart/form-data")

    assert response.status_code == 400
    assert response.get_json()["error"].startswith(
        "set2.xlsx isn't a SwingVision .xlsx export: "
    )
    _assert_nothing_left(webapp_config, import_config)


def test_report_shows_no_tips_cached_for_another_match_with_the_same_id(
    client, finalized_match_id, webapp_config
):
    """Ids restart with a fresh database; a cached report from the old one
    must not appear on the new match's report as if it were about it."""
    from ai.records import CoachingItem, CoachingReport, SupportingStat

    reports = webapp_config.coach.reports_dir
    reports.mkdir(parents=True)
    stale = CoachingReport(
        match_id=finalized_match_id,
        generated_at="2026-11-01T00:00:00+00:00",
        model="m",
        strategy=[
            CoachingItem(
                "strategy",
                "ZZ stale observation",
                "ZZ stale tip",
                SupportingStat("FS%", 12.5),
                "high",
            )
        ],
        stats_fingerprint="made from another match's figures",
    )
    (reports / f"{finalized_match_id}.json").write_text(
        json.dumps(stale.to_dict()), encoding="utf-8"
    )

    response = client.get(f"/report/{finalized_match_id}")

    assert response.status_code == 200
    assert b"ZZ stale" not in response.data


def test_report_keeps_tips_cached_before_fingerprints_and_says_so(
    client, finalized_match_id, webapp_config
):
    """S21: tips saved before Rally AI recorded which stats they came from
    are still shown (nothing is regenerated), marked as such."""
    from ai.records import CoachingItem, CoachingReport, SupportingStat

    reports = webapp_config.coach.reports_dir
    reports.mkdir(parents=True)
    older = CoachingReport(
        match_id=finalized_match_id,
        generated_at="2026-11-01T00:00:00+00:00",
        model="m",
        strategy=[
            CoachingItem(
                "strategy", "ZZ older observation", "ZZ older tip", SupportingStat("FS%", 12.5),
                "high",
            )
        ],
    )
    (reports / f"{finalized_match_id}.json").write_text(
        json.dumps(older.to_dict()), encoding="utf-8"
    )

    page = client.get(f"/report/{finalized_match_id}").get_data(as_text=True)

    assert "ZZ older tip" in page
    assert "made before Rally AI recorded which stats" in page


@pytest.mark.parametrize(
    "body",
    [
        [],
        {"pros": ["a list"], "cons": None, "notes": None},
        {"pros": {"x": 1}, "cons": None, "notes": None},
        {"pros": 5, "cons": None, "notes": None},
    ],
)
def test_journal_update_refuses_what_is_not_text(client, finalized_match_id, body):
    response = client.put(f"/api/matches/{finalized_match_id}/journal", json=body)

    assert response.status_code == 400
    assert "error" in response.get_json()


def test_journal_text_is_escaped_in_the_standalone_report(client, finalized_match_id):
    script = "<script>alert('x')</script>"
    client.put(
        f"/api/matches/{finalized_match_id}/journal",
        json={"pros": script, "cons": script, "notes": script},
    )

    page = client.get(f"/report/{finalized_match_id}").data

    assert b"<script>alert" not in page
    assert b"&lt;script&gt;alert" in page


def test_journal_update_keeps_a_field_it_was_not_sent(client, finalized_match_id):
    client.put(
        f"/api/matches/{finalized_match_id}/journal",
        json={"pros": "Served well", "cons": "Footwork", "notes": "Windy"},
    )

    body = client.put(
        f"/api/matches/{finalized_match_id}/journal", json={"notes": "Very windy"}
    ).get_json()

    assessment = body["self_assessment"]
    assert (assessment["pros"], assessment["cons"], assessment["notes"]) == (
        "Served well",
        "Footwork",
        "Very windy",
    )


@pytest.mark.parametrize("body", [{"journal_text": 5}, {"journal_text": ["a"]}, ["x"]])
def test_coach_refuses_a_malformed_request_before_any_call(
    client, finalized_match_id, monkeypatch, body
):
    def no_client():
        raise AssertionError("no client may be built for a malformed request")

    monkeypatch.setattr("webapp.api.get_anthropic_client", no_client)

    response = client.post(f"/api/matches/{finalized_match_id}/coach", json=body)

    assert response.status_code == 400


def _mark_loaded(import_config, name="2026-08-06_Alex.json"):
    from swingvision_import.review import save_pending

    record = load_pending(import_config.pending_dir / name)
    record.loaded_match_id = 9
    save_pending(record, import_config.pending_dir)


def test_suggest_on_a_loaded_match_is_a_409_not_a_crash(
    client, xlsx_bytes, import_config, monkeypatch
):
    _upload(client, xlsx_bytes)
    _mark_loaded(import_config)
    monkeypatch.setattr("webapp.api.get_anthropic_client", lambda: object())

    response = client.post("/api/pending/2026-08-06_Alex.json/suggest")

    assert response.status_code == 409
    assert "already loaded" in response.get_json()["error"]


def test_footage_check_on_a_loaded_match_is_refused_before_a_job_starts(
    client, xlsx_bytes, import_config, monkeypatch
):
    _upload(client, xlsx_bytes)
    _mark_loaded(import_config)

    def no_client():
        raise AssertionError("no footage client for a closed review")

    monkeypatch.setattr("webapp.api.get_footage_client", no_client)

    response = client.post("/api/pending/2026-08-06_Alex.json/footage", json={})

    assert response.status_code == 409
    assert "already loaded" in response.get_json()["error"]


def test_coach_replies_are_cached_in_the_apps_own_folder_not_the_repo(
    client, finalized_match_id, webapp_config, monkeypatch
):
    """Running the tests must never overwrite a real reflection in ai/."""
    monkeypatch.setattr("webapp.api.get_anthropic_client", lambda: _FakeCoachClient())

    client.post(f"/api/matches/{finalized_match_id}/coach", json={"journal_text": "x"})

    assert (webapp_config.coach.journal_feedback_dir / f"{finalized_match_id}.json").exists()


def test_a_cached_reflection_needs_no_api_key(client, finalized_match_id, monkeypatch):
    monkeypatch.setattr("webapp.api.get_anthropic_client", lambda: _FakeCoachClient())
    client.post(f"/api/matches/{finalized_match_id}/coach", json={"journal_text": "x"})

    def no_key():
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")

    monkeypatch.setattr("webapp.api.get_anthropic_client", no_key)
    response = client.post(f"/api/matches/{finalized_match_id}/coach", json={"journal_text": "x"})

    assert response.status_code == 200
    assert response.get_json()["feedback"] == "Great serving today - keep it up."


def test_no_api_key_is_said_plainly_not_a_500(client, finalized_match_id, monkeypatch):
    def no_key():
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")

    monkeypatch.setattr("webapp.api.get_anthropic_client", no_key)
    for url in (
        f"/api/matches/{finalized_match_id}/coach",
        "/api/pending/missing.json/suggest",
    ):
        response = client.post(url, json={"journal_text": "y"})
        assert response.status_code in (404, 503), url
    response = client.post(f"/api/matches/{finalized_match_id}/coach", json={"journal_text": "y"})
    assert response.status_code == 503
    assert "ANTHROPIC_API_KEY" in response.get_json()["error"]


def test_a_failed_reflection_is_a_502_with_the_reason(client, finalized_match_id, monkeypatch):
    class Broken:
        class messages:  # noqa: N801 - shaped like the SDK
            @staticmethod
            def create(**kwargs):
                return FakeMessage(content=[FakeTextBlock(text="not json")])

    monkeypatch.setattr("webapp.api.get_anthropic_client", lambda: Broken())

    response = client.post(f"/api/matches/{finalized_match_id}/coach", json={"journal_text": "z"})

    assert response.status_code == 502
    assert response.get_json()["error"]


def test_a_staged_file_whose_match_is_already_in_the_database_is_listed_as_loaded(
    client, xlsx_bytes, finalized_match_id
):
    """Finalized before loaded_match_id existed: finalize would refuse it
    ("already loaded"), so the list must not offer it as waiting on review."""
    _upload(client, xlsx_bytes)  # 2026-08-06 vs Alex, the row finalized_match_id holds

    listed = {m["json_filename"]: m for m in client.get("/api/pending").get_json()}

    entry = listed["2026-08-06_Alex.json"]
    assert entry["loaded"] is True
    assert "already in your stats" in entry["note"]


@pytest.mark.parametrize(
    "route, body",
    [
        ("games", {"action": "not_played", "point": 1}),
        ("confirm-point", {"source_point_number": 1, "point_end_type": "ace"}),
    ],
)
def test_a_review_write_to_an_unreadable_staged_file_says_so(client, import_config, route, body):
    """Not a 400 quoting the JSON parser at the reviewer, as if they sent a bad request."""
    import_config.pending_dir.mkdir(parents=True, exist_ok=True)
    (import_config.pending_dir / "broken.json").write_text('{"date": "2026-01-01"', "utf-8")

    response = client.post(f"/api/pending/broken.json/{route}", json=body)

    assert response.status_code == 422
    assert response.get_json()["error"] == "broken.json could not be read as a staged match."


def test_a_reflection_cached_before_fingerprints_is_returned_marked_without_a_key(
    client, finalized_match_id, webapp_config, monkeypatch
):
    """S21: an older reflection for the same text is shown, marked, with no
    API call (and so no key needed) - asking again by name still can."""
    monkeypatch.setattr("webapp.api.get_anthropic_client", lambda: _FakeCoachClient())
    client.post(f"/api/matches/{finalized_match_id}/coach", json={"journal_text": "x"})
    path = webapp_config.coach.journal_feedback_dir / f"{finalized_match_id}.json"
    older = json.loads(path.read_text(encoding="utf-8"))
    older.pop("stats_fingerprint", None)
    path.write_text(json.dumps(older), encoding="utf-8")

    def no_key():
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")

    monkeypatch.setattr("webapp.api.get_anthropic_client", no_key)
    response = client.post(f"/api/matches/{finalized_match_id}/coach", json={"journal_text": "x"})

    assert response.status_code == 200
    assert response.get_json()["made_from_earlier_stats"] is True
