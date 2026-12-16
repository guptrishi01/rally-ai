"""Film Review's footage for a finalized *tracked* match.

A tracked match reaches the app three ways: (a) a phone sends the video and
the laptop presses Start, (b) the dashboard's "No export - track the video"
form (`/api/track`), (c) `scripts/track_match.py` staging straight into the
pending folder. (a) and (b) save the video under
`data/media/<date>_<opponent>/`; (c) leaves it where it was recorded. Either
way the staged record's `tracking.video` names the file the tracker read, and
that is the file Film Review should play - never another match's video that
happens to share the folder, never a path taken from the request.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from swingvision_import import games_review
from swingvision_import.db import get_connection
from swingvision_import.load import finalize_and_load
from swingvision_import.records import MatchRecord, PointRecord, SetRecord
from swingvision_import.review import claimed_match_ids, save_pending
from tests.outputs.conftest import build_record

VIDEO_BYTES = b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)) * 8


def _finalize_tracked(
    import_config, *, video: Path | str, pending_name: str, name: str | None = None
) -> int:
    """Stages and finalizes a reviewed tracked match whose recording is `video`.

    Mirrors what the app's finalize leaves behind: the match row, and the
    staged JSON (kept) carrying `loaded_match_id`.
    """
    record = build_record()
    record.pending_name = pending_name
    record.tracking["video"]["path"] = str(video)
    record.tracking["video"]["name"] = name or Path(str(video)).name
    for point in record.sets[0].points:
        if point.point_won is None:
            point.point_won, point.point_end_type = True, "winner"
            point.confirmed_by = "human"
        point.needs_review = False
    # Game 2 is one point: its points do not finish it, so the reviewer
    # decides it in Games & sets (tracked matches too, 2026-12-10).
    games_review.apply_action(record, {"action": "game_won", "point": 7, "winner": "guest"})
    connection = get_connection(import_config.db_path, import_config.schema_path)
    try:
        match_id = finalize_and_load(
            connection,
            record,
            claimed_elsewhere=frozenset(
                claimed_match_ids(import_config.pending_dir, excluding=pending_name)
            ),
        )
    finally:
        connection.close()
    record.loaded_match_id = match_id
    save_pending(record, import_config.pending_dir)
    return match_id


def _finalize_imported(import_config) -> int:
    """A finalized SwingVision import with no footage at all."""
    record = MatchRecord(
        date="2026-08-06",
        opponent="Alex",
        result="W",
        pending_name="2026-08-06_Alex.json",
        sets=[
            SetRecord(
                1, 1, 0, False,
                [PointRecord(game_number=1, point_number=1, is_serving=True,
                             first_serve_in=True, second_serve_in=None,
                             point_end_type="ace", point_won=True, net_approach=False)],
            )
        ],
    )
    connection = get_connection(import_config.db_path, import_config.schema_path)
    try:
        match_id = finalize_and_load(connection, record)
    finally:
        connection.close()
    record.loaded_match_id = match_id
    save_pending(record, import_config.pending_dir)
    return match_id


@pytest.fixture
def outside_video(tmp_path) -> Path:
    """A recording outside data/media, as `track_match.py` leaves it (path c)."""
    folder = tmp_path / "Videos" / "phone dump"
    folder.mkdir(parents=True)
    video = folder / "IMG_0042.MOV"
    video.write_bytes(VIDEO_BYTES)
    return video


def test_a_cli_tracked_match_lists_and_plays_its_own_recording(
    client, import_config, outside_video
):
    match_id = _finalize_tracked(
        import_config, video=outside_video, pending_name="2026-08-21_Opponent.json"
    )

    body = client.get(f"/api/matches/{match_id}/media").get_json()

    assert body["videos"] == [f"/api/matches/{match_id}/video"]
    assert body["reason"] is None
    played = client.get(body["videos"][0])
    assert played.status_code == 200
    assert played.data == VIDEO_BYTES
    assert played.mimetype == "video/quicktime"


def test_the_recording_can_be_seeked(client, import_config, outside_video):
    match_id = _finalize_tracked(
        import_config, video=outside_video, pending_name="2026-08-21_Opponent.json"
    )

    part = client.get(f"/api/matches/{match_id}/video", headers={"Range": "bytes=10-19"})

    assert part.status_code == 206
    assert part.data == VIDEO_BYTES[10:20]
    assert part.headers["Accept-Ranges"] == "bytes"


def test_a_web_tracked_video_in_the_media_folder_uses_the_static_route(
    client, import_config, webapp_config
):
    folder = webapp_config.media_dir / "2026-08-21_Opponent"
    folder.mkdir(parents=True)
    video = folder / "Match_Day.MP4"
    video.write_bytes(VIDEO_BYTES)
    match_id = _finalize_tracked(
        import_config, video=video, pending_name="2026-08-21_Opponent.json"
    )

    body = client.get(f"/api/matches/{match_id}/media").get_json()

    assert body == {"videos": ["/media/2026-08-21_Opponent/Match_Day.MP4"], "reason": None}
    assert client.get(body["videos"][0]).data == VIDEO_BYTES


def test_two_matches_tracked_on_one_day_each_show_only_their_own_video(
    client, import_config, webapp_config
):
    # Paths (a) and (b) save every video of that day and opponent into one
    # "<date>_<opponent>" folder, while the second match is staged as "_2".
    folder = webapp_config.media_dir / "2026-08-21_Opponent"
    folder.mkdir(parents=True)
    morning, evening = folder / "morning.mp4", folder / "evening.mp4"
    morning.write_bytes(b"morning")
    evening.write_bytes(b"evening")
    first = _finalize_tracked(import_config, video=morning, pending_name="2026-08-21_Opponent.json")
    second = _finalize_tracked(
        import_config, video=evening, pending_name="2026-08-21_Opponent_2.json"
    )

    first_videos = client.get(f"/api/matches/{first}/media").get_json()["videos"]
    second_videos = client.get(f"/api/matches/{second}/media").get_json()["videos"]

    assert first_videos == ["/media/2026-08-21_Opponent/morning.mp4"]
    assert second_videos == ["/media/2026-08-21_Opponent/evening.mp4"]


def test_a_moved_recording_is_found_in_the_match_folder_by_name(
    client, import_config, webapp_config, tmp_path
):
    # Staged on another machine (a cluster path) and the video copied into
    # the match's media folder by hand.
    folder = webapp_config.media_dir / "2026-08-21_Opponent"
    folder.mkdir(parents=True)
    (folder / "rec.mp4").write_bytes(VIDEO_BYTES)
    match_id = _finalize_tracked(
        import_config,
        video="/scratch/user/runs/rec.mp4",
        pending_name="2026-08-21_Opponent.json",
    )

    body = client.get(f"/api/matches/{match_id}/media").get_json()

    assert body["videos"] == ["/media/2026-08-21_Opponent/rec.mp4"]


def test_a_missing_recording_says_why(client, import_config, tmp_path):
    gone = tmp_path / "Videos" / "deleted.mp4"
    match_id = _finalize_tracked(import_config, video=gone, pending_name="2026-08-21_Opponent.json")

    body = client.get(f"/api/matches/{match_id}/media").get_json()

    assert body["videos"] == []
    assert "deleted.mp4" in body["reason"]
    assert "not on disk" in body["reason"]
    # The folder it was in is not disclosed.
    assert str(gone.parent) not in body["reason"]
    refused = client.get(f"/api/matches/{match_id}/video")
    assert refused.status_code == 404
    assert refused.get_json()["error"] == body["reason"]


def test_an_import_without_footage_says_so(client, import_config):
    match_id = _finalize_imported(import_config)

    body = client.get(f"/api/matches/{match_id}/media").get_json()

    assert body["videos"] == []
    assert "No video was uploaded" in body["reason"]
    assert client.get(f"/api/matches/{match_id}/video").status_code == 404


def test_an_unknown_match_is_404(client):
    assert client.get("/api/matches/999/media").status_code == 404
    assert client.get("/api/matches/999/video").status_code == 404


@pytest.mark.parametrize("name", ["secrets.env", "some.db", "notes.txt", "noext"])
def test_only_a_video_file_is_ever_served(client, import_config, tmp_path, name):
    # Even a staged record naming some other file (hand-edited, or a bug)
    # cannot turn the route into a file reader.
    other = tmp_path / "elsewhere" / name
    other.parent.mkdir()
    other.write_bytes(b"not a video")
    match_id = _finalize_tracked(
        import_config, video=other, pending_name="2026-08-21_Opponent.json"
    )

    body = client.get(f"/api/matches/{match_id}/media").get_json()

    assert body["videos"] == []
    assert "is not a video file" in body["reason"]
    assert client.get(f"/api/matches/{match_id}/video").status_code == 404


def test_a_relative_recorded_path_is_not_resolved_against_the_server(
    client, import_config, tmp_path, monkeypatch
):
    # A relative path would resolve against wherever the server was started.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "rec.mp4").write_bytes(VIDEO_BYTES)
    match_id = _finalize_tracked(
        import_config, video="rec.mp4", pending_name="2026-08-21_Opponent.json"
    )

    body = client.get(f"/api/matches/{match_id}/media").get_json()

    assert body["videos"] == []
    assert "not on disk" in body["reason"]


def test_a_recorded_name_cannot_climb_out_of_the_match_folder(
    client, import_config, webapp_config
):
    (webapp_config.media_dir / "2026-08-21_Opponent").mkdir(parents=True)
    (webapp_config.media_dir / "elsewhere.mp4").write_bytes(VIDEO_BYTES)
    match_id = _finalize_tracked(
        import_config,
        video="/gone/rec.mp4",
        name="../elsewhere.mp4",
        pending_name="2026-08-21_Opponent.json",
    )

    body = client.get(f"/api/matches/{match_id}/media").get_json()

    assert body["videos"] == []
    assert "not on disk" in body["reason"]


def test_the_video_route_takes_no_path_from_the_request(client, import_config, outside_video):
    match_id = _finalize_tracked(
        import_config, video=outside_video, pending_name="2026-08-21_Opponent.json"
    )

    assert client.get(f"/api/matches/{match_id}/video/../../rallyai.db").status_code == 404
    assert client.get(f"/api/matches/{match_id}/video?path=C:/Windows/win.ini").data == (
        VIDEO_BYTES
    )


def test_highlights_use_the_second_same_day_match_s_own_recording(
    client, import_config, webapp_config
):
    folder = webapp_config.media_dir / "2026-08-21_Opponent"
    folder.mkdir(parents=True)
    (folder / "morning.mp4").write_bytes(b"morning")
    first = _finalize_tracked(
        import_config, video=folder / "morning.mp4", pending_name="2026-08-21_Opponent.json"
    )
    # The evening recording is gone: the second match must say so, not
    # borrow the morning's.
    second = _finalize_tracked(
        import_config,
        video=folder / "evening.mp4",
        pending_name="2026-08-21_Opponent_2.json",
    )

    assert client.get(f"/api/matches/{first}/highlights").get_json()["available"] is True
    evening = client.get(f"/api/matches/{second}/highlights").get_json()
    assert evening["available"] is False
    assert "not on disk" in evening["reason"]
