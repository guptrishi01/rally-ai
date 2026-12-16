from __future__ import annotations

import io
import json
import zipfile
from types import SimpleNamespace

import pytest

from outputs import raw_export
from outputs.schema_check import validate
from swingvision_import import games_review
from swingvision_import.db import get_connection
from swingvision_import.load import finalize_and_load
from swingvision_import.review import save_pending
from tests.outputs.conftest import build_record, fake_artifacts


@pytest.fixture
def document(record):
    return raw_export.build_export(record, artifacts=fake_artifacts(), generated_at="2026-11-27")


def test_committed_schema_file_matches_the_specs():
    assert raw_export.load_schema() == raw_export.json_schema()


def test_export_validates_against_its_schema(document):
    assert validate(document, raw_export.load_schema()) == []
    assert document["schema_version"] == raw_export.SCHEMA_VERSION


def test_csv_round_trip_is_exact(document):
    files = raw_export.csv_bundle(document)
    assert set(files) == {f"{t}.csv" for t in raw_export.TABLES} | {"metadata.json"}
    assert raw_export.read_csv_bundle(files) == document
    # ... and through the zip a download hands out.
    with zipfile.ZipFile(io.BytesIO(raw_export.zip_bytes(files))) as archive:
        unzipped = {name: archive.read(name).decode("utf-8") for name in archive.namelist()}
    assert raw_export.read_csv_bundle(unzipped) == document


def test_header_states_units_frame_clock_and_speed(document):
    assert document["units"]["distance"] == "m"
    assert document["units"]["speed_alternative"]["factor"] == pytest.approx(1.609344)
    frame = document["coordinate_frame"]
    assert "near baseline" in frame["origin"] and "right" in frame["x_axis"]
    assert frame["homography_court_to_image"][0][0] == 20.0
    assert document["clock"]["kind"] == "video_pts"
    assert document["clock"]["offset_seconds"] == 0.0
    assert document["clock"]["video"]["checksum"] == "abc"
    assert document["speed_definition"]["is_radar_speed"] is False
    assert "first bounce" in document["speed_definition"]["interval"]


def test_suggestions_and_unknowns_are_never_exported_as_winners(document):
    points = {p["point_id"]: p for p in document["points"]}
    suggested, unknown = points["s1g1p2"], points["s1g1p3"]
    assert suggested["tracked_player_won"] is None and suggested["point_end_type"] is None
    assert suggested["winner_review_status"] == "suggestion"
    assert suggested["suggested_tracked_player_won"] is False
    assert unknown["tracked_player_won"] is None
    assert unknown["suggested_tracked_player_won"] is None
    assert unknown["winner_review_status"] == "unknown"
    assert points["s1g1p4"]["winner_review_status"] == "confirmed_human"
    assert points["s1g2p1"]["winner_review_status"] == "confirmed_footage"
    assert document["review_summary"]["suggestion"] == 1
    assert any("no staged winner" in note for note in document["notes"])


def test_shots_carry_provenance_per_value(document):
    shots = {s["shot_id"]: s for s in document["shots"]}
    serve = shots["a1s1"]
    assert serve["video_time"] == {
        "value": 10.0,
        "provenance": "measured",
        "confidence": 0.9,
        "source": None,
    }
    assert serve["player"]["provenance"] == "inferred"
    assert serve["hit_x"]["provenance"] == "interpolated"
    assert serve["speed_kmh"]["value"] == pytest.approx(80.0 * 1.609344)
    assert serve["speed_kmh"]["provenance"] == serve["speed_mph"]["provenance"]
    assert serve["spin"]["value"] is None and serve["spin"]["provenance"] is None
    assert shots["a3s2"]["result"] == {
        "value": None,
        "provenance": None,
        "confidence": None,
        "source": None,
    }
    assert shots["a2s1"]["role"] == "fault" and shots["a2s1"]["point_id"] == "s1g1p2"
    assert shots["a6s1"]["role"] == "between_points" and shots["a6s1"]["point_id"] is None


def test_events_take_bounce_times_from_checkpoints_only_when_they_match(record, document):
    bounces = {e["shot_id"]: e for e in document["events"] if e["kind"] == "bounce"}
    assert bounces["a1s1"]["t"]["value"] == 10.6
    assert bounces["a1s1"]["t"]["source"] == "tracker-checkpoint"
    assert bounces["a4s2"]["t"]["provenance"] == "interpolated"
    # The rally shot's bounce has no event near it: its time stays unknown.
    assert bounces["a1s3"]["t"]["value"] is None
    assert bounces["a1s3"]["note"] == "no tracker bounce event matched this position"
    nets = [e for e in document["events"] if e["kind"] == "net"]
    assert nets[0]["point_id"] == "s1g1p2"
    without = raw_export.build_export(record)
    timeless = [e for e in without["events"] if e["kind"] == "bounce"]
    assert all(e["t"]["value"] is None for e in timeless)
    assert any("not recovered" in note for note in without["notes"])


def test_games_and_sets(document):
    games = document["games"]
    # Two of game 1's points have no winner: its points do not finish it,
    # so it has no winner - never its last point's.
    assert games[0]["winner"] is None and games[0]["winner_basis"] == "unfinished"
    assert games[0]["winner_review_status"] == "unknown"
    assert games[0]["points_without_winner"] == 2
    assert games[1]["server"] == "opponent"
    assert document["sets"][0]["score_source"] == "entered"


def test_swingvision_import_states_no_provenance(record):
    record.tracking = None
    for point in record.sets[0].points:
        point.tracking = None
    row = SimpleNamespace(
        shot_number=1,
        player="Pat Host",
        shot_type="first_serve",
        stroke="Serve",
        result="In",
        video_time=5.0,
        hit_side="near",
        hit_zone="deuce",
        hit_x=0.1,
        hit_y=-0.2,
        bounce_x=1.0,
        bounce_y=17.0,
        speed_mph=90.0,
        direction=None,
        spin=None,
    )
    document = raw_export.build_export(record, swingvision_shots={1: [row]})
    shot = document["shots"][0]
    assert shot["video_time"] == {
        "value": 5.0,
        "provenance": None,
        "confidence": None,
        "source": "swingvision-export",
    }
    assert shot["point_id"] == "s1g1p1"
    assert document["clock"]["kind"] == "swingvision_video_time"
    assert document["clock"]["offset_seconds"] is None
    assert document["speed_definition"]["method"] == "swingvision_estimate"
    assert validate(document, raw_export.load_schema()) == []
    bare = raw_export.build_export(record)
    assert bare["shots"] == [] and any("No shot-level" in n for n in bare["notes"])


def _finalize(tmp_path, record):
    for point in record.sets[0].points:
        if point.point_won is None:
            point.point_won, point.point_end_type = True, "winner"
        point.needs_review = False
    # Game 2 is one point (lost): its points do not finish it, so the
    # reviewer decides it in Games & sets, as the entered 1-1 requires.
    games_review.apply_action(record, {"action": "game_won", "point": 7, "winner": "guest"})
    connection = get_connection(tmp_path / "db.sqlite", raw_export.Path("data/schema.sql"))
    match_id = finalize_and_load(connection, record)
    return connection, match_id


def test_finalized_match_joins_its_staged_json_when_they_agree(tmp_path):
    staged = build_record()
    connection, match_id = _finalize(tmp_path, staged)
    pending = tmp_path / "pending"
    save_pending(staged, pending)
    try:
        document = raw_export.export_finalized(connection, match_id, pending, use_checkpoints=False)
        bare = raw_export.export_finalized(connection, match_id, None)
    finally:
        connection.close()
    assert document["source"]["kind"] == "finalized" and document["source"]["match_id"] == match_id
    assert len(document["shots"]) == 12
    statuses = [p["winner_review_status"] for p in document["points"]]
    assert statuses[3] == "confirmed_human" and statuses[0] == "finalized"
    assert validate(document, raw_export.load_schema()) == []
    assert bare["shots"] == [] and bare["clock"]["kind"] == "none"
    assert any("No staged JSON" in n for n in bare["notes"])


def test_finalized_match_ignores_a_staged_json_that_disagrees(tmp_path):
    staged = build_record()
    connection, match_id = _finalize(tmp_path, staged)
    try:
        database = raw_export.record_from_database(connection, match_id)
        other = build_record()
        other.sets[0].points[0].point_won = False
        merged, note = raw_export.merge_staged(database, other)
        with pytest.raises(ValueError):
            raw_export.record_from_database(connection, match_id + 99)
    finally:
        connection.close()
    assert merged.tracking is None and "differ" in note


def test_export_staged_reads_a_pending_file(tmp_path):
    path = save_pending(build_record(), tmp_path)
    document = raw_export.export_staged(path, use_checkpoints=True)
    # The recorded work folder does not exist here: no events, said so.
    assert document["source"]["events_from_checkpoints"] is False
    assert document["source"]["pending_name"] == path.name


def test_write_export_writes_json_csv_and_zip(tmp_path, document):
    paths = raw_export.write_export(document, tmp_path / "out", "m")
    assert json.loads(paths["json"].read_text(encoding="utf-8")) == document
    files = {p.name: p.read_text(encoding="utf-8") for p in paths["csv_dir"].iterdir()}
    assert raw_export.read_csv_bundle(files) == document
    assert zipfile.is_zipfile(paths["csv_zip"])


def test_csv_readers_refuse_another_schema(document):
    with pytest.raises(ValueError):
        raw_export.table_from_csv("shots", "a,b\n1,2\n")
    files = raw_export.csv_bundle(document)
    head = json.loads(files["metadata.json"])
    head["schema_version"] = "0.0.1"
    files["metadata.json"] = json.dumps(head)
    with pytest.raises(ValueError):
        raw_export.read_csv_bundle(files)


def test_schema_catches_a_suggestion_smuggled_in_as_a_status(document):
    document["points"][1]["winner_review_status"] = "probably_won"
    document["shots"][0]["stroke"]["provenance"] = "guessed"
    problems = validate(document, raw_export.load_schema())
    assert any("winner_review_status" in p for p in problems)
    assert any("provenance" in p for p in problems)


def test_a_tracked_match_exports_the_reviewers_corrected_shots(record):
    from swingvision_import import corrections

    corrections.correct_shots(
        record,
        1,
        [
            {"op": "edit", "shot": "p1s3", "values": {"result": "Out", "stroke": "Backhand"}},
            {
                "op": "add",
                "values": {"video_time": 13.0, "player": "Opponent", "stroke": "Forehand"},
            },
        ],
        by="human",
        now=lambda: "2026-11-27T00:00:00+00:00",
    )
    document = raw_export.build_export(
        record, artifacts=fake_artifacts(), generated_at="2026-11-27"
    )
    assert validate(document, raw_export.load_schema()) == []
    shots = {s["shot_id"]: s for s in document["shots"]}
    edited, added = shots["a1s3"], shots["a1u1"]
    assert edited["correction"] == "edited"
    assert edited["result"] == {
        "value": "Out",
        "provenance": "user_entered",
        "confidence": None,
        "source": "reviewer-correction",
    }
    assert edited["stroke"]["provenance"] == "user_entered"
    # The tracker's own values travel beside the reviewer's.
    assert edited["original"] == {"result": "In", "stroke": "Forehand"}
    # A field nobody changed keeps the tracker's provenance.
    assert edited["video_time"]["provenance"] != "user_entered"
    assert added["correction"] == "added" and added["original"] is None
    assert added["player"]["provenance"] == "user_entered"
    assert added["shot_number"] == 4 and added["confidence"] is None
    assert shots["a1s1"]["correction"] == "tracker" and shots["a1s1"]["original"] is None
    files = raw_export.csv_bundle(document)
    assert "correction" in files["shots.csv"].splitlines()[0]
    assert raw_export.read_csv_bundle(files) == document


def test_a_deleted_shot_is_left_out_of_the_export(record):
    from swingvision_import import corrections

    corrections.correct_shots(
        record, 1, [{"op": "delete", "shot": "p1s2", "kind": "false"}], by="human"
    )
    document = raw_export.build_export(record, generated_at="2026-11-27")
    ids = [s["shot_id"] for s in document["shots"] if s["attempt"] == 1]
    assert "a1s2" not in ids
    assert [s["shot_number"] for s in document["shots"] if s["attempt"] == 1] == [1, 2]


def test_a_game_its_points_do_not_finish_has_no_winner_until_a_reviewer_decides(record):
    unfinished = raw_export.build_export(record)["games"][1]
    # Game 2 is one point: the tracker's score block names the guest, but a
    # game its points do not finish has no winner in the export.
    assert (unfinished["winner"], unfinished["winner_basis"]) == (None, "unfinished")
    assert unfinished["winner_review_status"] == "unknown"
    games_review.apply_action(record, {"action": "game_won", "point": 7, "winner": "guest"})
    decided = raw_export.build_export(record)["games"][1]
    assert (decided["winner"], decided["winner_basis"]) == ("opponent", "decision")
    assert decided["winner_review_status"] == "confirmed_human"
    for point in record.sets[0].points[:4]:
        point.point_won, point.point_end_type = True, "winner"
    by_points = raw_export.build_export(record)["games"][0]
    assert (by_points["winner"], by_points["winner_basis"]) == ("tracked_player", "points")


def test_a_finalized_game_decision_reads_back_the_same_winner(tmp_path):
    staged = build_record()
    connection, match_id = _finalize(tmp_path, staged)
    try:
        document = raw_export.export_finalized(connection, match_id, None)
        rows = connection.execute(
            'SELECT games_won, games_lost FROM "set" WHERE match_id = ?', (match_id,)
        ).fetchall()
    finally:
        connection.close()
    games = document["games"]
    assert [(g["winner"], g["winner_basis"]) for g in games] == [
        ("tracked_player", "points"),
        ("opponent", "decision"),
    ]
    assert games[1]["winner_review_status"] == "finalized"
    assert rows == [(1, 1)]


def test_a_swingvision_export_that_cannot_be_reread_only_loses_its_shots(tmp_path, record):
    record.tracking = None
    for point in record.sets[0].points:
        point.tracking = None
    path = save_pending(record, tmp_path)

    class Pipeline:
        def shots_by_point(self, staged):
            raise FileNotFoundError("export.xlsx")

    document = raw_export.export_staged(path, pipeline=Pipeline())
    assert document["shots"] == [] and any("No shot-level" in n for n in document["notes"])
    assert len(document["points"]) == len(record.sets[0].points)


def test_an_unreadable_staged_json_is_ignored_by_the_finalized_export(tmp_path):
    staged = build_record()
    connection, match_id = _finalize(tmp_path, staged)
    pending = tmp_path / "pending"
    save_pending(staged, pending).write_text("not json", encoding="utf-8")
    try:
        document = raw_export.export_finalized(connection, match_id, pending, use_checkpoints=False)
    finally:
        connection.close()
    assert document["source"]["kind"] == "finalized"
    assert document["shots"] == [] and any("No staged JSON" in n for n in document["notes"])


def test_a_finalized_export_says_where_each_tally_came_from_and_counts_unknown_games_again(
    tmp_path,
):
    staged = build_record()
    # Staging could not name five games' winners; review has since settled
    # every point, so the database knows them all.
    staged.tracking["score"]["sets"][0]["unknown_games"] = 5
    connection, match_id = _finalize(tmp_path, staged)
    pending = tmp_path / "pending"
    save_pending(staged, pending)
    try:
        entered = raw_export.export_finalized(connection, match_id, pending, use_checkpoints=False)
        staged.tracking["score"]["sets"][0]["source"] = "known_winners"
        save_pending(staged, pending)
        counted = raw_export.export_finalized(connection, match_id, pending, use_checkpoints=False)
        bare = raw_export.export_finalized(connection, match_id, None)
    finally:
        connection.close()
    row = entered["sets"][0]
    # The entered tally is kept as entered at finalize (review.retally_sets).
    assert (row["score_source"], row["unknown_games"], row["complete"]) == ("entered", 0, True)
    assert counted["sets"][0]["score_source"] == "database"
    assert counted["sets"][0]["unknown_games"] == 0
    assert bare["sets"][0]["score_source"] == "database"
    assert bare["sets"][0]["unknown_games"] == 0
    assert validate(entered, raw_export.load_schema()) == []
