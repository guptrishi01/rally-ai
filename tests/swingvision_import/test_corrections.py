"""Tests for event-level corrections to a tracked match (corrections.py)."""

from __future__ import annotations

import pytest

from swingvision_import import corrections, review, sources
from swingvision_import.config import ImportConfig
from swingvision_import.pipeline import SwingVisionImportPipeline
from tests.swingvision_import.tracked_match import GUEST, HOST, tracked_record

STAMP = "2026-11-27T10:00:00+00:00"


def _correct(record, number, operations, **kwargs):
    """Applies corrections with a fixed clock and author."""
    kwargs.setdefault("by", "Reviewer")
    return corrections.correct_shots(record, number, operations, now=lambda: STAMP, **kwargs)


def _point(record, number):
    return corrections.find_point(record, number)


def test_shot_ids_name_the_point_and_shot():
    assert corrections.shot_id(12, 3) == "p12s3"


def test_without_corrections_the_rows_are_the_trackers_own():
    record = tracked_record()
    assert corrections.corrected_rows(record.tracking) == record.tracking["shots"]
    shots = corrections.current_shots(record.tracking, 1)
    assert [s.id for s in shots] == ["p1s1", "p1s2", "p1s3", "p1s4"]
    assert all(s.status == "tracker" for s in shots)


def test_an_edit_keeps_the_trackers_row_and_is_audited():
    record = tracked_record()
    original = [dict(row) for row in record.tracking["shots"]]
    result = _correct(
        record,
        1,
        [{"op": "edit", "shot": "p1s2", "values": {"stroke": "Backhand"}}],
        reason="clearly a backhand",
    )
    assert record.tracking["shots"] == original  # the tracker's output is untouched
    edited = next(s for s in result.shots if s.id == "p1s2")
    assert edited.status == "edited"
    assert edited.row["stroke"] == "Backhand"
    assert edited.original["stroke"] == "Forehand"
    assert edited.changed == ("stroke",)
    [entry] = result.entries
    assert entry["by"] == "Reviewer"
    assert entry["at"] == STAMP
    assert entry["reason"] == "clearly a backhand"
    assert entry["before"]["stroke"] == "Forehand"
    assert entry["after"]["stroke"] == "Backhand"
    assert entry["point_before"]["point_won"] is True
    assert corrections.history(record.tracking, 1) == [entry]
    assert corrections.history(record.tracking, 3) == []
    assert sources.tracker_export(record).shots[1].stroke == "Backhand"
    assert edited.to_dict()["changed"] == ["stroke"]


def test_a_correction_never_clears_the_review_flag():
    record = tracked_record()
    result = _correct(record, 1, [{"op": "edit", "shot": "p1s4", "values": {"result": "In"}}])
    assert result.point.needs_review is True
    assert review.unresolved_flags(record)


def test_stating_the_last_shots_result_settles_the_winner_from_the_shots():
    record = tracked_record()
    result = _correct(record, 1, [{"op": "edit", "shot": "p1s4", "values": {"result": "In"}}])
    assert result.winner_basis == "corrected_ending"
    assert result.point.point_won is False  # the Guest's last ball landed in
    assert result.point.point_end_type is not None


def test_confirming_an_unknown_points_ending_gives_it_a_winner():
    record = tracked_record(calls="unknown")
    assert _point(record, 1).point_won is None
    result = _correct(record, 1, [{"op": "edit", "shot": "p1s4", "values": {"result": "Out"}}])
    assert result.winner_basis == "corrected_ending"
    assert result.point.point_won is True


def test_a_change_that_leaves_the_outcome_alone_keeps_it():
    record = tracked_record()
    result = _correct(record, 1, [{"op": "edit", "shot": "p1s2", "values": {"stroke": "Backhand"}}])
    assert result.winner_basis == "unchanged"
    assert result.point.point_won is True


def test_a_change_to_what_the_unconfirmed_ending_means_clears_the_winner():
    record = tracked_record()
    # The last shot was really the Host's: the tracker's "Out" now reads
    # as Host losing - a new guess nobody made, so the winner is cleared.
    result = _correct(record, 1, [{"op": "edit", "shot": "p1s4", "values": {"player": HOST}}])
    assert result.winner_basis == "cleared"
    assert result.point.point_won is None
    assert result.point.point_end_type is None
    assert result.notes
    assert review.unresolved_flags(record)


def test_a_confirmed_point_keeps_the_persons_choice_when_the_shots_agree():
    record = tracked_record()
    review.confirm_point(
        record,
        set_number=1,
        game_number=1,
        point_number=1,
        point_end_type="winner",
        point_won=True,
        net_approach=True,
    )
    result = _correct(record, 1, [{"op": "edit", "shot": "p1s2", "values": {"stroke": "Backhand"}}])
    assert result.winner_basis == "kept_confirmed"
    point = result.point
    assert (point.needs_review, point.confirmed_by) == (False, "human")
    assert (point.point_end_type, point.net_approach) == ("winner", True)


def test_a_confirmed_point_the_shots_now_contradict_is_flagged_again():
    record = tracked_record()
    review.confirm_point(
        record,
        set_number=1,
        game_number=1,
        point_number=1,
        point_end_type="winner",
        point_won=True,
        net_approach=False,
    )
    result = _correct(record, 1, [{"op": "edit", "shot": "p1s4", "values": {"result": "In"}}])
    assert result.winner_basis == "reflagged"
    assert (result.point.needs_review, result.point.confirmed_by) == (True, None)
    assert result.notes


def test_a_confirmed_ending_the_corrected_server_cannot_have_is_flagged_again():
    # Integration rule: corrections obey the same server/serve consistency as
    # a confirmation (review.apply_outcome) - a confirmed ace cannot survive
    # a correction saying the opponent served.
    record = tracked_record()
    review.confirm_point(
        record,
        set_number=1,
        game_number=1,
        point_number=1,
        point_end_type="ace",
        point_won=True,
        net_approach=False,
    )
    result = _correct(record, 1, [{"op": "edit", "shot": "p1s1", "values": {"player": GUEST}}])
    assert result.point.is_serving is False
    assert result.winner_basis == "reflagged"
    assert (result.point.needs_review, result.point.confirmed_by) == (True, None)
    assert "who served" in result.notes[0]


def test_a_confirmed_point_keeps_its_serve_facts_in_step_with_its_ending():
    record = tracked_record()
    review.confirm_point(
        record,
        set_number=1,
        game_number=1,
        point_number=1,
        point_end_type="winner",
        point_won=True,
        net_approach=False,
    )
    result = _correct(record, 1, [{"op": "edit", "shot": "p1s2", "values": {"stroke": "Backhand"}}])
    point = result.point
    assert result.winner_basis == "kept_confirmed"
    if point.first_serve_in is False:
        assert point.second_serve_in is True
    elif point.first_serve_in is True:
        assert point.second_serve_in is None


def test_a_stated_ending_that_does_not_fit_the_server_is_not_staged(monkeypatch):
    record = tracked_record()
    real = corrections._regenerate

    def ace_for_the_receiver(rows, host, number):
        point = real(rows, host, number)
        point.is_serving, point.point_won, point.point_end_type = False, True, "ace"
        return point

    monkeypatch.setattr(corrections, "_regenerate", ace_for_the_receiver)
    result = _correct(record, 1, [{"op": "edit", "shot": "p1s4", "values": {"result": "Out"}}])
    assert result.winner_basis == "cleared"
    assert (result.point.point_won, result.point.point_end_type) == (None, None)
    assert result.point.needs_review is True


def test_the_pipeline_takes_the_pending_files_lock_for_a_correction(tmp_path, monkeypatch):
    config = ImportConfig(pending_dir=tmp_path)
    record = tracked_record()
    path = review.save_pending(record, tmp_path)
    taken = []
    real_lock = review.pending_lock

    def spy(p):
        taken.append(p)
        return real_lock(p)

    monkeypatch.setattr(review, "pending_lock", spy)
    SwingVisionImportPipeline(config).correct_shots(
        path, 1, [{"op": "edit", "shot": "p1s2", "values": {"stroke": "Backhand"}}], by="R"
    )
    assert taken == [path]
    assert not list(tmp_path.glob("*.tmp"))


def test_a_changed_hitter_moves_to_that_players_end():
    record = tracked_record()
    result = _correct(record, 1, [{"op": "edit", "shot": "p1s3", "values": {"player": GUEST}}])
    shot = next(s for s in result.shots if s.id == "p1s3")
    assert shot.row["hit_side"] == "far"
    assert set(shot.changed) == {"player", "hit_side"}
    # Back to the tracker's hitter: the tracker's end comes back too.
    result = _correct(record, 1, [{"op": "edit", "shot": "p1s3", "values": {"player": HOST}}])
    shot = next(s for s in result.shots if s.id == "p1s3")
    assert shot.row["hit_side"] == "near"
    assert shot.changed == ()


def test_a_hitter_with_no_other_shot_in_the_point_takes_the_other_end():
    record = tracked_record()
    # With the Guest's return deleted, the Guest has no live shot in point 3:
    # an added Guest shot has no known end, and the serve given to the
    # Guest moves to the end opposite the tracker's.
    result = _correct(
        record,
        3,
        [
            {"op": "delete", "shot": "p3s2"},
            {"op": "add", "values": {"video_time": 26.5, "player": GUEST}},
        ],
    )
    assert next(s for s in result.shots if s.id == "p3a1").row["hit_side"] is None
    _correct(record, 3, [{"op": "delete", "shot": "p3a1"}])
    result = _correct(record, 3, [{"op": "edit", "shot": "p3s1", "values": {"player": GUEST}}])
    assert next(s for s in result.shots if s.id == "p3s1").row["hit_side"] == "far"


def test_a_shot_moved_in_time_is_renumbered_in_time_order():
    record = tracked_record()
    result = _correct(record, 1, [{"op": "edit", "shot": "p1s3", "values": {"video_time": 13.5}}])
    live = [s for s in result.shots if s.status != "deleted"]
    assert [s.id for s in live] == ["p1s1", "p1s2", "p1s4", "p1s3"]
    assert [s.row["shot_number"] for s in live] == [1, 2, 3, 4]


def test_a_missed_shot_is_added_and_can_be_edited_and_removed():
    record = tracked_record()
    result = _correct(
        record,
        1,
        [{"op": "add", "values": {"video_time": 12.6, "player": GUEST, "stroke": "Backhand"}}],
    )
    added = next(s for s in result.shots if s.status == "added")
    assert added.id == "p1a1"
    assert added.original is None
    assert added.row["hit_side"] == "far"
    assert added.row["shot_number"] == 4
    result = _correct(record, 1, [{"op": "edit", "shot": "p1a1", "values": {"player": HOST}}])
    added = next(s for s in result.shots if s.id == "p1a1")
    assert (added.row["player"], added.row["hit_side"]) == (HOST, "near")
    result = _correct(record, 1, [{"op": "edit", "shot": "p1a1", "values": {"result": "In"}}])
    assert next(s for s in result.shots if s.id == "p1a1").row["result"] == "In"
    result = _correct(record, 1, [{"op": "delete", "shot": "p1a1"}])
    assert all(s.id != "p1a1" for s in result.shots)
    assert "p1a1" not in record.tracking["corrections"]["shots"]


def test_added_shot_ids_never_collide():
    record = tracked_record()
    add = {"op": "add", "values": {"video_time": 11.5, "player": HOST}}
    _correct(record, 1, [add, add])
    _correct(record, 1, [{"op": "delete", "shot": "p1a1"}])
    result = _correct(record, 1, [add])
    assert sorted(s.id for s in result.shots if s.status == "added") == ["p1a2", "p1a3"]


def test_an_added_last_shot_states_the_ending():
    record = tracked_record(calls="unknown")
    result = _correct(
        record, 1, [{"op": "add", "values": {"video_time": 14.0, "player": HOST, "result": "In"}}]
    )
    assert result.winner_basis == "corrected_ending"
    assert result.point.point_won is True


def test_a_false_hit_and_a_bounce_taken_for_a_hit_are_deleted_and_revertable():
    record = tracked_record()
    result = _correct(record, 1, [{"op": "delete", "shot": "p1s3", "kind": "bounce"}])
    deleted = next(s for s in result.shots if s.id == "p1s3")
    assert (deleted.status, deleted.delete_kind) == ("deleted", "bounce")
    assert len(corrections.corrected_rows(record.tracking)) == 6
    assert result.entries[0]["kind"] == "bounce"
    assert result.entries[0]["after"] is None
    result = _correct(record, 1, [{"op": "revert", "shot": "p1s3"}])
    assert next(s for s in result.shots if s.id == "p1s3").status == "tracker"
    assert result.entries[0]["before"] is None  # it was deleted
    assert result.entries[0]["after"]["shot_number"] == 3
    assert len(corrections.history(record.tracking)) == 2


def test_reverting_an_edit_restores_the_tracker_value():
    record = tracked_record()
    _correct(record, 1, [{"op": "edit", "shot": "p1s2", "values": {"stroke": "Backhand"}}])
    result = _correct(record, 1, [{"op": "revert", "shot": "p1s2"}])
    assert next(s for s in result.shots if s.id == "p1s2").row["stroke"] == "Forehand"


def test_a_point_the_corrections_set_aside_is_still_rebuilt_on_its_own():
    record = tracked_record()
    # Every shot labelled "none" makes reconstruction set the point aside;
    # its fields are then rebuilt from its own shots.
    operations = [
        {"op": "edit", "shot": f"p1s{k}", "values": {"shot_type": "none"}} for k in range(1, 5)
    ]
    result = _correct(record, 1, operations)
    assert result.point.is_serving is False


@pytest.mark.parametrize(
    ("operations", "message"),
    [
        ([], "No corrections"),
        ([{"op": "split", "shot": "p1s1"}], "Unknown correction"),
        ([{"op": "edit", "shot": "p3s1", "values": {"stroke": "Serve"}}], "has no shot"),
        ([{"op": "edit", "shot": "p1s1", "values": {}}], "No values"),
        ([{"op": "edit", "shot": "p1s1", "values": {"speed_mph": 90}}], "cannot be corrected"),
        ([{"op": "edit", "shot": "p1s1", "values": {"video_time": "soon"}}], "number"),
        ([{"op": "edit", "shot": "p1s1", "values": {"video_time": 500.0}}], "outside"),
        ([{"op": "edit", "shot": "p1s1", "values": {"video_time": float("nan")}}], "outside"),
        ([{"op": "edit", "shot": "p1s1", "values": {"player": "Umpire"}}], "player must"),
        ([{"op": "edit", "shot": "p1s1", "values": {"stroke": "Lob"}}], "stroke must"),
        ([{"op": "edit", "shot": "p1s1", "values": {"result": "Wide"}}], "result must"),
        ([{"op": "edit", "shot": "p1s1", "values": {"shot_type": "smash"}}], "shot_type must"),
        ([{"op": "add", "values": {"player": HOST}}], "needs its time"),
        ([{"op": "add", "values": {"video_time": 12.0}}], "needs its hitter"),
        ([{"op": "delete", "shot": "p1s1", "kind": "maybe"}], "kind must"),
        (
            [
                {"op": "delete", "shot": "p1s1"},
                {"op": "edit", "shot": "p1s1", "values": {"stroke": "Serve"}},
            ],
            "revert it",
        ),
        ([{"op": "delete", "shot": f"p1s{k}"} for k in range(1, 5)], "no shots"),
    ],
)
def test_a_bad_correction_changes_nothing(operations, message):
    record = tracked_record()
    before = record.to_dict()
    with pytest.raises(corrections.CorrectionError, match=message):
        _correct(record, 1, operations)
    assert record.to_dict() == before


def test_corrections_need_an_author_a_known_point_and_a_tracked_match():
    record = tracked_record()
    with pytest.raises(corrections.CorrectionError, match="who"):
        _correct(record, 1, [{"op": "revert", "shot": "p1s1"}], by="  ")
    with pytest.raises(corrections.CorrectionError, match="No staged point"):
        _correct(record, 7, [{"op": "revert", "shot": "p1s1"}])
    record.tracking = None
    with pytest.raises(corrections.CorrectionError, match="tracker"):
        _correct(record, 1, [{"op": "revert", "shot": "p1s1"}])


def test_a_match_without_both_names_cannot_be_corrected():
    record = tracked_record()
    record.tracking["settings"] = {"host_name": HOST}
    with pytest.raises(corrections.CorrectionError, match="both players"):
        _correct(record, 1, [{"op": "revert", "shot": "p1s1"}])


def test_the_tracker_rules_here_match_the_trackers():
    from tracking.evaluate import TRACKER_RULES

    assert corrections.TRACKER_RULES == TRACKER_RULES


def test_the_pipeline_saves_a_correction_and_the_staged_json_round_trips(tmp_path):
    config = ImportConfig(pending_dir=tmp_path)
    record = tracked_record()
    path = review.save_pending(record, tmp_path)
    result = SwingVisionImportPipeline(config).correct_shots(
        path,
        1,
        [{"op": "edit", "shot": "p1s2", "values": {"stroke": "Backhand"}}],
        by="Reviewer",
        reason="checked",
    )
    assert result.winner_basis == "unchanged"
    reloaded = review.load_pending(path)
    assert corrections.history(reloaded.tracking)[0]["reason"] == "checked"
    assert reloaded.tracking["shots"][1]["stroke"] == "Forehand"
    assert corrections.corrected_rows(reloaded.tracking)[1]["stroke"] == "Backhand"
