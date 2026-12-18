from __future__ import annotations

import json
from pathlib import Path

import pytest

from swingvision_import.records import MatchRecord, PointRecord, SetRecord
from swingvision_import.review import (
    ConfirmationError,
    confirm_point,
    find_pending_path,
    load_pending,
    save_pending,
    unresolved_flags,
)


def _sample_record(needs_review: bool) -> MatchRecord:
    point = PointRecord(
        game_number=1,
        point_number=1,
        is_serving=True,
        point_won=True,
        point_end_type="winner",
        needs_review=needs_review,
    )
    return MatchRecord(
        date="2026-08-06",
        opponent="Alex",
        result="W",
        sets=[SetRecord(set_number=1, games_won=6, games_lost=4, points=[point])],
    )


def test_unresolved_flags_reports_pending_points():
    flags = unresolved_flags(_sample_record(needs_review=True))
    assert len(flags) == 1
    assert "point 1" in flags[0]


def test_unresolved_flags_empty_once_confirmed():
    assert unresolved_flags(_sample_record(needs_review=False)) == []


def test_json_round_trip(tmp_path: Path):
    record = _sample_record(needs_review=False)
    path = save_pending(record, tmp_path)
    assert load_pending(path) == record


def test_unresolved_flags_reports_every_flagged_point_across_multiple_sets():
    flagged_a = PointRecord(1, 1, True, True, "winner", needs_review=True)
    clean = PointRecord(1, 2, True, True, "ace", needs_review=False)
    flagged_b = PointRecord(2, 1, False, False, "unforced_error", needs_review=True)
    record = MatchRecord(
        date="2026-08-06",
        opponent="Alex",
        result="W",
        sets=[
            SetRecord(set_number=1, games_won=6, games_lost=4, points=[flagged_a, clean]),
            SetRecord(set_number=2, games_won=6, games_lost=3, points=[flagged_b]),
        ],
    )

    flags = unresolved_flags(record)

    assert len(flags) == 2
    assert any("set 1" in f and "point 1" in f for f in flags)
    assert any("set 2" in f and "point 1" in f for f in flags)


def test_unresolved_flags_includes_the_ai_suggestion_when_present():
    point = PointRecord(
        game_number=1,
        point_number=1,
        is_serving=True,
        point_won=False,
        point_end_type="unforced_error",
        needs_review=True,
        ai_suggested_point_end_type="forced_error",
        ai_suggestion_reasoning="Wide angle return left no time to recover.",
    )
    record = MatchRecord(
        date="2026-08-06",
        opponent="Alex",
        result="W",
        sets=[SetRecord(set_number=1, games_won=6, games_lost=4, points=[point])],
    )

    flags = unresolved_flags(record)

    assert len(flags) == 1
    assert "Claude suggests 'forced_error'" in flags[0]
    assert "Wide angle return" in flags[0]


def test_unresolved_flags_omits_suggestion_text_when_none_was_generated():
    flags = unresolved_flags(_sample_record(needs_review=True))

    assert "Claude suggests" not in flags[0]


def test_save_pending_sanitizes_filesystem_unsafe_characters_in_opponent_name(tmp_path: Path):
    record = _sample_record(needs_review=False)
    record.opponent = 'Team A/B: "The Rematch"?'

    path = save_pending(record, tmp_path)

    assert path.exists()
    assert path.parent == tmp_path
    for unsafe_char in '<>:"/\\|?*':
        assert unsafe_char not in path.name
    assert load_pending(path).opponent == record.opponent


def test_save_pending_falls_back_to_a_placeholder_for_an_all_unsafe_opponent_name(tmp_path: Path):
    record = _sample_record(needs_review=False)
    record.opponent = "///"

    path = save_pending(record, tmp_path)

    assert path.exists()
    assert "unknown" in path.name


def test_save_pending_twice_overwrites_the_same_file_rather_than_duplicating(tmp_path: Path):
    record = _sample_record(needs_review=False)
    first_path = save_pending(record, tmp_path)

    record.pros = "Updated after re-review"
    second_path = save_pending(record, tmp_path)

    assert first_path == second_path
    assert list(tmp_path.glob("*.json")) == [first_path]
    assert load_pending(second_path).pros == "Updated after re-review"


def test_find_pending_path_locates_a_previously_saved_record(tmp_path: Path):
    record = _sample_record(needs_review=False)
    saved_path = save_pending(record, tmp_path)

    found = find_pending_path(record.date, record.opponent, tmp_path)

    assert found == saved_path


def test_find_pending_path_returns_none_when_nothing_was_ever_staged(tmp_path: Path):
    assert find_pending_path("2026-08-06", "Alex", tmp_path) is None


def test_confirm_point_sets_fields_and_clears_needs_review():
    record = _sample_record(needs_review=True)

    confirm_point(
        record,
        set_number=1,
        game_number=1,
        point_number=1,
        point_end_type="ace",
        point_won=True,
        net_approach=True,
    )

    point = record.sets[0].points[0]
    assert point.point_end_type == "ace"
    assert point.point_won is True
    assert point.net_approach is True
    assert point.needs_review is False


def test_confirm_point_rejects_an_unknown_point_end_type():
    record = _sample_record(needs_review=True)

    with pytest.raises(ConfirmationError, match="not a valid point_end_type"):
        confirm_point(
            record,
            set_number=1,
            game_number=1,
            point_number=1,
            point_end_type="let",
            point_won=True,
            net_approach=False,
        )


def test_confirm_point_rejects_a_winning_end_type_with_point_won_false():
    record = _sample_record(needs_review=True)

    with pytest.raises(ConfirmationError, match="requires point_won=true"):
        confirm_point(
            record,
            set_number=1,
            game_number=1,
            point_number=1,
            point_end_type="ace",
            point_won=False,
            net_approach=False,
        )


def test_confirm_point_rejects_a_losing_end_type_with_point_won_true():
    record = _sample_record(needs_review=True)

    with pytest.raises(ConfirmationError, match="requires point_won=false"):
        confirm_point(
            record,
            set_number=1,
            game_number=1,
            point_number=1,
            point_end_type="double_fault",
            point_won=True,
            net_approach=False,
        )


def test_confirm_point_raises_when_no_point_matches():
    record = _sample_record(needs_review=True)

    with pytest.raises(ConfirmationError, match="no point at set 2 game 1 point 1"):
        confirm_point(
            record,
            set_number=2,
            game_number=1,
            point_number=1,
            point_end_type="ace",
            point_won=True,
            net_approach=False,
        )


# ---------------------------------------------------------------------------
# Staged-filename collisions
# ---------------------------------------------------------------------------


def _match(**overrides) -> MatchRecord:
    base = dict(date="2026-11-14", opponent="Alex", result="W")
    base.update(overrides)
    return MatchRecord(**base)


def test_two_different_matches_same_day_same_opponent_both_survive(tmp_path):
    """Used to collapse into one file, silently destroying the first."""
    first = save_pending(_match(notes="morning match"), tmp_path)
    second = save_pending(_match(result="L", notes="evening match"), tmp_path)

    assert first.name == "2026-11-14_Alex.json"
    assert second.name == "2026-11-14_Alex_2.json"
    assert load_pending(first).notes == "morning match"
    assert load_pending(second).notes == "evening match"


def test_a_third_match_keeps_counting(tmp_path):
    save_pending(_match(), tmp_path)
    save_pending(_match(), tmp_path)

    assert save_pending(_match(), tmp_path).name == "2026-11-14_Alex_3.json"


def test_updating_a_record_rewrites_its_own_file(tmp_path):
    """The seven update paths (suggestions, footage verdicts, confirmations,
    archived sources) must keep overwriting their own file, not spawn one."""
    record = _match()
    first = save_pending(record, tmp_path)

    record.notes = "updated in place"
    again = save_pending(record, tmp_path)

    assert again == first
    assert list(tmp_path.glob("*.json")) == [first]
    assert load_pending(first).notes == "updated in place"


def test_a_suffixed_record_keeps_its_own_name_when_updated(tmp_path):
    """The dangerous case: a suffixed record must not derive the unsuffixed
    name on its next save and overwrite the other match."""
    first = save_pending(_match(notes="first"), tmp_path)
    second_record = _match(notes="second")
    second = save_pending(second_record, tmp_path)

    second_record.notes = "second, edited"
    save_pending(second_record, tmp_path)

    assert second.name == "2026-11-14_Alex_2.json"
    assert load_pending(first).notes == "first"
    assert load_pending(second).notes == "second, edited"


def test_a_record_staged_before_this_change_adopts_its_file(tmp_path):
    """Existing pending files have no pending_name; loading one must claim
    the file it came from rather than allocating a suffixed copy."""
    legacy = tmp_path / "2026-11-14_Alex.json"
    legacy.write_text(
        json.dumps(MatchRecord(date="2026-11-14", opponent="Alex", result="W").to_dict()),
        encoding="utf-8",
    )

    record = load_pending(legacy)
    record.notes = "edited after upgrade"
    saved = save_pending(record, tmp_path)

    assert saved == legacy
    assert list(tmp_path.glob("*.json")) == [legacy]


def test_a_point_with_no_winner_is_unresolved_whatever_its_flag_says():
    from swingvision_import.review import retally_sets

    record = _sample_record(needs_review=False)
    point = record.sets[0].points[0]
    point.point_won = None
    point.point_end_type = None
    assert unresolved_flags(record) == [
        "set 1 game 1 point 1: who won is not known - a person has to choose"
    ]
    point.point_won = True  # half filled in is still not known
    assert len(unresolved_flags(record)) == 1
    # A SwingVision import has no tracked score block: its sets are left alone.
    untouched = _sample_record(needs_review=False)
    assert retally_sets(untouched).sets[0].games_won == 6


def test_a_tracked_matchs_sets_are_counted_by_the_one_game_rule():
    """No majority and no last-point rule: a game its points do not finish
    counts for nobody (the games gate makes the reviewer decide it first)."""
    from swingvision_import.review import retally_sets

    def game(number, first, *won):
        return [
            PointRecord(
                number, n, True, w, "winner" if w else "unforced_error",
                source_point_number=first + n,
            )
            for n, w in enumerate(won, start=1)
        ]

    points = game(1, 0, True, True, True, True) + game(2, 10, True, False, True)
    record = MatchRecord(
        date="2026-08-06", opponent="Alex", result="W", sets=[SetRecord(1, 5, 0, points=points)]
    )
    record.tracking = {"score": {"sets": [{"source": "known_winners"}]}}
    retally_sets(record)
    assert (record.sets[0].games_won, record.sets[0].games_lost) == (1, 0)


# --- Windows replace race (R5-S4) -----------------------------------------


def _race(write, read, saves: int = 200, readers: int = 2) -> dict[str, int]:
    """Saves `saves` times while `readers` threads keep reading the file.

    Readers pause 1 ms between reads, like a fast poller: they keep the
    file open often enough to collide with the saves (on Windows a replace
    is refused while any reader has the file open) without starving the
    writer completely.
    """
    import threading
    import time

    stop = threading.Event()
    counts = {"write_errors": 0, "read_errors": 0, "reads": 0}
    guard = threading.Lock()

    def reader() -> None:
        while not stop.is_set():
            try:
                ok = read()
            except Exception:  # every failure counts
                ok = False
            with guard:
                counts["reads"] += 1
                counts["read_errors"] += 0 if ok else 1
            time.sleep(0.001)

    threads = [threading.Thread(target=reader) for _ in range(readers)]
    for thread in threads:
        thread.start()
    try:
        for _ in range(saves):
            try:
                write()
            except OSError:
                counts["write_errors"] += 1
    finally:
        stop.set()
        for thread in threads:
            thread.join()
    return counts


def test_saves_and_reads_survive_concurrent_readers(tmp_path: Path):
    record = _sample_record(needs_review=True)
    path = save_pending(record, tmp_path)

    counts = _race(
        lambda: save_pending(record, tmp_path), lambda: load_pending(path) == record
    )

    assert counts["reads"] > 0
    assert counts["write_errors"] == 0
    assert counts["read_errors"] == 0
    assert load_pending(path) == record


def test_retry_while_busy_retries_until_the_file_is_free(monkeypatch):
    from swingvision_import import review

    monkeypatch.setattr(review.time, "sleep", lambda seconds: None)
    calls = []

    def flaky() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError(32, "The process cannot access the file")
        return "done"

    assert review.retry_while_busy(flaky) == "done"
    assert len(calls) == 3


def test_retry_while_busy_gives_up_after_its_attempts(monkeypatch):
    from swingvision_import import review

    waits = []
    monkeypatch.setattr(review.time, "sleep", waits.append)

    def busy() -> None:
        raise PermissionError(5, "Access is denied")

    with pytest.raises(PermissionError):
        review.retry_while_busy(busy)
    assert len(waits) == review.BUSY_ATTEMPTS - 1
    assert max(waits) == review.BUSY_MAX_WAIT_SECONDS
    assert sum(waits) < 3  # bounded: a stuck file fails in seconds, not forever


def test_a_save_that_stays_busy_raises_and_leaves_no_temporary(tmp_path: Path, monkeypatch):
    from swingvision_import import review

    record = _sample_record(needs_review=False)
    path = save_pending(record, tmp_path)
    monkeypatch.setattr(review.time, "sleep", lambda seconds: None)

    def busy(source, target) -> None:
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(review.os, "replace", busy)
    with pytest.raises(PermissionError):
        save_pending(record, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


# --- The rest of review.py, so this file alone covers the module ----------


def test_an_unreadable_file_under_the_name_is_taken_rather_than_orphaned(tmp_path: Path):
    (tmp_path / "2026-11-14_Alex.json").write_text("{not json", encoding="utf-8")
    assert save_pending(_match(), tmp_path).name == "2026-11-14_Alex.json"


def test_restaging_the_same_exports_lands_on_the_same_file(tmp_path: Path):
    first = save_pending(_match(source_file="data/uploads/a.xlsx"), tmp_path)
    again = save_pending(_match(source_file="elsewhere/a.xlsx"), tmp_path)
    assert again == first


def test_valid_json_that_is_not_a_staged_match_is_a_value_error(tmp_path: Path):
    path = tmp_path / "job.json"
    path.write_text(json.dumps(["not", "a", "match"]), encoding="utf-8")
    with pytest.raises(ValueError, match="not a staged match"):
        load_pending(path)


def test_pending_lock_is_one_lock_per_file(tmp_path: Path):
    from swingvision_import.review import pending_lock, point_key

    assert pending_lock(tmp_path / "a.json") is pending_lock(tmp_path / "." / "a.json")
    assert pending_lock(tmp_path / "a.json") is not pending_lock(tmp_path / "b.json")
    point = _sample_record(needs_review=True).sets[0].points[0]
    assert point_key(1, point) == (1, 1, 1)


def test_review_progress_names_what_restaging_would_lose():
    from swingvision_import.review import review_progress

    assert review_progress(_sample_record(needs_review=True)) is None
    loaded = _sample_record(needs_review=True)
    loaded.loaded_match_id = 7
    assert "match 7" in review_progress(loaded)
    cleared = _sample_record(needs_review=False)
    cleared.sets[0].points[0].source_point_number = 12
    assert "1 point(s) reviewed" in review_progress(cleared)
    confirmed = _sample_record(needs_review=True)
    confirmed.sets[0].points[0].confirmed_by = "human"
    assert "1 point(s) reviewed" in review_progress(confirmed)


def test_loaded_records_are_found_and_claimed(tmp_path: Path):
    from swingvision_import.review import claimed_match_ids, find_loaded_pending

    assert find_loaded_pending(1, tmp_path / "missing") is None
    loaded = _match(loaded_match_id=3)
    save_pending(loaded, tmp_path)
    save_pending(_match(result="L"), tmp_path)
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")

    assert find_loaded_pending(3, tmp_path).loaded_match_id == 3
    assert find_loaded_pending(4, tmp_path) is None
    assert claimed_match_ids(tmp_path) == {3}
    assert claimed_match_ids(tmp_path, excluding=loaded.pending_name) == set()


def test_confirm_point_refuses_non_boolean_flags_and_skips_other_points():
    record = _sample_record(needs_review=True)
    record.sets[0].points.insert(0, PointRecord(1, 2, True, True, "winner", needs_review=True))
    with pytest.raises(ConfirmationError, match="true or false"):
        confirm_point(record, set_number=1, game_number=1, point_number=1,
                      point_end_type="winner", point_won="yes", net_approach=False)
    confirm_point(record, set_number=1, game_number=1, point_number=1,
                  point_end_type="winner", point_won=True, net_approach=False)
    assert [p.needs_review for p in record.sets[0].points] == [True, False]


def test_check_outcome_refuses_endings_from_the_wrong_side_of_the_serve():
    from swingvision_import.review import check_outcome

    serving = PointRecord(1, 1, True, True, "winner")
    receiving = PointRecord(1, 2, False, True, "winner")
    with pytest.raises(ConfirmationError, match="not a valid"):
        check_outcome(serving, "smash", True)
    with pytest.raises(ConfirmationError, match="server's ending"):
        check_outcome(receiving, "ace", True)
    with pytest.raises(ConfirmationError, match="receiver's ending"):
        check_outcome(serving, "return_winner", True)


def test_apply_outcome_keeps_the_serve_facts_in_step():
    from swingvision_import.review import apply_outcome

    double = PointRecord(1, 1, True, True, "winner", first_serve_in=True)
    apply_outcome(double, "double_fault", False, False)
    assert (double.first_serve_in, double.second_serve_in) == (False, False)
    second = PointRecord(1, 2, True, True, "winner", first_serve_in=False)
    apply_outcome(second, "winner", True, False)
    assert second.second_serve_in is True
    first = PointRecord(1, 3, True, True, "winner", first_serve_in=True, second_serve_in=True)
    apply_outcome(first, "winner", True, False)
    assert first.second_serve_in is None


def _large_tracked_record() -> MatchRecord:
    """A record shaped like a tracked match: nested tracking dicts on match and points."""
    points = [
        PointRecord(
            game_number=1,
            point_number=n,
            is_serving=n % 2 == 0,
            point_won=None,
            point_end_type=None,
            needs_review=True,
            tracking={"shots": [{"t": n + k / 10, "xy": (k, n)} for k in range(5)]},
        )
        for n in range(1, 4)
    ]
    return MatchRecord(
        date="2026-08-21",
        opponent="Opponent",
        result="W",
        sets=[SetRecord(set_number=1, games_won=7, games_lost=6, points=points)],
        tracking={"score": {"sets": [{"games_won": 7, "source": "entered"}]}, "pair": (1, 2)},
    )


def test_save_pending_writes_exactly_what_to_dict_would(tmp_path):
    record = _large_tracked_record()
    path = save_pending(record, tmp_path)
    assert path.read_text(encoding="utf-8") == json.dumps(record.to_dict(), indent=2)
    assert load_pending(path) == MatchRecord.from_dict(json.loads(json.dumps(record.to_dict())))


def test_save_pending_does_not_deep_copy_the_record(tmp_path, monkeypatch):
    # dataclasses.asdict deep-copies every nested tracking dict: on the real
    # tracked match (5.8 MB staged) that copy was 1.2 s of each 2.2 s
    # confirmation. Saving serializes the fields in place instead.
    def copying(self):
        raise AssertionError("save_pending should not deep-copy the record")

    monkeypatch.setattr(MatchRecord, "to_dict", copying)
    path = save_pending(_large_tracked_record(), tmp_path)
    assert json.loads(path.read_text(encoding="utf-8"))["tracking"]["pair"] == [1, 2]


def test_save_pending_still_refuses_a_value_json_cannot_hold(tmp_path):
    record = _large_tracked_record()
    record.tracking = {"bad": {1, 2}}
    with pytest.raises(TypeError, match="set"):
        save_pending(record, tmp_path)
    assert not list(tmp_path.iterdir())  # nothing half-written is left behind


# --- A tracking job reserves the name its match will stage as ----------------


def _job(pending_dir: Path, json_filename: str, video: object = "match.mp4") -> Path:
    """Writes a web app tracking job record, as webapp.tracking_jobs does."""
    from swingvision_import.review import TRACKING_WORK_DIR

    work = pending_dir / TRACKING_WORK_DIR
    work.mkdir(parents=True, exist_ok=True)
    path = work / f"{Path(json_filename).stem}.job.json"
    path.write_text(json.dumps({"json_filename": json_filename, "video": video}), "utf-8")
    return path


def _probe(source: str) -> MatchRecord:
    return MatchRecord(date="2026-11-14", opponent="Alex", result="W", source_file=source)


def test_an_import_skips_a_name_a_tracking_job_holds(tmp_path):
    from swingvision_import.review import allocate_pending_name

    _job(tmp_path, "2026-11-14_Alex.json")
    assert allocate_pending_name(_probe("C:/x/export.xlsx"), tmp_path) == "2026-11-14_Alex_2.json"
    path = save_pending(_probe("C:/x/export.xlsx"), tmp_path)
    assert path.name == "2026-11-14_Alex_2.json"


def test_the_jobs_own_video_lands_on_the_name_it_reserved(tmp_path):
    """The tracker allocates its name only when it stages; it must land on
    its job's name even if another video's job (registered later, under the
    next suffix) staged first."""
    from swingvision_import.review import allocate_pending_name

    _job(tmp_path, "2026-11-14_Alex.json", "morning.mp4")
    _job(tmp_path, "2026-11-14_Alex_2.json", "evening.mp4")
    assert allocate_pending_name(_probe("D:/m/evening.mp4"), tmp_path) == "2026-11-14_Alex_2.json"
    assert allocate_pending_name(_probe("D:/m/morning.mp4"), tmp_path) == "2026-11-14_Alex.json"
    # A third video, and an export, both go past every reserved name.
    assert allocate_pending_name(_probe("D:/m/night.mp4"), tmp_path) == "2026-11-14_Alex_3.json"
    assert allocate_pending_name(_probe("C:/x/e.xlsx"), tmp_path) == "2026-11-14_Alex_3.json"


def test_a_staged_name_is_decided_by_its_file_not_its_job(tmp_path):
    """Once the tracker has staged, the staged file's own sources decide, as
    for any staged match; the job record left behind changes nothing."""
    from swingvision_import.review import allocate_pending_name

    _job(tmp_path, "2026-11-14_Alex.json", "morning.mp4")
    save_pending(_probe("D:/m/morning.mp4"), tmp_path)
    assert allocate_pending_name(_probe("D:/m/morning.mp4"), tmp_path) == "2026-11-14_Alex.json"
    assert allocate_pending_name(_probe("C:/x/e.xlsx"), tmp_path) == "2026-11-14_Alex_2.json"


def test_a_dismissed_job_releases_its_name(tmp_path):
    from swingvision_import.review import allocate_pending_name

    _job(tmp_path, "2026-11-14_Alex.json").unlink()
    assert allocate_pending_name(_probe("C:/x/export.xlsx"), tmp_path) == "2026-11-14_Alex.json"


@pytest.mark.parametrize("content", ["{ not json", "[1, 2]", '{"video": ""}', '{"video": 3}'])
def test_a_job_record_that_names_no_video_reserves_nothing(tmp_path, content):
    """Taken rather than orphaned, as an unreadable staged file is."""
    from swingvision_import.review import allocate_pending_name

    _job(tmp_path, "2026-11-14_Alex.json").write_text(content, "utf-8")
    assert allocate_pending_name(_probe("C:/x/export.xlsx"), tmp_path) == "2026-11-14_Alex.json"


def _same_day(pending: Path, loaded: list[int | None]) -> list[Path]:
    from swingvision_import.review import save_pending as save

    paths = []
    for n, match_id in enumerate(loaded):
        record = MatchRecord(
            date="2026-09-01",
            opponent="Sam",
            result="W",
            sets=[SetRecord(1, 6, 0, [PointRecord(1, 1, True, True, "ace")])],
            source_file=f"part{n}.xlsx",
        )
        record.loaded_match_id = match_id
        paths.append(save(record, pending))
    return paths


def test_the_staged_file_of_a_match_is_found_by_its_id_not_its_date(tmp_path: Path):
    """Two matches against one opponent on one day: each row has its own file."""
    from swingvision_import.review import pending_path_for_match

    first, second = _same_day(tmp_path, [1, 2])
    assert first != second

    assert pending_path_for_match(1, "2026-09-01", "Sam", tmp_path) == first
    assert pending_path_for_match(2, "2026-09-01", "Sam", tmp_path) == second
    # A row no staged file claims is not given another match's file.
    assert pending_path_for_match(3, "2026-09-01", "Sam", tmp_path) is None


def test_a_file_staged_before_loaded_match_id_is_still_found_by_name(tmp_path: Path):
    from swingvision_import.review import pending_path_for_match

    (legacy,) = _same_day(tmp_path, [None])

    assert pending_path_for_match(5, "2026-09-01", "Sam", tmp_path) == legacy
    assert pending_path_for_match(5, "2026-09-02", "Sam", tmp_path) is None


def test_an_unreadable_staged_file_is_still_found_by_name(tmp_path: Path):
    from swingvision_import.review import pending_path_for_match

    broken = tmp_path / "2026-09-01_Sam.json"
    broken.write_text("{not json", encoding="utf-8")

    assert pending_path_for_match(1, "2026-09-01", "Sam", tmp_path) == broken


def test_finding_a_matchs_staged_file_does_not_reparse_unchanged_files(tmp_path, monkeypatch):
    """S20: the shot map asks once per match; each unchanged staged file is
    parsed once, not once per question."""
    from swingvision_import import review as review_module
    from swingvision_import.records import MatchRecord as Record

    pending = tmp_path / "pending"
    for i in range(3):
        record = Record(date=f"2026-08-0{i + 1}", opponent="Alex", result="W", sets=[])
        record.loaded_match_id = i + 1
        review_module.save_pending(record, pending)
    parsed = []
    real = review_module.load_pending
    monkeypatch.setattr(review_module, "load_pending", lambda p: parsed.append(p) or real(p))

    for match_id in (1, 2, 3, 1, 2, 3):
        assert review_module.pending_path_for_match(match_id, "x", "y", pending) is not None
    first = len(parsed)
    assert review_module.find_loaded_pending(2, pending).loaded_match_id == 2
    assert review_module.claimed_match_ids(pending) == {1, 2, 3}

    assert first <= 3
    assert len(parsed) <= 4  # the one record find_loaded_pending returns


def test_a_staged_file_changed_on_disk_is_read_again(tmp_path):
    from swingvision_import import review as review_module
    from swingvision_import.records import MatchRecord as Record

    pending = tmp_path / "pending"
    record = Record(date="2026-08-01", opponent="Alex", result="W", sets=[])
    path = review_module.save_pending(record, pending)
    assert review_module.pending_path_for_match(7, "2026-08-01", "Alex", pending) == path

    record.loaded_match_id = 9
    review_module.save_pending(record, pending)

    assert review_module.pending_path_for_match(7, "2026-08-01", "Alex", pending) is None
    assert review_module.pending_path_for_match(9, "2026-08-01", "Alex", pending) == path


def test_a_staged_file_that_vanishes_mid_scan_is_skipped(tmp_path, monkeypatch):
    from swingvision_import import review as review_module
    from swingvision_import.records import MatchRecord as Record

    pending = tmp_path / "pending"
    record = Record(date="2026-08-01", opponent="Alex", result="W", sets=[])
    record.loaded_match_id = 4
    gone = review_module.save_pending(record, pending)
    real_stat = Path.stat

    def stat(self, *args, **kwargs):
        if self == gone:
            raise FileNotFoundError(self)
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    assert review_module.claimed_match_ids(pending) == set()


def test_a_loaded_record_that_cannot_be_read_back_is_none(tmp_path, monkeypatch):
    from swingvision_import import review as review_module
    from swingvision_import.records import MatchRecord as Record

    pending = tmp_path / "pending"
    record = Record(date="2026-08-01", opponent="Alex", result="W", sets=[])
    record.loaded_match_id = 5
    review_module.save_pending(record, pending)
    assert review_module.claimed_match_ids(pending) == {5}  # remembered

    def broken(path):
        raise ValueError("changed under us")

    monkeypatch.setattr(review_module, "load_pending", broken)
    assert review_module.find_loaded_pending(5, pending) is None
