"""The "Games & sets" review step (games_review.py) - owner decision C1, 2026-11-27."""

from __future__ import annotations

from pathlib import Path

import pytest

from stats.scoring import DECIDED_LOST_NOTE, DECIDED_WON_NOTE
from swingvision_import import games_review as gr
from swingvision_import import review
from swingvision_import.db import get_connection
from swingvision_import.load import UnresolvedGamesError, finalize_and_load
from swingvision_import.raw import RawShotRow
from swingvision_import.reconstruct import ReconstructedPoint, assign_boundaries_by_server
from swingvision_import.records import MatchRecord, PointRecord, SetRecord
from swingvision_import.review import load_pending, retally_sets, save_pending
from tracking.rules import parse_score

_SCHEMA = Path("data/schema.sql")


def _game(host_serves: bool, wins: list[bool]) -> list[tuple[bool, bool]]:
    return [(host_serves, won) for won in wins]


def _record(games: list[list[tuple[bool, bool]]], target=None, reviewed=True) -> MatchRecord:
    """A reconstruction whose games are bounded by server changes."""
    points = []
    number = 0
    for game in games:
        for serving, won in game:
            number += 1
            points.append(ReconstructedPoint(number, serving, won, True, None, "winner", False))
    sets = assign_boundaries_by_server(points)
    for set_record in sets:
        for point in set_record.points:
            point.needs_review = not reviewed
            point.point_end_type = "winner" if point.point_won else "unforced_error"
    record = MatchRecord(
        date="2026-01-01",
        opponent="X",
        result="W",
        sets=sets,
        games_review=gr.new_block(target),
    )
    return gr.rebuild(record)


HOLD = [True] * 4
LOSE = [False] * 4


def _six_two() -> list:
    """Eight games, served alternately, the host winning six of them."""
    games = []
    for index in range(8):
        host_serves = index % 2 == 0
        games.append(_game(host_serves, HOLD if index not in (1, 3) else LOSE))
    return games


def test_applies_to_a_reconstruction_and_a_tracked_match_not_a_direct_parse():
    record = _record([_game(True, HOLD)])
    assert gr.applies(record) and not gr.is_tracked(record)
    record.tracking = {"source": "tracker"}
    assert gr.applies(record) and gr.is_tracked(record)
    plain = MatchRecord(date="d", opponent="o", result="W", sets=[SetRecord(1, 0, 0, False, [])])
    assert not gr.applies(plain)
    assert gr.unresolved(plain) == []
    assert gr.summary_notes(plain) == []
    assert gr.payload(plain)["applies"] is False
    assert gr.rebuild(plain) is plain
    with pytest.raises(
        gr.GamesReviewError, match="Shots import or a tracked match"
    ):
        gr.apply_action(plain, {"action": "undo", "decision": 1})


def test_target_prefers_an_entered_score_over_the_sets_sheet():
    sheet = [(7, 6), (6, 2)]
    assert gr.build_target(sheet)["source"] == "sets_sheet"
    entered = gr.build_target(sheet, parse_score("6-4"))
    assert entered == {
        "source": "entered",
        "sets": [{"set_number": 1, "games_won": 6, "games_lost": 4}],
    }
    assert gr.build_target(None) is None and gr.build_target([]) is None


def test_a_clean_set_has_nothing_to_resolve_and_rebuilds_its_row():
    record = _record(_six_two(), gr.build_target([(6, 2)]))
    view = gr.view(record)
    assert [g.winner for g in view.games].count(gr.HOST) == 6
    assert view.discrepancies == []
    assert gr.unresolved(record) == []
    retally_sets(record)
    assert [(s.set_number, s.games_won, s.games_lost) for s in record.sets] == [(1, 6, 2)]


def test_an_unfinished_game_is_listed_and_blocks_finalize(tmp_path):
    games = _six_two()
    games[2] = _game(True, [True, True, False])  # three points: no game
    record = _record(games, gr.build_target([(6, 2)]))
    items = gr.view(record).discrepancies
    assert [i["kind"] for i in items] == [gr.UNFINISHED_GAME]
    assert "Set 1 game 3" in items[0]["message"] and "3 points" in items[0]["message"]
    # Exactly one way to make 6-2: the open game is the host's - offered only.
    assert items[0]["suggestion"]["winner"] == gr.HOST
    assert "a count from the score, not a sighting" in items[0]["suggestion"]["reason"]
    connection = get_connection(tmp_path / "db.sqlite", _SCHEMA)
    with pytest.raises(UnresolvedGamesError, match="Games & sets"):
        finalize_and_load(connection, record)
    assert connection.execute("SELECT COUNT(*) FROM match").fetchone() == (0,)

    entry = gr.apply_action(
        record, {"action": "game_won", "point": 10, "winner": "host", "via": "suggestion"}
    )
    assert entry["by"] == "human" and entry["via"] == "suggestion" and entry["at"]
    assert "accepting the suggestion" in entry["what"]
    assert gr.unresolved(record) == []
    match_id = finalize_and_load(connection, record)
    row = connection.execute(
        'SELECT games_won, games_lost FROM "set" WHERE match_id = ?', (match_id,)
    ).fetchone()
    assert row == (6, 2)


def test_a_one_point_last_game_says_1_point_not_1_points():
    games = _six_two()
    games.append(_game(True, [True]))  # a lone point after the set's last game
    record = _record(games, gr.build_target([(6, 2)]))
    messages = [i["message"] for i in gr.view(record).discrepancies]
    lone = [m for m in messages if "(point 33, 1 point)" in m]
    assert len(lone) == 1
    assert "1 points" not in lone[0]
    assert "last game recorded" in lone[0]
    # A multi-point game keeps the plural.
    games = _six_two()
    games[2] = _game(True, [True, True, False])
    many = gr.view(_record(games, gr.build_target([(6, 2)]))).discrepancies[0]["message"]
    assert "3 points)" in many


def test_two_open_games_shared_between_players_get_no_suggestion():
    games = _six_two()
    games[0] = _game(True, [True, True])
    games[1] = _game(False, [False, False])
    record = _record(games, gr.build_target([(6, 2)]))
    items = gr.view(record).discrepancies
    assert [i["kind"] for i in items] == [gr.UNFINISHED_GAME, gr.UNFINISHED_GAME]
    assert all(i["suggestion"] is None for i in items)
    # Both open games forced to one player: then it is offered.
    forced = _record(games, gr.build_target([(5, 3)]))
    hints = [i["suggestion"] for i in gr.view(forced).discrepancies]
    assert [h["winner"] for h in hints] == [gr.GUEST, gr.GUEST]
    assert "all 2 open games" in hints[0]["reason"]
    # A score that cannot be reached by any sharing: nothing offered.
    beyond = _record(games, gr.build_target([(4, 4)]))
    assert all(i["suggestion"] is None for i in gr.view(beyond).discrepancies)


def test_a_point_with_no_winner_leaves_its_game_open():
    record = _record(_six_two(), gr.build_target([(6, 2)]))
    record.sets[0].points[0].point_won = None
    item = gr.view(record).discrepancies[0]
    assert "1 of its points has no winner yet" in item["message"]


def test_two_points_with_no_winner_take_the_plural_verb():
    record = _record(_six_two(), gr.build_target([(6, 2)]))
    record.sets[0].points[0].point_won = None
    record.sets[0].points[1].point_won = None
    item = gr.view(record).discrepancies[0]
    assert "2 of its points have no winner yet" in item["message"]


def test_a_game_served_by_both_players_is_listed():
    games = _six_two()
    record = _record(games, gr.build_target([(6, 2)]))
    record.sets[0].points[1].is_serving = False  # one stray server inside game 1
    kinds = [i["kind"] for i in gr.view(record).discrepancies]
    assert kinds == [gr.MIXED_SERVER]
    # Saying who won the game settles it.
    gr.apply_action(record, {"action": "game_won", "point": 2, "winner": "host"})
    assert gr.unresolved(record) == []


def test_split_merge_and_not_played_reshape_the_games():
    games = _six_two()
    games[0] = _game(True, [True, True, True, True, True])  # a stray fifth point
    record = _record(games, gr.build_target([(6, 2)]))
    assert gr.view(record).discrepancies[0]["kind"] == gr.UNFINISHED_GAME
    gr.apply_action(record, {"action": "not_played", "point": 5})
    assert gr.view(record).not_played == [5]
    assert gr.unresolved(record) == []
    retally_sets(record)
    assert 5 not in {p.source_point_number for p in record.sets[0].points}

    record = _record(_six_two(), gr.build_target([(6, 2)]))
    gr.apply_action(record, {"action": "split", "before": 3})
    view = gr.view(record)
    assert len(view.games) == 9 and len(view.sets) == 2  # one game past the score
    kinds = [i["kind"] for i in view.discrepancies]
    assert gr.EXTRA_GAMES in kinds and gr.UNFINISHED_GAME in kinds
    entry = gr.apply_action(record, {"action": "merge", "before": 3})
    assert len(gr.view(record).games) == 8
    assert "merged" in entry["what"]


def test_undo_restores_and_the_audit_keeps_everything():
    record = _record(_six_two(), gr.build_target([(6, 2)]))
    first = gr.apply_action(record, {"action": "not_played", "point": 1})
    assert gr.view(record).not_played == [1]
    undo = gr.apply_action(record, {"action": "undo", "decision": first["id"]})
    assert gr.view(record).not_played == []
    assert undo["what"].startswith("Undid: Point 1 marked as not played")
    block = record.games_review
    assert [e["id"] for e in block["audit"]] == [1, 2] and block["decisions"] == []
    with pytest.raises(gr.GamesReviewError, match="No active decision"):
        gr.apply_action(record, {"action": "undo", "decision": first["id"]})


def test_a_newer_decision_on_a_game_replaces_the_older():
    games = _six_two()
    games[2] = _game(True, [True, True, False])
    record = _record(games, gr.build_target([(6, 2)]))
    gr.apply_action(record, {"action": "game_won", "point": 9, "winner": "guest"})
    gr.apply_action(record, {"action": "game_won", "point": 10, "winner": "host"})
    assert [d["winner"] for d in record.games_review["decisions"]] == ["host"]


def test_set_score_disagreement_and_accepting_a_set():
    record = _record(_six_two(), gr.build_target([(5, 3)]))
    items = gr.view(record).discrepancies
    assert [i["kind"] for i in items] == [gr.SET_SCORE]
    assert "counts 6-2" in items[0]["message"] and "5-3" in items[0]["message"]
    gr.apply_action(record, {"action": "accept_set", "set_number": 1, "use": "score"})
    gr.apply_action(record, {"action": "accept_set", "set_number": 1, "use": "counted"})
    assert [d["use"] for d in record.games_review["decisions"]] == ["counted"]
    assert gr.unresolved(record) == []
    retally_sets(record)
    assert (record.sets[0].games_won, record.sets[0].games_lost) == (6, 2)
    gr.apply_action(record, {"action": "accept_set", "set_number": 1, "use": "score"})
    retally_sets(record)
    assert (record.sets[0].games_won, record.sets[0].games_lost) == (5, 3)


def test_a_set_with_the_wrong_number_of_games_is_listed():
    record = _record(_six_two()[:7], gr.build_target([(6, 2)]))
    items = gr.view(record).discrepancies
    assert items[-1]["kind"] == gr.SET_SCORE
    assert "has 7 game(s)" in items[-1]["message"]


def test_without_a_target_sets_are_cut_by_the_rules():
    games = _six_two() + [_game(True, HOLD), _game(False, [True, True])]
    record = _record(games)
    view = gr.view(record)
    assert [len(s.games) for s in view.sets] == [8, 2]
    assert [i["kind"] for i in view.discrepancies] == [gr.UNFINISHED_GAME]
    assert "last game recorded" in view.discrepancies[0]["message"]
    # The last game may be left unfinished; no other game may.
    with pytest.raises(gr.GamesReviewError, match="Only the last game"):
        gr.apply_action(record, {"action": "game_won", "point": 1, "winner": "none"})
    gr.apply_action(record, {"action": "game_won", "point": 37, "winner": "none"})
    assert gr.unresolved(record) == []
    retally_sets(record)
    assert [(s.games_won, s.games_lost) for s in record.sets] == [(6, 2), (1, 0)]


def test_a_tiebreak_set_marks_its_thirteenth_game():
    games = []
    for index in range(12):
        games.append(_game(index % 2 == 0, HOLD if index % 2 == 0 else LOSE))
    games.append(
        [(True, True), (False, True), (False, True), (True, True), (True, True)]
        + [(False, True), (False, True)]
    )
    record = _record(games, gr.build_target([(7, 6)]))
    view = gr.view(record)
    assert view.games[-1].tiebreak and view.games[-1].winner == gr.HOST
    assert view.discrepancies == []
    retally_sets(record)
    assert record.sets[0].is_tiebreak_set


def test_invalid_actions_are_refused():
    record = _record(_six_two(), gr.build_target([(6, 2)]))
    cases = [
        ({"action": "fly"}, "action must be"),
        ({"action": "game_won", "point": 999, "winner": "host"}, "No played point"),
        ({"action": "game_won", "point": 1, "winner": "both"}, "winner must be"),
        ({"action": "game_won", "point": 1, "winner": "host", "via": "x"}, "via must be"),
        ({"action": "game_won", "point": "1", "winner": "host"}, "whole number"),
        ({"action": "game_won", "point": True, "winner": "host"}, "whole number"),
        ({"action": "not_played", "point": 999}, "No played point"),
        ({"action": "merge", "before": 999}, "No played point"),
        ({"action": "merge", "before": 1}, "does not begin a game after the first"),
        ({"action": "merge", "before": 2}, "does not begin a game after the first"),
        ({"action": "split", "before": 5}, "already begins a game"),
        ({"action": "accept_set", "set_number": 9, "use": "score"}, "No set 9"),
        ({"action": "accept_set", "set_number": 1, "use": "both"}, "use must be"),
    ]
    for action, message in cases:
        with pytest.raises(gr.GamesReviewError, match=message):
            gr.apply_action(record, action)
    with pytest.raises(gr.GamesReviewError, match="action must be"):
        gr.apply_action(record, "not a dict")
    bare = _record(_six_two())
    with pytest.raises(gr.GamesReviewError, match="no score to accept"):
        gr.apply_action(bare, {"action": "accept_set", "set_number": 1, "use": "score"})


def test_the_block_survives_a_save_and_load(tmp_path):
    record = _record(_six_two(), gr.build_target([(6, 2)]))
    gr.apply_action(record, {"action": "accept_set", "set_number": 1, "use": "counted"})
    path = save_pending(record, tmp_path)
    again = load_pending(path)
    assert again.games_review["decisions"][0]["use"] == "counted"
    assert gr.view(again).sets[0].accepted == "counted"


def test_summary_notes_name_the_games_and_what_does_not_add_up():
    games = _six_two()
    games[2] = _game(True, [True, True, False])
    record = _record(games, gr.build_target([(6, 2)], parse_score("6-2")))
    notes = gr.summary_notes(record)
    assert notes[0].startswith("Games come from changes of server: 8 game(s) in 1 set(s), 0")
    assert "against the score you entered (6-2)" in notes[0]
    assert notes[1].startswith("Unfinished games (1): Set 1 game 3")
    many = _record(
        [_game(i % 2 == 0, [True, True, False]) for i in range(14)], gr.build_target([(7, 7)])
    )
    assert "And 2 more." in gr.summary_notes(many)[1]
    sheet = _record(_six_two(), gr.build_target([(5, 3)]))
    assert "the Sets sheet (5-3)" in gr.summary_notes(sheet)[0]
    assert gr.summary_notes(sheet)[1].startswith("Set 1 counts 6-2")


def test_a_set_made_only_by_the_entered_score_is_not_counted_as_found():
    # A short recording: 7 games, all inside set 1, with "6-4, 6-3" entered.
    games = [_game(i % 2 == 0, HOLD if i % 2 == 0 else LOSE) for i in range(7)]
    record = _record(games, gr.build_target([], parse_score("6-4, 6-3")))
    assert [len(s.games) for s in gr.view(record).sets] == [7, 0]
    notes = gr.summary_notes(record)
    assert notes[0].startswith(
        "Games come from changes of server: 7 game(s) in 1 set(s) "
        "(the score you entered has 2), 0 served by both players."
    )
    assert (
        "7 of 7 games have a known finish: 4-3 against the score you entered (6-4, 6-3)."
        in notes[0]
    )
    assert "0-0" not in notes[0]
    # The empty set is still a discrepancy the reviewer has to see.
    assert any(n.startswith("Set 2 has 0 game(s)") for n in notes[1:])


def test_a_tally_from_unreviewed_winners_says_so_and_how_many_games_it_counts():
    """On the real 2026-08-21 export the step showed 3-2, 2-1 against an
    entered 7-6, 6-2 as if they were scores: 8 of 21 games had a known
    finish, all from guessed winners."""
    games = _six_two()
    games[2] = _game(True, [True, True, False])
    unreviewed = _record(games, gr.build_target([(6, 2)], parse_score("6-2")), reviewed=False)

    note = gr.summary_notes(unreviewed)[0]
    assert (
        "Set tallies so far, from unreviewed point winners - 7 of 8 games have a known "
        "finish: 5-2 against the score you entered (6-2)." in note
    )
    body = gr.payload(unreviewed)
    assert body["sets"][0]["known_games"] == 7
    assert body["sets"][0]["unreviewed_points"] == 31

    reviewed = _record(games, gr.build_target([(6, 2)], parse_score("6-2")))
    assert "Set tallies so far, 7 of 8 games have a known finish: 5-2" in (
        gr.summary_notes(reviewed)[0]
    )
    assert gr.payload(reviewed)["sets"][0]["unreviewed_points"] == 0


def test_payload_carries_points_keys_footage_times_and_audit():
    games = _six_two()
    games[2] = _game(True, [True, True, False])
    record = _record(games, gr.build_target([(6, 2)]))
    shots = {
        9: [
            RawShotRow(9, 1, "Me", "first_serve", "Serve", "In", 120.5, "near", "deuce"),
        ]
    }
    body = gr.payload(record, shots)
    assert body["applies"] and body["open"] == 1
    item = body["discrepancies"][0]
    game = item["details"][0]
    assert (game["first"], game["start_time"], game["part"], game["last"]) == (9, 120.5, 0, False)
    point = game["points"][0]
    assert point["side"] == "deuce" and point["video_time"] == 120.5
    assert (point["set_number"], point["game_number"], point["point_number"]) == (1, 3, 1)
    assert game["points"][1]["side"] is None
    assert body["sets"][0]["target"] == [6, 2] and body["sets"][0]["accepted"] is None
    gr.apply_action(record, {"action": "game_won", "point": 9, "winner": "host"})
    after = gr.payload(record)
    assert after["open"] == 0 and len(after["audit"]) == 1 and len(after["decisions"]) == 1
    assert after["sets"][0]["games"][2]["decided"] is True


def test_a_match_tiebreak_is_one_game_played_to_ten():
    target = gr.build_target(None, parse_score("6-2, 2-6, 10-8"))
    assert target["sets"][2] == {
        "set_number": 3,
        "games_won": 1,
        "games_lost": 0,
        "match_tiebreak": True,
    }
    # Serve alternates on from set 1 (which ended on the guest's serve).
    second = [_game(i % 2 == 0, HOLD if i in (1, 3) else LOSE) for i in range(8)]
    decider = [
        [(True, True)]
        + [(False, True)] * 2
        + [(True, True)] * 2
        + [(False, True)] * 2
        + [(True, False)] * 2
        + [(False, True)] * 2
        + [(True, False)]
        + [(True, True)]
    ]
    record = _record(_six_two() + second + decider, target)
    # The tiebreak's lone first point, served between two of the guest's
    # turns, is taken for a stray inside set 2's last game: listed, not hidden.
    kinds = {d["kind"] for d in gr.view(record).discrepancies}
    assert kinds == {gr.MIXED_SERVER, gr.UNFINISHED_GAME}
    gr.apply_action(record, {"action": "split", "before": 65})
    view = gr.view(record)
    assert [len(s.games) for s in view.sets] == [8, 8, 1]
    last = view.sets[2].games[0]
    assert last.tiebreak and last.winner == gr.HOST  # 10-3: a seven-point count would not end it
    assert view.discrepancies == []
    retally_sets(record)
    assert [(s.games_won, s.games_lost) for s in record.sets] == [(6, 2), (2, 6), (1, 0)]
    # With nothing recorded after the second set, the match tiebreak is said missing.
    short = _record(_six_two() + second, target)
    assert gr.view(short).discrepancies[-1]["message"].startswith("Set 3 has 0 game(s)")


def test_merging_two_games_joins_them():
    record = _record(_six_two(), gr.build_target([(6, 2)]))
    gr.apply_action(record, {"action": "merge", "before": 5})
    view = gr.view(record)
    assert len(view.games[0].points) == 8 and view.games[0].server == "mixed"
    assert {d["kind"] for d in view.discrepancies} >= {gr.MIXED_SERVER}


# --------------------------------------------------------------------------
# Hand-written scoring cases (V3_AND_FUTURE_TEST_PLAN.md section 5)
# --------------------------------------------------------------------------


def _stopped_in_set_two() -> list:
    """6-4, then 2-1 in set 2, then two points of a game nobody finished.

    Serve alternates throughout, starting with the host. Set 1: the host
    holds every service game and breaks in the last (6-4). Set 2: holds 2-1. The
    fragment is the guest's service game, its points numbered 53 and 54.
    """
    set_one = [
        _game(index % 2 == 0, HOLD if index % 2 == 0 or index == 9 else LOSE) for index in range(10)
    ]
    set_two = [_game(True, HOLD), _game(False, LOSE), _game(True, HOLD)]
    fragment = _game(False, [True, False])
    return set_one + set_two + [fragment]


def test_a_blank_sets_sheet_takes_the_entered_score():
    target = gr.build_target([], parse_score("6-4, 2-1"))
    assert target == {
        "source": "entered",
        "sets": [
            {"set_number": 1, "games_won": 6, "games_lost": 4},
            {"set_number": 2, "games_won": 2, "games_lost": 1},
        ],
    }


def test_an_abandoned_match_lists_its_last_game_as_unfinished():
    target = gr.build_target([], parse_score("6-4, 2-1"))
    record = _record(_stopped_in_set_two(), target)
    view = gr.view(record)
    assert [s.counted for s in view.sets[:2]] == [(6, 4), (2, 1)]
    last = view.games[-1]
    assert [p.source_point_number for p in last.points] == [53, 54]
    assert last.winner is None
    unfinished = [d for d in view.discrepancies if d["kind"] == gr.UNFINISHED_GAME]
    assert [d["id"] for d in unfinished] == ["game:53"]
    assert "last game recorded, so the match may have stopped in it" in unfinished[0]["message"]
    # Nothing is filled in from the score: the fragment has no winner to suggest.
    assert unfinished[0]["suggestion"] is None
    entry = gr.apply_action(record, {"action": "game_won", "point": 53, "winner": "none"})
    assert entry["winner"] == gr.NOBODY and "nobody (the match stopped)" in entry["what"]
    assert not any(d["id"] == "game:53" for d in gr.view(record).discrepancies)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known gap (R4-I03, observed 2026-12-09): with the entered score 6-4, 2-1 the "
        "view cuts set 2 at its 3 finished games, so the fragment becomes 'set 3' and "
        "stays listed as extra games after 'the match stopped here'. Observed: "
        "unresolved() == ['1 game(s) come after the last set of the score you entered. "
        "...'] and rebuild gives sets [(1, 6, 4), (2, 2, 1), (3, 0, 0)]. Behaviour not "
        "changed here (tests-only item); the owner decides the fix."
    ),
)
def test_the_match_stopped_here_resolves_an_abandoned_match_into_two_sets():
    target = gr.build_target([], parse_score("6-4, 2-1"))
    record = _record(_stopped_in_set_two(), target)
    gr.apply_action(record, {"action": "game_won", "point": 53, "winner": "none"})
    assert gr.unresolved(record) == []
    gr.rebuild(record)
    assert [(s.set_number, s.games_won, s.games_lost) for s in record.sets] == [
        (1, 6, 4),
        (2, 2, 1),
    ]


def test_no_score_and_a_blank_sets_sheet_invent_no_set_discrepancy():
    target = gr.build_target([], None)
    assert target is None
    record = _record(_stopped_in_set_two(), target)
    view = gr.view(record)
    # Sets are cut by the rules: 6-4 ends set 1; the rest is set 2.
    assert [len(s.games) for s in view.sets] == [10, 4]
    assert [s.target for s in view.sets] == [None, None]
    assert [(d["kind"], d["id"]) for d in view.discrepancies] == [(gr.UNFINISHED_GAME, "game:53")]
    assert "against" not in gr.summary_notes(record)[0]
    gr.apply_action(record, {"action": "game_won", "point": 53, "winner": "none"})
    assert gr.unresolved(record) == []
    retally_sets(record)
    assert [(s.set_number, s.games_won, s.games_lost) for s in record.sets] == [
        (1, 6, 4),
        (2, 2, 1),
    ]
    # The unfinished game's points are still stored, in set 2's fourth game.
    assert [(p.game_number, p.point_number) for p in record.sets[1].points[-2:]] == [
        (4, 1),
        (4, 2),
    ]


# --------------------------------------------------------------------------
# No-ad scoring and tiebreak service rotation (test plan section 5)
# --------------------------------------------------------------------------


def test_a_game_won_four_three_finishes_only_under_no_ad():
    games = _six_two()
    # 3-0 up, pegged back to 3-3, then the deciding point: 4-3.
    games[2] = _game(True, [True, True, True, False, False, False, True])
    record = _record(games, gr.build_target([(6, 2)]))
    assert record.ad_scoring is True
    items = gr.view(record).discrepancies
    assert [(i["kind"], i["id"]) for i in items] == [(gr.UNFINISHED_GAME, "game:9")]
    assert "do not finish a game by the rules" in items[0]["message"]

    record.ad_scoring = False
    view = gr.view(record)
    assert view.games[2].winner == gr.HOST and not view.games[2].decided
    assert view.discrepancies == []
    assert gr.unresolved(record) == []


def test_no_ad_still_refuses_a_game_that_runs_past_its_deciding_point():
    # 4-3 is over in no-ad, so an eighth point is a stray, not more of the game.
    record = _record([_game(True, [True, True, True, False, False, False, True, True])])
    flat = [p for s in record.sets for p in s.points]
    assert gr._game_winner(flat, tiebreak=False, ad_scoring=False) is None
    assert gr._game_winner(flat[:7], tiebreak=False, ad_scoring=False) == gr.HOST
    assert gr._game_winner(flat[:7], tiebreak=False, ad_scoring=True) is None


def test_no_ad_does_not_end_a_tiebreak_without_two_clear():
    # A tiebreak keeps "two clear" whatever the game format: 7-6 is not over.
    wins = [True, False] * 6 + [True]
    record = _record([_game(True, wins)])
    flat = [p for s in record.sets for p in s.points]
    assert gr._game_winner(flat, tiebreak=True, ad_scoring=False) is None
    assert gr._game_winner(flat + flat[:1], tiebreak=True, ad_scoring=False) == gr.HOST


# Twelve tiebreak points served by the rotation the rules set: the host (whose
# turn it is) serves one, then two each. The host wins it 7-5.
_TIEBREAK_SERVERS = [True, False, False, True, True, False, False, True, True, False, False, True]
_TIEBREAK_WINS = [True, False, True, True, False, True, False, True, False, True, False, True]


def _seven_six_set() -> list:
    """Twelve held games, served alternately from the host, then the tiebreak."""
    games = [_game(i % 2 == 0, HOLD if i % 2 == 0 else LOSE) for i in range(12)]
    games.append(list(zip(_TIEBREAK_SERVERS, _TIEBREAK_WINS)))
    return games


def test_tiebreak_rotation_is_not_served_by_both_but_an_ordinary_game_is():
    record = _record(_seven_six_set(), gr.build_target([(7, 6)]))
    view = gr.view(record)
    tiebreak = view.games[12]
    assert (tiebreak.game_number, len(tiebreak.points)) == (13, 12)
    # Both players served in it, as the rules say they must - and that is
    # not a discrepancy for a tiebreak.
    assert tiebreak.tiebreak and tiebreak.server == "mixed"
    assert tiebreak.winner == gr.HOST
    assert view.discrepancies == []

    # The same set with one point of an ordinary game served by the other
    # player: that game is listed, the tiebreak still is not.
    record.sets[0].points[1].is_serving = False
    items = gr.view(record).discrepancies
    assert [(i["kind"], i["games"]) for i in items] == [(gr.MIXED_SERVER, [1])]
    assert "Set 1 game 1" in items[0]["message"]


def test_an_entered_tiebreak_score_marks_the_thirteenth_game_on_rebuild():
    # Set 2: the guest (who received first in the tiebreak) serves first;
    # every game is held except the guest's service game 5, broken: 6-4.
    set_two = []
    for index in range(10):
        host_serves = index % 2 == 1
        set_two.append(_game(host_serves, HOLD if host_serves or index == 4 else LOSE))
    target = gr.build_target([], parse_score("7-6(5), 6-4"))
    assert [(s["games_won"], s["games_lost"]) for s in target["sets"]] == [(7, 6), (6, 4)]
    record = _record(_seven_six_set() + set_two, target)
    assert gr.view(record).discrepancies == []

    # Scramble the staged marks, then let rebuild write them from the view.
    for set_record in record.sets:
        for point in set_record.points:
            point.is_tiebreak_game = False
    gr.rebuild(record)
    first, second = record.sets
    assert (first.games_won, first.games_lost, first.is_tiebreak_set) == (7, 6, True)
    assert (second.games_won, second.games_lost, second.is_tiebreak_set) == (6, 4, False)
    marked = {p.game_number for p in first.points if p.is_tiebreak_game}
    assert marked == {13}
    assert len([p for p in first.points if p.is_tiebreak_game]) == 12
    assert not any(p.is_tiebreak_game for p in second.points)


def test_a_point_marked_not_played_needs_no_winner():
    """Marked as not played, a flagged point no longer holds finalize back."""
    from swingvision_import.review import unresolved_flags

    games = _six_two()
    games[0] = _game(True, [True, True, True, True, True])  # a stray fifth point
    record = _record(games, gr.build_target([(6, 2)]))
    stray = next(p for s in record.sets for p in s.points if p.source_point_number == 5)
    stray.needs_review = True
    stray.point_won = None
    stray.point_end_type = None
    assert len(unresolved_flags(record)) == 1
    assert gr.not_played_points(record) == frozenset()

    decision = gr.apply_action(record, {"action": "not_played", "point": 5})
    assert gr.not_played_points(record) == frozenset({5})
    assert unresolved_flags(record) == [] and gr.unresolved(record) == []

    # Undone, the point is back in the review queue exactly as it was.
    gr.apply_action(record, {"action": "undo", "decision": decision["id"]})
    assert len(unresolved_flags(record)) == 1 and stray.needs_review

    # A record this review does not apply to has no such mark.
    record.tracking = {"source": "tracker"}
    assert gr.not_played_points(record) == frozenset()


def test_a_match_with_a_point_not_played_finalizes_without_it(tmp_path):
    games = _six_two()
    games[0] = _game(True, [True, True, True, True, True])
    record = _record(games, gr.build_target([(6, 2)]))
    stray = next(p for s in record.sets for p in s.points if p.source_point_number == 5)
    stray.needs_review = True
    gr.apply_action(record, {"action": "not_played", "point": 5})
    conn = get_connection(tmp_path / "m.db", _SCHEMA)
    match_id = finalize_and_load(conn, record)
    counted = conn.execute(
        'SELECT COUNT(*) FROM point p JOIN "set" s ON p.set_id = s.set_id WHERE s.match_id = ?',
        (match_id,),
    ).fetchone()[0]
    assert counted == 32


# --- Tracked matches (owner's decision 2026-12-10: one game-winner rule) ------


def _tracked(sets, entered=None, scoring=None, reviewed=True) -> MatchRecord:
    """A match staged as the tracker stages one: sets and games already cut.

    Args:
        sets: Per set, its games as (host serves, [point winners], tiebreak).
        entered: (host, guest) games per set entered at staging, or None.
        scoring: The tracker's stated format block.
        reviewed: Whether every point has been confirmed.
    """
    staged = []
    number = 0
    for set_number, games in enumerate(sets, start=1):
        points = []
        for game_number, (serving, wins, tiebreak) in enumerate(games, start=1):
            for point_number, won in enumerate(wins, start=1):
                number += 2  # attempt numbers skip, as folded faults make them
                end = None if won is None else ("winner" if won else "unforced_error")
                points.append(
                    PointRecord(
                        game_number,
                        point_number,
                        serving,
                        won,
                        end,
                        is_tiebreak_game=tiebreak,
                        needs_review=not reviewed,
                        source_point_number=number,
                    )
                )
        staged.append(SetRecord(set_number, 0, 0, False, points))
    described = [
        {"set_number": n, "games_won": won, "games_lost": lost, "source": "entered"}
        for n, (won, lost) in enumerate(entered or [], start=1)
    ] or [{"set_number": n, "source": "known_winners"} for n in range(1, len(sets) + 1)]
    return MatchRecord(
        date="2026-08-21",
        opponent="Opponent",
        result="W",
        sets=staged,
        tracking={"score": {"sets": described}, "scoring": scoring or {}},
    )


def _tracked_six_two(**kwargs):
    games = [(i % 2 == 0, HOLD if i not in (1, 3) else LOSE, False) for i in range(8)]
    return _tracked([games], **kwargs)


def test_a_tracked_match_is_checked_against_the_score_entered_at_staging():
    record = _tracked_six_two(entered=[(6, 2)])
    view = gr.view(record)
    assert view.target == {
        "source": "entered",
        "sets": [{"set_number": 1, "games_won": 6, "games_lost": 2}],
    }
    assert view.discrepancies == [] and gr.unresolved(record) == []
    # Without an entered score there is nothing to check the sets against.
    assert gr.view(_tracked_six_two()).target is None
    partial = _tracked_six_two(entered=[(6, 2)])
    partial.tracking["score"]["sets"].append({"source": "known_winners"})
    assert gr.view(partial).target is None


def test_confirmed_points_that_do_not_add_up_to_the_entered_score_are_named():
    record = _tracked_six_two(entered=[(5, 3)])
    [item] = gr.view(record).discrepancies
    assert item["kind"] == gr.SET_SCORE
    assert item["message"].startswith("Set 1 counts 6-2 from its games")
    assert "the score you entered says 5-3" in item["message"]
    connection_error = gr.unresolved(record)
    assert connection_error == [item["message"]]


def test_a_tracked_match_keeps_the_trackers_sets_and_lists_a_set_never_reached():
    first = [(i % 2 == 0, HOLD, False) for i in range(6)]
    second = [(True, HOLD, False), (False, LOSE, False)]
    record = _tracked([first, second], entered=[(6, 0), (1, 1), (6, 4)])
    view = gr.view(record)
    assert [len(one.games) for one in view.sets] == [6, 2, 0]
    kinds = [(i["kind"], i["set_number"]) for i in view.discrepancies]
    # Set 2's tally fits; set 3 was never reached; no "games beyond".
    assert kinds == [(gr.SET_SCORE, 3)]
    gr.apply_action(record, {"action": "split", "before": 4})
    # A split adds a game to set 1 (its first point's set), never to set 2.
    assert [len(one.games) for one in gr.view(record).sets] == [7, 2, 0]


def test_a_game_waiting_on_point_winners_is_not_counted_twice():
    games = [(i % 2 == 0, HOLD if i not in (1, 3) else LOSE, False) for i in range(8)]
    games[0] = (True, [True, None, True, None], False)
    record = _tracked([games], entered=[(6, 2)], reviewed=False)
    view = gr.view(record)
    [item] = view.discrepancies
    assert item["kind"] == gr.UNFINISHED_GAME and item["waiting_on_points"] == 2
    # Point review lists the two points; the games gate leaves the game to it.
    assert gr.unresolved(record) == []
    assert len(review.unresolved_flags(record)) == 32
    body = gr.payload(record)
    assert (body["open"], body["waiting"], body["tracked"]) == (0, 1, True)
    # No deadlock: once the points have winners the game is judged again.
    for point in record.sets[0].points:
        if point.point_won is None:
            point.point_won, point.point_end_type = True, "winner"
        point.needs_review = False
    assert review.unresolved_flags(record) == [] and gr.unresolved(record) == []


def test_a_decision_cannot_contradict_what_a_games_points_give():
    record = _tracked_six_two(entered=[(6, 2)])
    with pytest.raises(gr.GamesReviewError, match="points already finish it"):
        gr.apply_action(record, {"action": "game_won", "point": 2, "winner": "guest"})
    # Agreeing with the points settles a game served by both players.
    record.sets[0].points[1].is_serving = False
    assert [i["kind"] for i in gr.view(record).discrepancies] == [gr.MIXED_SERVER]
    gr.apply_action(record, {"action": "game_won", "point": 2, "winner": "host"})
    assert gr.unresolved(record) == []


def test_a_tracked_match_tiebreak_is_played_to_the_stated_points():
    sets = [
        [(i % 2 == 0, HOLD if i % 2 == 0 else LOSE, False) for i in range(6)],
        [(i % 2 == 0, LOSE if i % 2 == 0 else HOLD, False) for i in range(6)],
        [(True, [True] * 7, True)],
    ]
    record = _tracked(sets, scoring={"match_tiebreak_points": 10})
    super_tiebreak = gr.view(record).sets[2].games[0]
    assert super_tiebreak.first_to == 10 and super_tiebreak.winner is None
    record.sets[2].points.extend(
        PointRecord(1, n, True, True, "winner", is_tiebreak_game=True, source_point_number=900 + n)
        for n in (8, 9, 10)
    )
    assert gr.view(record).sets[2].games[0].winner == gr.HOST


def test_a_decided_tracked_game_reaches_sql_and_counts_for_hold_and_break(tmp_path):
    from stats.queries import match_stats

    games = [(i % 2 == 0, HOLD if i not in (1, 3) else LOSE, False) for i in range(8)]
    games[0] = (True, [True, True, False], False)  # a point missing from the recording
    record = _tracked([games], entered=[(6, 2)])
    connection = get_connection(tmp_path / "db.sqlite", _SCHEMA)
    with pytest.raises(UnresolvedGamesError, match="Set 1 game 1"):
        finalize_and_load(connection, record)
    gr.apply_action(record, {"action": "game_won", "point": 2, "winner": "host"})
    record.sets[0].points[0].notes = f"{DECIDED_LOST_NOTE}\nseen from the far end"
    match_id = finalize_and_load(connection, record)
    rows = connection.execute(
        'SELECT games_won, games_lost FROM "set" WHERE match_id = ?', (match_id,)
    ).fetchall()
    notes = [
        row[0]
        for row in connection.execute(
            "SELECT notes FROM point WHERE game_number = 1 ORDER BY point_number"
        )
    ]
    assert rows == [(6, 2)]
    # The decision sits on the game's last point; a stale line elsewhere goes.
    assert notes == ["seen from the far end", None, DECIDED_WON_NOTE]
    serving = match_stats(connection, match_id).serving
    connection.close()
    assert (serving.service_games_won, serving.service_games_total) == (4, 4)
    assert serving.service_games_incomplete == 0


def test_a_tracked_point_marked_not_played_leaves_point_review_and_corrections_still_work():
    from swingvision_import import corrections
    from tests.swingvision_import.tracked_match import tracked_record

    record = tracked_record(calls="unknown")
    numbers = [p.source_point_number for s in record.sets for p in s.points]
    assert gr.applies(record) and len(review.unresolved_flags(record)) == len(numbers)
    gr.apply_action(record, {"action": "not_played", "point": numbers[-1]})
    assert gr.not_played_points(record) == {numbers[-1]}
    assert len(review.unresolved_flags(record)) == len(numbers) - 1
    result = corrections.correct_shots(
        record,
        numbers[-1],
        [{"op": "edit", "shot": f"p{numbers[-1]}s1", "values": {"stroke": "Serve"}}],
        by="Reviewer",
    )
    assert result.point.source_point_number == numbers[-1]
    assert gr.not_played_points(record) == {numbers[-1]}
    assert len(review.unresolved_flags(record)) == len(numbers) - 1
