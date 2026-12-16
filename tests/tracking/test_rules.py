"""Tests for what the rules of tennis say about a tracked match."""

from __future__ import annotations

import pytest

from tracking import rules
from tracking.config import ScoringConfig
from tracking.rules import EnteredSet, RulePoint

SIDES = ("deuce", "ad")
END = {"A": "near", "B": "far"}


def points(*runs, start=1):
    """Points from (server, count) or (server, [zones]) or (server, count, end) runs.

    Each run is one server's points, served from deuce, ad, deuce... unless
    its zones are given. Keys count up from `start`; each point is 30s on.
    """
    made = []
    for run in runs:
        server, what = run[0], run[1]
        end = run[2] if len(run) > 2 else END.get(server)
        zones = [SIDES[i % 2] for i in range(what)] if isinstance(what, int) else what
        for zone in zones:
            key = start + len(made)
            made.append(RulePoint(key, server, end, zone, 30.0 * key, 30.0 * key + 5))
    return made


def twelve_games():
    """Six-all, A serving the odd games, four points each."""
    return [("A" if game % 2 == 0 else "B", 4) for game in range(12)]


TIEBREAK_OF_NINE = [
    ("A", ["deuce"]),
    ("B", ["ad", "deuce"]),
    ("A", ["ad", "deuce"]),
    ("B", ["ad"]),
    ("B", ["deuce"], "near"),  # ends changed after six points
    ("A", ["ad", "deuce"], "far"),
]


def keys(structure):
    """Each game's keys."""
    return [list(game.keys) for game in structure.games]


def winners_for(structure, known):
    """Point key -> winner for every point, None unless given."""
    return {key: known.get(key) for game in structure.games for key in game.keys}


# --------------------------------------------------------------------------
# The rules themselves
# --------------------------------------------------------------------------


def test_the_serving_side_alternates_from_deuce():
    assert [rules.serving_side(n) for n in range(4)] == ["deuce", "ad", "deuce", "ad"]


def test_a_tiebreak_is_served_one_point_then_two_each():
    served = [rules.tiebreak_server(n, "A") for n in range(1, 10)]
    assert "".join(served) == "ABBAABBAA"


def test_ends_change_after_every_six_points_of_a_tiebreak():
    changes = [n for n in range(1, 20) if rules.tiebreak_ends_change_before(n)]
    assert changes == [7, 13, 19]


@pytest.mark.parametrize(
    "winners, target, ends",
    [
        ("AAAAAAA", 7, 7),
        ("AAAAAABBBBBBAA", 7, 14),  # six-all, then two clear
        ("AAAAAABBBBBBA", 7, None),
        ("AAAAAAA", 10, None),
    ],
)
def test_a_tiebreak_ends_at_its_target_two_clear(winners, target, ends):
    assert rules.tiebreak_over_at(list(winners), target) == ends


def test_a_game_ends_whoever_served_it():
    assert rules.game_over_at(list("BBBB")) == 4
    assert rules.game_over_at(list("AAABBBA")) is None
    assert rules.game_over_at(list("AAABBBA"), ad_scoring=False) == 7


@pytest.mark.parametrize(
    "score, over",
    [((6, 4), True), ((6, 5), False), ((7, 5), True), ((7, 6), True), ((6, 6), False)],
)
def test_a_set_is_over_at_six_two_clear_or_seven_six(score, over):
    assert rules.set_over(*score, ScoringConfig()) is over
    assert rules.set_over(*reversed(score), ScoringConfig()) is over


def test_an_advantage_set_is_never_over_at_seven_six():
    assert not rules.set_over(7, 6, ScoringConfig(tiebreak_at=None))
    assert rules.set_over(8, 6, ScoringConfig(tiebreak_at=None))


def test_ends_change_after_odd_games():
    assert [rules.changes_ends_after(n) for n in (1, 2, 3, 13)] == [True, False, True, True]


def test_other_names_the_other_person():
    assert rules.other("A") == "B" and rules.other("B") == "A"


# --------------------------------------------------------------------------
# A score the user entered
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("7-6(2), 6-2", (EnteredSet(7, 6, 2), EnteredSet(6, 2))),
        ("6-4 3-6 10-7", (EnteredSet(6, 4), EnteredSet(3, 6), EnteredSet(10, 7))),
        (" 6 - 0 ; 7-6 ( 5 ) ", (EnteredSet(6, 0), EnteredSet(7, 6, 5))),
        ("", ()),
        (None, ()),
    ],
)
def test_a_score_is_read_as_people_write_it(text, expected):
    assert rules.parse_score(text) == expected


@pytest.mark.parametrize("text", ["six-four", "6-4 and then some", "6:4"])
def test_a_score_that_cannot_be_read_is_refused(text):
    with pytest.raises(ValueError, match="cannot read the score"):
        rules.parse_score(text)


def test_the_unreadable_score_message_says_your_games_first_like_the_forms():
    with pytest.raises(ValueError) as caught:
        rules.parse_score("six-four")

    assert "your games first" in str(caught.value)
    assert "host" not in str(caught.value)


def test_an_entered_set_counts_its_games():
    assert EnteredSet(7, 6, 2).games == 13


# --------------------------------------------------------------------------
# Structure
# --------------------------------------------------------------------------


def test_a_change_of_server_is_a_game_boundary():
    structure = rules.build_structure(points(("A", 4), ("B", 5), ("A", 6)))
    assert keys(structure) == [[1, 2, 3, 4], [5, 6, 7, 8, 9], list(range(10, 16))]
    assert [g.server for g in structure.games] == ["A", "B", "A"]
    assert all(g.trusted and not g.tiebreak for g in structure.games)
    assert structure.dropped == {} and structure.servers == {}
    assert [(s.first, s.stop, s.complete) for s in structure.sets] == [(0, 3, False)]
    assert structure.to_dict()["games"][0]["keys"] == [1, 2, 3, 4]


def test_nothing_tracked_is_no_structure():
    structure = rules.build_structure([])
    assert structure.games == () and structure.sets == () and structure.findings == ()


def test_a_point_from_the_other_end_inside_a_game_whose_sides_alternate_is_dropped():
    played = points(("A", 2), ("B", ["ad"]), ("A", ["deuce", "ad"]), ("B", 4), start=1)
    structure = rules.build_structure(played)
    assert keys(structure)[0] == [1, 2, 4, 5]
    assert list(structure.dropped) == [3]
    assert "served from the other end in the middle of a game" in structure.dropped[3]


def test_a_misread_server_inside_a_game_is_given_the_games_server():
    # Between two ad-side points: it is the deuce-side point between them.
    played = points(("A", 2), ("B", ["deuce"]), ("A", ["ad"]), ("B", 4))
    structure = rules.build_structure(played)
    assert keys(structure)[0] == [1, 2, 3, 4]
    assert structure.servers == {3: ("A", "near")}
    assert structure.games[0].trusted
    assert [f.kind for f in structure.findings][:1] == [rules.SERVER_CORRECTED]


@pytest.mark.parametrize("zone", [None, "ad"])
def test_a_stray_the_sides_do_not_explain_is_left_in_and_said_so(zone):
    played = points(("A", 2), ("B", [zone]), ("A", ["ad"]), ("B", 4))
    structure = rules.build_structure(played)
    assert keys(structure)[0] == [1, 2, 3, 4]
    assert structure.servers == {} and structure.dropped == {}
    finding = next(f for f in structure.findings if f.kind == rules.STRAY_UNDETERMINED)
    assert finding.text.startswith("UNDETERMINED") and "What would resolve it" in finding.text


def test_a_single_point_between_two_games_is_not_a_game():
    played = points(("A", 4), ("B", ["ad"], "near"), ("B", 4), ("A", 4))
    structure = rules.build_structure(played)
    assert keys(structure) == [[1, 2, 3, 4], [6, 7, 8, 9], [10, 11, 12, 13]]
    assert "one point is not a game" in structure.dropped[5]


def test_a_single_deuce_point_before_a_game_that_starts_on_the_ad_side_is_its_first():
    played = points(("A", 4), ("B", ["deuce"], "near"), ("B", ["ad", "deuce", "ad"]), ("A", 4))
    structure = rules.build_structure(played)
    assert keys(structure) == [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]
    assert structure.servers == {5: ("B", "far")}


def test_a_single_point_at_the_very_start_or_end_is_kept():
    structure = rules.build_structure(points(("B", 1), ("A", 4), ("B", 1)))
    assert keys(structure) == [[1], [2, 3, 4, 5], [6]]


def test_a_point_with_no_server_is_reported_and_left_out_of_the_games():
    played = points(("A", 4)) + [RulePoint(9, None, None, None, 140.0, 145.0)]
    played += points(("B", 4), start=10)
    structure = rules.build_structure(played)
    assert [g.trusted for g in structure.games] == [True, False, True]
    assert structure.findings[0].kind == rules.NO_SERVER
    verdicts, _ = rules.settle(structure, winners_for(structure, {}))
    assert verdicts[1].reason == "its points cannot be counted on: no server"


def test_a_game_served_from_the_wrong_side_is_not_trusted_and_says_where_to_look():
    played = points(("A", 4), ("B", ["deuce", "ad", "ad", "deuce"]), ("A", 4))
    structure = rules.build_structure(played)
    game = structure.games[1]
    assert not game.trusted and game.problem == "point 3 was served from the ad side"
    text = next(f.text for f in structure.findings if f.kind == rules.SIDES_WRONG)
    assert text.startswith("UNDETERMINED - how many points the game at 150-245s had")
    assert "185-210s, the break the missing point would be in" in text


def test_a_game_that_starts_on_the_ad_side_points_at_the_minute_before():
    played = points(("A", 4), ("B", ["ad", "deuce", "ad", "deuce"]), ("A", 4))
    text = rules.build_structure(played).findings[0].text
    assert "the minute before 150s, where the game's first point should be" in text


@pytest.mark.parametrize("length, flagged", [(3, True), (4, False), (7, True), (8, False)])
def test_a_game_of_a_length_no_game_has_is_reported(length, flagged):
    structure = rules.build_structure(points(("A", 4), ("B", length), ("A", 4)))
    found = [f for f in structure.findings if f.kind == rules.GAME_LENGTH]
    assert bool(found) is flagged
    if flagged:
        assert f"{length} were found" in found[0].text


def test_no_ad_games_can_have_seven_points_and_the_last_game_can_be_short():
    scoring = ScoringConfig(ad_scoring=False)
    structure = rules.build_structure(points(("A", 4), ("B", 7), ("A", 2)), scoring)
    assert not [f for f in structure.findings if f.kind == rules.GAME_LENGTH]


def test_six_all_is_followed_by_a_tiebreak_read_by_its_rotation():
    played = points(*twelve_games(), *TIEBREAK_OF_NINE, ("B", 4), ("A", 4))
    structure = rules.build_structure(played)
    tiebreak = structure.games[12]
    assert tiebreak.tiebreak and tiebreak.target == 7 and len(tiebreak.keys) == 9
    assert [g.server for g in structure.games[13:]] == ["B", "A"]
    assert [(s.first, s.stop, s.complete) for s in structure.sets] == [
        (0, 13, True),
        (13, 15, False),
    ]
    assert structure.sets[0].to_dict()["entered"] is None


def test_a_point_that_does_not_fit_a_tiebreaks_rotation_early_on_is_not_one_of_its_points():
    runs = list(TIEBREAK_OF_NINE)
    runs.insert(3, ("A", ["ad"]))  # a third serve running by A before six points are played
    played = points(*twelve_games(), *runs, ("B", 4))
    structure = rules.build_structure(played)
    assert len(structure.games[12].keys) == 9
    assert list(structure.dropped) == [54]
    assert "it is not a tiebreak point" in structure.dropped[54]


def test_a_tiebreak_ends_at_the_first_point_that_does_not_fit_once_it_could_be_over():
    # After nine points the same player serves on from the ad side: a new game.
    played = points(
        *twelve_games(), *TIEBREAK_OF_NINE, ("A", ["ad", "deuce", "ad", "deuce"], "far")
    )
    structure = rules.build_structure(played)
    assert len(structure.games[12].keys) == 9
    after = structure.games[13]
    assert not after.trusted and after.problem == "point 1 was served from the ad side"
    kinds = [f.kind for f in structure.findings]
    assert rules.SERVE_ORDER in kinds


def test_twelve_games_not_followed_by_a_tiebreaks_pattern_is_said_so():
    # The entered score says the set reached six-all, so a tiebreak was due.
    played = points(*twelve_games(), ("A", 4), ("B", 4))
    structure = rules.build_structure(played, entered=rules.parse_score("7-6(5)"))
    assert not any(g.tiebreak for g in structure.games)
    text = next(f.text for f in structure.findings if f.kind == rules.NOT_A_TIEBREAK)
    assert text.startswith("UNDETERMINED - what was played from")


def test_without_a_score_twelve_games_need_not_be_six_all():
    # 6-4 then two games of the next set is twelve games too: with no score
    # and no winners, a missing tiebreak there is not a finding - where the
    # sets end is (2026-11-27 audit, T1).
    played = points(*twelve_games(), ("A", 4), ("B", 4))
    kinds = [f.kind for f in rules.build_structure(played).findings]
    assert rules.NOT_A_TIEBREAK not in kinds
    assert rules.SET_ENDS in kinds


def test_a_tiebreak_needs_three_points_to_be_recognised():
    played = points(*twelve_games(), ("A", ["deuce"]), ("B", ["ad"]))
    assert not any(g.tiebreak for g in rules.build_structure(played).games)


def test_an_advantage_set_has_no_tiebreak():
    played = points(*twelve_games(), *TIEBREAK_OF_NINE)
    structure = rules.build_structure(played, ScoringConfig(tiebreak_at=None))
    assert not any(g.tiebreak for g in structure.games)
    assert not [f for f in structure.findings if f.kind == rules.NOT_A_TIEBREAK]


def test_a_deciding_match_tiebreak_is_recognised_after_two_tiebreak_sets():
    scoring = ScoringConfig(match_tiebreak=True)
    one_set = [*twelve_games(), *TIEBREAK_OF_NINE]
    played = points(*one_set, *one_set, *TIEBREAK_OF_NINE, ("B", ["ad", "deuce"], "near"))
    structure = rules.build_structure(played, scoring)
    last = structure.games[-1]
    assert last.tiebreak and last.target == 10 and len(last.keys) == 11
    assert len(structure.sets) == 3


def test_the_same_player_serving_two_games_running_is_reported_not_changed():
    played = points(("A", 4), ("A", 4, "far"), ("B", 4))
    structure = rules.build_structure(played, names={"A": "Host", "B": "Guest"})
    assert keys(structure) == [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]
    text = next(f.text for f in structure.findings if f.kind == rules.SERVE_ORDER)
    assert text.startswith("Host served two games running (from 150s)")
    assert "nothing was changed" in text


def test_ends_that_do_not_change_as_the_rules_say_are_reported_not_changed():
    # After the first game the players should change ends: B would then
    # serve from A's end. Here B serves from the other end - no change -
    # and then they change after the second game, when they should stay.
    played = points(("A", 4), ("B", 4), ("A", 4, "far"), ("B", 4, "far"), ("A", 4, "near"))
    findings = [f for f in rules.build_structure(played).findings if f.kind == rules.ENDS]
    assert [f.keys for f in findings] == [(5,), (9,)]
    assert "the players did not change ends before the game at 150s" in findings[0].text
    assert "the players changed ends before the game at 270s" in findings[1].text


def test_ends_changed_as_the_rules_say_raise_nothing():
    played = points(("A", 4), ("B", 4, "near"), ("A", 4, "far"), ("B", 4, "far"), ("A", 4))
    assert rules.build_structure(played).findings == ()


def test_ends_and_serve_order_are_not_judged_without_a_server_or_an_end():
    played = points(("A", 4, None), ("B", 4, "near"))
    played.append(RulePoint(99, None, None, None, 290.0, 291.0))
    played += points(("A", 4, "far"), start=100)
    kinds = {f.kind for f in rules.build_structure(played).findings}
    assert rules.ENDS not in kinds and rules.SERVE_ORDER not in kinds


# --------------------------------------------------------------------------
# The entered score and the sets
# --------------------------------------------------------------------------


def a_set_six_two():
    """Eight games, A serving first."""
    return [("A" if game % 2 == 0 else "B", 4) for game in range(8)]


def test_an_entered_score_that_fits_marks_out_the_sets():
    played = points(*twelve_games(), *TIEBREAK_OF_NINE, *a_set_six_two())
    structure = rules.build_structure(played, entered=rules.parse_score("7-6(2) 6-2"))
    assert structure.entered_used
    assert [(s.first, s.stop, s.complete) for s in structure.sets] == [
        (0, 13, True),
        (13, 21, True),
    ]
    assert structure.sets[1].entered == EnteredSet(6, 2)
    assert structure.to_dict()["sets"][0]["entered"] == {"host": 7, "guest": 6, "tiebreak": 2}


@pytest.mark.parametrize("score", ["6-2", "6-2 6-3", "7-6 6-2", "6-2 6-2 6-2"])
def test_an_entered_score_that_does_not_fit_is_set_aside_and_said_so(score):
    played = points(*a_set_six_two(), *a_set_six_two())
    structure = rules.build_structure(played, entered=rules.parse_score(score))
    assert not structure.entered_used
    text = next(f.text for f in structure.findings if f.kind == rules.ENTERED_SCORE)
    assert text.startswith("UNDETERMINED - how the entered score")
    assert "The entered score was not used" in text


def test_an_entered_score_with_a_tiebreak_in_the_wrong_place_does_not_fit():
    played = points(*twelve_games(), *TIEBREAK_OF_NINE, *a_set_six_two())
    structure = rules.build_structure(played, entered=rules.parse_score("6-2 7-6"))
    assert not structure.entered_used


def test_an_entered_match_tiebreak_takes_one_game():
    scoring = ScoringConfig(match_tiebreak=True)
    one_set = [*twelve_games(), *TIEBREAK_OF_NINE]
    played = points(*one_set, *one_set, *TIEBREAK_OF_NINE, ("B", ["ad", "deuce"], "near"))
    for third in ("10-8", "1-0"):
        structure = rules.build_structure(played, scoring, rules.parse_score(f"7-6 6-7 {third}"))
        assert structure.entered_used and len(structure.sets) == 3


# --------------------------------------------------------------------------
# Winners
# --------------------------------------------------------------------------


def settled(played, known, **more):
    """Structure and verdicts for points with some winners known."""
    entered = more.pop("entered", ())
    structure = rules.build_structure(played, more.get("scoring"), entered)
    verdicts, findings = rules.settle(structure, winners_for(structure, known), **more)
    return structure, verdicts, findings


def test_a_four_point_game_leaves_no_choice():
    played = points(("A", 4), ("B", 4), ("A", 4))
    _, verdicts, _ = settled(played, {5: "B", 7: "B"})
    middle = verdicts[1]
    assert middle.settled == {6: "B", 8: "B"} and middle.winner == "B"
    assert middle.readings == 1 and middle.reason == ""
    assert middle.to_dict()["settled"] == {"6": "B", "8": "B"}


def test_the_first_and_last_games_are_not_settled_without_an_entered_score():
    played = points(("A", 4), ("B", 4), ("A", 4))
    _, verdicts, _ = settled(played, {})
    assert verdicts[0].reason.startswith("may be cut short")
    assert verdicts[2].settled == {} and verdicts[2].readings is None


def test_a_game_whose_winners_were_all_seen_has_nothing_to_say():
    played = points(("A", 4), ("B", 4), ("A", 4))
    known = {key: "A" for key in range(1, 13)}
    _, verdicts, _ = settled(played, known)
    assert [v.reason for v in verdicts] == ["", "", ""]
    assert verdicts[1].readings == 1 and verdicts[1].winner == "A"


def test_unseen_winners_with_more_than_one_reading_are_counted_never_filled_in():
    played = points(("A", 4), ("B", 5), ("A", 4))
    _, verdicts, _ = settled(played, {8: "B", 9: "B"})
    middle = verdicts[1]
    # B won the last two; four-one to B, with A's one point among the first three.
    assert middle.settled == {} and middle.winner == "B" and middle.readings == 3
    assert middle.shares == {5: 1, 6: 1, 7: 1}  # A wins each in one reading of three
    assert "3 unseen winner(s) could go more than one way (3 legal readings)" == middle.reason
    assert middle.to_dict()["shares"] == {"5": 1, "6": 1, "7": 1}
    assert not hasattr(middle, "placeholders")


def test_a_game_with_no_legal_reading_settles_nothing_and_says_so():
    played = points(("A", 4), ("B", 5), ("A", 4))
    _, verdicts, _ = settled(played, {5: "A", 6: "A", 7: "B", 8: "B"})
    assert verdicts[1].readings == 0 and verdicts[1].settled == {}
    assert verdicts[1].reason.startswith("no way for these points to make one game")


def test_too_many_unseen_winners_are_not_enumerated():
    played = points(("A", 4), ("B", 6), ("A", 4))
    _, verdicts, _ = settled(played, {}, scoring=ScoringConfig(max_unknown=5))
    assert verdicts[1].reason == "6 unseen winners: too many to check"


def test_a_no_ad_game_is_settled_by_its_own_rule():
    played = points(("A", 4), ("B", 7), ("A", 4))
    known = {5: "A", 6: "A", 7: "A", 8: "B", 9: "B", 10: "B"}
    _, ad, _ = settled(played, known)
    _, no_ad, _ = settled(played, known, scoring=ScoringConfig(ad_scoring=False))
    assert ad[1].readings == 0
    assert no_ad[1].readings == 2 and no_ad[1].settled == {}


def test_a_tiebreak_set_tells_who_won_the_games_nobody_saw():
    # Twelve games then a tiebreak: six each. A is seen to win six of the
    # first eleven, so the twelfth - whose winners nobody saw - was B's.
    played = points(*twelve_games(), *TIEBREAK_OF_NINE, ("B", 4))
    known = {}
    for game in range(11):
        winner = "A" if game % 2 == 0 else "B"
        known.update({4 * game + n: winner for n in range(1, 5)})
    _, verdicts, findings = settled(played, known)
    twelfth = verdicts[11]
    assert twelfth.winner == "B" and twelfth.settled == {45: "B", 46: "B", 47: "B", 48: "B"}
    assert findings == []
    # The tiebreak itself is open: nothing says who won it.
    assert verdicts[12].tiebreak and verdicts[12].winner is None and verdicts[12].settled == {}


def test_the_entered_score_settles_who_won_the_tiebreak():
    played = points(*twelve_games(), *TIEBREAK_OF_NINE, *a_set_six_two())
    known = {49: "A", 50: "A", 51: "A", 52: "A", 53: "A", 54: "B"}
    _, verdicts, findings = settled(
        played, known, entered=rules.parse_score("7-6(2) 6-2"), host="A"
    )
    tiebreak = verdicts[12]
    assert tiebreak.winner == "A" and tiebreak.settled[57] == "A"
    assert tiebreak.readings == 2  # the guest's second point was one of two
    assert findings == []
    # Entered as lost, against five points seen won: said so, nothing changed.
    _, lost, findings = settled(played, known, entered=rules.parse_score("6-7 6-2"), host="A")
    assert [f.kind for f in findings] == [rules.ENTERED_SCORE]
    assert lost[12].winner == "A"


def test_an_entered_tiebreak_score_the_points_found_cannot_make_is_said_so():
    played = points(*twelve_games(), *TIEBREAK_OF_NINE, *a_set_six_two())
    _, verdicts, findings = settled(played, {}, entered=rules.parse_score("7-6(4) 6-2"))
    assert [f.kind for f in findings] == [rules.ENTERED_SCORE]
    assert "gives its loser 4 point(s), and no tiebreak of the 9 points found" in findings[0].text
    assert verdicts[12].winner == "A"  # who won it is still used


def test_the_entered_score_is_counted_from_the_hosts_side():
    played = points(*a_set_six_two())
    known = six_two(guest_games=(1, 3))
    for host, clean in (("A", True), ("B", False)):
        _, _, findings = settled(played, known, entered=rules.parse_score("6-2"), host=host)
        assert (findings == []) is clean


def six_two(guest_games, unseen=()):
    """Winners of an eight-game set A wins 6-2, all seen except the games in `unseen`."""
    known = {}
    for game in range(8):
        if game in unseen:
            continue
        winner = "B" if game in guest_games else "A"
        known.update({4 * game + n: winner for n in range(1, 5)})
    return known


def test_the_entered_score_decides_a_game_nobody_saw():
    played = points(*a_set_six_two())
    known = six_two(guest_games=(1, 3), unseen=(5,))
    structure, verdicts, findings = settled(
        played, known, entered=rules.parse_score("6-2"), host="A"
    )
    assert structure.entered_used and findings == []
    assert verdicts[5].winner == "A" and len(verdicts[5].settled) == 4


def test_two_unseen_games_one_of_them_the_guests_are_left_open():
    # Which of the two the guest won is not known: nothing is settled, and
    # nothing is filled in to make the set add up.
    played = points(*a_set_six_two())
    known = six_two(guest_games=(1,), unseen=(3, 5))
    _, verdicts, findings = settled(played, known, entered=rules.parse_score("6-2"), host="A")
    assert findings == []
    for game in (3, 5):
        assert verdicts[game].settled == {} and verdicts[game].winner is None
        assert verdicts[game].readings == 2 and set(verdicts[game].shares.values()) == {1}


def test_a_set_that_cannot_reach_the_entered_score_is_said_so_and_settled_game_by_game():
    played = points(*a_set_six_two())
    known = six_two(guest_games=(1, 3, 5))  # seen: 5-3, entered: 6-2
    _, verdicts, findings = settled(played, known, entered=rules.parse_score("6-2"), host="A")
    assert [f.kind for f in findings] == [rules.ENTERED_SCORE]
    assert "at the entered score of 6-2" in findings[0].text
    assert all(v.readings == 1 for v in verdicts)


def test_a_tiebreak_set_that_cannot_be_six_all_is_said_so():
    played = points(*twelve_games(), *TIEBREAK_OF_NINE, ("B", 4))
    known = {key: "A" for key in range(1, 49)}
    _, _, findings = settled(played, known)
    assert [f.kind for f in findings] == [rules.SET_ILLEGAL]
    assert "no way of filling in the rest makes a legal set." in findings[0].text


def test_a_miscounted_game_is_free_to_go_either_way_in_its_set():
    # 6-2 entered; the guest is seen to win one game; a miscounted game and
    # an unseen one are the only places the other can be: neither is settled.
    runs = a_set_six_two()
    runs[3] = ("B", ["deuce", "ad", "ad", "deuce"])
    played = points(*runs)
    known = six_two(guest_games=(1,), unseen=(5,))
    structure, verdicts, findings = settled(
        played, known, entered=rules.parse_score("6-2"), host="A"
    )
    assert not structure.games[3].trusted and findings == []
    assert verdicts[3].readings is None and verdicts[5].settled == {}


def test_a_long_stretch_with_unknown_sets_is_only_settled_game_by_game():
    # Sixteen games and no tiebreak: two sets, but where one ends is not known.
    played = points(*a_set_six_two(), *a_set_six_two())
    known = {key: "A" for key in range(1, 65)}
    _, verdicts, findings = settled(played, known)
    assert findings == [] and all(v.readings in (None, 1) for v in verdicts)


def test_a_match_tiebreak_is_settled_to_its_target_and_the_entered_winner():
    scoring = ScoringConfig(match_tiebreak=True)
    one_set = [*twelve_games(), *TIEBREAK_OF_NINE]
    played = points(*one_set, *one_set, *TIEBREAK_OF_NINE, ("B", ["ad"], "near"))
    known = {key: "A" for key in range(1, 200)}
    for key in range(115, 125):
        known[key] = None
    known[124] = None
    structure = rules.build_structure(played, scoring, rules.parse_score("7-6 7-6 10-0"))
    assert structure.entered_used
    winners = winners_for(structure, known)
    verdicts, findings = rules.settle(structure, winners, scoring, host="A")
    last = verdicts[-1]
    assert last.tiebreak and last.winner == "A" and len(last.settled) == 10
    lost, _ = rules.settle(
        rules.build_structure(played, scoring, rules.parse_score("7-6 7-6 0-10")),
        winners,
        scoring,
        host="A",
    )
    assert lost[-1].winner == "B"


def test_a_set_longer_than_the_checked_limit_is_left_to_its_games():
    scoring = ScoringConfig(max_set_games=4)
    played = points(*a_set_six_two())
    known = six_two(guest_games=(1, 3, 5))
    _, _, findings = settled(
        played, known, entered=rules.parse_score("6-2"), scoring=scoring, host="A"
    )
    assert findings == []


@pytest.mark.parametrize(
    "entered, target, length",
    [
        (EnteredSet(7, 6, 2), 7, 9),
        (EnteredSet(7, 6, 5), 7, 12),
        (EnteredSet(7, 6, 8), 7, 18),  # 10-8
        (EnteredSet(1, 0, 8), 10, 18),  # a match tiebreak, 10-8
        (EnteredSet(7, 6), 7, None),
        (None, 7, None),
    ],
)
def test_an_entered_tiebreak_score_says_how_many_points_it_had(entered, target, length):
    assert rules.tiebreak_length(entered, target) == length


def test_the_entered_tiebreak_score_ends_the_tiebreak_where_the_rotation_would_run_on():
    # After a nine-point tiebreak the next two points happen to fit points
    # ten and eleven of the rotation (the other player, ad then deuce).
    runs = [*twelve_games(), *TIEBREAK_OF_NINE, ("B", ["ad", "deuce", "ad", "deuce"], "near")]
    played = points(*runs, ("A", 4, "far"))
    loose = rules.build_structure(played)
    assert len(loose.games[12].keys) == 11  # the rotation alone runs on
    pinned = rules.build_structure(played, entered=rules.parse_score("7-6(2)"))
    assert len(pinned.games[12].keys) == 9
    after = pinned.games[13]
    assert len(after.keys) == 4 and not after.trusted  # it began on the ad side: said so


# --------------------------------------------------------------------------
# 2026-11-27 audit, T1: sets end where the entered score says
# --------------------------------------------------------------------------


def _games(count, first="A"):
    other = "B" if first == "A" else "A"
    return [(first if game % 2 == 0 else other, 4) for game in range(count)]


def test_a_set_ends_where_the_entered_score_says_with_no_tiebreak():
    structure = rules.build_structure(
        points(*_games(20)), entered=rules.parse_score("6-4, 6-4")
    )
    spans = [(s.first, s.stop, s.complete) for s in structure.sets]
    assert spans == [(0, 10, True), (10, 20, True)]
    assert structure.entered_used
    assert rules.NOT_A_TIEBREAK not in [f.kind for f in structure.findings]


def test_a_second_set_tiebreak_is_found_after_a_set_without_one():
    played = points(*_games(10), *_games(12), *TIEBREAK_OF_NINE)
    structure = rules.build_structure(played, entered=rules.parse_score("6-4, 7-6(2)"))
    assert [len(g.keys) for g in structure.games if g.tiebreak] == [9]
    assert structure.entered_used


def test_a_match_tiebreak_after_two_sets_is_found():
    rotation = [(rules.tiebreak_server(n, "A"), [rules.serving_side(n - 1)], None)
                for n in range(1, 19)]
    played = points(*_games(20), *rotation)
    structure = rules.build_structure(
        played, ScoringConfig(match_tiebreak=True), entered=rules.parse_score("6-4, 4-6, 10-8")
    )
    assert [len(g.keys) for g in structure.games if g.tiebreak] == [18]
    assert len(structure.games) == 21 and structure.entered_used


def test_without_a_score_a_late_tiebreak_still_places_the_set_before_it():
    # 6-4 (10 games), then 12 games and a tiebreak: the tiebreak is found
    # at game 22, and its set began twelve games earlier.
    played = points(*_games(10), *_games(12), *TIEBREAK_OF_NINE)
    structure = rules.build_structure(played)
    assert [g.tiebreak for g in structure.games].count(True) == 1
    assert [(s.first, s.stop) for s in structure.sets] == [(0, 10), (10, 23)]


@pytest.mark.parametrize("text", ["76-4", "8-6", "6-4(3)", "11-4"])
def test_scores_no_set_can_have_are_refused(text):
    with pytest.raises(ValueError):
        rules.parse_score(text)


# --------------------------------------------------------------------------
# 2026-12-10: a tiebreak read through a missed point and a missed change of
# ends (the 2026-12-01 night match: 19 games in one "set" before this)
# --------------------------------------------------------------------------


def _tiebreak_as_tracked(first="A", first_end="near", length=14, missed=(), swap_from=None):
    """A tiebreak's points as a tracker reports them.

    Each point is served from the end the rules say. `missed` points are
    left out; from point `swap_from` on, the tracker names each server the
    other player (a change of ends it did not see).
    """
    runs = []
    for number in range(1, length + 1):
        if number in missed:
            continue
        server = rules.tiebreak_server(number, first)
        changes = (number - 1) // 6
        end = first_end
        if (server == first) != (changes % 2 == 0):
            end = "far" if first_end == "near" else "near"
        named = rules.other(server) if swap_from and number >= swap_from else server
        runs.append((named, [rules.serving_side(number - 1)], end))
    return runs


def test_a_tiebreak_point_the_tracker_missed_is_reported_not_added():
    # Point 4 of the tiebreak was not found: points 1-3 and 5 still fit.
    played = points(*twelve_games(), *_tiebreak_as_tracked(length=9, missed=(4,)), ("B", 4))
    structure = rules.build_structure(played)
    tiebreak = structure.games[12]
    assert tiebreak.tiebreak and len(tiebreak.keys) == 8
    assert not tiebreak.trusted and tiebreak.problem == "point 4 not found"
    assert not structure.dropped
    text = next(f.text for f in structure.findings if f.kind == rules.MISSING_POINT)
    assert text.startswith("UNDETERMINED - tiebreak point 4: the points either side of")
    assert "It is not added" in text
    assert [g.server for g in structure.games[13:]] == ["B"]


def test_a_tiebreak_missing_its_first_point_or_two_of_its_first_five_does_not_start_there():
    starts_on_ad = points(*_tiebreak_as_tracked(length=9)[1:])
    assert not rules._fits_tiebreak(starts_on_ad, 0)
    two_missed = points(*_tiebreak_as_tracked(length=9, missed=(2, 4)))
    assert not rules._fits_tiebreak(two_missed, 0)
    one_missed = points(*_tiebreak_as_tracked(length=9, missed=(2,)))
    assert rules._fits_tiebreak(one_missed, 0)


def test_a_change_of_ends_missed_inside_a_tiebreak_is_read_through_and_said_so():
    played = points(*twelve_games(), *_tiebreak_as_tracked(length=9, swap_from=7), ("B", 4))
    structure = rules.build_structure(played)
    tiebreak = structure.games[12]
    assert tiebreak.tiebreak and len(tiebreak.keys) == 9
    assert not tiebreak.trusted and tiebreak.problem == "players swapped from point 7"
    assert not structure.servers and not structure.dropped  # nothing changed
    text = next(
        f.text for f in structure.findings if f.kind == rules.ENDS and "who is who" in f.text
    )
    assert "the tracker missed that change of ends" in text
    assert "player A or player B" in text


def test_a_wrong_server_where_ends_do_not_change_is_not_a_missed_change():
    # Point 5 named the other player: not a point where ends change.
    runs = _tiebreak_as_tracked(length=9)
    runs[4] = (rules.other(runs[4][0]), runs[4][1], runs[4][2])
    played = points(*twelve_games(), *runs, ("B", 4))
    tiebreak = rules.build_structure(played).games[12]
    assert len(tiebreak.keys) < 9 and tiebreak.trusted


def test_the_night_match_tiebreak_is_found_and_the_entered_score_fits():
    # Shaped on 2026-12-01: tiebreak points 4 and 10 not found, the change
    # of ends after six points missed, and a stray before point 12. Before
    # 2026-12-10 no tiebreak was read and all 20 games were one "set".
    runs = _tiebreak_as_tracked(missed=(4, 10), swap_from=7)
    stray = (runs[9][0], ["deuce"], runs[9][2])  # served before point 12, wrong side
    runs.insert(9, stray)
    played = points(*twelve_games(), *runs, *_games(7, first="B"))
    structure = rules.build_structure(played, entered=rules.parse_score("7-6(6), 6-1"))
    assert structure.entered_used
    assert [(s.first, s.stop) for s in structure.sets] == [(0, 13), (13, 20)]
    tiebreak = structure.games[12]
    assert len(tiebreak.keys) == 12
    assert tiebreak.problem == (
        "point 4 not found; point 10 not found; players swapped from point 7"
    )
    assert len(structure.dropped) == 1
    assert "it is not a tiebreak point" in next(iter(structure.dropped.values()))


def test_a_misfitting_entered_score_says_where_it_stops_fitting():
    cases = [
        (points(*_games(9)), "6-4", "set 1 (6-4) needs 10 game(s) from game 1 on, and 9"),
        (points(*_games(11)), "6-4", "1 game(s) from 1230s are left over"),
        (
            points(*twelve_games(), ("A", 4), ("B", 4)),
            "7-6(5)",
            "set 1 (7-6) ends in a tiebreak, and its last game, game 13 (from 1470s), is not",
        ),
    ]
    for played, score, wanted in cases:
        structure = rules.build_structure(played, entered=rules.parse_score(score))
        text = next(f.text for f in structure.findings if f.kind == rules.ENTERED_SCORE)
        assert wanted in text, (score, text)


def test_a_deciding_tiebreak_where_the_score_has_a_set_says_so():
    one_set = [*twelve_games(), *TIEBREAK_OF_NINE]
    played = points(*one_set, *one_set, *TIEBREAK_OF_NINE, *_games(8))
    structure = rules.build_structure(
        played, ScoringConfig(match_tiebreak=True), rules.parse_score("7-6 6-7 6-3")
    )
    text = next(f.text for f in structure.findings if f.kind == rules.ENTERED_SCORE)
    assert "a tiebreak was found as game 27 (from 3450s), before set 3 (6-3)'s 9 games" in text


def test_set_ends_says_an_entered_score_was_set_aside_rather_than_missing():
    played = points(*_games(16))
    structure = rules.build_structure(played, entered=rules.parse_score("6-4"))
    text = next(f.text for f in structure.findings if f.kind == rules.SET_ENDS)
    assert "with no final score entered" not in text
    assert "the entered score does not fit the games found" in text


def test_a_missing_tiebreak_is_reported_once_however_many_strays_follow():
    # Two single points between games at six-all used to report it three
    # times (2026-12-01 at 3988s, 4018s and 4495s).
    played = points(*twelve_games(), ("A", ["deuce"], "far"), ("B", ["ad"], "near"), ("A", 4))
    structure = rules.build_structure(played, entered=rules.parse_score("7-6(5)"))
    kinds = [f.kind for f in structure.findings]
    assert kinds.count(rules.NOT_A_TIEBREAK) == 1


# --------------------------------------------------------------------------
# A recording that begins part-way through a set, with no score entered
# --------------------------------------------------------------------------


def test_a_tiebreak_after_the_first_recorded_game_is_read_when_its_rotation_fits():
    # 2026-08-18 part 2: one game, then the set-1 tiebreak (eleven points,
    # ends changing after the sixth), then set 2.
    played = points(
        ("A", 4), *_tiebreak_as_tracked("B", "far", length=11), ("A", 4, "far"), ("B", 4, "near")
    )
    structure = rules.build_structure(played)
    tiebreak = structure.games[1]
    assert tiebreak.tiebreak and len(tiebreak.keys) == 11 and tiebreak.trusted
    assert (tiebreak.server, tiebreak.end) == ("B", "far")
    assert [(s.first, s.stop, s.complete) for s in structure.sets] == [
        (0, 2, True), (2, 4, False)
    ]
    assert not structure.dropped and not structure.servers
    text = next(f.text for f in structure.findings if f.kind == rules.OPENING_TIEBREAK)
    assert text.startswith("UNDETERMINED - how set 1 began: no score was entered")
    assert "1 game(s) of the set were recorded before it" in text
    assert text.endswith("What would resolve it: entering the final score.")


def test_a_recording_that_begins_inside_a_tiebreak_says_which_point_it_begins_at():
    played = points(*_tiebreak_as_tracked("A", "near", length=11, missed=(1, 2)), ("B", 4))
    structure = rules.build_structure(played)
    tiebreak = structure.games[0]
    assert tiebreak.tiebreak and len(tiebreak.keys) == 9
    assert (tiebreak.server, tiebreak.end) == ("A", "near")  # point 1's, worked out
    assert not tiebreak.trusted and tiebreak.problem == "points 1-2 before the recording"
    text = next(f.text for f in structure.findings if f.kind == rules.OPENING_TIEBREAK)
    assert "its first recorded point is its point 3, and points 1-2 were not recorded" in text


def test_one_misread_point_leaves_ordinary_games_and_says_what_to_watch():
    runs = _tiebreak_as_tracked("B", "far", length=11)
    runs[3] = ("A", ["ad"], "near")  # point 4 read as the near player's (a walk-in taken for it)
    played = points(("A", 4), *runs)
    structure = rules.build_structure(played)
    assert not any(game.tiebreak for game in structure.games)
    odd = played[4 + 3]
    found = [f for f in structure.findings if f.kind == rules.OPENING_TIEBREAK]
    assert len(found) == 1
    assert found[0].text.startswith(
        f"UNDETERMINED - whether a tiebreak began at {played[4].start:.0f}s"
    )
    assert f"the point at {odd.start:.0f}s is not - it was read as served by player A" in (
        found[0].text
    )
    # The same points with the score entered are not probed at all.
    entered = rules.parse_score("7-6, 6-4")
    scored = rules.build_structure(played, entered=entered)
    assert not any(f.kind == rules.OPENING_TIEBREAK for f in scored.findings)


def test_a_point_with_no_server_or_side_keeps_the_opening_probe_from_fitting():
    runs = _tiebreak_as_tracked("B", "far", length=11)
    runs[3] = (None, ["ad"], "near")
    played = points(("A", 4), *runs)
    text = next(
        f.text for f in rules.build_structure(played).findings
        if f.kind == rules.OPENING_TIEBREAK
    )
    assert "it was read as served with no server from the near end" in text
    sideless = points(("A", [None, "ad", "deuce", "ad"]), ("B", 4))
    assert not any(
        f.kind == rules.OPENING_TIEBREAK for f in rules.build_structure(sideless).findings
    )


def test_ordinary_games_with_no_score_are_read_as_before():
    played = points(*twelve_games(), *TIEBREAK_OF_NINE, ("A", 4))
    structure = rules.build_structure(played)
    assert [game.tiebreak for game in structure.games].count(True) == 1
    assert structure.games[12].tiebreak
    assert not any(f.kind == rules.OPENING_TIEBREAK for f in structure.findings)
