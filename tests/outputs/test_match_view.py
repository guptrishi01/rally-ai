from __future__ import annotations

from outputs import match_view
from outputs.match_view import ScoreState
from stats import scoring
from swingvision_import import games_review
from swingvision_import.records import MatchRecord, PointRecord, SetRecord
from tests.outputs.conftest import build_record


def _score(host=0, guest=0, unknown=0, serving=True, tiebreak=False):
    return ScoreState(1, 1, 1, tiebreak, 0, 0, 0, host, guest, unknown, serving)


def test_statuses_cover_every_review_state(record):
    views = match_view.build_views(record)
    assert [v.status for v in views] == [
        match_view.UNCONFIRMED,
        match_view.SUGGESTION,
        match_view.UNKNOWN,
        match_view.CONFIRMED_HUMAN,
        match_view.CONFIRMED_FOOTAGE,
    ]
    assert match_view.review_status(views[0].point, finalized=True) == match_view.FINALIZED
    plain = PointRecord(1, 1, True, True, "ace")
    assert match_view.review_status(plain) == match_view.AUTO_ACCEPTED


def test_a_suggestion_is_never_the_winner(record):
    views = match_view.build_views(record)
    suggested = views[1]
    assert suggested.winner is None
    assert match_view.suggestion(suggested.point) == {
        "tracked_player_won": False,
        "reason": "leaning Out",
        "basis": "weak_reading",
    }
    # A point that has a winner never carries a suggestion.
    assert match_view.suggestion(views[0].point) is None
    assert match_view.suggestion(views[2].point) is None


def test_score_counts_unknown_points_instead_of_hiding_them(record):
    views = match_view.build_views(record)
    fourth = views[3].score
    assert (fourth.points_host, fourth.points_guest, fourth.points_unknown) == (1, 0, 2)
    assert fourth.game_score_text() is None
    assert fourth.break_point() is None
    second_game = views[4].score
    # Game 1 has points with no winner, so it is not known to be won.
    assert (second_game.games_host, second_game.games_guest) == (0, 0)
    assert second_game.games_unknown == 1
    assert second_game.game_score_text() == ("0", "0")
    assert second_game.break_point() is False


def test_point_times_include_the_folded_fault(record):
    view = match_view.build_views(record)[1]
    assert view.attempts == (2, 3)
    assert view.start == 20.0 and view.rally_start == 24.0 and view.end == 25.0
    assert view.rally_length == 2
    owner = match_view.attempt_owner(match_view.build_views(record))
    assert owner[2] == ("s1g1p2", "fault") and owner[3] == ("s1g1p2", "rally")
    assert 6 not in owner


def test_game_score_text_and_break_points():
    assert _score(3, 3).game_score_text() == ("40", "40")
    assert _score(4, 3).game_score_text() == ("AD", "40")
    assert _score(3, 4).game_score_text() == ("40", "AD")
    assert _score(2, 1).game_score_text() == ("30", "15")
    assert _score(6, 5, tiebreak=True).game_score_text() == ("6", "5")
    assert _score(1, 3, serving=True).break_point() is True
    assert _score(3, 1, serving=False).break_point() is True
    assert _score(3, 3, serving=True).break_point() is False
    assert _score(6, 6, tiebreak=True).break_point() is False


def test_game_winners_follow_the_points_by_the_rules_then_a_decision(record):
    winners = match_view.game_winners(record)
    # No last-point rule and no tracker rules block: game 1 has unknown
    # points, game 2 is one point - neither is finished.
    assert winners == {(1, 1): (None, "unfinished"), (1, 2): (None, "unfinished")}
    for point in record.sets[0].points[:4]:
        point.point_won, point.point_end_type = True, "winner"
    games_review.apply_action(record, {"action": "game_won", "point": 7, "winner": "guest"})
    assert match_view.game_winners(record) == {
        (1, 1): (True, "points"),
        (1, 2): (False, "decision"),
    }


def test_a_finalized_decision_is_read_from_the_last_points_notes():
    points = [PointRecord(1, n, True, True, "winner", notes=None) for n in range(1, 3)] + [
        PointRecord(2, 1, False, False, "unforced_error", notes=scoring.DECIDED_LOST_NOTE)
    ]
    record = MatchRecord(
        date="d", opponent="o", result="W", sets=[SetRecord(1, 0, 1, False, points)]
    )
    assert match_view.game_winners(record) == {
        (1, 1): (None, "unfinished"),
        (1, 2): (False, "decision"),
    }


def test_a_match_tiebreak_set_is_played_to_ten():
    wins = [True] * 7
    points = [
        PointRecord(1, n, n % 2 == 0, w, "winner", is_tiebreak_game=True)
        for n, w in enumerate(wins, start=1)
    ]
    record = MatchRecord(
        date="d", opponent="o", result="W", sets=[SetRecord(3, 1, 0, True, points)]
    )
    assert match_view.game_winners(record)[(3, 1)] == (None, "unfinished")
    points += [PointRecord(1, n, True, True, "winner", is_tiebreak_game=True) for n in (8, 9, 10)]
    assert match_view.game_winners(record)[(3, 1)] == (True, "points")


def test_a_staged_game_reshaped_or_wholly_not_played_is_counted_by_its_points(record):
    for point in record.sets[0].points:
        point.point_won, point.point_end_type = True, "winner"
    games_review.apply_action(record, {"action": "split", "before": 4})
    games_review.apply_action(record, {"action": "not_played", "point": 7})
    winners = match_view.game_winners(record)
    assert winners == {(1, 1): (True, "points"), (1, 2): (None, "unfinished")}
    merged = build_record()
    for point in merged.sets[0].points:
        point.point_won, point.point_end_type = True, "winner"
    games_review.apply_action(merged, {"action": "merge", "before": 7})
    assert match_view.game_winners(merged) == winners


def test_names_and_blocks(record):
    assert match_view.host_name(record) == "Pat Host"
    assert match_view.guest_name(record) == "Opponent"
    assert sorted(match_view.attempt_blocks(record)) == [1, 2, 3, 4, 5, 6, 7]
    record.tracking = None
    assert match_view.host_name(record) == "Tracked player"
    assert match_view.attempt_blocks(record) == {}
    assert match_view.winner_basis(PointRecord(1, 1, True, True, "ace")) is None
    assert match_view.winner_basis(record.sets[0].points[0]) == "seen"


def test_in_no_ad_the_deciding_point_is_a_break_point():
    """Stats count the 3-3 point as a break point in no-ad; the export must too."""
    no_ad = ScoreState(1, 1, 7, False, 0, 0, 0, 3, 3, 0, True, ad_scoring=False)
    assert no_ad.break_point() is True
    assert _score(3, 3, serving=True).break_point() is False


def test_build_views_reads_the_match_format_for_break_points():
    points = [
        PointRecord(1, n, True, n % 2 == 0, "winner" if n % 2 == 0 else "unforced_error")
        for n in range(1, 8)
    ]
    for point in points:
        point.needs_review = False
    record = MatchRecord("2026-12-01", "Opp", "W", sets=[SetRecord(1, 1, 0, False, points)])
    record.ad_scoring = False
    seventh = match_view.build_views(record)[6].score
    assert (seventh.points_host, seventh.points_guest) == (3, 3)
    assert seventh.break_point() is True
