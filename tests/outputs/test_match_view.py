from __future__ import annotations

from outputs import match_view
from outputs.match_view import ScoreState
from swingvision_import.records import PointRecord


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
    assert (second_game.games_host, second_game.games_guest) == (1, 0)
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


def test_game_winners_fall_back_to_the_rules_block(record):
    record.sets[0].points[3].point_won = None  # the game's last point unknown
    winners = match_view.game_winners(record)
    assert winners[(1, 1)] == (True, "rules")
    assert winners[(1, 2)] == (False, "last_point")
    record.tracking["score"] = {}
    assert match_view.game_winners(record)[(1, 1)] == (None, "unknown")


def test_names_and_blocks(record):
    assert match_view.host_name(record) == "Pat Host"
    assert match_view.guest_name(record) == "Opponent"
    assert sorted(match_view.attempt_blocks(record)) == [1, 2, 3, 4, 5, 6, 7]
    record.tracking = None
    assert match_view.host_name(record) == "Tracked player"
    assert match_view.attempt_blocks(record) == {}
    assert match_view.winner_basis(PointRecord(1, 1, True, True, "ace")) is None
    assert match_view.winner_basis(record.sets[0].points[0]) == "seen"
