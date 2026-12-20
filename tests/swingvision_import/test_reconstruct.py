from __future__ import annotations

from dataclasses import replace

import pytest

from swingvision_import.raw import RawShotRow
from swingvision_import.reconstruct import (
    ReconstructedPoint,
    assign_boundaries_by_server,
    assign_game_set_boundaries,
    build_shot_pattern_summary,
    group_shots_by_point,
    is_second_serve_attempt,
    merge_shots,
    reconstruct_all,
    reconstruct_point,
)

HOST = "Tamsin Vale"
GUEST = "Opponent"


def _shot(point, shot, player, shot_type, stroke, result) -> RawShotRow:
    return RawShotRow(point, shot, player, shot_type, stroke, result)


def test_reconstruct_point_clean_host_winner_at_the_serve():
    shots = [
        _shot(1, 1, HOST, "first_serve", "Serve", "In"),
        _shot(1, 2, GUEST, "first_return", "Forehand", "In"),
        _shot(1, 3, HOST, "serve_plus_one", "Forehand", "In"),
    ]

    point = reconstruct_point(1, shots, HOST)

    assert point.is_serving is True
    assert point.point_won is True
    assert point.point_end_type == "winner"


def test_reconstruct_point_host_unforced_error_after_own_serve():
    shots = [
        _shot(1, 1, HOST, "first_serve", "Serve", "In"),
        _shot(1, 2, GUEST, "first_return", "Forehand", "In"),
        _shot(1, 3, HOST, "in_play", "Backhand", "Net"),
    ]

    point = reconstruct_point(1, shots, HOST)

    assert point.point_won is False
    assert point.point_end_type == "unforced_error"


def test_reconstruct_point_ace():
    shots = [_shot(5, 1, HOST, "first_serve", "Serve", "In")]

    point = reconstruct_point(5, shots, HOST)

    assert point.point_end_type == "ace"
    assert point.point_won is True


def test_reconstruct_point_double_fault_ignores_the_ambiguous_trailing_shot():
    # Mirrors the real, confirmed-ambiguous pattern: a second_serve marked
    # Out (a fault) followed by a second_return shot in the same point,
    # which shouldn't happen if the serve genuinely faulted. The serve
    # shot's own Result is authoritative regardless.
    shots = [
        _shot(6, 1, HOST, "second_serve", "Serve", "Out"),
        _shot(6, 2, GUEST, "second_return", "Backhand", "In"),
    ]

    point = reconstruct_point(6, shots, HOST)

    assert point.point_end_type == "double_fault"
    assert point.point_won is False


def test_reconstruct_point_net_approach_via_volley_stroke():
    shots = [
        _shot(1, 1, GUEST, "first_serve", "Serve", "In"),
        _shot(1, 2, HOST, "first_return", "Forehand", "In"),
        _shot(1, 3, GUEST, "serve_plus_one", "Forehand", "In"),
        _shot(1, 4, HOST, "in_play", "Forehand Volley", "In"),
    ]

    point = reconstruct_point(1, shots, HOST)

    assert point.net_approach is True


def test_reconstruct_point_no_net_approach_without_a_volley_or_overhead():
    shots = [
        _shot(1, 1, HOST, "first_serve", "Serve", "In"),
        _shot(1, 2, GUEST, "first_return", "Forehand", "Net"),
    ]

    point = reconstruct_point(1, shots, HOST)

    assert point.net_approach is False


def test_reconstruct_point_returns_none_for_a_gap():
    assert reconstruct_point(4, [], HOST) is None


def test_reconstruct_point_return_winner_when_the_point_ends_at_the_return():
    shots = [
        _shot(1, 1, GUEST, "first_serve", "Serve", "In"),
        _shot(1, 2, HOST, "first_return", "Forehand", "In"),
    ]

    point = reconstruct_point(1, shots, HOST)

    assert point.is_serving is False
    assert point.point_end_type == "return_winner"


def test_reconstruct_point_return_error_when_the_return_itself_misses():
    shots = [
        _shot(1, 1, GUEST, "first_serve", "Serve", "In"),
        _shot(1, 2, HOST, "first_return", "Forehand", "Net"),
    ]

    point = reconstruct_point(1, shots, HOST)

    assert point.point_end_type == "return_error"


def test_reconstruct_point_uses_generic_winner_not_return_winner_past_the_return():
    shots = [
        _shot(1, 1, GUEST, "first_serve", "Serve", "In"),
        _shot(1, 2, HOST, "first_return", "Forehand", "In"),
        _shot(1, 3, GUEST, "serve_plus_one", "Forehand", "In"),
        _shot(1, 4, HOST, "return_plus_one", "Backhand", "In"),
    ]

    point = reconstruct_point(1, shots, HOST)

    assert point.point_end_type == "winner"


def test_group_shots_by_point_sorts_by_shot_number():
    shots = [
        _shot(1, 2, HOST, "first_return", "Forehand", "In"),
        _shot(1, 1, GUEST, "first_serve", "Serve", "In"),
        _shot(2, 1, HOST, "first_serve", "Serve", "In"),
    ]

    grouped = group_shots_by_point(shots)

    assert [s.shot_number for s in grouped[1]] == [1, 2]
    assert list(grouped[2]) == [shots[2]]


def _point(point_won: bool) -> ReconstructedPoint:
    return ReconstructedPoint(
        point_number=0,
        is_serving=True,
        point_won=point_won,
        first_serve_in=True,
        second_serve_in=None,
        point_end_type="winner" if point_won else "unforced_error",
        net_approach=False,
    )


def _quick_game(host_wins: bool) -> list[ReconstructedPoint]:
    """4 points, all won by one side - the fastest possible game."""
    return [_point(host_wins) for _ in range(4)]


def test_assign_game_set_boundaries_numbers_points_within_a_game():
    sets = assign_game_set_boundaries(_quick_game(host_wins=True))

    assert len(sets) == 1
    assert sets[0].games_won == 1
    assert sets[0].games_lost == 0
    assert [p.point_number for p in sets[0].points] == [1, 2, 3, 4]
    assert all(p.game_number == 1 for p in sets[0].points)
    assert all(not p.is_tiebreak_game for p in sets[0].points)


def test_assign_game_set_boundaries_handles_a_deuce_game():
    # 3-3 (deuce), then host wins the next two points to close the game.
    points = [_point(True), _point(False), _point(True), _point(False), _point(True), _point(False)]
    points += [_point(True), _point(True)]

    sets = assign_game_set_boundaries(points)

    assert len(sets) == 1
    assert sets[0].games_won == 1
    assert sets[0].games_lost == 0
    assert len(sets[0].points) == 8


def test_assign_game_set_boundaries_flags_points_in_a_six_all_tiebreak():
    # 6 games to host, 6 to guest (4 points each, alternating), then a
    # tiebreak-game's worth of points on top.
    points: list[ReconstructedPoint] = []
    for i in range(12):
        points += _quick_game(host_wins=(i % 2 == 0))
    tiebreak_points = [_point(True) for _ in range(7)]
    points += tiebreak_points

    sets = assign_game_set_boundaries(points)

    # 12 regular games (6-6) plus a completed 7-0 tiebreak game -> the set
    # closes 7-6 to host.
    assert len(sets) == 1
    assert sets[0].games_won == 7
    assert sets[0].games_lost == 6
    assert sets[0].is_tiebreak_set is True
    tiebreak_game_points = [p for p in sets[0].points if p.game_number == 13]
    assert len(tiebreak_game_points) == 7
    assert all(p.is_tiebreak_game for p in tiebreak_game_points)
    non_tiebreak_points = [p for p in sets[0].points if p.game_number != 13]
    assert all(not p.is_tiebreak_game for p in non_tiebreak_points)


def test_assign_game_set_boundaries_leaves_a_trailing_partial_game_uncounted_as_a_set():
    # Only 2 points played in game 1 - an interrupted recording. Still
    # returned as a (partial) set rather than dropped.
    sets = assign_game_set_boundaries([_point(True), _point(False)])

    assert len(sets) == 1
    assert len(sets[0].points) == 2
    assert sets[0].games_won == 0
    assert sets[0].games_lost == 0


def test_assign_game_set_boundaries_no_ad_scoring_wins_at_four_regardless_of_margin():
    # 3-3 (deuce under ad-scoring), then one more point - under no-ad this
    # wins the game outright at 4-3, not requiring a 2-point margin.
    points = [_point(True), _point(False), _point(True), _point(False), _point(True), _point(False)]
    points.append(_point(True))

    sets = assign_game_set_boundaries(points, ad_scoring=False)

    assert len(sets) == 1
    assert sets[0].games_won == 1
    assert len(sets[0].points) == 7


def test_reconstruct_all_skips_gaps_and_reports_them():
    shots = [
        _shot(1, 1, HOST, "first_serve", "Serve", "In"),
        # Point 2: a gap, no shots at all.
        _shot(3, 1, HOST, "first_serve", "Serve", "In"),
    ]

    result = reconstruct_all(shots, HOST)

    assert result.skipped_points == [2]
    assert result.excluded_points == []
    total_points = sum(len(s.points) for s in result.sets)
    assert total_points == 2


def test_reconstruct_all_excludes_points_with_no_rally_shot_but_does_not_skip_them():
    # Point 2 here is exactly the real pattern found in production data: the
    # host feeds a ball across (Type=="none") and the guest nets it back -
    # never a served point, so it must not be treated as a gap or as a real
    # point that shifts subsequent point/game numbering.
    shots = [
        _shot(1, 1, HOST, "first_serve", "Serve", "In"),
        _shot(1, 2, GUEST, "first_return", "Forehand", "Net"),
        _shot(2, 0, HOST, "none", "Feed", "In"),
        _shot(2, 1, GUEST, "none", "Backhand", "Net"),
        _shot(3, 1, HOST, "first_serve", "Serve", "In"),
        _shot(3, 2, GUEST, "first_return", "Forehand", "Net"),
    ]

    result = reconstruct_all(shots, HOST)

    assert result.excluded_points == [2]
    assert result.skipped_points == []
    total_points = sum(len(s.points) for s in result.sets)
    assert total_points == 2
    assert (result.shot_rows, result.rally_typed_shots) == (6, 4)
    assert result.no_rally_types is False


def test_reconstruct_all_says_when_no_shot_carries_a_rally_type(caplog):
    # Every shot tracked, but the Type column is "none" throughout: nothing
    # is invented from Stroke, so there are no points, and that is reported.
    shots = [
        _shot(1, 1, HOST, "none", "Serve", "In"),
        _shot(1, 2, GUEST, "none", "Backhand", "Net"),
        _shot(2, 1, GUEST, "none", "Serve", "In"),
    ]

    with caplog.at_level("WARNING", logger="swingvision_import.reconstruct"):
        result = reconstruct_all(shots, HOST, boundaries="serve")

    assert result.points == []
    assert result.sets == []
    assert result.excluded_points == [1, 2]
    assert (result.shot_rows, result.rally_typed_shots) == (3, 0)
    assert result.no_rally_types is True
    assert "None of the 3 shot(s) carries a rally-type Type" in caplog.text


def test_an_empty_shot_list_is_not_reported_as_missing_types():
    result = reconstruct_all([], HOST, boundaries="serve")

    assert result.shot_rows == 0
    assert result.no_rally_types is False


def _reconstructed_point(point_number: int, point_won: bool) -> ReconstructedPoint:
    return ReconstructedPoint(
        point_number=point_number,
        is_serving=True,
        point_won=point_won,
        first_serve_in=True,
        second_serve_in=None,
        point_end_type="winner" if point_won else "unforced_error",
        net_approach=False,
    )


def test_build_shot_pattern_summary_returns_none_for_no_points():
    assert build_shot_pattern_summary([], {}) is None


def test_build_shot_pattern_summary_computes_rally_length_and_win_rate_split():
    points = [
        _reconstructed_point(1, point_won=True),  # 2 shots -> short, won
        _reconstructed_point(2, point_won=False),  # 3 shots -> short, lost
        _reconstructed_point(3, point_won=True),  # 6 shots -> long, won
        _reconstructed_point(4, point_won=False),  # 8 shots -> long, lost
    ]
    shots_by_point = {
        1: [_shot(1, i, HOST, "in_play", "Forehand", "In") for i in range(2)],
        2: [_shot(2, i, HOST, "in_play", "Forehand", "In") for i in range(3)],
        3: [_shot(3, i, HOST, "in_play", "Forehand", "In") for i in range(6)],
        4: [_shot(4, i, HOST, "in_play", "Forehand", "In") for i in range(8)],
    }

    summary = build_shot_pattern_summary(points, shots_by_point)

    assert summary == {
        "avg_rally_length": 4.75,
        "rally_win_rate_short": 50.0,
        "rally_win_rate_long": 50.0,
    }


def test_build_shot_pattern_summary_leaves_a_point_with_no_winner_out_of_the_win_rates():
    points = [
        _reconstructed_point(1, point_won=True),  # 2 shots -> short, won
        _reconstructed_point(2, point_won=None),  # 6 shots, winner unknown
    ]
    shots_by_point = {
        1: [_shot(1, i, HOST, "in_play", "Forehand", "In") for i in range(2)],
        2: [_shot(2, i, HOST, "in_play", "Forehand", "In") for i in range(6)],
    }

    summary = build_shot_pattern_summary(points, shots_by_point)

    # Its length still counts; it is neither a won nor a lost long rally.
    assert summary == {
        "avg_rally_length": 4.0,
        "rally_win_rate_short": 100.0,
        "rally_win_rate_long": 0.0,
    }


def test_build_shot_pattern_summary_treats_a_missing_shot_lookup_as_zero_length():
    points = [_reconstructed_point(1, point_won=True)]

    summary = build_shot_pattern_summary(points, shots_by_point={})

    assert summary["avg_rally_length"] == 0.0
    assert summary["rally_win_rate_short"] == 100.0
    assert summary["rally_win_rate_long"] == 0.0


def test_merge_shots_shifts_later_files_point_numbers_to_continue_the_sequence():
    file1 = [
        _shot(1, 1, HOST, "first_serve", "Serve", "In"),
        _shot(2, 1, HOST, "first_serve", "Serve", "In"),
    ]
    file2 = [
        # This file's own Point counter restarts from 1, like a real
        # second-half export.
        _shot(1, 1, GUEST, "first_serve", "Serve", "In"),
        _shot(2, 1, GUEST, "first_serve", "Serve", "In"),
    ]

    merged = merge_shots([file1, file2])

    assert [s.point_number for s in merged] == [1, 2, 3, 4]
    # Original per-shot data is otherwise untouched.
    assert merged[2].player == GUEST


def test_merge_shots_with_a_single_file_leaves_point_numbers_unchanged():
    file1 = [_shot(1, 1, HOST, "first_serve", "Serve", "In")]

    merged = merge_shots([file1])

    assert [s.point_number for s in merged] == [1]


def test_merge_shots_handles_an_empty_file_without_disrupting_the_offset():
    file1 = [_shot(1, 1, HOST, "first_serve", "Serve", "In")]
    empty_file: list[RawShotRow] = []
    file2 = [_shot(1, 1, GUEST, "first_serve", "Serve", "In")]

    merged = merge_shots([file1, empty_file, file2])

    assert [s.point_number for s in merged] == [1, 2]


def _serve(point, player, shot_type, result, zone=None) -> RawShotRow:
    return RawShotRow(point, 1, player, shot_type, "Serve", result, hit_zone=zone)


def test_a_fault_and_the_serve_after_it_from_the_same_side_are_one_point():
    # The real pattern: SwingVision numbers each serve attempt as its own
    # "point", and here labels both attempts first_serve.
    shots = [
        _serve(1, HOST, "first_serve", "Out", "deuce"),
        _serve(2, HOST, "first_serve", "In", "deuce"),
        _shot(2, 2, GUEST, "first_return", "Forehand", "Net"),
        _serve(3, HOST, "first_serve", "In", "ad"),
    ]

    result = reconstruct_all(shots, HOST)

    assert result.merged_fault_points == [1]
    assert [p.point_number for p in result.points] == [2, 3]
    merged = result.points[0]
    assert merged.first_serve_in is False
    assert merged.second_serve_in is True
    assert merged.point_won is True


def test_a_fault_then_a_missed_second_serve_is_a_double_fault():
    shots = [
        _serve(1, HOST, "first_serve", "Net", "ad"),
        _serve(2, HOST, "second_serve", "Out", "ad"),
    ]

    result = reconstruct_all(shots, HOST)

    assert len(result.points) == 1
    assert result.points[0].point_end_type == "double_fault"
    assert result.points[0].point_won is False


def test_a_fault_returned_anyway_still_folds_into_the_second_serve():
    # A returner often hits a faulted serve back; the stray return must not
    # make the fault a point of its own.
    shots = [
        _serve(1, HOST, "first_serve", "Out", "deuce"),
        _shot(1, 2, GUEST, "first_return", "Backhand", "In"),
        _serve(2, HOST, "first_serve", "In", "deuce"),
    ]

    assert reconstruct_all(shots, HOST).merged_fault_points == [1]


def test_serves_from_alternating_sides_are_separate_points():
    shots = [
        _serve(1, HOST, "first_serve", "Out", "deuce"),
        _serve(2, HOST, "first_serve", "In", "ad"),
    ]

    result = reconstruct_all(shots, HOST)

    assert result.merged_fault_points == []
    assert len(result.points) == 2


def test_a_first_serve_that_landed_in_is_not_folded_into_the_next_serve():
    # Same side twice with the first serve in is a let or a tracking slip -
    # ambiguous, so it is left as two points for the reviewer.
    previous = [_serve(1, HOST, "first_serve", "In", "deuce")]
    current = [_serve(2, HOST, "first_serve", "In", "deuce")]

    assert is_second_serve_attempt(previous, current) is False


def test_swingvisions_own_second_serve_label_outweighs_an_in_first_serve():
    previous = [_serve(1, HOST, "first_serve", "In", "deuce")]
    current = [_serve(2, HOST, "second_serve", "In", "deuce")]

    assert is_second_serve_attempt(previous, current) is True


def test_different_servers_are_never_one_point():
    previous = [_serve(1, HOST, "first_serve", "Out", "deuce")]
    current = [_serve(2, GUEST, "second_serve", "In", "deuce")]

    assert is_second_serve_attempt(previous, current) is False


def test_attempts_from_different_export_parts_are_never_one_point():
    previous = [_serve(1, HOST, "first_serve", "Out", "deuce")]
    current = [
        RawShotRow(2, 1, HOST, "second_serve", "Serve", "In", hit_zone="deuce", source_part=1)
    ]

    assert is_second_serve_attempt(previous, current) is False


def test_without_a_serving_side_the_second_serve_label_decides():
    fault = [_serve(1, HOST, "first_serve", "Out")]

    assert is_second_serve_attempt(fault, [_serve(2, HOST, "second_serve", "In")]) is True
    assert is_second_serve_attempt(fault, [_serve(2, HOST, "first_serve", "In")]) is False


def test_an_attempt_with_no_serve_is_never_a_second_serve():
    previous = [_serve(1, HOST, "first_serve", "Out", "deuce")]
    current = [_shot(2, 1, GUEST, "in_play", "Forehand", "In")]

    assert is_second_serve_attempt(previous, current) is False


def test_a_third_attempt_starts_a_new_point():
    # Fault, fault (a double fault), then the next point's serve: only the
    # first pair is one point.
    shots = [
        _serve(1, HOST, "first_serve", "Out", "deuce"),
        _serve(2, HOST, "second_serve", "Out", "deuce"),
        _serve(3, HOST, "first_serve", "In", "ad"),
    ]

    result = reconstruct_all(shots, HOST)

    assert result.merged_fault_points == [1]
    assert [p.point_end_type for p in result.points] == ["double_fault", "ace"]


# ---------------------------------------------------------------------------
# What the players did next outranks a serve's own Result cell
# ---------------------------------------------------------------------------


def test_a_serve_marked_out_that_the_server_played_on_from_was_in():
    # Real export, point 2: a first-serve fault, then a serve marked "Out"
    # with a five-shot rally behind it. That read as a double fault the
    # server won - a pair the point table's own CHECK constraint rejects.
    shots = [
        _serve(1, HOST, "first_serve", "Out", "deuce"),
        _serve(2, HOST, "first_serve", "Out", "deuce"),
        RawShotRow(2, 2, GUEST, "first_return", "Forehand", "In"),
        RawShotRow(2, 3, HOST, "serve_plus_one", "Forehand", "In"),
    ]

    point = reconstruct_all(shots, HOST).points[0]

    assert point.point_end_type == "winner"
    assert point.point_won is True
    assert point.first_serve_in is False
    assert point.second_serve_in is True


def test_a_double_fault_is_lost_even_when_the_fault_was_hit_back_into_the_net():
    shots = [
        _shot(6, 1, HOST, "second_serve", "Serve", "Out"),
        _shot(6, 2, GUEST, "second_return", "Backhand", "Net"),
    ]

    point = reconstruct_point(6, shots, HOST)

    assert point.point_end_type == "double_fault"
    assert point.point_won is False


def test_the_opponents_double_fault_is_won_even_when_we_hit_the_fault_out():
    shots = [
        _shot(6, 1, GUEST, "second_serve", "Serve", "Net"),
        _shot(6, 2, HOST, "second_return", "Backhand", "Out"),
    ]

    point = reconstruct_point(6, shots, HOST)

    assert point.point_end_type == "return_winner"
    assert point.point_won is True


def test_an_unreturned_second_serve_after_a_fault_is_an_ace():
    shots = [
        _serve(1, HOST, "first_serve", "Net", "ad"),
        _serve(2, HOST, "second_serve", "In", "ad"),
    ]

    point = reconstruct_all(shots, HOST).points[0]

    assert point.point_end_type == "ace"
    assert point.point_won is True


# --------------------------------------------------------------------------
# Chains of serve attempts (fold_chains) - what the independent tracker passes
# --------------------------------------------------------------------------


def test_a_let_after_a_fault_is_still_one_point_when_chains_are_folded():
    shots = [
        _serve(1, HOST, "first_serve", "Net", "deuce"),
        _serve(2, HOST, "second_serve", "Net", "deuce"),  # replayed: a let
        _serve(3, HOST, "second_serve", "In", "deuce"),
        _shot(3, 2, GUEST, "second_return", "Forehand", "Out"),
        _serve(4, HOST, "first_serve", "In", "ad"),
    ]
    chained = reconstruct_all(shots, HOST, fold_chains=True)
    assert [p.point_number for p in chained.points] == [3, 4]
    assert chained.merged_fault_points == [1, 2]
    first = chained.points[0]
    assert (first.first_serve_in, first.second_serve_in, first.point_won) == (False, True, True)
    # Today's behaviour for SwingVision exports is unchanged: the pair folds, the third stands.
    plain = reconstruct_all(shots, HOST)
    assert [p.point_number for p in plain.points] == [2, 3, 4]
    assert plain.merged_fault_points == [1]


def test_a_producer_that_labels_its_own_second_serves_is_taken_at_its_word():
    # Two points running from the same side, 40s apart, the first serve's
    # landing not seen: on a SwingVision export that reads as a fault and
    # its second serve. The tracker decides that itself and labels it.
    shots = [
        _serve(1, HOST, "first_serve", None, "deuce"),
        _serve(2, HOST, "first_serve", "In", "deuce"),
        _serve(3, HOST, "first_serve", "In", "ad"),
        _serve(4, HOST, "second_serve", "In", "deuce"),  # labelled, though the sides differ
    ]
    plain = reconstruct_all(shots, HOST)
    assert plain.merged_fault_points == [1]
    trusted = reconstruct_all(shots, HOST, trust_serve_labels=True)
    assert [p.point_number for p in trusted.points] == [1, 2, 4]
    assert trusted.merged_fault_points == [3]
    assert is_second_serve_attempt(shots[:1], shots[1:2], trust_labels=True) is False
    assert is_second_serve_attempt(shots[2:3], shots[3:], trust_labels=True) is True
    other = [_serve(5, GUEST, "second_serve", "In", "deuce")]
    assert is_second_serve_attempt(shots[3:], other, trust_labels=True) is False


def test_a_chain_at_the_end_of_the_match_is_closed_as_one_point():
    shots = [
        _serve(1, HOST, "first_serve", "Net", "deuce"),
        _serve(2, HOST, "second_serve", "Net", "deuce"),
        _serve(3, HOST, "second_serve", "Net", "deuce"),
    ]
    result = reconstruct_all(shots, HOST, fold_chains=True)
    (point,) = result.points
    assert point.point_number == 3 and point.point_end_type == "double_fault"
    assert result.merged_fault_points == [1, 2]


# --------------------------------------------------------------------------
# Game boundaries from who served (boundaries="serve")
# --------------------------------------------------------------------------


def _served(serving: bool, won: bool) -> ReconstructedPoint:
    return ReconstructedPoint(
        point_number=0,
        is_serving=serving,
        point_won=won,
        first_serve_in=True,
        second_serve_in=None,
        point_end_type="winner",
        net_approach=False,
    )


def _game_of(serving: bool, host_wins: bool, points: int = 4) -> list[ReconstructedPoint]:
    """One game: `points` points with one server, its winner taking all but (points - 4)."""
    lost = [_served(serving, not host_wins)] * (points - 4)
    return lost + [_served(serving, host_wins)] * 4


def _games(points):
    return [(s.games_won, s.games_lost, s.is_tiebreak_set, len(s.points)) for s in points]


def test_a_change_of_server_is_a_game_boundary():
    points = []
    for game in range(8):  # the host wins every game but the sixth and the eighth
        host_wins = game not in (5, 7)
        points += _game_of(game % 2 == 0, host_wins, points=6 if game == 2 else 4)
    sets = assign_boundaries_by_server(points)
    # 6-1 after seven games ends the set; the eighth game opens the next.
    assert _games(sets) == [(6, 1, False, 30), (0, 1, False, 4)]
    assert [p.game_number for p in sets[0].points[:5]] == [1, 1, 1, 1, 2]
    assert [p.point_number for p in sets[0].points[8:14]] == [1, 2, 3, 4, 5, 6]


def test_one_wrong_winner_does_not_move_the_boundaries_as_replaying_the_score_does():
    points = []
    for game in range(6):
        points += _game_of(game % 2 == 0, True)
    points[1] = _served(True, False)  # one point of the first game misread
    assert _games(assign_boundaries_by_server(points)) == [(6, 0, False, 24)]
    assert _games(assign_game_set_boundaries(points)) != [(6, 0, False, 24)]


def test_a_single_point_by_the_other_server_stays_inside_the_game():
    points = _game_of(True, True)[:2] + [_served(False, False)] + _game_of(True, True)[:3]
    points += _game_of(False, False)
    sets = assign_boundaries_by_server(points)
    assert [p.game_number for p in sets[0].points] == [1] * 6 + [2] * 4
    assert (sets[0].games_won, sets[0].games_lost) == (1, 1)


def test_a_game_tied_on_misread_points_goes_to_whoever_won_its_last_point():
    points = [_served(True, True), _served(True, False), _served(True, False), _served(True, True)]
    points += _game_of(False, True)
    sets = assign_boundaries_by_server(points)
    assert (sets[0].games_won, sets[0].games_lost) == (2, 0)


def _tiebreak(turns, host_first=True, host_wins=True):
    points, serving = [], host_first
    for count in turns:
        points += [_served(serving, host_wins)] * count
        serving = not serving
    return points


def test_twelve_games_into_short_turns_of_serve_is_a_tiebreak_set():
    twelve = []
    for game in range(12):
        twelve += _game_of(game % 2 == 0, True)  # the winners are read as all the host's...
    points = twelve + _tiebreak([1, 2, 2, 2]) + _game_of(True, False) + _game_of(False, False)
    sets = assign_boundaries_by_server(points)
    # ...yet the set is not closed at 6-0: twelve games then a tiebreak is 7-6.
    assert _games(sets) == [(7, 6, True, 55), (0, 2, False, 8)]
    assert [p.is_tiebreak_game for p in sets[0].points[-7:]] == [True] * 7
    assert sets[0].points[-1].game_number == 13
    lost = twelve + _tiebreak([1, 2, 2, 2], host_wins=False) + _game_of(True, False)
    assert _games(assign_boundaries_by_server(lost))[0] == (6, 7, True, 55)


def test_a_tiebreak_turn_left_open_runs_into_the_next_sets_first_game():
    twelve = []
    for game in range(12):
        twelve += _game_of(game % 2 == 0, game % 2 == 0)
    # 1,2,2,2 = seven points, then the same server serves on: two more
    # tiebreak points (7-2) and a game of four.
    points = twelve + _tiebreak([1, 2, 2, 2])[:5] + [_served(False, False)] * 2
    points += [_served(True, True)] * 2 + _game_of(True, True) + _game_of(False, False)
    sets = assign_boundaries_by_server(points)
    assert _games(sets)[0] == (7, 6, True, 48 + 9)
    assert _games(sets)[1] == (1, 1, False, 8)
    # With no score that ends a tiebreak, the open turn belongs to the next game.
    unfinished = twelve + _tiebreak([1, 2, 2, 2], host_wins=False)[:5]
    unfinished += [_served(False, True)] * 2 + [_served(True, True)] * 6
    assert len(assign_boundaries_by_server(unfinished)[0].points) == 48 + 7


def test_a_seven_nil_tiebreak_followed_by_another_set_keeps_its_first_point():
    twelve = []
    for game in range(12):
        twelve += _game_of(game % 2 == 0, game % 2 == 0)
    # 7-0 to the host, served H, G G, H H, G G. The guest received first, so
    # the guest opens set 2: the tiebreak's last turn and set 2's first game
    # are one run of six serves, leaving only five tiebreak points apart.
    points = twelve + _tiebreak([1, 2, 2, 2]) + _game_of(False, False) + _game_of(True, True)
    sets = assign_boundaries_by_server(points)
    # Before the fix the tiebreak's first point joined game 12 (five points)
    # and the set closed 7-6 with no tiebreak marked.
    assert _games(sets) == [(7, 6, True, 55), (1, 1, False, 8)]
    assert [p.game_number for p in sets[0].points[-8:]] == [12] + [13] * 7
    assert [p.is_tiebreak_game for p in sets[0].points[-7:]] == [True] * 7
    # Only the score can say the run's first two serves finish it: with one of
    # the five read the other way (4-1) nothing finishes, and no tiebreak is
    # claimed - the Games & sets step lists the set instead.
    misread = list(points)
    misread[49] = _served(False, False)
    sets = assign_boundaries_by_server(misread)
    assert not any(p.is_tiebreak_game for s in sets for p in s.points)


def test_short_turns_before_twelve_games_are_not_a_tiebreak():
    points = _game_of(True, True) + _tiebreak([1, 2, 2, 2], host_first=False)
    sets = assign_boundaries_by_server(points)
    assert not any(p.is_tiebreak_game for p in sets[0].points)
    # A match of eleven games has no twelfth to run into a tiebreak.
    eleven = []
    for game in range(11):
        eleven += _game_of(game % 2 == 0, game % 2 == 0)
    assert not assign_boundaries_by_server(eleven)[0].is_tiebreak_set
    # Twelve games that run into a thirteenth game, not a tiebreak: 7-5.
    seven_five = []
    for game in range(14):
        seven_five += _game_of(game % 2 == 0, game % 2 == 0 or game == 11)
    assert _games(assign_boundaries_by_server(seven_five)) == [
        (7, 5, False, 48),
        (1, 1, False, 8),
    ]


def test_a_last_game_that_was_not_played_out_is_left_uncounted():
    points = _game_of(True, True) + [_served(False, False)] * 2
    sets = assign_boundaries_by_server(points)
    assert _games(sets) == [(1, 0, False, 6)]
    assert assign_boundaries_by_server([]) == []


def test_reconstruct_all_takes_boundaries_from_serves_when_asked():
    shots = []
    for point in range(1, 9):
        server = HOST if point <= 4 else GUEST
        shots.append(_shot(point, 1, server, "first_serve", "Serve", "In"))
    served = reconstruct_all(shots, HOST, boundaries="serve")
    assert [(s.games_won, s.games_lost) for s in served.sets] == [(1, 1)]
    with pytest.raises(ValueError, match="'score' or 'serve'"):
        reconstruct_all(shots, HOST, boundaries="guess")


# --- 2026-11-27 audit, C10 --------------------------------------------------


def test_a_first_serve_followed_by_a_second_serve_in_one_group_was_a_fault():
    point = reconstruct_point(
        1,
        [
            _shot(1, 1, HOST, "first_serve", "Serve", "In"),
            _shot(1, 2, HOST, "second_serve", "Serve", "In"),
            _shot(1, 3, GUEST, "second_return", "Forehand", "Out"),
        ],
        HOST,
    )

    assert (point.first_serve_in, point.second_serve_in) == (False, True)


@pytest.mark.parametrize("result", [None, "", "Unknown"])
def test_a_last_shot_with_no_result_leaves_the_winner_unknown(result):
    point = reconstruct_point(
        1,
        [
            _shot(1, 1, GUEST, "first_serve", "Serve", "In"),
            _shot(1, 2, HOST, "first_return", "Forehand", result),
        ],
        HOST,
    )

    assert point.point_won is None
    assert point.point_end_type is None


def test_a_fault_is_not_folded_across_a_recording_gap():
    shots = [
        RawShotRow(1, 1, HOST, "first_serve", "Serve", "Out", hit_zone="deuce"),
        # point 2 is a gap: no shots at all
        RawShotRow(3, 1, HOST, "second_serve", "Serve", "In", hit_zone="deuce"),
        RawShotRow(3, 2, GUEST, "second_return", "Forehand", "Out"),
    ]

    result = reconstruct_all(shots, HOST)

    assert result.skipped_points == [2]
    assert result.merged_fault_points == []
    assert [p.point_number for p in result.points] == [1, 3]


# --- 2026-11-27 owner decision: fold across a skipped number ---------------


def _gap_pair(second_time: float, second_zone: str = "deuce") -> list[RawShotRow]:
    return [
        RawShotRow(1, 1, HOST, "first_serve", "Serve", "Out", 100.0, hit_zone="deuce"),
        # point 2 is empty: no shots at all
        RawShotRow(3, 1, HOST, "second_serve", "Serve", "In", second_time, hit_zone=second_zone),
        RawShotRow(3, 2, GUEST, "second_return", "Forehand", "Out", second_time + 1),
    ]


def test_a_fault_folds_across_an_empty_number_when_close_and_from_the_same_side():
    # The 2026-08-21 case (#91 -> #93, #128 -> #130): 16.6 s apart, same side.
    result = reconstruct_all(_gap_pair(116.6), HOST)

    assert result.skipped_points == [2]
    assert result.merged_fault_points == [1]
    assert result.folded_across_gaps == [2]
    assert [p.point_number for p in result.points] == [3]
    assert (result.points[0].first_serve_in, result.points[0].second_serve_in) == (False, True)


def test_a_fault_is_not_folded_across_a_long_gap():
    result = reconstruct_all(_gap_pair(100.0 + 60), HOST)

    assert result.merged_fault_points == []
    assert result.folded_across_gaps == []
    assert [p.point_number for p in result.points] == [1, 3]
    # The limit is a parameter, and a gap within it folds.
    assert reconstruct_all(_gap_pair(160.0), HOST, gap_fold_seconds=61).folded_across_gaps == [2]


def test_a_fault_is_not_folded_across_a_gap_to_the_other_side():
    result = reconstruct_all(_gap_pair(110.0, second_zone="ad"), HOST)

    assert result.merged_fault_points == []
    assert [p.point_number for p in result.points] == [1, 3]


def test_a_fault_is_not_folded_across_a_gap_without_times():
    shots = [replace(s, video_time=None) for s in _gap_pair(110.0)]
    assert reconstruct_all(shots, HOST).merged_fault_points == []
    # Next to each other (no empty number), the time is not needed.
    adjacent = [replace(s, point_number=2) if s.point_number == 3 else s for s in shots]
    assert reconstruct_all(adjacent, HOST).merged_fault_points == [1]


def test_a_fold_across_a_gap_needs_a_serve_and_a_side_on_both_attempts():
    from swingvision_import.reconstruct import _folds_across_gap

    serve = RawShotRow(1, 1, HOST, "first_serve", "Serve", "Out", 100.0, hit_zone="deuce")
    rally = RawShotRow(3, 1, GUEST, "in_play", "Forehand", "In", 110.0, hit_zone="deuce")
    unzoned = replace(serve, point_number=3, video_time=110.0, hit_zone=None)
    assert not _folds_across_gap([serve], [rally], 25.0)
    assert not _folds_across_gap([serve], [unzoned], 25.0)


# --- Empty point numbers: what the sheet shows around them, never a cause ---


def test_empty_numbers_are_described_by_the_serves_around_them_not_given_a_cause():
    """Measured on the 2026-08-21 export: 35 of 49 empty numbers sit between
    two serves by one server from alternating sides, spaced like consecutive
    points - the serving order shows no point missing there. A change of
    server cannot show either way; anything else is left undetermined."""
    shots = [
        RawShotRow(1, 1, HOST, "first_serve", "Serve", "In", 10.0, hit_zone="deuce"),
        RawShotRow(1, 2, GUEST, "first_return", "Forehand", "Out", 11.0),
        # 2 empty: host's next serve is from the other side
        RawShotRow(3, 1, HOST, "first_serve", "Serve", "In", 38.0, hit_zone="ad"),
        RawShotRow(3, 2, GUEST, "first_return", "Forehand", "Out", 39.0),
        # 4 and 5 empty: the next serve is the guest's
        RawShotRow(6, 1, GUEST, "first_serve", "Serve", "In", 90.0, hit_zone="deuce"),
        RawShotRow(6, 2, HOST, "first_return", "Forehand", "Out", 91.0),
        # 7 empty: the guest serves again from the same side after a point
        RawShotRow(8, 1, GUEST, "first_serve", "Serve", "In", 130.0, hit_zone="deuce"),
        RawShotRow(8, 2, HOST, "first_return", "Forehand", "Out", 131.0),
    ]

    result = reconstruct_all(shots, HOST)

    assert result.skipped_points == [2, 4, 5, 7]
    assert result.empty_number_context == {
        "fault_then_second_serve": [],
        "between_alternating_serves": [2],
        "before_server_change": [4, 5],
        "undetermined": [7],
    }


def test_an_empty_number_a_fault_was_folded_across_is_described_as_such():
    result = reconstruct_all(_gap_pair(116.6), HOST)

    assert result.empty_number_context["fault_then_second_serve"] == [2]
    assert result.empty_number_context["undetermined"] == []
