"""Tests for checking changes of ends against the serving pattern."""

from __future__ import annotations

import pytest

from tracking import ends
from tracking.config import EndsConfig
from tracking.ends import ServedPoint, review_ends, serve_runs, snap_swaps
from tracking.players import EndSwap, SwapCandidate
from tracking.provenance import Provenance


def game(start, side, count=5, spacing=25.0):
    """`count` points served from one end, `spacing` seconds apart, 5s long each."""
    return [ServedPoint(start + k * spacing, start + k * spacing + 5.0, side) for k in range(count)]


def swap(pts, settled=None):
    return EndSwap(pts, 0, Provenance.INFERRED, 0.4, "looked swapped", settled or pts - 60.0)


def candidate(pts, margin, accepted=False, judged=None):
    return SwapCandidate(
        pts=pts,
        frame=0,
        judged_pts=judged or pts + 6.0,
        away=120.0,
        margin=margin,
        stay=0.6,
        swap=0.6 + 2 * margin,
        same_end=True,
        crossed=False,
        stayed=False,
        accepted=accepted,
        reason="logged",
    )


def match():
    """Four games: near, [changeover 125-300], near, far, [changeover 555-750], far.

    Then one last game from the near end, which is never judged.
    """
    points = game(20.0, "near") + game(300.0, "near")
    points += game(450.0, "far") + game(750.0, "far") + game(900.0, "near")
    return points


def test_points_fall_into_runs_served_from_one_end():
    assert serve_runs(match()) == [(0, 9), (10, 19), (20, 24)]


def test_a_single_point_from_the_other_end_does_not_break_a_run():
    points = game(0.0, "near", 3) + game(80.0, "far", 1) + game(110.0, "near", 3)
    assert serve_runs(points) == [(0, 6)]
    # Two points from the other end are a turn of serve, not a misread.
    points = game(0.0, "near", 3) + game(80.0, "far", 2) + game(140.0, "near", 3)
    assert serve_runs(points) == [(0, 2), (3, 4), (5, 7)]


def test_a_change_of_ends_is_moved_into_the_break_it_belongs_to():
    # Dated 4s into the next point, as the tracker dates it.
    (moved,) = snap_swaps([swap(304.0, settled=150.0)], match())
    assert moved.pts == pytest.approx((125.0 + 300.0) / 2)
    # With no break between points in its stretch it stays where it was.
    (kept,) = snap_swaps([swap(5.0, settled=1.0)], match())
    assert kept.pts == 5.0


def test_a_match_whose_changes_fit_the_serving_pattern_is_left_alone():
    recorded = [swap(220.0, 150.0), swap(680.0, 600.0)]
    review = review_ends(recorded, [], match())
    assert [s.pts for s in review.swaps] == pytest.approx([212.5, 652.5])
    assert review.findings == () and review.notes == ()
    assert review.changed  # only because the changes were re-dated
    again = review_ends(review.swaps, [], match())
    assert not again.changed


def test_a_run_with_no_change_and_a_lean_in_its_break_gets_one():
    recorded = [swap(212.5, 150.0)]
    logged = [candidate(741.0, 0.12), candidate(60.0, -0.6), candidate(222.0, 0.4, accepted=True)]
    review = review_ends(recorded, logged, match())

    assert [round(s.pts, 1) for s in review.swaps] == [212.5, 652.5]
    added = review.swaps[1]
    assert added.provenance is Provenance.INFERRED and added.confidence == pytest.approx(0.12)
    assert "serving pattern requires" in added.reason
    (finding,) = review.findings
    assert finding["action"] == "change of ends added" and finding["points"] == 10
    assert finding["break"] == [555.0, 750.0]
    assert review.changed and "concluded from the rules" in review.notes[0]
    # What was judged across a long break, or accepted, is carried; mid-game is not.
    assert [entry["margin"] for entry in review.candidates] == [0.12, 0.4]
    assert review.candidates[0]["break"] == [555.0, 750.0]
    assert review.to_dict()["findings"] == [finding]


def test_the_rules_alone_never_add_a_change():
    recorded = [swap(212.5, 150.0)]
    # Appearance leaned against it.
    against = review_ends(recorded, [candidate(741.0, -0.2)], match())
    assert len(against.swaps) == 1 and not against.changed
    assert "UNDETERMINED" in against.notes[0] and "leaned against" in against.notes[0]
    assert against.findings[0]["margin"] == -0.2
    # Appearance was never logged (an older checkpoint).
    unlogged = review_ends(recorded, [], match())
    assert len(unlogged.swaps) == 1
    assert "was not recorded" in unlogged.notes[0] and "swapped in everything after 750s" in (
        unlogged.notes[0]
    )


def test_a_run_with_no_break_long_enough_is_reported_not_fixed():
    points = game(20.0, "near", 10, spacing=20.0) + game(400.0, "far") + game(600.0, "near")
    review = review_ends([], [candidate(100.0, 0.3)], points)
    assert review.swaps == ()
    assert review.findings[0]["action"] == "none: no break long enough"
    assert "too short to change ends in" in review.notes[0]


def test_short_runs_and_the_last_run_are_not_judged():
    # A tiebreak's turns of serve are runs of two points.
    tiebreak = []
    for k in range(6):
        tiebreak += game(20.0 + 60.0 * k, "near" if k % 2 else "far", 2)
    assert review_ends([], [], tiebreak).findings == ()
    # One long last game, served from one end throughout, with no change.
    assert review_ends([], [], game(0.0, "near", 12)).findings == ()
    assert review_ends([], [], []).swaps == ()
    assert ends.EndsReview(()).to_dict()["source"] == ends.SOURCE


def test_the_thresholds_are_settings():
    recorded = [swap(212.5, 150.0)]
    strict = EndsConfig(lean_margin=0.2)
    review = review_ends(recorded, [candidate(741.0, 0.10)], match(), strict)
    assert len(review.swaps) == 1


# --- 2026-11-27 audit, T2 ---------------------------------------------------


def _one_long_game(start=100.0):
    """One deuce game served by A from the near end: 8 points plus 2 faults,
    with a 40s ball-retrieval break in it; then B's game from the far end."""
    points, t = [], start
    for k in range(10):
        points.append(ServedPoint(t, t + 6.0, "near", "A", fault=k in (2, 6)))
        t += 46.0 if k == 4 else 20.0
    for _ in range(4):
        points.append(ServedPoint(t, t + 6.0, "far", "B"))
        t += 20.0
    return points


def test_one_long_game_is_not_taken_for_two_games_from_one_end():
    points = _one_long_game()
    gap = (points[4].end, points[5].start)

    review = review_ends([], [candidate(gap[0] + 5.0, 0.12, judged=gap[0] + 20.0)], points)

    assert review.changed is False
    assert review.findings == ()


def test_faults_do_not_count_toward_a_run():
    # Two servers, 9 attempts of which 2 are faults: 7 points, under 8.
    points = [ServedPoint(k * 20.0, k * 20.0 + 5, "near", "A", fault=k in (1, 3)) for k in range(5)]
    points += [ServedPoint(200 + k * 20.0, 205 + k * 20.0, "near", "B") for k in range(4)]
    points += [ServedPoint(400.0, 405.0, "far", "A")]

    assert review_ends([], [], points).findings == ()


def test_a_faint_lean_is_not_enough_to_add_a_change_of_ends():
    points = game(20.0, "near", 4) + game(300.0, "near", 4) + game(450.0, "far", 4)
    points = [
        ServedPoint(p.start, p.end, p.server_side, "A" if i < 4 or i >= 8 else "B")
        for i, p in enumerate(points)
    ]

    faint = review_ends([], [candidate(150.0, 0.02, judged=290.0)], points)
    clear = review_ends([], [candidate(150.0, 0.12, judged=290.0)], points)

    assert faint.changed is False
    assert clear.changed is True
