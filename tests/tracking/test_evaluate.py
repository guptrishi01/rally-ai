"""Tests for scoring tracker output against a reference export and against review."""

from __future__ import annotations

import json
from dataclasses import asdict, replace

import pytest

from swingvision_import import reconstruct
from swingvision_import.raw import RawShotRow
from swingvision_import.records import MatchRecord
from tracking import evaluate

OFFSET = 2.0


def _row(point, shot, t, player, side, stroke, shot_type, result="In", bounce=None, speed=None):
    return RawShotRow(
        point_number=point,
        shot_number=shot,
        player=player,
        shot_type=shot_type,
        stroke=stroke,
        result=result,
        video_time=t,
        hit_side=side,
        bounce_x=None if bounce is None else bounce[0],
        bounce_y=None if bounce is None else bounce[1],
        speed_mph=speed,
    )


def _reference():
    """Three points, on SwingVision's clock (OFFSET behind the video)."""
    r = []
    # Point 1: host serves from near, three shots, host's forehand wins.
    r += [
        _row(1, 1, 8.0, "Ref", "near", "Serve", "first_serve", bounce=(1.0, 18.0), speed=90),
        _row(1, 2, 9.5, "Opp", "far", "Backhand", "first_return", bounce=(0.5, 5.0), speed=50),
        _row(1, 3, 11.0, "Ref", "near", "Forehand", "serve_plus_one", bounce=(-2.0, 21.0)),
    ]
    # Point 2: guest serves from far; host returns into the net.
    r += [
        _row(2, 1, 38.0, "Opp", "far", "Serve", "first_serve", bounce=(-1.0, 7.0), speed=80),
        _row(2, 2, 39.2, "Ref", "near", "Forehand", "first_return", result="Net"),
    ]
    # Point 3: host serves; only the serve and a return.
    r += [
        _row(3, 1, 68.0, "Ref", "near", "Serve", "first_serve", bounce=(1.5, 17.0), speed=95),
        _row(3, 2, 69.4, "Opp", "far", "Forehand", "first_return", bounce=(0.0, 4.0)),
    ]
    return r


def _tracker():
    """The tracker's view: on the video clock, with its own mistakes."""
    t = []
    t += [
        _row(1, 1, 10.02, "Me", "near", "Serve", "first_serve", bounce=(1.2, 18.5), speed=86),
        _row(1, 2, 11.48, "Them", "far", "Unclear", "first_return", bounce=(0.5, 5.4)),
        _row(1, 3, 13.05, "Me", "far", "Backhand", "serve_plus_one", bounce=(-2.0, 22.0)),
    ]
    # Point 2's return was missed entirely; an extra hit was seen at 45s.
    t += [
        _row(2, 1, 40.1, "Them", "far", "Serve", "first_serve", bounce=(-1.0, 7.5), speed=70),
        _row(2, 2, 45.0, "Me", "near", "Forehand", "in_play", result="Out"),
    ]
    t += [
        _row(3, 1, 70.0, "Me", "near", "Serve", "first_serve", bounce=(1.5, 17.0)),
        _row(3, 2, 71.4, "Them", "far", "Forehand", "first_return", bounce=(0.0, 4.0)),
    ]
    return t


def _compare(**kwargs):
    arguments = dict(reference_host="Ref", tracker_host="Me", clock_offset=OFFSET)
    arguments.update(kwargs)
    return evaluate.compare_shots(_reference(), _tracker(), **arguments)


def test_ratios_and_spreads_carry_their_denominators():
    assert str(evaluate.Ratio(7, 9)) == "7/9 (78%)"
    assert str(evaluate.Ratio(0, 0)) == "0/0 (n/a)" and evaluate.Ratio(0, 0).value is None
    assert evaluate.Ratio(1, 4).to_dict() == {"hits": 1, "total": 4, "value": 0.25}
    spread = evaluate.Distribution.of([1.0, 2.0, 3.0])
    assert spread.median == 2.0 and spread.count == 3
    assert str(evaluate.Distribution.of([])) == "n/a (n=0)"
    assert str(spread).startswith("median 2.00, p90 2.80")


def test_stroke_families_compare_both_vocabularies():
    assert evaluate.stroke_family("Forehand Volley") == "volley"
    assert evaluate.stroke_family("Backhand") == "backhand"
    assert evaluate.stroke_family("Unclear") is None and evaluate.stroke_family(None) is None
    assert evaluate.stroke_family("Lob") == "lob"


def test_shots_pair_closest_first_one_to_one():
    reference = [_row(1, 1, 10.0, "R", "near", "Serve", "first_serve")]
    tracker = [
        _row(1, 1, 12.1, "T", "near", "Serve", "first_serve"),
        _row(1, 2, 11.95, "T", "near", "Serve", "first_serve"),
    ]
    assert evaluate.match_shots(reference, tracker, OFFSET, 0.15) == [(0, 1)]
    assert evaluate.match_shots([], tracker, OFFSET, 0.15) == []


def test_every_measure_is_reported_with_its_denominator():
    result = _compare()
    assert result.reference_shots == 7 and result.tracker_shots == 7
    assert str(result.shot_recall) == "6/7 (86%)"
    assert str(result.shot_precision) == "6/7 (86%)"
    assert {k: str(v) for k, v in result.recall_by_side.items()} == {
        "near": "3/4 (75%)",
        "far": "3/3 (100%)",
    }
    assert str(result.hitter_side) == "5/6 (83%)"
    assert str(result.stroke) == "4/5 (80%)"
    assert str(result.stroke_abstained) == "1/6 (17%)"
    assert result.stroke_confusion == {
        "serve->serve": 3,
        "forehand->backhand": 1,
        "forehand->forehand": 1,
    }
    assert str(result.shot_type) == "6/6 (100%)"
    assert str(result.serve_recall) == "3/3 (100%)"
    assert str(result.server_side) == "3/3 (100%)"
    # Point 2: the reference says the server won (return in the net); the
    # tracker's last shot is an extra hit by the receiver that went out -
    # it agrees for a different reason. Points 1 and 3 agree.
    assert str(result.winner) == "3/3 (100%)"
    assert result.bounce_error_m.count == 6
    assert result.bounce_error_by_half["far"].count == 3
    assert result.speed_difference_mph.count == 2
    assert result.speed_difference_mph.mean == pytest.approx(-7.0)
    assert result.speed_abs_difference_mph.mean == pytest.approx(7.0)
    assert not result.offset_estimated and result.window == (9.02, 72.4)


def test_the_confidence_table_shows_how_often_each_band_was_right():
    confidence = {(1, 1): 0.9, (1, 2): 0.5, (1, 3): 0.5, (2, 2): 0.1, (3, 1): 0.95}
    result = _compare(confidence=confidence)
    assert result.confidence_calibration == [
        {"bin": "0.0-0.2", "shots": 1, "paired": 0},
        {"bin": "0.4-0.6", "shots": 2, "paired": 2},
        {"bin": "0.8-1.0", "shots": 2, "paired": 2},
    ]


def test_the_lines_read_as_agreement_with_a_weak_reference_and_serialise():
    result = _compare(confidence={(1, 1): 0.9})
    lines = result.lines()
    assert lines[0].startswith("Against a SwingVision export (a weak reference, not ground truth)")
    assert "clock offset +2.00s (given)" in lines[0]
    assert any(line.strip().startswith("serve recall     3/3 (100%)") for line in lines)
    assert any("landing far" in line for line in lines)
    assert any("0.8-1.0" in line for line in lines)
    assert any(line.startswith("Note: Only 6 paired bounce(s)") for line in lines)
    data = json.loads(json.dumps(result.to_dict()))
    assert data["shot_recall"] == {"hits": 6, "total": 7, "value": pytest.approx(6 / 7)}
    assert data["recall_by_side"]["near"]["total"] == 4
    assert data["bounce_error_by_half"]["far"]["count"] == 3


def test_an_unknown_offset_is_estimated_and_said_to_be():
    result = _compare(clock_offset=None)
    assert result.offset_estimated and result.clock_offset == pytest.approx(2.0, abs=0.03)
    assert any("estimated by pairing" in note for note in result.notes)
    assert "(estimated)" in result.lines()[0]
    assert evaluate.estimate_clock_offset([], _tracker()) == (0.0, 0)


def test_a_window_with_no_reference_shots_says_nothing_could_be_scored():
    result = _compare(window=(500.0, 600.0))
    assert result.reference_shots == 0 and result.shot_recall.value is None
    assert any("nothing could be scored" in note for note in result.notes)
    assert result.lines()[-1].startswith("Note:")
    empty = evaluate.compare_shots(
        _reference(), [], reference_host="Ref", tracker_host="Me", clock_offset=OFFSET
    )
    assert empty.window is None and empty.reference_shots == 7


def test_rows_without_a_time_are_left_out_of_a_window():
    rows = [_row(1, 1, None, "R", "near", "Serve", "first_serve"), _reference()[0]]
    assert evaluate.in_window(rows, 0.0, 100.0, 0.0) == [rows[1]]
    assert evaluate.is_serve(_row(1, 1, 1.0, "R", "near", "Serve", "none"))


def _staged(confirm=True):
    rows = _tracker()
    result = reconstruct.reconstruct_all(rows, "Me")
    record = MatchRecord(date="2026-08-21", opponent="Them", result="W", sets=result.sets)
    record.tracking = {"shots": [asdict(r) for r in rows], "settings": {"host_name": "Me"}}
    points = [p for s in record.sets for p in s.points]
    if confirm:
        points[0].confirmed_by = "human"
        points[1].confirmed_by = "human"
        points[1].point_won = not points[1].point_won
        points[1].point_end_type = "forced_error"
    return record, points


def test_confirmed_points_score_the_trackers_original_guess():
    record, points = _staged()
    result = evaluate.compare_confirmed(record)
    assert result.confirmed_points == 2 and result.traced_points == 2
    assert str(result.point_won) == "1/2 (50%)" and str(result.end_type) == "1/2 (50%)"
    assert sum(result.end_type_pairs.values()) == 2
    lines = result.lines()
    assert lines[0].startswith("Against the reviewer's confirmations (human judgements)")
    assert any("pairs" in line for line in lines)
    assert json.loads(json.dumps(result.to_dict()))["point_won"]["hits"] == 1


def test_confirmations_are_scored_apart_for_calls_suggestions_and_unknowns():
    record, points = _staged()
    points[2].confirmed_by = "human"
    # The tracker called the first, only suggested the second (wrongly, as
    # it turned out) and had nothing for the third.
    points[0].tracking = {"ending": {"call": "confident", "host_won": points[0].point_won}}
    points[1].tracking = {"ending": {"call": "suggestion", "host_won": not points[1].point_won}}
    points[2].tracking = {"ending": {"call": "unknown", "host_won": None}}
    result = evaluate.compare_confirmed(record)
    assert result.traced_points == 3
    assert str(result.point_won) == "1/1 (100%)" and str(result.suggested) == "0/1 (0%)"
    assert result.unknown == 1
    text = "\n".join(result.lines())
    assert "suggestions      0/1 (0%)" in text and "no winner given  1 point(s)" in text
    assert result.to_dict()["unknown"] == 1
    assert evaluate.winner_calls(record) == {
        1: {"call": "confident", "host_won": points[0].point_won, "basis": None},
        2: {"call": "suggestion", "host_won": not points[1].point_won, "basis": None},
        3: {"call": "unknown", "host_won": None, "basis": None},
    }
    plain, _ = _staged()
    assert evaluate.winner_calls(plain) == {}


@pytest.mark.parametrize(
    "sources, wording",
    [
        (["entered", "entered"], "(the score you entered, not measured by the tracker)."),
        (["entered", "called"], "(as staged: set 1 entered, set 2 from called games)."),
    ],
)
def test_the_staged_score_says_where_each_sets_tally_came_from(sources, wording):
    points = _points((1, 10.0 - OFFSET, "host", 3, "In"))
    tracker = _points((1, 10.0, "host", 3, "In"))
    result = evaluate.compare_points(
        points, tracker, reference_host="Me", tracker_host="Me", clock_offset=OFFSET,
        staged_sets=[(7, 6), (6, 2)], staged_sources=sources,
    )
    assert f"tracker 7-6, 6-2 {wording}" in "\n".join(result.lines())


def test_who_won_is_scored_in_three_rows_when_the_calls_are_given():
    reference = _points(
        (1, 10.0 - OFFSET, "host", 3, "In"),
        (2, 40.0 - OFFSET, "host", 2, "Net"),
        (3, 70.0 - OFFSET, "host", 2, "Net"),
    )
    tracker = _points(
        (1, 10.0, "host", 3, "In"),
        (2, 40.0, "host", 2, "Net"),
        (3, 70.0, "host", 2, "Net"),
    )
    calls = {
        1: {"call": "confident", "host_won": True, "basis": "estimated"},
        2: {"call": "suggestion", "host_won": False, "basis": "rules"},
    }  # point 3 has no call at all: unknown
    result = evaluate.compare_points(
        reference, tracker, reference_host="Me", tracker_host="Me", clock_offset=OFFSET,
        calls=calls, staged_sets=[(0, 0)],
    )
    assert str(result.host_won) == "1/1 (100%)" and str(result.server_won) == "1/1 (100%)"
    assert str(result.suggested) == "0/1 (0%)" and result.unknown == 1
    spans = result.table
    assert [row["tracker"][0]["call"] for row in spans] == ["confident", "suggestion", "unknown"]
    assert [row["tracker"][0]["host_won"] for row in spans] == [True, None, None]
    assert spans[1]["tracker"][0]["suggested"] is False
    text = "\n".join(result.lines())
    assert "tracker 0-0 (as staged)." in text and "no winner given  1 point(s)" in text
    assert result.to_dict()["suggested"] == {"hits": 0, "total": 1, "value": 0.0}
    # The rules' only possible winner is a suggestion too, scored on its own line.
    assert str(result.suggested_by_rules) == "0/1 (0%)" and "by the rules   0/1 (0%)" in text
    assert result.to_dict()["suggested_by_rules"]["total"] == 1
    # Confident calls are split by what they rest on; a landing estimated with
    # room to spare is its own line, and bases with no calls are left out.
    assert result.called_by_basis == {"estimated": evaluate.Ratio(1, 1)}
    assert "    estimated    1/1 (100%)  (called: landing estimated" in text
    assert result.to_dict()["called_by_basis"]["estimated"]["total"] == 1
    shots = evaluate.compare_shots(
        reference, tracker, reference_host="Me", tracker_host="Me", clock_offset=OFFSET,
        calls=calls,
    )
    assert str(shots.host_won) == "1/1 (100%)" and str(shots.winner) == "1/1 (100%)"
    everything = evaluate.compare_shots(
        reference, tracker, reference_host="Me", tracker_host="Me", clock_offset=OFFSET
    )
    assert str(everything.host_won) == "3/3 (100%)"
    labels = {
        "points": [
            {"start": 10.0, "end": 13.0, "real": True, "host_won": True},
            {"start": 40.0, "end": 42.0, "real": True, "host_won": True},
            {"start": 70.0, "end": 72.0, "real": True, "host_won": True},
        ]
    }
    footage = evaluate.compare_footage(labels, tracker, "Me", calls=calls)
    assert str(footage.host_won) == "1/1 (100%)" and str(footage.suggested) == "0/1 (0%)"
    assert footage.unknown_winner == 1
    assert "host won point (no winner given) 1 point(s)" in "\n".join(footage.lines())


def test_confirmations_that_cannot_be_traced_or_matches_not_tracked_say_so():
    record, points = _staged()
    points[0].source_point_number = 999
    result = evaluate.compare_confirmed(record)
    assert result.traced_points == 1
    assert "1 confirmed point(s) could not be traced" in result.notes[0]
    imported, _ = _staged()
    imported.tracking = None
    result = evaluate.compare_confirmed(imported)
    assert result.traced_points == 0 and "not staged by the tracker" in result.notes[0]
    assert "Note:" in result.lines()[-1]
    unconfirmed, _ = _staged(confirm=False)
    assert evaluate.compare_confirmed(unconfirmed).confirmed_points == 0
    assert not any("pairs" in line for line in evaluate.compare_confirmed(unconfirmed).lines())


def test_tracker_confidence_reads_every_trace_including_folded_faults():
    tracking = {
        "attempts": [
            {
                "shots": [{"point_number": 2, "shot_number": 1, "confidence": 0.7}],
                "folded_fault": {
                    "shots": [{"point_number": 1, "shot_number": 1, "confidence": 0.3}]
                },
            },
            {"shots": [{"point_number": 3, "shot_number": 1, "confidence": 0.9}]},
        ]
    }
    assert evaluate.tracker_confidence(tracking) == {(2, 1): 0.7, (1, 1): 0.3, (3, 1): 0.9}
    assert evaluate.tracker_confidence(None) == {}


# --------------------------------------------------------------------------
# Who served and who won, by person; and points lined up in time
# --------------------------------------------------------------------------


def test_who_served_and_who_won_are_scored_by_person_not_only_by_end():
    result = _compare()
    assert str(result.server_identity) == "3/3 (100%)"
    assert str(result.host_won) == "3/3 (100%)"
    assert {k: str(v) for k, v in result.precision_by_side.items()} == {
        "near": "2/3 (67%)",  # the extra hit at 45s was at the near end
        "far": "4/4 (100%)",
    }
    lines = "\n".join(result.lines())
    assert "server is host   3/3" in lines and "host won point   3/3" in lines
    assert "precision, near 2/3" in lines
    assert result.to_dict()["precision_by_side"]["far"]["total"] == 4


def test_a_missed_change_of_ends_shows_as_server_identity_not_server_end():
    # The same shots at the same ends, but the tracker has host and guest
    # the wrong way round - what one missed change of ends does.
    swapped = [
        _row(r.point_number, r.shot_number, r.video_time, {"Me": "Them", "Them": "Me"}[r.player],
             r.hit_side, r.stroke, r.shot_type, r.result)
        for r in _tracker()
    ]
    result = evaluate.compare_shots(
        _reference(), swapped, reference_host="Ref", tracker_host="Me", clock_offset=OFFSET
    )
    assert str(result.server_side) == "3/3 (100%)"
    assert str(result.server_identity) == "0/3 (0%)"
    # "The server won" cannot see it; "the host won" can.
    assert str(result.winner) == "3/3 (100%)" and str(result.host_won) == "0/3 (0%)"


def _points(*specs):
    """Rows for points given as (number, start, server, shots, last result)."""
    rows = []
    for number, start, server, shots, result in specs:
        for n in range(shots):
            host = (n % 2 == 0) == (server == "host")
            rows.append(
                _row(
                    number,
                    n + 1,
                    start + 1.5 * n,
                    "Me" if host else "Them",
                    "near" if host else "far",
                    "Serve" if n == 0 else "Forehand",
                    "first_serve" if n == 0 else "in_play",
                    result if n == shots - 1 else "In",
                )
            )
    return rows


def test_points_are_reconstructed_and_placed_in_time():
    fault = _points((1, 10.0, "host", 1, "Net"))
    fault[0] = evaluate.RawShotRow(**{**asdict(fault[0]), "hit_zone": "deuce"})
    second = _points((2, 18.0, "host", 3, "Out"))
    second[0] = evaluate.RawShotRow(
        **{**asdict(second[0]), "hit_zone": "deuce", "shot_type": "second_serve"}
    )
    untimed = _row(2, 9, None, "Me", "near", "Forehand", "in_play")
    spans, result = evaluate.point_spans(fault + second + [untimed], "Me", offset=2.0)
    (span,) = spans
    assert (span.number, span.fault_number, span.shots) == (2, 1, 3)
    assert (span.start, span.end) == (12.0, 23.0)  # from the folded fault's serve
    assert span.host_serving and not span.host_won and span.server_side == "near"
    assert span.to_dict()["fault_number"] == 1
    assert evaluate.set_scores(result) == [(0, 0)]


def test_points_align_as_one_to_one_missed_split_merged_complex_and_extra():
    def span(number, start, end):
        return evaluate.PointSpan(number, start, end, True, True, "near", 2)

    reference = [span(1, 10, 15), span(2, 40, 50), span(3, 70, 72), span(4, 76, 80),
                 span(5, 100, 105), span(6, 130, 140), span(7, 143, 150)]
    tracker = [span(11, 10.2, 15.5), span(12, 40, 44), span(13, 46, 50), span(14, 70, 80),
               span(15, 130, 142.0), span(16, 142.5, 150), span(17, 200, 205)]
    groups = evaluate.align_points(reference, tracker)
    assert groups == [
        (evaluate.ONE_TO_ONE, [0], [0]),
        (evaluate.SPLIT, [1], [1, 2]),
        (evaluate.MERGED, [2, 3], [3]),
        (evaluate.MISSED, [4], []),
        (evaluate.COMPLEX, [5, 6], [4, 5]),
        (evaluate.EXTRA, [], [6]),
    ]


def test_the_point_comparison_counts_every_category_and_scores_the_one_to_one():
    reference = _points(
        (1, 8.0, "host", 3, "In"), (2, 38.0, "guest", 2, "Net"), (3, 68.0, "host", 2, "In")
    )
    tracker = _points(
        (1, 10.0, "host", 3, "In"),  # agrees
        (2, 40.0, "host", 2, "Net"),  # the same point with host and guest swapped
        (4, 120.0, "guest", 2, "Out"),  # nothing in the reference
    )
    result = evaluate.compare_points(
        reference, tracker, reference_host="Me", tracker_host="Me", clock_offset=OFFSET,
        window=(0.0, 200.0),
    )
    assert (result.reference_points, result.tracker_points) == (3, 3)
    assert result.groups[evaluate.ONE_TO_ONE] == (2, 2, 2)
    assert result.groups[evaluate.MISSED] == (1, 1, 0)
    assert result.groups[evaluate.EXTRA] == (1, 0, 1)
    assert str(result.server_identity) == "1/2 (50%)" and str(result.host_won) == "1/2 (50%)"
    assert str(result.server_won) == "2/2 (100%)"
    assert [row["category"] for row in result.table] == [
        "one_to_one", "one_to_one", "missed", "extra"
    ]
    assert result.table[1]["tracker"][0]["host_serving"] is True
    text = "\n".join(result.lines())
    assert "one_to_one    2 group(s): 2 reference, 2 tracker" in text
    assert "Set scores (host first): reference 0-0; tracker 1-0 (from its rows)." in text
    assert "no winner given  0 point(s)" in text
    assert json.dumps(result.to_dict())
    empty = evaluate.compare_points(
        [], [], reference_host="Me", tracker_host="Me", clock_offset=0.0
    )
    assert "reference none; tracker none" in "\n".join(empty.lines())


# --------------------------------------------------------------------------
# Labels checked against the footage
# --------------------------------------------------------------------------


def test_the_tracker_is_scored_against_labels_made_from_the_footage():
    tracker = _points(
        (1, 10.0, "host", 3, "In"),
        (2, 40.0, "host", 2, "Net"),
        (3, 60.0, "guest", 2, "Net"),
        (4, 64.0, "guest", 2, "Out"),
        (5, 120.0, "guest", 2, "Out"),
    )
    labels = {
        "points": [
            {"start": 10.0, "end": 13.0, "real": True, "server": "host", "host_won": True},
            {"start": 40.0, "end": 42.0, "real": True, "server": "guest", "host_won": None},
            {"start": 59.0, "end": 66.0, "real": True},  # the tracker split it in two
            {"start": 90.0, "end": 95.0, "real": True, "server": "host", "host_won": False},
            {"start": 119.0, "end": 122.0, "real": False, "note": "a ball knocked back"},
            {"start": 150.0, "end": 152.0, "real": False},
        ],
        "ends": [
            {"start": 20.0, "end": 39.0, "changed": True},
            {"start": 70.0, "end": 85.0, "changed": False},
            {"start": 100.0, "end": 118.0, "changed": True},
        ],
    }
    result = evaluate.compare_footage(labels, tracker, "Me", swap_times=[30.0, 75.0])
    assert (result.labelled_points, result.labelled_non_points) == (4, 2)
    assert str(result.points_found) == "2/4 (50%)"
    assert str(result.points_missed) == "1/4 (25%)" and str(result.points_split) == "1/4 (25%)"
    assert str(result.non_points_clean) == "1/2 (50%)"
    assert str(result.server) == "1/2 (50%)" and str(result.host_won) == "1/1 (100%)"
    assert str(result.ends) == "1/3 (33%)"
    assert len(result.rows) == 9 and result.rows[-1]["tracker_swaps"] == 0
    assert "Only 9 label(s)" in result.notes[0]
    text = "\n".join(result.lines())
    assert "the truth, as far as it was sampled" in text and "changes of ends" in text
    assert result.to_dict()["server"] == {"hits": 1, "total": 2, "value": 0.5}
    nothing = evaluate.compare_footage({}, tracker, "Me")
    assert str(nothing.points_found) == "0/0 (n/a)"
    # Labels outside the stretch that was tracked are left out, not scored as missed.
    part = evaluate.compare_footage(labels, tracker, "Me", [30.0], window=(0.0, 45.0))
    assert (part.labelled_points, part.labelled_non_points) == (2, 0)
    assert str(part.points_found) == "2/2 (100%)" and str(part.ends) == "1/1 (100%)"


def test_serving_sides_serve_attempts_and_game_lengths_are_scored_from_footage_labels():
    def serve(point, t, kind, zone, result="In"):
        row = _row(point, 1, t, "Me", "near", "Serve", kind, result)
        return replace(row, hit_zone=zone)

    rows = [
        serve(1, 10.0, "first_serve", "deuce", "Net"),
        serve(2, 18.0, "second_serve", "deuce"),
        _row(2, 2, 19.0, "Them", "far", "Forehand", "second_return", "Net"),
        serve(3, 40.0, "first_serve", "ad"),
        _row(3, 2, 41.0, "Them", "far", "Forehand", "first_return", "Net"),
    ]
    labels = {
        "points": [
            {"start": 10.0, "end": 19.0, "real": True, "side": "deuce", "attempts": 2},
            {"start": 40.0, "end": 41.0, "real": True, "side": "deuce", "attempts": 2},
        ],
        "games": [
            {"start": 9.0, "end": 45.0, "points": 2},
            {"start": 9.0, "end": 45.0, "points": 4},
        ],
    }
    result = evaluate.compare_footage(labels, rows, "Me")
    assert str(result.side) == "1/2 (50%)" and str(result.attempts) == "1/2 (50%)"
    assert str(result.games) == "1/2 (50%)"
    assert result.rows[-1]["tracker_points"] == 2
    text = "\n".join(result.lines())
    assert "serving side" in text and "points in a game" in text
    assert result.to_dict()["games"]["total"] == 2
    assert "Only 4 label(s)" in result.notes[0]


def test_many_labels_carry_no_small_sample_note():
    labels = {"ends": [{"start": k, "end": k + 1, "changed": False} for k in range(30)]}
    assert evaluate.compare_footage(labels, [], "Me").notes == ()


# --------------------------------------------------------------------------
# An export with no shot Type (the 2026-12-01 export)
# --------------------------------------------------------------------------


def _untyped(rows):
    """The reference as an export with an empty Type column parses it."""
    return [replace(row, shot_type="none") for row in rows]


def test_the_rally_types_are_reconstructions_own():
    assert evaluate.RALLY_SHOT_TYPES == reconstruct._RALLY_SHOT_TYPES


def test_an_export_with_no_usable_type_is_detected():
    assert evaluate.has_shot_types(_reference())
    assert not evaluate.has_shot_types(_untyped(_reference()))
    assert not evaluate.has_shot_types([replace(_reference()[0], shot_type="None")])
    assert not evaluate.has_shot_types([])
    feed = replace(_reference()[0], shot_type="none", stroke="Feed")
    assert evaluate.has_shot_types([feed, _reference()[1]])


def test_types_are_derived_from_stroke_and_nothing_else_changes():
    rows = _untyped(_reference()) + [
        _row(4, 1, 90.0, "Ref", "near", "Feed", "none"),
        _row(4, 2, 91.0, "Opp", "far", "Forehand Volley", "none"),
        _row(4, 3, 92.0, "Opp", "far", None, "none"),
    ]
    derived = evaluate.derive_shot_types(rows)
    assert [row.shot_type for row in derived] == [
        "first_serve", "in_play", "in_play", "first_serve", "in_play", "first_serve",
        "in_play", "none", "in_play", "in_play",
    ]
    assert [replace(row, shot_type="none") for row in derived] == rows
    assert evaluate.has_shot_types(derived)


def test_with_no_type_the_type_dependent_shot_measures_are_not_measured():
    result = evaluate.compare_shots(
        _untyped(_reference()), _tracker(), reference_host="Ref", tracker_host="Me",
        clock_offset=OFFSET, reference_types=evaluate.TYPES_MISSING,
    )
    text = "\n".join(result.lines())
    assert "server is host   not measured (no shot Type in the export)" in text
    assert "host won point   not measured" in text and "shot role        not measured" in text
    assert evaluate.MISSING_TYPES_NOTE in text
    assert "shot recall      6/7" in text  # timing does not need Type
    data = result.to_dict()
    assert all(data[name] is None for name in ("shot_type", "server_identity", "winner",
                                               "host_won"))
    assert data["reference_types"] == "missing" and data["reference_caveat"]
    assert data["shot_recall"]["total"] == 7


def test_a_derived_reference_labels_every_type_dependent_shot_measure():
    result = evaluate.compare_shots(
        evaluate.derive_shot_types(_untyped(_reference())), _tracker(), reference_host="Ref",
        tracker_host="Me", clock_offset=OFFSET, reference_types=evaluate.TYPES_FROM_STROKE,
    )
    out = result.lines()
    assert out[0] == evaluate.DERIVED_TYPES_CAVEAT
    text = "\n".join(out)
    assert f"server is host   {result.server_identity}  [derived reference]" in text
    assert f"host won point   {result.host_won}  [derived reference]" in text
    assert "shot role        not measured (roles derived from Stroke" in text
    data = result.to_dict()
    assert data["shot_type"] is None and data["host_won"]["total"] == result.host_won.total
    assert data["reference_types"] == "derived_from_stroke"
    assert data["reference_caveat"] == evaluate.DERIVED_TYPES_CAVEAT
    typed = _compare()
    assert "derived" not in "\n".join(typed.lines()) and "reference_caveat" not in typed.to_dict()


def test_with_no_type_points_are_reported_as_not_measured_never_as_zero():
    result = evaluate.compare_points(
        _untyped(_reference()), _tracker(), reference_host="Ref", tracker_host="Me",
        clock_offset=OFFSET, reference_types=evaluate.TYPES_MISSING,
    )
    assert result.reference_points == 0
    text = "\n".join(result.lines())
    assert text.startswith("Points: NOT MEASURED against the export - 3 from the tracker")
    assert "--types-from-stroke" in text and "0/0" not in text
    data = result.to_dict()
    assert data["reference_points"] is None and data["host_won"] is None
    assert data["groups"] is None and data["table"] is None and data["tracker_points"] == 3
    assert data["reference_caveat"] == evaluate.MISSING_TYPES_NOTE


def test_points_against_a_derived_reference_are_labelled_derived():
    result = evaluate.compare_points(
        evaluate.derive_shot_types(_untyped(_reference())), _tracker(), reference_host="Ref",
        tracker_host="Me", clock_offset=OFFSET, reference_types=evaluate.TYPES_FROM_STROKE,
    )
    assert result.reference_points == 3
    out = result.lines()
    assert out[0] == evaluate.DERIVED_TYPES_CAVEAT
    text = "\n".join(out)
    assert "3 in the reference (reconstructed from DERIVED types)" in text
    assert "agreement with a DERIVED weak reference, not accuracy" in text
    assert "Set scores (host first): reference 0-0 (derived); tracker" in text
    data = result.to_dict()
    assert data["reference_types"] == "derived_from_stroke"
    assert data["reference_caveat"] == evaluate.DERIVED_TYPES_CAVEAT
    assert data["reference_points"] == 3
