"""Tests for the review modal's 3D point replay payload (tracking.point_replay)."""

from __future__ import annotations

import math
import re

import pytest

from tracking import point_replay as replay


def _tag(value, provenance="measured", confidence=0.9, source="test"):
    return {"value": value, "provenance": provenance, "confidence": confidence, "source": source}


def _trace(number, shot, pts, fields, guesses=(), landing=None, notes=()):
    trace = {
        "point_number": number,
        "shot_number": shot,
        "event_index": shot,
        "pts": pts,
        "time_uncertainty": 0.02,
        "confidence": 0.8,
        "tracked": True,
        "fields": fields,
        "guesses": list(guesses),
        "notes": list(notes),
    }
    if landing is not None:
        trace["landing"] = landing
    return trace


LANDING = {
    "estimate": {
        "ok": True,
        "reason": "fitted 14 positions",
        "court_xy": [1.5, 22.0],
        "covariance": [[0.09, 0.0], [0.0, 0.36]],
        "sigma_m": [0.3, 0.6],
        "refits": 200,
        "contact_height_m": 0.9,
        "flight_seconds": 1.1,
        "speed_mps": 25.0,
        "provenance": "inferred",
        "source": "physics-v1",
    },
    "call": {
        "value": "In",
        "line": "baseline",
        "margin_m": 1.77,
        "sigma_m": 0.6,
        "clearance_m": 0.3,
        "wide": False,
        "in_share": 0.97,
        "out_share": 0.03,
        "net_share": 0.0,
        "reason": "in by 1.8 m",
    },
    "target": "singles",
    "wide_margin_m": 1.0,
}


def _block(**changes):
    block = {
        "number": 4,
        "kind": "served",
        "start": 40.0,
        "end": 42.0,
        "server_side": "near",
        "server": "Host",
        "serve_zone": "deuce",
        "zone_source": "feet",
        "second_serve": False,
        "fault": False,
        "confidence": 0.7,
        "reasons": ["serve seen"],
        "ending": {"known": "estimated", "call": "suggestion"},
        "shots": [
            _trace(
                4,
                1,
                40.0,
                {
                    "player": _tag("Host"),
                    "hit_side": _tag("near"),
                    "video_time": _tag(40.0),
                    "stroke": _tag("Serve", "inferred", 0.6, "segment-v1"),
                    "result": _tag("In"),
                    "hit_xy": _tag([0.5, -0.3], "interpolated", None, None),
                    "bounce_xy": _tag([-1.2, 16.5], "measured", 0.8, "ball"),
                },
            ),
            _trace(
                4,
                2,
                41.0,
                {
                    "player": _tag("Guest", "inferred"),
                    "hit_side": _tag("far"),
                    "video_time": _tag(41.0),
                    "stroke": _tag("Unclear", "inferred", None),
                    "result": _tag(None, "inferred", None, "assemble-v1"),
                    "hit_xy": _tag([-1.0, 24.5], "measured", None, None),
                    "landing_xy": _tag([1.5, 22.0], "inferred", None, "physics-v1"),
                },
                guesses=("stroke", "result"),
                landing=LANDING,
                notes=("landing estimated, no call",),
            ),
        ],
    }
    block.update(changes)
    return block


def test_no_tracking_means_no_replay():
    assert replay.point_replay(None) is None
    assert replay.point_replay({}) is None


def test_provenance_is_carried_through_and_guesses_stay_guesses():
    body = replay.point_replay(_block())
    serve, ret = body["shots"]
    assert serve["hit"]["provenance"] == "interpolated"
    assert serve["bounce"] == {
        "xy": [-1.2, 16.5],
        "provenance": "measured",
        "confidence": 0.8,
        "source": "ball",
    }
    assert serve["stroke"]["provenance"] == "inferred" and not serve["stroke"]["guess"]
    assert serve["time"]["value"] == 40.0
    assert ret["player"]["provenance"] == "inferred"
    assert ret["stroke"]["guess"] and ret["result"]["guess"]
    assert ret["result"]["value"] is None
    assert ret["notes"] == ["landing estimated, no call"]
    assert body["server"] == "Host" and body["server_side"] == "near"
    assert body["legend"][0]["style"] == "measured"
    assert body["court"]["net_height_centre_m"] == pytest.approx(0.914)
    assert body["court"]["net_height_post_m"] == pytest.approx(1.07)


def test_a_seen_bounce_is_joined_on_the_ground_never_as_a_flight():
    serve = replay.point_replay(_block())["shots"][0]
    flight = serve["flight"]
    assert flight["kind"] == "ground_line"
    assert all(point[2] == 0.0 for point in flight["points"])
    # A line is no better than its weaker end: interpolated hit, measured bounce.
    assert flight["provenance"] == "interpolated"
    assert serve["landing"] is None and serve["contact_height"] is None


def test_an_estimated_landing_is_flagged_inferred_with_its_95_region_and_approximate_arc():
    body = replay.point_replay(_block())
    ret = body["shots"][1]
    landing = ret["landing"]
    assert landing["xy"] == [1.5, 22.0]
    assert landing["provenance"] == "inferred"
    assert landing["source"] == "physics-v1"
    assert landing["call"]["value"] == "In" and landing["call"]["wide"] is False
    major, minor = landing["ellipse_95"]["semi_axes_m"]
    assert major == pytest.approx(math.sqrt(5.991 * 0.36), abs=1e-3)
    assert minor == pytest.approx(math.sqrt(5.991 * 0.09), abs=1e-3)
    assert ret["contact_height"] == {"value": 0.9, "provenance": "inferred", "source": "physics-v1"}
    flight = ret["flight"]
    assert flight["kind"] == "approximate_arc"
    assert flight["provenance"] == "inferred"
    assert "approximate" in flight["note"]
    assert flight["points"][0] == [-1.0, 24.5, 0.9]
    assert flight["points"][-1] == [1.5, 22.0, 0.0]
    assert max(p[2] for p in flight["points"]) > 0.9
    summary = body["summary"]
    assert summary["landings_estimated"] == 1 and summary["approximate_arcs"] == 1
    assert summary["bounces_seen"] == 1 and summary["bounces_measured"] == 1
    assert "estimated from the ball's flight" in summary["statement"]
    assert "no path here is a measured flight" in summary["statement"]


def test_without_contact_height_an_estimate_is_joined_on_the_ground_as_inferred():
    landing = {**LANDING, "estimate": {**LANDING["estimate"], "contact_height_m": None}}
    block = _block()
    block["shots"][1]["landing"] = landing
    ret = replay.point_replay(block)["shots"][1]
    assert ret["contact_height"] is None
    assert ret["flight"]["kind"] == "ground_line"
    assert ret["flight"]["provenance"] == "inferred"


def test_unknown_positions_are_not_invented():
    block = _block()
    del block["shots"][1]["fields"]["hit_xy"]
    failed = {"estimate": {"ok": False, "reason": "too few positions", "court_xy": None}}
    block["shots"][1]["landing"] = failed
    ret = replay.point_replay(block)["shots"][1]
    assert ret["hit"] is None and ret["flight"] is None
    assert ret["landing"]["xy"] is None and ret["landing"]["ellipse_95"] is None
    assert ret["landing"]["reason"] == "too few positions"
    summary = replay.point_replay(block)["summary"]
    assert summary["landings_unknown"] == 1
    assert "1 not known" in summary["statement"]
    assert ret["landing"]["region_note"] is None


def test_every_estimated_landing_says_its_region_is_the_fits_own_and_uncalibrated():
    block = _block()
    # A second estimate, on the first shot too, so "every" is checked on more than one.
    del block["shots"][0]["fields"]["bounce_xy"]
    block["shots"][0]["landing"] = LANDING
    body = replay.point_replay(block)
    estimated = [s for s in body["shots"] if s["landing"] and s["landing"]["xy"] is not None]
    assert len(estimated) == 2
    for shot in estimated:
        note = shot["landing"]["region_note"]
        assert note == replay.LANDING_REGION_NOTE
    note = replay.LANDING_REGION_NOTE
    assert "fit's own" in note
    assert "have not been calibrated" in note
    assert "Not a calibrated 95% region" in note
    # The 2026-08-21 measurement, with its denominator.
    assert "2026-08-21" in note
    assert "1 of 26" in note
    assert "17 of 21" in note and "about 2 m" in note
    assert "weak reference" in note
    # It describes the region, never how any point or shot ended.
    words = set(re.findall(r"[a-z]+", note.lower()))
    assert not words & {"in", "out", "net", "winner", "won", "lost", "fault", "ace", "error"}
    # The summary no longer presents the ellipse as a plain 95% region.
    assert "95% region" not in body["summary"]["statement"]
    assert "not calibrated" in body["summary"]["statement"]


def test_a_folded_fault_comes_first_and_is_marked():
    fault = _block(number=3)
    fault["shots"] = [fault["shots"][0]]
    body = replay.point_replay(_block(folded_fault=fault))
    assert [s["part"] for s in body["shots"]] == ["folded_fault", "point", "point"]
    assert body["folded_fault"] is True
    assert body["summary"]["folded_fault_shots"] == 1 and body["summary"]["shots"] == 2


def test_corrections_show_as_the_reviewers_and_deleted_shots_are_left_out():
    corrected = [
        {
            "id": "p4s1",
            "row": {"shot_number": 1, "video_time": 40.0},
            "status": "tracker",
            "original": {"shot_number": 1},
            "changed": [],
        },
        {
            "id": "p4s2",
            "row": {"shot_number": 2, "result": "Out", "video_time": 41.2},
            "status": "edited",
            "original": {"shot_number": 2},
            "changed": ["result", "video_time"],
        },
        {
            "id": "p4a1",
            "row": {"shot_number": 3, "player": "Host", "video_time": 42.5},
            "status": "added",
            "original": None,
            "changed": ["player", "video_time"],
        },
        {
            "id": "p4s9",
            "row": {"shot_number": 9},
            "status": "deleted",
            "original": {"shot_number": 9},
            "changed": [],
            "delete_kind": "bounce",
        },
    ]
    body = replay.point_replay(_block(), corrected)
    first, edited, added = body["shots"]
    assert first["status"] == "tracker" and first["bounce"] is not None
    assert edited["result"] == {
        "value": "Out",
        "provenance": "user_entered",
        "confidence": None,
        "source": "reviewer-correction",
        "guess": False,
    }
    assert edited["time"]["value"] == 41.2 and edited["time"]["provenance"] == "user_entered"
    # The tracker's own geometry is still drawn for an edited shot.
    assert edited["landing"]["xy"] == [1.5, 22.0]
    assert added["status"] == "added" and added["hit"] is None and added["flight"] is None
    assert added["player"]["value"] == "Host"
    assert added["trace_shot_number"] is None
    assert body["removed"] == [{"trace_shot_number": 9, "kind": "bounce"}]


def test_untagged_time_falls_back_to_the_traces_own():
    block = _block()
    del block["shots"][0]["fields"]["video_time"]
    serve = replay.point_replay(block)["shots"][0]
    assert serve["time"]["value"] == 40.0 and serve["time"]["provenance"] is None


def test_precision_and_host_come_from_the_match_block():
    match = {
        "settings": {"host_name": "Host"},
        "calibration": {
            "quality": {
                "near_depth_m_per_px": 0.014,
                "far_depth_m_per_px": 0.28,
                "far_baseline_found": False,
            }
        },
    }
    body = replay.point_replay(_block(), (), match)
    assert body["host_name"] == "Host"
    assert body["precision"] == {
        "near_depth_m_per_px": 0.014,
        "far_depth_m_per_px": 0.28,
        "far_baseline_found": False,
    }
    assert replay.point_replay(_block())["precision"] is None
    assert replay.point_replay(_block(), (), {"calibration": {"quality": {}}})["precision"] is None


def test_ellipse_95_handles_rotation_and_refuses_nonsense():
    tilted = replay.ellipse_95([[1.0, 0.5], [0.5, 1.0]])
    assert tilted["angle_rad"] == pytest.approx(math.pi / 4, abs=1e-4)
    assert tilted["semi_axes_m"][0] == pytest.approx(math.sqrt(5.991 * 1.5), abs=1e-3)
    assert replay.ellipse_95([[0.0, 0.0], [0.0, 4.0]])["angle_rad"] == pytest.approx(
        math.pi / 2, abs=1e-4
    )
    assert replay.ellipse_95(None) is None
    assert replay.ellipse_95([[1.0]]) is None
    assert replay.ellipse_95([["a", 0], [0, 1]]) is None
    assert replay.ellipse_95([[-1.0, 0.0], [0.0, 1.0]]) is None
    assert replay.ellipse_95([[float("nan"), 0.0], [0.0, 1.0]]) is None


def test_approximate_arc_refuses_impossible_flights():
    with pytest.raises(ValueError):
        replay.approximate_arc([0, 0], [0, 20], 1.0, 0.0)
    with pytest.raises(ValueError):
        replay.approximate_arc([0, 0], [0, 20], 1.0, 1.0, samples=1)
    arc = replay.approximate_arc([0, 0], [0, 20], 1.0, 1.0, samples=3)
    assert arc[0] == [0.0, 0.0, 1.0] and arc[-1] == [0.0, 20.0, 0.0]


def test_malformed_positions_are_treated_as_unknown():
    block = _block()
    block["shots"][0]["fields"]["hit_xy"] = _tag([0.5], "measured")
    block["shots"][0]["fields"]["bounce_xy"] = _tag(["x", 1.0], "measured")
    landing = {**LANDING, "estimate": {**LANDING["estimate"], "court_xy": ["x", 2.0]}}
    block["shots"][1]["landing"] = landing
    body = replay.point_replay(block)
    serve, ret = body["shots"]
    assert serve["hit"] is None and serve["bounce"] is None and serve["flight"] is None
    assert ret["landing"]["xy"] is None and ret["flight"] is None


def test_a_point_with_a_hidden_corrections_entry_without_row_numbers_still_orders():
    corrected = [{"status": "added", "original": None, "row": {}, "changed": []}]
    body = replay.point_replay(_block(), corrected)
    assert body["shots"][0]["shot_number"] == 1 and body["shots"][0]["hit"] is None
