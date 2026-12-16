"""Tests for the hidden-bounce landing validation harness. No video or checkpoint is read."""

from __future__ import annotations

import json

import numpy as np
import pytest

from scripts import validate_landing as vl
from tracking.config import LandingConfig
from tracking.landing import LandingEstimate


def _track(hits=(10.0, 13.0), bounces=((11.0, [0.0, 20.0]),), unc=(0.31, 0.65)):
    """A track: ball seen every 1/60 s from 9 to 15 s, the given hits and bounces."""
    times = np.arange(9.0, 15.0, 1 / 60)
    return vl.Track(
        times,
        np.column_stack([times * 10, times * 5]),
        [
            {"pts": p, "provenance": "measured", "image_xy": [100.0 * k, 50.0]}
            for k, p in enumerate(hits)
        ],
        [{"pts": t, "court_xy": xy, "uncertainty_m": list(unc)} for t, xy in bounces],
    )


def _shot(pts, point, number=1, side="near", provenance="measured", shot_type="rally"):
    return {
        "pts": pts,
        "point_number": point,
        "shot_number": number,
        "time_uncertainty": 0.02,
        "fields": {
            "bounce_xy": {"provenance": provenance},
            "hit_side": {"value": side},
            "hit_xy": {"value": [0.5, -1.0]},
            "shot_type": {"value": shot_type},
        },
    }


def _staged(shots, rows, zone=None):
    return {
        "tracking": {
            "attempts": [{"serve_zone": zone, "shots": shots}],
            "shots": rows,
            "calibration": {"homography": np.eye(3).tolist(), "image_size": [1920, 1080]},
        }
    }


def _row(point, x, y, number=1):
    return {"point_number": point, "shot_number": number, "bounce_x": x, "bounce_y": y}


def _estimate(xy=(0.0, 18.0), refit_sd=0.05, floor=0.3, ok=True):
    """An estimate whose refits sit tightly at `xy`."""
    if not ok:
        return LandingEstimate(False, "only 3 tracked positions after the hit")
    spread = refit_sd**2
    total = spread + floor**2
    rng = np.random.default_rng(0)
    return LandingEstimate(
        True,
        "fitted",
        court_xy=xy,
        covariance=((total, 0.0), (0.0, total)),
        refit_covariance=((spread, 0.0), (0.0, spread)),
        samples=np.asarray(xy) + rng.normal(0, refit_sd, (200, 2)),
        refits=200,
    )


def test_shots_are_chosen_near_hitter_past_the_net_and_paired_within_a_flight():
    track = _track(hits=(10.0, 13.0, 20.0), bounces=((11.0, [0, 20]), (17.5, [0, 20])))
    shots = [
        _shot(10.0, 1),  # chosen: bounce 1.0 s later, before the next hit
        _shot(13.0, 2),  # first bounce 4.5 s later: another rally's bounce, left out
        _shot(10.0, 3, side="far"),  # far hitter
        _shot(10.0, 4, provenance="inferred"),  # bounce not measured
        _shot(10.0, 5),  # bounce on the near side of the net
        _shot(20.0, 6),  # no bounce after it at all
        _shot(10.0, 7),  # no shot row
    ]
    rows = [_row(1, 0, 20), _row(2, 0, 20), _row(3, 0, 20), _row(4, 0, 20), _row(5, 0, 8)]
    rows.append(_row(6, 0, 20))
    chosen, mispaired = vl.select_shots(_staged(shots, rows), track, 2.0)
    assert [(s["point_number"], t) for s, _, _, t in chosen] == [(1, 11.0)]
    assert mispaired == 1


def test_fit_inputs_hide_the_track_from_the_cut_and_follow_the_hits_provenance():
    track = _track()
    config = LandingConfig()
    kwargs = vl.fit_inputs(_shot(10.0, 1), track, config, cut_at=10.5)
    assert kwargs["times"].min() > 10.01 and kwargs["times"].max() < 10.5
    assert kwargs["contact_pixel"] == [0.0, 50.0] and kwargs["time_sd"] == 0.02
    assert kwargs["feet"] == [0.5, -1.0] and kwargs["serve"] is False
    assert kwargs["seed"] == config.seed + 10_000
    # A shot with no checkpoint hit at its time is an inferred hit: no contact, >= 0.3 s.
    inferred = vl.fit_inputs(_shot(11.5, 1), track, config, cut_at=20.0)
    assert inferred["contact_pixel"] is None and inferred["time_sd"] == 0.3
    # The flight ends before the next hit even when the cut is later.
    assert inferred["times"].max() < 13.0 - 0.03 + 1e-9
    assert vl.is_serve(_shot(1.0, 1, shot_type="first_serve"))


def test_check_shot_records_both_calls_and_the_seen_bounce():
    track = _track()
    shot = _shot(10.0, 1)
    calls = []

    def fit(camera, times, pixels, **kwargs):
        calls.append(len(times))
        return _estimate((0.0, 18.0)) if len(calls) == 1 else _estimate(ok=False)

    rows = vl.check_shot(
        None,
        shot,
        {"serve_zone": None},
        _row(1, 0.0, 20.0),
        11.0,
        track,
        LandingConfig(),
        ["cut05", "cut60"],
        fit=fit,
    )
    first, second = rows
    assert calls[0] > calls[1]  # a longer cut hides more of the track
    assert first["ok"] and first["seen_in"] is True and first["seen_call"]["value"] == "In"
    assert first["call"]["value"] == "In" and first["call_refit_only"]["value"] == "In"
    # The floor only narrows the clearance, never widens it.
    assert first["call"]["clearance_m"] < first["call_refit_only"]["clearance_m"]
    assert first["refit_cov"][0][0] == pytest.approx(0.0025)
    assert not second["ok"] and second["call"] is None and second["est"] is None
    # A serve with no known zone has no box to be judged against.
    serve = _shot(10.0, 1, shot_type="first_serve")
    rows = vl.check_shot(
        None,
        serve,
        {"serve_zone": None},
        _row(1, 0.0, 20.0),
        11.0,
        track,
        LandingConfig(),
        ["cut05"],
        fit=lambda *a, **k: _estimate(),
    )
    assert rows[0]["box"] is None and rows[0]["call"] is None and rows[0]["seen_in"] is None


def _summary_row(mode, est, seen, call, refit_call, seen_in=True, refit_sd=0.05):
    total, spread = refit_sd**2 + 0.09, refit_sd**2
    return {
        "mode": mode,
        "ok": est is not None,
        "est": est,
        "seen": seen,
        "seen_unc": [0.3, 0.6],
        "seen_in": seen_in,
        "cov": [[total, 0], [0, total]],
        "refit_cov": [[spread, 0], [0, spread]],
        "call": call,
        "call_refit_only": refit_call,
    }


def test_summary_counts_coverage_and_agreement_with_their_denominators():
    wide_in = {"value": "In", "wide": True}
    narrow_out = {"value": "Out", "wide": False}
    rows = [
        # Seen 0.2 m off: inside the floored region, outside the refits' own.
        _summary_row("cut05", [0.0, 18.0], [0.0, 18.2], wide_in, wide_in),
        # Seen 1.0 m off: outside both regions; a narrow wrong Out that the floor removes.
        _summary_row("cut30", [0.0, 18.0], [0.0, 19.0], None, narrow_out),
        _summary_row("cut60", None, [0.0, 18.0], None, None),
    ]
    summary = vl.summarise({"rec": rows})
    whole = summary["rec"]
    assert whole["tried"] == 3 and whole["ok"] == 2
    assert whole["coverage"] == {
        "with_floor": 1,
        "refit_only": 0,
        "refit_plus_seen_uncertainty": 2,  # the seen bounce's 0.6 m along is generous
    }
    assert whole["with_floor"] == {"calls": 1, "agree": 1, "wide": 1, "wide_agree": 1}
    assert whole["refit_only"] == {"calls": 2, "agree": 1, "wide": 1, "wide_agree": 1}
    assert summary["rec/cut60"]["ok"] == 0 and summary["all"] == whole
    lines = vl.report_lines(summary)
    assert any(
        line.startswith("rec | 2/3 | 1/2 / 0/2 / 2/2 | 1/1 | 1/1 | 1/2 | 1/1") for line in lines
    )


def test_run_writes_rows_and_summarise_pools_recordings(tmp_path, monkeypatch, capsys):
    staged = tmp_path / "staged.json"
    staged.write_text(json.dumps(_staged([_shot(10.0, 1)], [_row(1, 0.0, 20.0)])))
    monkeypatch.setattr(vl, "camera_of", lambda record: object())
    monkeypatch.setattr(vl, "estimate_landing", lambda *a, **k: _estimate())
    out = tmp_path / "rows.json"
    args = vl.build_parser().parse_args(["run", "work", str(staged), str(out), "--limit", "5"])
    assert vl.run(args, loader=lambda work: _track()) == 0
    written = json.loads(out.read_text())
    assert written["shots"] == 1 and len(written["rows"]) == 3 and written["mispaired"] == 0
    assert "1 shot(s) x 3 mode(s)" in capsys.readouterr().out

    summary = tmp_path / "summary.json"
    assert vl.main(["summarise", f"a={out}", str(out), "--json", str(summary)]) == 0
    pooled = json.loads(summary.read_text())
    assert pooled["a"]["tried"] == 3 and pooled["rows"]["tried"] == 3
    assert pooled["all"]["tried"] == 6


def test_problems_the_user_can_fix_exit_2(tmp_path, monkeypatch, capsys):
    staged = tmp_path / "staged.json"
    staged.write_text(json.dumps({"tracking": {}}))
    assert vl.main(["run", "work", str(staged), str(tmp_path / "o.json")]) == 2
    assert "no court calibration" in capsys.readouterr().err
    staged.write_text(json.dumps(_staged([], [])))
    monkeypatch.setattr(vl, "camera_of", lambda record: object())
    monkeypatch.setattr(vl, "load_track", lambda work: _track())
    args = vl.build_parser().parse_args(
        ["run", "w", str(staged), str(tmp_path / "o.json"), "--modes", "cut99"]
    )
    with pytest.raises(ValueError, match="Unknown mode"):
        vl.run(args, loader=lambda work: _track())


def test_camera_of_refuses_a_calibration_no_camera_fits():
    with pytest.raises(ValueError, match="No camera"):
        vl.camera_of(
            {
                "tracking": {
                    "calibration": {
                        "homography": np.zeros((3, 3)).tolist(),
                        "image_size": [1920, 1080],
                    }
                }
            }
        )


def test_load_track_refuses_a_folder_without_checkpoints(tmp_path):
    with pytest.raises(ValueError, match="No readable chunk checkpoints"):
        vl.load_track(tmp_path)
