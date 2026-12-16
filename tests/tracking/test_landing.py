"""Tests for `tracking.landing`: unseen landings estimated from the ball's flight.

Synthetic throughout: a known launch is flown by the module's own flight
model, projected through a known camera, cut short where a far bounce would
hide behind the net tape, and the landing recovered from what is left.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tracking import assemble, landing
from tracking.config import LandingConfig, TrackerConfig
from tracking.players import FAR, NEAR
from tracking.provenance import Provenance, Tagged

from . import points as P
from .conftest import exact_calibration, make_camera

WIDE = (1920, 1080)
FAST = LandingConfig(samples=16, iterations=25, sample_iterations=15)


@pytest.fixture(scope="module")
def real_like():
    """A camera like the real recording's: 2.45m up, 6.3m behind the baseline."""
    return make_camera(size=WIDE, focal=0.67, height=2.45, back=6.3)


@pytest.fixture(scope="module")
def camera(real_like):
    """That camera, as `landing` recovers it from a court calibration."""
    recovered = landing.Camera.from_calibration(exact_calibration(real_like, WIDE))
    assert recovered is not None
    return recovered


def fly(theta, until=3.0, rate=60.0):
    """Flies one ball and samples it at a video frame rate."""
    times = np.arange(1, int(until * rate)) / rate
    flight = landing.simulate(
        np.asarray([theta], dtype=float), np.array([0.0202]), times, until, 1 / 240
    )
    return times, flight.positions[0], flight.landing[0], bool(flight.net[0])


def launch(x=0.5, vx=0.0, vy=24.0, vz=4.0, z=1.0, y=-0.5, spin=-0.5):
    """A groundstroke from the near baseline toward the far end."""
    return [x, y, z, vx, vy, vz, spin, 0.75, 0.65, 0.0]


def observe(camera, times, positions, until, noise=0.8, seed=1):
    """What the tracker would have seen: pixels up to `until`, with jitter."""
    keep = times < until
    pixels, _ = camera.project(positions[keep])
    pixels = pixels + np.random.default_rng(seed).normal(0.0, noise, pixels.shape)
    return times[keep], pixels


# --------------------------------------------------------------------------
# The camera and the flight model
# --------------------------------------------------------------------------


def test_the_camera_recovered_from_the_calibration_projects_like_the_real_one(real_like, camera):
    points = np.array([[0.0, 0.0, 0.0], [3.0, 11.885, 0.914], [-2.0, 20.0, 2.5], [4.1, 23.77, 0]])
    lifted = np.hstack([points, np.ones((len(points), 1))]) @ real_like.T
    truth = lifted[:, :2] / lifted[:, 2:]
    pixels, depth = camera.project(points)
    assert np.allclose(pixels, truth, atol=0.5)
    assert (depth > 0).all()
    assert camera.centre == pytest.approx([0.0, -6.3, 2.45], abs=0.05)
    above = camera.at_height(truth[2], 2.5)
    assert above == pytest.approx(points[2], abs=0.05)


def test_a_recovered_z_axis_pointing_down_is_turned_round(real_like):
    # The ground homography cannot tell up from down; the camera must be above.
    flipped = real_like.copy()
    flipped[:, 2] = -flipped[:, 2]
    camera = landing.Camera.from_matrix(-flipped)
    assert camera.centre[2] == pytest.approx(2.45, abs=1e-6)
    lifted = np.array([1.0, 15.0, 1.5, 1.0]) @ real_like.T
    assert camera.project(np.array([1.0, 15.0, 1.5]))[0] == pytest.approx(
        lifted[:2] / lifted[2], abs=1e-6
    )
    assert landing.Camera.from_matrix(make_camera(size=WIDE, height=0.0)) is None


def test_without_drag_or_spin_the_flight_is_the_textbook_parabola():
    theta = np.array([[0.0, 0.0, 1.0, 0.0, 20.0, 5.0, 0.0, 0.75, 0.65, 0.0]])
    flight = landing.simulate(theta, np.array([0.0]), np.array([0.5]), 3.0, 1 / 480)
    g = landing.GRAVITY
    rise = 5.0 + np.sqrt(25.0 + 2 * g * (1.0 - landing.BALL_RADIUS_M))
    when = rise / g
    assert flight.landing[0, 2] == pytest.approx(when, abs=0.005)
    assert flight.landing[0, 1] == pytest.approx(20.0 * when, abs=0.05)
    assert flight.positions[0, 0] == pytest.approx([0.0, 10.0, 1.0 + 2.5 - g / 8], abs=0.01)
    assert flight.clearance[0] > 0 and not flight.net[0]


def test_a_ball_too_low_at_the_net_or_short_of_it_did_not_clear():
    low = launch(vy=25.0, vz=1.5)
    short = launch(vy=6.0, vz=2.0)
    flight = landing.simulate(
        np.array([low, short], dtype=float), np.full(2, 0.0202), np.array([0.1]), 3.0, 1 / 240
    )
    assert flight.net.tolist() == [True, True]
    assert flight.clearance[0] < 0  # met the tape
    assert np.isnan(flight.cross_time[1])  # came down before ever crossing


def test_a_contact_time_offset_delays_the_whole_flight():
    base = launch()
    later = list(base)
    later[9] = 0.2
    times = np.array([0.1, 0.5])
    flight = landing.simulate(
        np.array([base, later], dtype=float), np.full(2, 0.0202), times, 3.0, 1 / 240
    )
    assert flight.landing[1, 2] - flight.landing[0, 2] == pytest.approx(0.2, abs=1e-6)
    assert flight.positions[1, 0] == pytest.approx(base[:3])  # before contact: at contact


# --------------------------------------------------------------------------
# Recovering a landing
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shot, value",
    [
        (launch(x=0.5, vx=-0.3, vy=22.0, vz=4.5), "In"),  # lands mid-court at the far end
        (launch(x=-1.0, vx=0.6, vy=31.0, vz=6.0, spin=0.5), "Out"),  # sails far beyond the baseline
    ],
)
def test_a_hidden_far_landing_is_recovered_from_the_flight(camera, shot, value):
    times, positions, truth, net = fly(shot)
    assert not net
    seen_times, pixels = observe(camera, times, positions, truth[2] - 0.15)
    estimate = landing.estimate_landing(
        camera, seen_times, pixels, hit_pts=0.0, hitter_side=NEAR,
        feet=(shot[0], shot[1]), config=FAST,
    )
    assert estimate.ok, estimate.reason
    assert estimate.provenance is Provenance.INFERRED and estimate.source == landing.SOURCE
    error = np.subtract(estimate.court_xy, truth[:2])
    assert abs(error[0]) < 0.4 and abs(error[1]) < 1.5
    sd = estimate.sigma_m
    assert sd[1] > sd[0] > 0  # depth is the weak direction from behind the baseline
    call = landing.call_landing(estimate, NEAR, config=FAST)
    assert call.value == value
    assert call.clearance_m > 0 and call.reason
    record = estimate.to_dict()
    assert record["court_xy"] and record["sigma_m"] and "samples" not in record


def test_the_region_adds_the_seen_bounce_floor_to_the_refits_spread(camera):
    # Measured 2026-12-10: the refits' spread alone held hidden seen bounces
    # 0-44% of the time and could be a centimetre or two wide. The region is
    # that spread plus the floor a seen bounce carries, in every direction.
    times, positions, truth, _ = fly(launch(x=0.5, vx=-0.3, vy=22.0, vz=4.5))
    seen_times, pixels = observe(camera, times, positions, truth[2] - 0.15)
    estimate = landing.estimate_landing(
        camera, seen_times, pixels, hit_pts=0.0, hitter_side=NEAR, feet=(0.5, -0.5), config=FAST
    )
    floor = landing.REGION_FLOOR_M**2
    assert landing.REGION_FLOOR_M == 0.3
    region, refits = np.array(estimate.covariance), np.array(estimate.refit_covariance)
    assert region - refits == pytest.approx(np.eye(2) * floor)
    assert min(estimate.sigma_m) >= landing.REGION_FLOOR_M
    record = estimate.to_dict()
    assert np.array(record["refit_covariance"]) == pytest.approx(refits, abs=1e-4)
    assert landing.LandingEstimate(False, "no flight").to_dict()["refit_covariance"] is None


def test_a_landing_next_to_the_line_is_unclear(camera):
    near_line = launch(x=0.0, vy=31.0, vz=4.5)  # comes down 0.1m inside the baseline
    times, positions, truth, _ = fly(near_line)
    assert abs(truth[1] - 23.77) < 0.2
    seen_times, pixels = observe(camera, times, positions, truth[2] - 0.3)
    estimate = landing.estimate_landing(
        camera, seen_times, pixels, hit_pts=0.0, hitter_side=NEAR, feet=(0.0, -0.5), config=FAST
    )
    call = landing.call_landing(estimate, NEAR, config=FAST)
    assert call.value is None and not call.wide
    assert "unclear" in call.reason


def test_a_far_hitters_shot_is_followed_toward_the_camera(camera):
    shot = [1.0, 24.0, 1.0, -1.0, -24.0, 4.0, -0.5, 0.75, 0.65, 0.0]
    times, positions, truth, net = fly(shot)
    assert not net and truth[1] < 11.885
    seen_times, pixels = observe(camera, times, positions, truth[2] - 0.1)
    estimate = landing.estimate_landing(
        camera, seen_times + 100.0, pixels, hit_pts=100.0, hitter_side=FAR, feet=(1.0, 24.0),
        config=FAST,
    )
    assert estimate.ok, estimate.reason
    assert np.hypot(*np.subtract(estimate.court_xy, truth[:2])) < 0.5
    assert landing.call_landing(estimate, FAR, config=FAST).value == "In"


def test_positions_after_the_flight_ended_are_left_out(camera):
    shot = launch(vy=22.0, vz=4.5)
    times, positions, truth, _ = fly(shot)
    seen_times, pixels = observe(camera, times, positions, truth[2] - 0.15)
    # ...then the ball is picked up and carried off somewhere else entirely.
    junk_times = seen_times[-1] + np.arange(1, 13) / 60
    junk = np.column_stack([np.linspace(200, 260, 12), np.linspace(900, 880, 12)])
    estimate = landing.estimate_landing(
        camera, np.concatenate([seen_times, junk_times]), np.vstack([pixels, junk]),
        hit_pts=0.0, hitter_side=NEAR, feet=(shot[0], shot[1]), config=FAST,
    )
    assert estimate.ok
    assert estimate.observations == len(seen_times)
    assert abs(estimate.court_xy[1] - truth[1]) < 1.5


@pytest.mark.parametrize(
    "count, feet, reason",
    [
        (5, (0.5, -0.5), "only 5 tracked positions"),
        (40, None, "where the ball was struck from is not known"),
    ],
)
def test_too_little_to_go_on_abstains(camera, count, feet, reason):
    times, positions, _, _ = fly(launch())
    pixels, _ = camera.project(positions[:count])
    estimate = landing.estimate_landing(
        camera, times[:count], pixels, hit_pts=0.0, hitter_side=NEAR, feet=feet, config=FAST
    )
    assert not estimate.ok and reason in estimate.reason
    assert estimate.court_xy is None
    call = landing.call_landing(estimate, NEAR)
    assert call.value is None and call.reason == estimate.reason


def test_a_track_no_flight_explains_abstains(camera):
    times = np.arange(1, 50) / 60
    rng = np.random.default_rng(3)
    pixels = np.column_stack([rng.uniform(200, 1700, 49), rng.uniform(300, 900, 49)])
    estimate = landing.estimate_landing(
        camera, times, pixels, hit_pts=0.0, hitter_side=NEAR, feet=(0.0, -0.5), config=FAST
    )
    assert not estimate.ok
    assert "fit" in estimate.reason or "flight" in estimate.reason


def test_a_flight_that_needs_implausible_spin_abstains(camera):
    floater = launch(vy=26.0, vz=1.5, spin=7.0)  # held up by far more lift than a stroke gives
    times, positions, truth, _ = fly(floater)
    seen_times, pixels = observe(camera, times, positions, truth[2] - 0.15)
    estimate = landing.estimate_landing(
        camera, seen_times, pixels, hit_pts=0.0, hitter_side=NEAR, feet=(0.5, -0.5), config=FAST
    )
    assert not estimate.ok and "implausible spin" in estimate.reason
    assert estimate.spin_accel > 4.0


def test_a_ball_hit_into_the_net_is_called_net(camera):
    shot = launch(vy=19.0, vz=0.5, z=0.9)
    times, positions, truth, net = fly(shot)
    assert net
    seen_times, pixels = observe(camera, times, positions, 0.45)
    estimate = landing.estimate_landing(
        camera, seen_times, pixels, hit_pts=0.0, hitter_side=NEAR, feet=(shot[0], shot[1]),
        config=FAST,
    )
    assert estimate.net_share >= 0.95
    call = landing.call_landing(estimate, NEAR, config=FAST)
    assert call.value is None and "not called from an estimate" in call.reason
    allowed = LandingConfig(samples=16, iterations=25, sample_iterations=15, call_net=True)
    call = landing.call_landing(estimate, NEAR, config=allowed)
    assert call.value == "Net" and not call.wide


# --------------------------------------------------------------------------
# The call
# --------------------------------------------------------------------------


def spread(x, y, sd=(0.1, 0.2), count=200, net=0.0):
    """An estimate whose refits land around (x, y); a `net` share more did not clear."""
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.normal(x, sd[0], count), rng.normal(y, sd[1], count)])
    cov = np.cov(pts.T)
    refits = count if net >= 1.0 else int(round(count / (1.0 - net)))
    return landing.LandingEstimate(
        True, "test", court_xy=(x, y), covariance=tuple(map(tuple, cov)), samples=pts,
        refits=refits, net_share=net,
    )


@pytest.mark.parametrize(
    "y, value, wide",
    [
        (18.0, "In", True),  # 5.8m inside, sd 0.2: the region clears by far more than 1m
        (23.0, "In", False),  # inside, but the region clears the baseline by under 1m
        (23.6, None, False),  # the region straddles the baseline
        (24.6, "Out", False),
        (27.0, "Out", True),
        (12.5, "In", False),  # just past the net: the region clears it by under 1m
    ],
)
def test_a_call_needs_the_95_region_clear_of_the_line_and_wide_needs_room(y, value, wide):
    call = landing.call_landing(spread(0.0, y), NEAR, config=LandingConfig(wide_margin_m=1.0))
    assert (call.value, call.wide) == (value, wide)
    if value is not None:
        assert call.clearance_m > 0 and (call.clearance_m >= 1.0) == wide


def test_a_serve_is_judged_against_its_service_box():
    deep = spread(-2.0, 19.0, sd=(0.1, 0.2))
    assert landing.call_landing(deep, NEAR, serve_zone="deuce").value == "Out"  # long
    short = spread(-2.0, 15.0, sd=(0.1, 0.2))
    assert landing.call_landing(short, NEAR, serve_zone="deuce").value == "In"
    assert landing.call_landing(short, NEAR, serve_zone="ad").value == "Out"  # wrong box
    tagged, call, record = landing.judge_shot(short, NEAR, serve=True, serve_zone=None)
    assert tagged is None and "server's half is not known" in call.reason
    assert record["target"] == "service box"


def test_a_split_between_net_and_court_is_unclear_and_net_needs_95_percent():
    allowed = LandingConfig(call_net=True)
    assert landing.call_landing(spread(0.0, 16.0, net=0.5), NEAR, config=allowed).value is None
    assert landing.call_landing(spread(0.0, 16.0, net=0.96), NEAR, config=allowed).value == "Net"
    assert landing.call_landing(spread(0.0, 16.0, net=0.96), NEAR).value is None
    empty = landing.LandingEstimate(True, "test", refits=10, net_share=0.3)
    assert landing.call_landing(empty, NEAR).value is None


def test_a_clear_call_is_tagged_inferred_with_its_share():
    tagged, call, record = landing.judge_shot(spread(0.0, 18.0), NEAR)
    assert tagged == Tagged("In", Provenance.INFERRED, call.in_share, landing.SOURCE)
    assert record["call"]["wide"] is True and record["estimate"]["court_xy"] == [0.0, 18.0]
    assert record["wide_margin_m"] == LandingConfig().wide_margin_m


# --------------------------------------------------------------------------
# A whole match: which shots are estimated
# --------------------------------------------------------------------------


def _shot(pts, side, bounce=None, result=None, returned=False, provenance=Provenance.MEASURED):
    hit = SimpleNamespace(
        pts=pts, side=side, position=(0.5, -0.5) if side == NEAR else (0.5, 24.0),
        image_xy=None, provenance=provenance, time_uncertainty=0.03,
    )
    return SimpleNamespace(
        hit=hit, bounce=bounce, returned=returned, serve=False,
        result=Tagged(result, Provenance.INFERRED),
    )


def test_only_unseen_unknown_landings_are_estimated_and_only_from_seen_positions(
    camera, real_like
):
    shot = launch(vy=22.0, vz=4.5)
    times, positions, truth, _ = fly(shot, until=1.2)
    pixels, _ = camera.project(positions)
    state = np.ones(len(times), dtype=np.int8)
    state[::5] = 2  # bridged by the filter: never used
    pixels_with_bad = pixels.copy()
    pixels_with_bad[state == 2] += 300.0
    ball = SimpleNamespace(frame_pts=times + 10.0, state=state, image_xy=pixels_with_bad)
    unseen = _shot(10.0, NEAR)
    bounced = _shot(20.0, NEAR, bounce=object())
    known = _shot(30.0, NEAR, result="In")
    returned = _shot(40.0, NEAR, returned=True)
    events = SimpleNamespace(
        ball=ball, hits=[s.hit for s in (unseen, bounced, known, returned)],
        shots=[unseen, bounced, known, returned],
    )
    calibration = exact_calibration(real_like, WIDE)
    cache = {}
    found = landing.estimate_shots(events, calibration, FAST, cache)
    assert list(found) == [landing.key(10.0)]
    assert found[landing.key(10.0)].ok
    assert abs(found[landing.key(10.0)].court_xy[1] - truth[1]) < 1.5
    # A second call reuses the cache instead of fitting again.
    cache[landing.key(10.0)] = landing.LandingEstimate(False, "cached")
    assert landing.estimate_shots(events, calibration, FAST, cache)[10.0].reason == "cached"
    assert landing.estimate_shots(events, None, FAST) == {}
    assert landing.estimate_shots(events, calibration, LandingConfig(enabled=False)) == {}


def test_track_arrays_reads_measured_positions_from_either_kind_of_track():
    from tracking.ball import BallObservation, Visibility

    def obs(pts, provenance):
        return BallObservation(
            0, pts, (1.0, 2.0), None, (0.0, 0.0), 1.0, Visibility.VISIBLE, provenance, 0
        )

    seen = [obs(1.0, Provenance.MEASURED), obs(2.0, Provenance.INTERPOLATED)]
    full = SimpleNamespace(observations=seen)
    times, pixels = landing.track_arrays(full)
    assert times.tolist() == [1.0] and pixels.tolist() == [[1.0, 2.0]]


def test_an_inferred_hit_gets_a_wide_time_prior():
    inferred = SimpleNamespace(time_uncertainty=0.1, provenance=Provenance.INFERRED)
    seen = SimpleNamespace(time_uncertainty=0.03, provenance=Provenance.MEASURED)
    assert landing.hit_time_sd(inferred) == 0.3
    assert landing.hit_time_sd(seen) == 0.03


# --------------------------------------------------------------------------
# Assembly: an estimate informs the ending, within the tier rules
# --------------------------------------------------------------------------


def _assembled(estimate, piece=None):
    piece = piece or P.rally(NEAR, "deuce", 3, end="unknown")
    events, labels = P.build(piece)
    last = events.shots[-1]
    landings = {landing.key(last.hit.pts): estimate}
    return assemble.assemble(
        events, labels, assemble.MatchSetup("Host", "Guest", "A"), landings=landings
    )


def test_a_wide_estimated_landing_decides_the_point_and_says_how():
    match = _assembled(spread(0.0, 18.0))  # the host's last shot, well in
    assert match.export.shots[-1].result == "In"
    trace = match.traces[-1]
    assert trace.fields["result"].source == landing.SOURCE
    assert trace.fields["result"].provenance is Provenance.INFERRED
    assert "result" not in trace.guesses
    assert trace.fields["landing_xy"].value == pytest.approx((0.0, 18.0))
    assert any(n.startswith("result estimated from the ball's flight") for n in trace.notes)
    assert trace.to_dict()["landing"]["call"]["value"] == "In"
    assert assemble.ShotTrace.from_dict(trace.to_dict()).landing == trace.landing
    ending = match.endings[1]
    assert (ending["known"], ending["call"]) == ("estimated", "confident")
    assert ending["basis"] == "estimated"
    assert ending["host_won"] is True
    assert "estimated from the ball's flight" in ending["note"]
    assert match.summary["landings"]["confident_points"] == 1
    assert match.summary["landings"]["called"]["In"] == 1
    assert match.summary["endings"]["estimated"] == 1


def test_a_wide_estimate_may_feed_the_rules_but_what_they_derive_stays_a_suggestion():
    # The guest double-faults (second serve unseen) and loses three more points;
    # the third of those ends unseen, but its flight is estimated well out.
    def hold(server, person):
        return [P.serve(server, zone, person=person) for zone in ("deuce", "ad", "deuce", "ad")]

    pieces = [
        *hold(NEAR, "A"),
        P.serve(FAR, "deuce", person="B", landing="net"),
        (6.0, P.serve(FAR, "deuce", person="B", landing="unseen")),
        P.rally(FAR, "ad", 3, end="net", person="B"),
        P.rally(FAR, "deuce", 3, end="unknown", person="B"),
        P.rally(FAR, "ad", 3, end="net", person="B"),
        *hold(NEAR, "A"),
    ]
    events, labels = P.build(*pieces)
    unseen = events.shots[11]
    assert (unseen.hit.side, unseen.bounce) == (FAR, None)
    match = assemble.assemble(
        events, labels, assemble.MatchSetup("Host", "Guest", "A"),
        landings={landing.key(unseen.hit.pts): spread(0.0, -3.0)},  # 3m behind the near line
    )
    estimated = next(e for e in match.endings.values() if e["basis"] == "estimated")
    assert (estimated["known"], estimated["call"], estimated["host_won"]) == (
        "estimated", "confident", True
    )
    second = next(r for r in match.export.shots if r.shot_type == "second_serve")
    assert second.result is None
    ending = match.endings[second.point_number]
    # T4 (2026-11-27): whatever the rules derive is a suggestion, staged as nothing.
    assert (ending["call"], ending["basis"], ending["host_won"]) == ("suggestion", "rules", True)
    assert match.summary["calls"]["confident"] == sum(
        e["call"] == "confident" for e in match.endings.values()
    )


def test_an_estimate_without_room_to_spare_is_only_a_suggestion():
    match = _assembled(spread(0.0, 23.0))  # in, but the region clears the baseline by < 1m
    assert match.export.shots[-1].result == "In"
    ending = match.endings[1]
    assert (ending["call"], ending["basis"]) == ("suggestion", "weak_reading")
    assert ending["host_won"] is True
    assert "estimated from the ball's flight, but not with room to spare" in ending["reason"]
    assert ending["note"].startswith("UNDETERMINED - who won: staged with no winner")


def test_an_estimated_net_is_not_called_and_never_more_than_a_suggestion():
    match = _assembled(spread(0.0, 16.0, net=1.0))
    assert match.export.shots[-1].result is None  # not called by default
    events, labels = P.build(P.rally(NEAR, "deuce", 3, end="unknown"))
    config = TrackerConfig(landing=LandingConfig(call_net=True))
    netted = assemble.assemble(
        events, labels, assemble.MatchSetup("Host", "Guest", "A"), config=config,
        landings={landing.key(events.shots[-1].hit.pts): spread(0.0, 16.0, net=1.0)},
    )
    assert netted.export.shots[-1].result == "Net"
    assert netted.endings[1]["call"] == "suggestion"


def test_an_unclear_estimate_leaves_the_result_unknown_and_notes_why():
    match = _assembled(spread(0.0, 23.7))
    assert match.export.shots[-1].result is None
    trace = match.traces[-1]
    assert "result" in trace.guesses
    assert any(n.startswith("landing estimated, no call") for n in trace.notes)
    assert match.endings[1]["call"] == "unknown"


def test_a_seen_bounce_is_never_overridden_by_an_estimate():
    close = P.rally(NEAR, "deuce", 3, end="unknown")
    close.bounces.append(P.bounce(3.8, 0.0, 23.72))  # seen, too close to call
    match = _assembled(spread(0.0, 27.0), close)  # an estimate that says far out
    assert match.export.shots[-1].result == "In"  # leans the way the seen bounce does
    assert match.traces[-1].landing is None
    assert match.traces[-1].fields["result"].source != landing.SOURCE


def test_without_estimates_assembly_is_unchanged():
    piece = P.rally(NEAR, "deuce", 3, end="unknown")
    events, labels = P.build(piece)
    plain = assemble.assemble(events, labels, assemble.MatchSetup("Host", "Guest", "A"))
    assert plain.export.shots[-1].result is None
    assert all(t.landing is None and "landing" not in t.to_dict() for t in plain.traces)
    assert TrackerConfig().landing == LandingConfig()


# --------------------------------------------------------------------------
# Edge cases of the camera and the fit
# --------------------------------------------------------------------------


def test_a_line_of_sight_parallel_to_the_plane_never_reaches_it():
    # Rays here are (u, 1, v) for at_height's plane and (u, v, 1) for at_depth's.
    origin = np.zeros(3)
    upright = landing.Camera(
        np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 1.0, 0, 0]]), origin
    )
    assert upright.at_height((5.0, 0.0), 1.0) is None  # level with the camera
    assert upright.at_height((5.0, 2.0), 1.0) == pytest.approx([2.5, 0.5, 1.0])
    level = landing.Camera(np.hstack([np.eye(3), np.zeros((3, 1))]), origin)
    assert level.at_depth((5.0, 0.0), 10.0) is None
    assert level.at_depth((5.0, 2.0), 10.0) == pytest.approx([25.0, 10.0, 5.0])


def test_an_abstention_has_no_spread():
    abstained = landing.LandingEstimate(False, "no flight")
    assert abstained.sigma_m is None
    assert abstained.to_dict()["sigma_m"] is None


def test_with_no_line_of_sight_to_start_from_the_prior_is_the_only_start():
    blind = SimpleNamespace(at_height=lambda pixel, height: None)
    prior = np.arange(10, dtype=float)
    starts = landing._starts(
        blind, np.array([0.1, 0.2, 0.3]), np.zeros((3, 2)), prior, [(np.zeros(3), 0.0)]
    )
    assert starts.tolist() == [prior.tolist()]


def _groundstroke(camera):
    shot = launch(vy=22.0, vz=4.5)
    times, positions, truth, _ = fly(shot)
    seen_times, pixels = observe(camera, times, positions, truth[2] - 0.15)
    return shot, truth, seen_times, pixels


def _estimate(camera, shot, times, pixels, **options):
    settings = dict(hit_pts=0.0, hitter_side=NEAR, feet=(shot[0], shot[1]), config=FAST)
    settings.update(options)
    return landing.estimate_landing(camera, times, pixels, **settings)


def test_the_ball_seen_at_the_hit_anchors_the_flight_and_is_not_counted_as_a_sighting(camera):
    shot, truth, times, pixels = _groundstroke(camera)
    at_hit, _ = camera.project(np.array([shot[:3]]))
    estimate = _estimate(camera, shot, times, pixels, contact_pixel=at_hit[0])
    assert estimate.ok, estimate.reason
    assert estimate.observations == len(times)  # the contact pixel is a prior, not a sighting
    assert np.hypot(*np.subtract(estimate.court_xy, truth[:2])) < 1.0


def test_a_contact_pixel_nowhere_near_the_hitter_is_not_believed(camera):
    shot, _, times, pixels = _groundstroke(camera)
    # More than 3m from the hitter's feet at contact height: the start falls
    # back to the feet, and a flight forced through that pixel fits nothing.
    estimate = _estimate(camera, shot, times, pixels, contact_pixel=(100.0, 1000.0))
    assert not estimate.ok and "no flight from the hit fits the track" in estimate.reason


def test_an_uncertain_hit_seen_late_is_still_fitted(camera):
    shot, truth, times, pixels = _groundstroke(camera)
    late = times > 0.2  # first seen 0.2s after the reported hit, whose time is unsure
    estimate = _estimate(camera, shot, times[late], pixels[late], time_sd=0.1)
    assert estimate.ok, estimate.reason
    assert abs(estimate.court_xy[1] - truth[1]) < 1.5


def test_a_flight_seen_for_too_short_a_time_abstains(camera):
    shot, _, times, pixels = _groundstroke(camera)
    estimate = _estimate(camera, shot, np.linspace(0.02, 0.2, 10), pixels[:10])
    assert not estimate.ok and estimate.reason == "the tracked flight is too short to fit"


@pytest.mark.parametrize(
    "good, reason",
    [
        (6, "only 6 tracked positions fit one flight from the hit"),
        (12, "the part of the track that fits a flight is too short"),
    ],
)
def test_a_flight_buried_in_junk_abstains_when_too_little_of_it_fits(camera, good, reason):
    shot, _, times, pixels = _groundstroke(camera)
    rng = np.random.default_rng(0)
    junk_times = times[good - 1] + np.arange(1, 15) / 30
    junk = np.column_stack([rng.uniform(100, 1800, 14), rng.uniform(100, 1000, 14)])
    estimate = _estimate(
        camera, shot, np.concatenate([times[:good], junk_times]), np.vstack([pixels[:good], junk])
    )
    assert not estimate.ok and estimate.reason == reason
    assert estimate.observations == good


def test_refits_that_cannot_match_their_own_track_make_it_abstain(camera):
    shot, _, times, pixels = _groundstroke(camera)
    # Jitter far beyond what a refit may miss by: no refit counts.
    strict = LandingConfig(
        samples=8, iterations=25, sample_iterations=5, pixel_sigma=4.0, max_rms_px=1.5
    )
    estimate = _estimate(camera, shot, times, pixels, config=strict)
    assert not estimate.ok
    assert estimate.reason == "only 0 of 8 refits of the flight matched the track"


def test_a_fit_that_cannot_be_solved_stops_instead_of_failing(camera, monkeypatch):
    shot, _, times, pixels = _groundstroke(camera)

    def singular(*args, **kwargs):
        raise np.linalg.LinAlgError("Singular matrix")

    monkeypatch.setattr(landing.np.linalg, "solve", singular)
    estimate = _estimate(camera, shot, times, pixels)
    # No step is ever taken, so the unrefined starting guess is judged - and fails.
    assert not estimate.ok and "fit one flight" in estimate.reason


def test_no_landing_is_estimated_without_a_camera_above_the_court():
    events = SimpleNamespace(ball=None, hits=[], shots=[_shot(10.0, NEAR)])
    # An identity homography recovers no camera standing above the court.
    below = SimpleNamespace(homography=np.diag([1.0, 1.0, 1.0]), image_size=WIDE)
    assert landing.Camera.from_calibration(below) is None
    assert landing.estimate_shots(events, below, FAST) == {}


# --------------------------------------------------------------------------
# Light the estimate was never checked in (owner's decision, 2026-12-10)
# --------------------------------------------------------------------------


def _scene(brightness, rgb):
    from tracking.ball import SceneStats

    return SceneStats(100, brightness, 25.0, rgb, 0.0)


def test_estimates_are_held_back_in_light_unlike_the_daylight_reference():
    from tracking import conditions

    reference = conditions.load_reference()
    # The four real recordings' measured courts (cluster 6.7.0 staged files).
    day = _scene(114.1, (83.1, 119.2, 169.7))  # 2026-08-21, the reference match
    pale = _scene(152.3, (115.5, 157.7, 220.7))  # 2026-08-18 part 1, brighter
    other_court = _scene(115.3, (83.8, 124.5, 150.1))  # 2026-08-18 part 2
    floodlit = _scene(121.4, (123.7, 121.5, 115.1))  # 2026-12-01, night
    assert landing.held_light(day, reference) is None
    assert landing.held_light(pale, reference) is None
    assert landing.held_light(other_court, reference) is None
    night = landing.held_light(floodlit, reference)
    assert "court's colour (RGB 124, 122, 115)" in night and "floodlights" in night
    dark = landing.held_light(_scene(40.0, (32.0, 46.0, 66.0)), reference)
    assert dark.startswith("the court is darker than any daylight recording")
    assert "colour" not in dark
    # Nothing measured, nothing to compare with, or the hold turned off: nothing held.
    assert landing.held_light(None, reference) is None
    assert landing.held_light(floodlit, None) is None
    off = LandingConfig(hold_unvalidated_light=False)
    assert landing.held_light(floodlit, reference, config=off) is None


def test_a_wide_estimate_in_unchecked_light_is_a_suggestion_and_says_why():
    piece = P.rally(NEAR, "deuce", 3, end="unknown")
    events, labels = P.build(piece)
    landings = {landing.key(events.shots[-1].hit.pts): spread(0.0, 18.0)}
    why = "the court's colour is unlike the daylight reference's"
    match = assemble.assemble(
        events, labels, assemble.MatchSetup("Host", "Guest", "A"), landings=landings,
        light_hold=why,
    )
    assert match.export.shots[-1].result == "In"  # the reading itself is kept
    assert match.traces[-1].landing["held"] == why
    ending = match.endings[1]
    assert (ending["known"], ending["call"], ending["basis"]) == (
        "estimated", "suggestion", "estimated_held_light"
    )
    assert ending["host_won"] is True
    assert "held back for review" in ending["reason"] and why in ending["reason"]
    assert match.summary["landings"]["confident_points"] == 0
    assert match.summary["landings"]["held_light"] == {
        "reason": why, "wide_calls": 1, "points": 1, "suggested": 1
    }
    note = next(n for n in match.notes if n.startswith("Landings estimated from the ball's"))
    assert why in note and "1 point(s) that would have been called" in note
    # In daylight the same estimate is a call, and nothing about holding back is said.
    day = _assembled(spread(0.0, 18.0))
    assert day.endings[1]["call"] == "confident"
    assert "held_light" not in day.summary["landings"]
    assert "held" not in day.traces[-1].landing
    assert not any(n.startswith("Landings estimated from the ball's") for n in day.notes)


def test_a_narrow_estimate_in_unchecked_light_is_not_marked_held():
    piece = P.rally(NEAR, "deuce", 3, end="unknown")
    events, labels = P.build(piece)
    landings = {landing.key(events.shots[-1].hit.pts): spread(0.0, 23.0)}
    match = assemble.assemble(
        events, labels, assemble.MatchSetup("Host", "Guest", "A"), landings=landings,
        light_hold="night",
    )
    assert "held" not in match.traces[-1].landing
    assert match.endings[1]["basis"] == "weak_reading"
    assert "held_light" not in match.summary["landings"]
