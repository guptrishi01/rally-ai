"""Tests for shot_map.landscape: the maths, small samples, and who counts as a winner.

Everything is synthetic and deterministic; nothing reads the user's data.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from shot_map import landscape as ls
from shot_map.landscape import (
    Collection,
    LandscapeConfig,
    PointSample,
    build_landscape,
    collect,
    kmeans,
    make_rate,
    shrink,
    smooth,
    source_fingerprint,
    standardise,
    verdict,
    wilson,
    winner_status,
)
from swingvision_import.config import ImportConfig
from swingvision_import.parse import SwingVisionParser
from swingvision_import.raw import RawShotRow
from swingvision_import.records import MatchRecord, PointRecord, SetRecord
from swingvision_import.review import save_pending

HOST = "Me"
GUEST = "Them"


# --- statistics ------------------------------------------------------------


def test_wilson_matches_the_textbook_value():
    low, high = wilson(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-3)
    assert high == pytest.approx(0.9433, abs=1e-3)


def test_wilson_with_no_data_knows_nothing():
    assert wilson(0, 0) == (0.0, 1.0)


def test_wilson_narrows_as_points_accumulate():
    small = wilson(6, 10)
    large = wilson(600, 1000)
    assert (large[1] - large[0]) < (small[1] - small[0]) / 5


def test_make_rate_has_no_rate_without_points():
    assert make_rate(0, 0, 1.96).rate is None


def test_verdict_needs_enough_points_and_a_clear_interval():
    clear_high = make_rate(45, 50, 1.96)
    assert verdict(clear_high, 0.5, 10) == "stronger"
    assert verdict(make_rate(5, 50, 1.96), 0.5, 10) == "weaker"
    assert verdict(make_rate(26, 50, 1.96), 0.5, 10) == "unclear"
    # A perfect record on 4 points is not a strength - it is too few to say.
    assert verdict(make_rate(4, 4, 1.96), 0.5, 10) == "too_few"
    assert verdict(clear_high, None, 10) == "too_few"


def test_shrink_pulls_thin_areas_to_the_overall_rate():
    rates = shrink(np.array([0.0, 2.0, 200.0]), np.array([0.0, 2.0, 200.0]), 0.5, 6.0)
    assert rates[0] == pytest.approx(0.5)  # no data: exactly the prior
    assert rates[1] == pytest.approx(5 / 8)  # 2 of 2 won: barely moves
    assert rates[2] > 0.98  # lots of data: the data wins


def test_smooth_counts_nearby_points_with_unit_kernel_at_zero_distance():
    coords = np.array([[0.0, 0.0], [10.0, 10.0]])
    n_eff, w_eff = smooth(np.array([[0.0, 0.0]]), coords, np.array([1.0, 0.0]), np.ones(2))
    assert n_eff[0] == pytest.approx(1.0, abs=1e-6)
    assert w_eff[0] == pytest.approx(1.0, abs=1e-6)


def test_smooth_with_no_points_is_zero():
    n_eff, w_eff = smooth(np.zeros((3, 2)), np.zeros((0, 2)), np.zeros(0), np.ones(2))
    assert n_eff.tolist() == [0, 0, 0] and w_eff.tolist() == [0, 0, 0]


def test_standardise_imputes_missing_and_zeroes_constant_columns():
    raw = np.array([[1.0, 5.0, np.nan], [3.0, 5.0, np.nan], [np.nan, 5.0, np.nan]])
    z, measured = standardise(raw)
    assert measured.tolist() == [2, 3, 0]
    assert z[2, 0] == pytest.approx(0.0)  # imputed at the mean
    assert np.allclose(z[:, 1], 0) and np.allclose(z[:, 2], 0)
    assert z[:, 0].std() == pytest.approx(1.0)


def test_kmeans_is_deterministic_and_finds_obvious_groups():
    rng = np.random.default_rng(1)
    coords = np.vstack([rng.normal(-5, 0.3, (20, 2)), rng.normal(5, 0.3, (20, 2))])
    first = kmeans(coords, 2, seed=0)
    assert np.array_equal(first, kmeans(coords, 2, seed=0))
    assert set(first[:20]) == {0} and set(first[20:]) == {1}  # numbered left to right


def test_kmeans_handles_fewer_points_than_regions():
    assert kmeans(np.zeros((0, 2)), 3, 0).tolist() == []
    assert kmeans(np.array([[1.0, 2.0]]), 3, 0).tolist() == [0]


# --- who counts as a winner ------------------------------------------------


def _point(**kw) -> PointRecord:
    base = dict(
        game_number=1,
        point_number=1,
        is_serving=True,
        point_won=True,
        point_end_type="winner",
        source_point_number=1,
    )
    base.update(kw)
    return PointRecord(**base)


def test_unknown_winner_is_never_confirmed():
    assert winner_status(_point(point_won=None, confirmed_by="human"), ("human",)) == "unknown"


def test_only_trusted_confirmations_count():
    assert winner_status(_point(confirmed_by="human"), ("human",)) == "confirmed"
    assert winner_status(_point(confirmed_by="footage"), ("human",)) == "unconfirmed"
    assert winner_status(_point(confirmed_by="footage"), ("human", "footage")) == "confirmed"


def test_a_staged_call_still_under_review_is_unconfirmed():
    assert winner_status(_point(needs_review=True), ("human",)) == "unconfirmed"


def test_a_cleared_reconstructed_flag_without_confirmed_by_is_a_legacy_human_clear():
    assert winner_status(_point(needs_review=False), ("human",)) == "confirmed"
    # A direct-parse point was never flagged, so nobody confirmed it.
    direct = _point(needs_review=False, source_point_number=None)
    assert winner_status(direct, ("human",)) == "unconfirmed"


# --- synthetic samples -----------------------------------------------------


def _sample(
    i: int, *, serving: bool, rally: int, won: bool | None, status: str, match: str = "m1"
) -> PointSample:
    rng = random.Random(i)
    features = {name: None for name in ls.FEATURE_NAMES}
    features.update(
        serving=1.0 if serving else 0.0,
        second_serve=float(rng.random() < 0.3),
        rally_length=float(rally),
        forehand_share=rng.random(),
        backhand_share=rng.random(),
        net_share=0.0,
        pressure=float(rng.random() < 0.2),
        net_approach=0.0,
        hit_last=float(rng.random() < 0.5),
    )
    return PointSample(
        match,
        1,
        1 + i // 6,
        1 + i % 6,
        serving,
        won,
        status,
        None,
        features,
        [f"You · Serve · In ({i})"],
    )


def _planted(n: int = 240, status: str = "confirmed") -> Collection:
    """Serve points with short rallies are won 85%; long return rallies 15%."""
    rng = random.Random(7)
    samples = []
    for i in range(n):
        serving = i % 2 == 0
        rally = rng.randint(1, 3) if serving else rng.randint(7, 11)
        won = rng.random() < (0.85 if serving else 0.15)
        samples.append(_sample(i, serving=serving, rally=rally, won=won, status=status))
    return Collection(samples=samples)


def test_planted_strong_and_weak_patterns_come_out_on_the_right_sides():
    result = build_landscape(_planted())
    names_strong = [p.key for p in result.strongest]
    names_weak = [p.key for p in result.weakest]
    assert "serve" in names_strong
    assert "return" in names_weak
    assert all(p.verdict == "stronger" for p in result.strongest)
    serve = next(p for p in result.patterns if p.key == "serve")
    assert serve.rate.low > result.overall.rate
    assert serve.points == 120 and serve.rate.n == 120


def test_the_surface_rises_where_points_are_won_and_falls_where_they_are_lost():
    result = build_landscape(_planted())
    rates = [p["local"]["rate"] for p in result.points]
    served = [r for r, p in zip(rates, result.points) if p["serving"]]
    returned = [r for r, p in zip(rates, result.points) if not p["serving"]]
    assert min(served) > result.overall.rate > max(returned)
    grid = np.array(result.grid["rate"])
    assert grid.shape == (41, 41)
    assert np.all((grid >= 0) & (grid <= 1))


def test_build_landscape_is_deterministic():
    first = build_landscape(_planted()).to_dict()
    second = build_landscape(_planted()).to_dict()
    assert first == second


def test_a_handful_of_points_gives_a_nearly_flat_uncertain_surface():
    result = build_landscape(_planted(n=6))
    assert result.counts["basis_points"] == 6
    grid = np.array(result.grid["rate"])
    assert grid.max() - grid.min() < 0.35
    assert not any(any(row) for row in result.grid["certain"])
    assert result.strongest == [] and result.weakest == []
    assert all(p.verdict == "too_few" for p in result.patterns + result.regions)
    assert any("too few to rank" in note for note in result.notes)


def test_unconfirmed_winners_never_feed_the_confirmed_view():
    result = build_landscape(_planted(status="unconfirmed"))
    assert result.basis == "confirmed"
    assert result.overall is None
    assert result.counts["basis_points"] == 0
    assert result.counts["unconfirmed"] == 240
    assert all(not p["in_basis"] for p in result.points)
    assert result.strongest == [] and result.weakest == []
    assert np.allclose(np.array(result.grid["rate"]), 0.5)


def test_the_provisional_view_uses_unconfirmed_winners_and_says_so():
    result = build_landscape(_planted(status="unconfirmed"), include_unconfirmed=True)
    assert result.basis == "provisional"
    assert result.counts["basis_points"] == 240


def test_unknown_winners_are_drawn_but_never_counted_even_provisionally():
    collection = _planted()
    for sample in collection.samples[:40]:
        sample.point_won, sample.status = None, "unknown"
    result = build_landscape(collection, include_unconfirmed=True)
    assert result.counts["unknown"] == 40
    assert result.counts["points"] == 240
    assert result.counts["basis_points"] == 200
    unknown = [p for p in result.points if p["status"] == "unknown"]
    assert len(unknown) == 40 and all(p["point_won"] is None for p in unknown)
    assert all(not p["in_basis"] for p in unknown)


def test_side_and_match_filters():
    collection = _planted()
    collection.samples.append(
        _sample(999, serving=True, rally=2, won=True, status="confirmed", match="m2")
    )
    assert build_landscape(collection, side="serve").counts["points"] == 121
    assert build_landscape(collection, side="return").counts["points"] == 120
    only = build_landscape(collection, match="m2")
    assert only.counts["points"] == 1 and only.counts["matches"] == 1
    with pytest.raises(ValueError):
        build_landscape(collection, side="volley")


def test_empty_collection_still_renders():
    result = build_landscape(Collection())
    assert result.counts["points"] == 0 and result.points == [] and result.regions == []
    assert len(result.grid["rate"]) == 41


def test_last_ball_patterns_are_shown_but_never_ranked():
    collection = _planted()
    for sample in collection.samples:  # make "you hit last" a perfect predictor
        sample.features["hit_last"] = 1.0 if sample.point_won else 0.0
    result = build_landscape(collection)
    assert any(p.key == "you_last" for p in result.patterns)
    ranked = {p.key for p in result.strongest + result.weakest}
    assert not ranked & {"you_last", "opp_last"}


def test_wording_is_tips_not_directives_and_never_causal():
    result = build_landscape(_planted())
    text = " ".join(p.tip for p in result.patterns + result.regions) + result.disclaimer
    assert "tends to go with" in text
    for banned in ("you should", "you must", "leads to", "because of", "always"):
        assert banned not in text.lower()
    assert "not causes" in result.disclaimer
    assert "not coaching" in result.disclaimer


def test_regions_carry_counts_and_intervals():
    result = build_landscape(_planted())
    assert 2 <= len(result.regions) <= 6
    assert sum(r.points for r in result.regions) == 240
    for region in result.regions:
        assert region.name.startswith("Region ")
        assert 0 <= region.rate.low <= region.rate.high <= 1


def test_payload_is_json_ready():
    import json

    json.dumps(build_landscape(_planted()).to_dict())


# --- reading staged files --------------------------------------------------


def _tracked_record(date: str, *, confirmed_by: str | None, won: list[bool | None]) -> MatchRecord:
    shots: list[RawShotRow] = []
    points: list[PointRecord] = []
    for number, outcome in enumerate(won, start=1):
        length = 1 + number % 5
        for shot in range(1, length + 1):
            mine = shot % 2 == 1
            shots.append(
                RawShotRow(
                    point_number=number,
                    shot_number=shot,
                    player=HOST if mine else GUEST,
                    shot_type="first_serve" if shot == 1 else "in_play",
                    stroke="Serve" if shot == 1 else ("Forehand" if shot % 4 == 3 else "Backhand"),
                    result="In",
                    hit_side="near" if mine else "far",
                    bounce_x=1.0,
                    bounce_y=20.0 if mine else 4.0,
                    speed_mph=50.0 + shot,
                )
            )
        shots.append(
            RawShotRow(
                point_number=number,
                shot_number=99,
                player=HOST,
                shot_type="none",
                stroke="Feed",
                result="In",
            )
        )
        points.append(
            PointRecord(
                game_number=1 + (number - 1) // 4,
                point_number=1 + (number - 1) % 4,
                is_serving=True,
                point_won=outcome,
                point_end_type=None
                if outcome is None
                else ("winner" if outcome else "unforced_error"),
                first_serve_in=True,
                needs_review=confirmed_by is None,
                confirmed_by=confirmed_by if outcome is not None else None,
                source_point_number=number,
            )
        )
    points.append(
        PointRecord(
            game_number=9,
            point_number=1,
            is_serving=False,
            point_won=True,
            point_end_type="winner",
            source_point_number=500,
        )
    )
    return MatchRecord(
        date=date,
        opponent="Rival",
        result="W",
        sets=[SetRecord(set_number=1, games_won=6, games_lost=4, points=points)],
        tracking={
            "shots": [asdict(s) for s in shots],
            "settings": {"host_name": HOST, "guest_name": GUEST},
        },
    )


def test_collect_reads_staged_files_and_labels_each_winner(tmp_path: Path):
    pending = tmp_path / "pending"
    save_pending(
        _tracked_record("2026-01-01", confirmed_by="human", won=[True, False, True, True]), pending
    )
    save_pending(_tracked_record("2026-01-02", confirmed_by=None, won=[True, None, False]), pending)
    (pending / "broken.json").write_text("{not json", "utf-8")
    found = collect(
        pending, tmp_path / "missing.db", SwingVisionParser(ImportConfig()), LandscapeConfig()
    )
    statuses = sorted(s.status for s in found.samples)
    assert statuses.count("confirmed") == 4
    assert statuses.count("unconfirmed") == 2
    assert statuses.count("unknown") == 1
    assert {m.source for m in found.matches} == {"tracker"}
    assert all(not m.finalized for m in found.matches)
    assert any("could not be read" in n for n in found.notes)
    assert any("no shot data" in n for n in found.notes)  # point 500 has no shots
    assert all("Feed" not in line for s in found.samples for line in s.shots)  # feeds dropped
    two_shots = found.samples[0]  # my serve, their return: no rally shot of mine
    assert two_shots.features["speed"] is None and two_shots.features["depth"] is None
    rally = next(s for s in found.samples if s.features["rally_length"] == 4)
    assert rally.features["depth"] == pytest.approx(20.0 - ls.NET_Y)
    assert rally.features["speed"] == pytest.approx(53.0)
    assert rally.features["forehand_share"] == 1.0


def test_pressure_follows_the_game_score_and_stops_at_an_unknown_winner():
    points = [_point(game_number=1, point_won=w) for w in (True, True, True, False)]
    assert ls._pressure_flags(points) == [0.0, 0.0, 0.0, 1.0]  # 40-0 is game point
    unknown = [_point(game_number=1, point_won=w) for w in (True, None, True)]
    assert ls._pressure_flags(unknown) == [0.0, 0.0, None]


def test_collect_without_a_pending_dir_is_empty(tmp_path: Path):
    found = collect(
        tmp_path / "nope", tmp_path / "x.db", SwingVisionParser(ImportConfig()), LandscapeConfig()
    )
    assert found.samples == [] and found.matches == []


def test_fingerprint_changes_when_staged_data_changes(tmp_path: Path):
    pending = tmp_path / "pending"
    pending.mkdir()
    before = source_fingerprint(pending, tmp_path / "db.sqlite")
    (pending / "a.json").write_text("{}", "utf-8")
    assert source_fingerprint(pending, tmp_path / "db.sqlite") != before


def test_wilson_is_symmetric():
    low, high = wilson(3, 10)
    low2, high2 = wilson(7, 10)
    assert math.isclose(low, 1 - high2) and math.isclose(high, 1 - low2)


def test_a_point_marked_not_played_is_not_drawn(tmp_path: Path):
    """Games & sets "not played" leaves a point out of the match and SQL; the
    landscape must leave it out too, and out of the score replay."""
    pending = tmp_path / "pending"
    record = _tracked_record("2026-01-03", confirmed_by="human", won=[True, True, True, True])
    record.games_review = {
        "target": None,
        "decisions": [{"id": 1, "action": "not_played", "point": 2}],
        "audit": [],
    }
    save_pending(record, pending)

    found = collect(
        pending, tmp_path / "missing.db", SwingVisionParser(ImportConfig()), LandscapeConfig()
    )

    assert sorted(s.point_number for s in found.samples) == [1, 3, 4]
    assert found.matches[0].points == 3


def test_finalized_is_per_staged_file_not_per_date_and_opponent(tmp_path: Path):
    """Two matches one day against one opponent: only the loaded one is finalized."""
    import sqlite3

    pending = tmp_path / "pending"
    loaded = _tracked_record("2026-01-04", confirmed_by="human", won=[True, True])
    loaded.loaded_match_id = 1
    save_pending(loaded, pending)
    second = _tracked_record("2026-01-04", confirmed_by="human", won=[True, False])
    save_pending(second, pending)
    db = tmp_path / "rallyai.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE match (match_id INTEGER PRIMARY KEY, date TEXT, opponent TEXT)")
        conn.execute("INSERT INTO match VALUES (1, '2026-01-04', 'Rival')")

    found = collect(pending, db, SwingVisionParser(ImportConfig()), LandscapeConfig())

    assert sorted(m.finalized for m in found.matches) == [False, True]
