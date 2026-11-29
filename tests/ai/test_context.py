from __future__ import annotations

import json

from ai.context import build_context


def test_build_context_carries_match_metadata_and_self_assessment(sample_match_stats):
    context = build_context(sample_match_stats)

    assert context.match_id == 1
    assert context.opponent == "Alex"
    assert context.result == "W"
    assert context.pros == "Served big"
    assert context.cons == "Slow starts"
    assert context.energy_rating == 4
    assert context.mental_rating == 3


def test_build_context_maps_every_stat_using_stat_definitions_abbreviations(sample_match_stats):
    context = build_context(sample_match_stats)

    assert context.stats["FS%"] == sample_match_stats.serving.first_serve_pct
    assert context.stats["BP%"] == sample_match_stats.receiving.break_point_conversion_pct
    assert context.stats["W/UE"] == sample_match_stats.point_outcomes.winner_to_ue_ratio
    assert context.stats["NS%"] == sample_match_stats.net.net_success_pct
    assert context.stats["DC%"] == sample_match_stats.clutch.deuce_conversion_pct


def test_build_context_is_deterministic(sample_match_stats):
    assert build_context(sample_match_stats) == build_context(sample_match_stats)


def test_to_dict_is_json_serializable(sample_match_stats):
    context = build_context(sample_match_stats)

    assert json.loads(json.dumps(context.to_dict())) == context.to_dict()


def test_build_context_folds_in_shot_pattern_summary_when_given(sample_match_stats):
    summary = {"avg_rally_length": 4.75, "rally_win_rate_short": 50.0, "rally_win_rate_long": 50.0}

    context = build_context(sample_match_stats, summary)

    assert context.stats["avg_rally_length (from staging, before review)"] == 4.75
    # Win rates come from the pre-review guessed winners: never passed on.
    assert not any("win_rate" in key for key in context.stats)
    # Doesn't crowd out the existing SQL-derived stats.
    assert context.stats["FS%"] == sample_match_stats.serving.first_serve_pct


def test_build_context_omits_shot_pattern_keys_when_none(sample_match_stats):
    context = build_context(sample_match_stats, shot_pattern_summary=None)

    assert "avg_rally_length" not in context.stats


def test_a_figure_with_no_data_is_left_out_not_passed_as_zero(sample_match_stats):
    from dataclasses import replace

    outcomes = replace(sample_match_stats.point_outcomes, winner_to_ue_ratio=None)
    context = build_context(replace(sample_match_stats, point_outcomes=outcomes))

    assert "W/UE" not in context.stats
