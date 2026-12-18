from __future__ import annotations

import sqlite3
from pathlib import Path

from ai.config import AICoachConfig
from ai.pipeline import AICoachPipeline
from swingvision_import.load import finalize_and_load
from swingvision_import.records import MatchRecord, PointRecord, SetRecord
from swingvision_import.review import save_pending
from tests.ai.conftest import FakeAnthropicClient

_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "data" / "schema.sql"


def _seed_match(tmp_path: Path) -> tuple[sqlite3.Connection, int]:
    connection = sqlite3.connect(tmp_path / "test.db")
    connection.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
    record = MatchRecord(
        date="2026-08-06",
        opponent="Alex",
        result="W",
        energy_rating=4,
        mental_rating=3,
        pros="Served big",
        cons="Slow starts",
        sets=[
            SetRecord(
                set_number=1,
                games_won=6,
                games_lost=4,
                points=[
                    PointRecord(1, 1, True, True, "ace"),
                    PointRecord(1, 2, False, True, "return_winner"),
                ],
            ),
        ],
    )
    match_id = finalize_and_load(connection, record)
    return connection, match_id


def test_generate_calls_the_api_and_saves_a_report(tmp_path):
    connection, match_id = _seed_match(tmp_path)
    client = FakeAnthropicClient()
    pipeline = AICoachPipeline(config=AICoachConfig(reports_dir=tmp_path / "reports"))

    report = pipeline.generate(connection, client, match_id)

    assert report.match_id == match_id
    assert len(client.messages.calls) == 3
    assert (tmp_path / "reports" / f"{match_id}.json").exists()


def test_generate_skips_the_api_when_a_report_already_exists(tmp_path):
    connection, match_id = _seed_match(tmp_path)
    client = FakeAnthropicClient()
    pipeline = AICoachPipeline(config=AICoachConfig(reports_dir=tmp_path / "reports"))

    pipeline.generate(connection, client, match_id)
    calls_after_first = len(client.messages.calls)
    pipeline.generate(connection, client, match_id)

    assert len(client.messages.calls) == calls_after_first


def test_generate_force_true_regenerates_and_overwrites(tmp_path):
    connection, match_id = _seed_match(tmp_path)
    client = FakeAnthropicClient()
    pipeline = AICoachPipeline(config=AICoachConfig(reports_dir=tmp_path / "reports"))

    pipeline.generate(connection, client, match_id)
    calls_after_first = len(client.messages.calls)
    pipeline.generate(connection, client, match_id, force=True)

    assert len(client.messages.calls) == calls_after_first + 3


def test_generate_loaded_from_cache_matches_the_originally_generated_report(tmp_path):
    connection, match_id = _seed_match(tmp_path)
    client = FakeAnthropicClient()
    pipeline = AICoachPipeline(config=AICoachConfig(reports_dir=tmp_path / "reports"))

    first = pipeline.generate(connection, client, match_id)
    second = pipeline.generate(connection, client, match_id)

    assert first == second


def test_generate_folds_in_shot_pattern_summary_from_the_matching_pending_json(tmp_path):
    connection, match_id = _seed_match(tmp_path)
    pending_dir = tmp_path / "pending"
    save_pending(
        MatchRecord(
            date="2026-08-06",
            opponent="Alex",
            result="W",
            shot_pattern_summary={"avg_rally_length": 4.75},
        ),
        pending_dir,
    )
    client = FakeAnthropicClient()
    pipeline = AICoachPipeline(
        config=AICoachConfig(reports_dir=tmp_path / "reports", pending_dir=pending_dir)
    )

    pipeline.generate(connection, client, match_id)

    assert all("avg_rally_length" in call["system"] for call in client.messages.calls)


def test_staged_rally_lengths_are_left_out_once_review_set_points_aside(tmp_path):
    """The staged average counted every point; one the review marked not
    played is not part of the match, so the staged figure is not passed on."""
    connection, match_id = _seed_match(tmp_path)
    pending_dir = tmp_path / "pending"
    record = MatchRecord(
        date="2026-08-06",
        opponent="Alex",
        result="W",
        sets=[
            SetRecord(
                set_number=1,
                games_won=1,
                games_lost=0,
                points=[
                    PointRecord(1, 1, True, True, "ace", source_point_number=1),
                    PointRecord(1, 2, True, True, "ace", source_point_number=2),
                ],
            )
        ],
        shot_pattern_summary={"avg_rally_length": 4.75},
    )
    record.games_review = {
        "target": None,
        "decisions": [{"id": 1, "action": "not_played", "point": 2}],
        "audit": [],
    }
    record.loaded_match_id = match_id
    save_pending(record, pending_dir)
    client = FakeAnthropicClient()
    pipeline = AICoachPipeline(
        config=AICoachConfig(reports_dir=tmp_path / "reports", pending_dir=pending_dir)
    )

    pipeline.generate(connection, client, match_id)

    assert client.messages.calls
    assert all("avg_rally_length" not in call["system"] for call in client.messages.calls)


def test_generate_degrades_cleanly_when_the_matching_pending_json_is_corrupt(tmp_path):
    connection, match_id = _seed_match(tmp_path)
    pending_dir = tmp_path / "pending"
    pending_dir.mkdir(parents=True)
    (pending_dir / "2026-08-06_Alex.json").write_text("not valid json", encoding="utf-8")
    client = FakeAnthropicClient()
    pipeline = AICoachPipeline(
        config=AICoachConfig(reports_dir=tmp_path / "reports", pending_dir=pending_dir)
    )

    report = pipeline.generate(connection, client, match_id)

    assert report.match_id == match_id
    assert all("avg_rally_length" not in call["system"] for call in client.messages.calls)


def test_generate_degrades_cleanly_when_no_pending_json_matches(tmp_path):
    connection, match_id = _seed_match(tmp_path)
    client = FakeAnthropicClient()
    pipeline = AICoachPipeline(
        config=AICoachConfig(reports_dir=tmp_path / "reports", pending_dir=tmp_path / "pending")
    )

    report = pipeline.generate(connection, client, match_id)

    assert report.match_id == match_id
    assert all("avg_rally_length" not in call["system"] for call in client.messages.calls)


def _another_database_with_match_one(tmp_path: Path) -> sqlite3.Connection:
    """A fresh database whose match 1 is a different match (ids restart)."""
    folder = tmp_path / "fresh"
    folder.mkdir()
    connection = sqlite3.connect(folder / "test.db")
    connection.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
    record = MatchRecord(
        date="2027-01-09",
        opponent="Jordan",
        result="L",
        sets=[
            SetRecord(
                set_number=1,
                games_won=0,
                games_lost=1,
                points=[PointRecord(1, 1, True, False, "double_fault")],
            )
        ],
    )
    finalize_and_load(connection, record)
    return connection


def test_a_cached_report_for_another_match_with_the_same_id_is_not_reused(tmp_path):
    """A reset database restarts match ids: tips for the old match 1 must not
    be served as the new match 1's, citing figures it never had."""
    connection, match_id = _seed_match(tmp_path)
    client = FakeAnthropicClient()
    pipeline = AICoachPipeline(config=AICoachConfig(reports_dir=tmp_path / "reports"))
    pipeline.generate(connection, client, match_id)
    calls = len(client.messages.calls)

    fresh = _another_database_with_match_one(tmp_path)
    pipeline.generate(fresh, client, match_id)

    assert len(client.messages.calls) == calls + 3


def test_cached_report_returns_only_a_report_made_from_these_stats(tmp_path):
    from ai.pipeline import cached_report
    from stats.queries import match_stats

    connection, match_id = _seed_match(tmp_path)
    reports = tmp_path / "reports"
    pipeline = AICoachPipeline(config=AICoachConfig(reports_dir=reports))
    made = pipeline.generate(connection, FakeAnthropicClient(), match_id)
    fresh = _another_database_with_match_one(tmp_path)

    assert cached_report(reports, match_stats(connection, match_id)) == made
    assert cached_report(reports, match_stats(fresh, match_id)) is None
    assert cached_report(tmp_path / "nowhere", match_stats(connection, match_id)) is None
    (reports / f"{match_id}.json").write_text("{not json", encoding="utf-8")
    assert cached_report(reports, match_stats(connection, match_id)) is None


def test_a_report_cached_before_fingerprints_is_kept_and_marked(tmp_path):
    import json

    from ai.pipeline import cached_report
    from stats.queries import match_stats

    connection, match_id = _seed_match(tmp_path)
    reports = tmp_path / "reports"
    AICoachPipeline(config=AICoachConfig(reports_dir=reports)).generate(
        connection, FakeAnthropicClient(), match_id
    )
    path = reports / f"{match_id}.json"
    legacy = json.loads(path.read_text(encoding="utf-8"))
    legacy.pop("stats_fingerprint")
    path.write_text(json.dumps(legacy), encoding="utf-8")

    # S21: kept and marked, never silently regenerated at a cost.
    kept = cached_report(reports, match_stats(connection, match_id))
    assert kept is not None and kept.made_from_earlier_stats is True
    client = FakeAnthropicClient()
    pipeline = AICoachPipeline(config=AICoachConfig(reports_dir=reports))
    assert pipeline.generate(connection, client, match_id).made_from_earlier_stats is True
    assert client.messages.calls == []
    fresh = pipeline.generate(connection, client, match_id, force=True)
    assert fresh.made_from_earlier_stats is False
    assert client.messages.calls


def test_editing_the_journal_keeps_the_cached_report(tmp_path):
    from stats.queries import update_journal_fields

    connection, match_id = _seed_match(tmp_path)
    client = FakeAnthropicClient()
    pipeline = AICoachPipeline(config=AICoachConfig(reports_dir=tmp_path / "reports"))
    pipeline.generate(connection, client, match_id)
    calls = len(client.messages.calls)
    update_journal_fields(connection, match_id, pros="new", cons=None, notes=None)

    pipeline.generate(connection, client, match_id)

    assert len(client.messages.calls) == calls
