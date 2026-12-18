"""Tests for scripts/generate_report.py: a cached coaching report is rendered
without an API key, and a fresh one is made only when asked for by name.

No test builds a real Anthropic client: `get_anthropic_client` is replaced
by one that fails, so any attempt to build it is caught.
"""

from __future__ import annotations

import sys

import pytest

from ai.config import AICoachConfig
from ai.pipeline import AICoachPipeline
from scripts import generate_report
from swingvision_import.config import ImportConfig
from swingvision_import.db import get_connection
from swingvision_import.load import finalize_and_load
from swingvision_import.records import MatchRecord, PointRecord, SetRecord
from tests.ai.conftest import FakeAnthropicClient


@pytest.fixture
def setup(monkeypatch, tmp_path):
    """A database with one match, a reports folder, and no API key."""
    config = ImportConfig(pending_dir=tmp_path / "pending", db_path=tmp_path / "rallyai.db")
    connection = get_connection(config.db_path, config.schema_path)
    record = MatchRecord(
        date="2026-08-06",
        opponent="Alex",
        result="W",
        sets=[
            SetRecord(
                set_number=1,
                games_won=6,
                games_lost=4,
                points=[PointRecord(1, 1, True, True, "ace")],
            )
        ],
    )
    match_id = finalize_and_load(connection, record)
    connection.close()
    coach = AICoachConfig(reports_dir=tmp_path / "reports", pending_dir=config.pending_dir)
    monkeypatch.setattr(generate_report, "ImportConfig", lambda: config)
    monkeypatch.setattr(generate_report, "AICoachPipeline", lambda: AICoachPipeline(coach))
    monkeypatch.setattr(generate_report, "configure_logging", lambda: None)

    def no_key():
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")

    monkeypatch.setattr(generate_report, "get_anthropic_client", no_key)
    return config, coach, match_id, tmp_path


def _run(monkeypatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["generate_report.py", *args])
    generate_report.main()


def test_a_cached_report_is_rendered_without_an_api_key(setup, monkeypatch):
    config, coach, match_id, tmp_path = setup
    connection = get_connection(config.db_path, config.schema_path)
    AICoachPipeline(coach).generate(connection, FakeAnthropicClient(), match_id)
    connection.close()
    out = tmp_path / "report.html"

    _run(monkeypatch, str(match_id), "--output", str(out))

    assert out.exists()


def test_force_makes_a_fresh_report(setup, monkeypatch):
    config, coach, match_id, tmp_path = setup
    connection = get_connection(config.db_path, config.schema_path)
    AICoachPipeline(coach).generate(connection, FakeAnthropicClient(), match_id)
    connection.close()
    fake = FakeAnthropicClient()
    monkeypatch.setattr(generate_report, "get_anthropic_client", lambda: fake)

    _run(monkeypatch, str(match_id), "--force", "--output", str(tmp_path / "r.html"))

    assert fake.messages.calls


def test_no_cached_report_and_no_key_says_so(setup, monkeypatch):
    _, _, match_id, tmp_path = setup
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        _run(monkeypatch, str(match_id), "--output", str(tmp_path / "r.html"))

