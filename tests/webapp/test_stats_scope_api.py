"""GET /api/matches/<id>?set=&game= and /api/matches/<id>/scopes."""

from __future__ import annotations

import pytest

from swingvision_import.db import get_connection
from swingvision_import.load import finalize_and_load
from swingvision_import.records import MatchRecord, PointRecord, SetRecord


@pytest.fixture
def two_set_match(import_config) -> int:
    connection = get_connection(import_config.db_path, import_config.schema_path)
    record = MatchRecord(
        date="2026-08-20",
        opponent="Sam",
        result="W",
        sets=[
            SetRecord(
                set_number=1,
                games_won=1,
                games_lost=0,
                points=[PointRecord(1, n, True, True, "ace") for n in range(1, 5)]
                + [PointRecord(2, 1, False, False, "unforced_error")],
            ),
            SetRecord(
                set_number=2,
                games_won=1,
                games_lost=0,
                points=[PointRecord(1, n, False, True, "winner") for n in range(1, 5)],
            ),
        ],
    )
    match_id = finalize_and_load(connection, record)
    connection.close()
    return match_id


def test_match_scope_is_unchanged_and_says_so(client, two_set_match):
    body = client.get(f"/api/matches/{two_set_match}").get_json()
    assert body["scope"] == {"set_number": None, "game_number": None}
    assert body["point_outcomes"]["total_points_played"] == 9


def test_set_scope(client, two_set_match):
    body = client.get(f"/api/matches/{two_set_match}?set=2").get_json()
    assert body["scope"] == {"set_number": 2, "game_number": None}
    assert body["point_outcomes"]["total_points_played"] == 4
    assert body["receiving"]["return_games_won"] == 1


def test_game_scope(client, two_set_match):
    body = client.get(f"/api/matches/{two_set_match}?set=1&game=1").get_json()
    assert body["scope"] == {"set_number": 1, "game_number": 1}
    assert body["serving"]["aces"] == 4
    assert body["serving"]["service_hold_pct"] == 100.0
    assert body["receiving"]["return_win_pct"] is None


@pytest.mark.parametrize(
    "query, message",
    [
        ("game=1", "give the set"),
        ("set=3", "has no set 3"),
        ("set=1&game=7", "Game 7 is not in that set"),
        ("set=0", "positive whole number"),
        ("set=one", "positive whole number"),
        ("set=1&game=-1", "positive whole number"),
        ("set=%C2%B2", "positive whole number"),
    ],
)
def test_an_invalid_scope_is_400(client, two_set_match, query, message):
    response = client.get(f"/api/matches/{two_set_match}?{query}")
    assert response.status_code == 400
    assert message in response.get_json()["error"]


def test_an_unknown_match_is_404_with_or_without_a_scope(client, two_set_match):
    assert client.get("/api/matches/999").status_code == 404
    assert client.get("/api/matches/999?set=1").status_code == 404
    assert client.get("/api/matches/999?set=1&game=1").status_code == 404
    assert client.get("/api/matches/999/scopes").status_code == 404


def test_scopes_list_sets_and_games(client, two_set_match):
    scopes = client.get(f"/api/matches/{two_set_match}/scopes").get_json()
    assert [s["set_number"] for s in scopes] == [1, 2]
    assert [(g["game_number"], g["is_serving"], g["points"]) for g in scopes[0]["games"]] == [
        (1, True, 4),
        (2, False, 1),
    ]
    assert scopes[0]["games"][0]["is_tiebreak"] is False
