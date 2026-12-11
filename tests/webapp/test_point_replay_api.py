"""Tests for GET /api/pending/<file>/points/<n>/replay - the review modal's 3D replay."""

from __future__ import annotations

import pytest

from swingvision_import import review
from tests.swingvision_import.tracked_match import tracked_record
from tests.tracking.test_point_replay import _block
from webapp.app import create_app


@pytest.fixture
def client(import_config, webapp_config):
    app = create_app(import_config, webapp_config)
    app.config["TESTING"] = True
    record = tracked_record()
    for set_record in record.sets:
        for point in set_record.points:
            if point.source_point_number == 1:
                point.tracking = _block(number=1)
    review.save_pending(record, import_config.pending_dir)
    export = tracked_record(pending_name="x.json")
    export.tracking = None
    for set_record in export.sets:
        for point in set_record.points:
            point.tracking = None
    review.save_pending(export, import_config.pending_dir)
    return app.test_client()


def test_a_tracked_point_has_a_replay_with_corrections_applied(client):
    response = client.get("/api/pending/m.json/points/1/replay")
    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert body["available"] is True and body["source_point_number"] == 1
    assert body["host_name"] == "Host"
    # The point's shots come from the correction view (all untouched here).
    assert [s["status"] for s in body["shots"]] == ["tracker"] * 4
    assert body["shots"][0]["bounce"]["provenance"] == "measured"
    assert body["shots"][1]["landing"]["provenance"] == "inferred"


def test_a_point_with_no_tracking_has_no_replay(client):
    # A tracked match's point whose block carries no shots still has a block.
    response = client.get("/api/pending/m.json/points/3/replay")
    assert response.status_code == 200
    response = client.get("/api/pending/x.json/points/1/replay")
    assert response.status_code == 404
    assert response.get_json()["available"] is False


def test_unknown_files_and_points_are_404(client):
    assert client.get("/api/pending/nope.json/points/1/replay").status_code == 404
    assert client.get("/api/pending/m.json/points/42/replay").status_code == 404
