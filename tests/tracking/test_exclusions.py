"""Tests for stretch exclusions from a training export."""

from __future__ import annotations

import json
import math

import pytest

from tracking import dataset, exclusions

SHA = "a" * 64


def _span(**kwargs):
    span = {"start_seconds": 10.0, "end_seconds": 20.0, "reason": "blind task",
            "reserved_by": "owner", "reserved_on": "2026-12-02"}
    span.update(kwargs)
    return span


def _rows(*times):
    return [
        dataset.LabelRow("p1", k, t, f"frames/p1/{k:07d}.jpg", 1, 1.0, 1.0,
                         dataset.MEASURED, 0.9, 1, False, "train")
        for k, t in enumerate(times)
    ]


def test_rows_inside_a_span_and_its_margin_are_dropped():
    excluded = exclusions.parse({"video_sha256": SHA, "spans": [_span(), _span(
        start_seconds=50.0, end_seconds=50.0)]})
    rows = _rows(7.9, 8.0, 10.0, 15.0, 22.0, 22.1, 48.0, 50.0, 52.5)
    kept, dropped = exclusions.apply(rows, excluded, video_sha256=SHA, margin_seconds=2.0)
    assert [r.pts for r in kept] == [7.9, 22.1, 52.5]
    assert [r.pts for r in dropped] == [8.0, 10.0, 15.0, 22.0, 48.0, 50.0]
    note = exclusions.summary(excluded, 2.0, dropped)
    assert note["rows_dropped"] == 6 and note["context_margin_seconds"] == 2.0
    assert note["spans"][0]["reason"] == "blind task"


def test_a_zero_margin_keeps_the_neighbours():
    excluded = exclusions.parse({"video_sha256": SHA, "spans": [_span()]})
    kept, dropped = exclusions.apply(
        _rows(9.99, 10.0, 20.0, 20.01), excluded, video_sha256=SHA, margin_seconds=0
    )
    assert [r.pts for r in kept] == [9.99, 20.01] and len(dropped) == 2


def test_another_recordings_exclusions_fail_closed():
    excluded = exclusions.parse({"video_sha256": SHA, "spans": [_span()]})
    with pytest.raises(exclusions.ExclusionError, match="not this one"):
        exclusions.apply(_rows(1.0), excluded, video_sha256="b" * 64, margin_seconds=0)
    with pytest.raises(exclusions.ExclusionError, match="unknown"):
        exclusions.apply(_rows(1.0), excluded, video_sha256=None, margin_seconds=0)
    with pytest.raises(exclusions.ExclusionError, match="margin"):
        exclusions.apply(_rows(1.0), excluded, video_sha256=SHA, margin_seconds=-1)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ([], "JSON object"),
        ({"video_sha256": "A" * 64, "spans": [_span()]}, "video_sha256"),
        ({"video_sha256": "a" * 63, "spans": [_span()]}, "video_sha256"),
        ({"video_sha256": SHA, "spans": []}, "non-empty"),
        ({"video_sha256": SHA}, "non-empty"),
        ({"video_sha256": SHA, "spans": ["x"]}, "object"),
        ({"video_sha256": SHA, "spans": [_span(start_seconds=30.0)]}, "starts after"),
        ({"video_sha256": SHA, "spans": [_span(start_seconds=-1.0)]}, "non-negative"),
        ({"video_sha256": SHA, "spans": [_span(end_seconds=math.inf)]}, "finite"),
        ({"video_sha256": SHA, "spans": [_span(end_seconds="20")]}, "number"),
        ({"video_sha256": SHA, "spans": [_span(start_seconds=True)]}, "number"),
        ({"video_sha256": SHA, "spans": [_span(reason=" ")]}, "reason"),
        ({"video_sha256": SHA, "spans": [_span(reserved_by=None)]}, "reserved_by"),
        ({"video_sha256": SHA, "spans": [_span(reserved_on="soon")]}, "ISO date"),
    ],
)
def test_malformed_manifests_are_refused(data, message):
    with pytest.raises(exclusions.ExclusionError, match=message):
        exclusions.parse(data)


def test_a_manifest_is_read_from_its_file(tmp_path):
    path = tmp_path / "exclusions.json"
    path.write_text(json.dumps({"video_sha256": SHA, "spans": [_span()]}), encoding="utf-8")
    excluded = exclusions.load(path)
    assert excluded.video_sha256 == SHA and excluded.spans[0].end_seconds == 20.0
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(exclusions.ExclusionError, match="not valid JSON"):
        exclusions.load(path)
