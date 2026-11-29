"""Tests for the practice settings' own checks."""

from __future__ import annotations

import pytest

from tracking.practice.config import PracticeConfig


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"handedness": "both"}, "handedness"),
        ({"person_stride": 0}, "person_stride"),
        ({"process_width": 8}, "process_width"),
        ({"min_floor_marks": 3}, "at least 4"),
    ],
)
def test_impossible_settings_are_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        PracticeConfig(**settings)


def test_defaults_and_full_size():
    assert PracticeConfig().handedness == "right"
    assert PracticeConfig(process_width=None).process_width is None
