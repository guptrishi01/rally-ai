"""Keeps script tests away from the per-user model folder.

`scripts/track_match.py` asks for the hybrid stroke classifier by default,
which loads a model file from the per-user weights folder when there is
one. Pointing that folder at an empty temporary one makes every test see
"no model installed" - the same on every machine.
"""

from __future__ import annotations

import pytest

from tracking import models


@pytest.fixture(autouse=True)
def _no_user_models(monkeypatch, tmp_path):
    """Points the default weights folder at an empty temporary folder."""
    monkeypatch.setattr(models, "default_weights_dir", lambda: tmp_path / "no-user-models")


@pytest.fixture(autouse=True)
def _no_user_benchmark(monkeypatch, tmp_path):
    """Keeps the benchmark's split manifest out of the real per-user folder.

    `benchmark.default_labels_dir` reads LOCALAPPDATA when a config is
    made, so the exporter's split check and registration land in a
    temporary folder instead of `%LOCALAPPDATA%\\rally-ai\\benchmark`.
    """
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
