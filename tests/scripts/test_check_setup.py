"""Tests for scripts/check_setup.py, on synthetic court pictures only."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from scripts import check_setup
from tests.tracking.conftest import make_camera, render_court


def _photo(tmp_path, camera=None, name="setup.png"):
    image = np.full((540, 960, 3), 80, dtype=np.uint8) if camera is None else render_court(camera)
    path = tmp_path / name
    cv2.imwrite(str(path), image[:, :, ::-1])
    return path


def test_a_low_camera_prints_advice_and_exits_1(tmp_path, capsys):
    photo = _photo(tmp_path, make_camera(height=2.47, back=5.0, aim_y=6.0))
    preview = tmp_path / "preview.jpg"

    status = check_setup.main([str(photo), "--record", "1080p60", "--preview", str(preview)])

    out = capsys.readouterr().out
    assert status == 1
    assert "FIX Raise the phone" in out
    assert "Far baseline: NOT found" in out
    assert "Predicted (geometry, not measured):" in out
    assert "h = (0.914 + " in out
    assert preview.read_bytes()[:2] == b"\xff\xd8"


def test_a_ready_setup_exits_0_and_json_is_complete(tmp_path, capsys):
    photo = _photo(tmp_path, make_camera(height=5.0, back=8.0, aim_y=14.0))

    status = check_setup.main([str(photo), "--record", "4k60", "--json"])

    data = json.loads(capsys.readouterr().out)
    assert status == 0
    assert data["ok"] is True and data["ready"] is True
    assert data["source"]["record_size"] == [3840, 2160]
    assert all(p["predicted"] for p in data["predictions"])


def test_no_court_exits_2_with_hints(tmp_path, capsys):
    status = check_setup.main([str(_photo(tmp_path))])

    out = capsys.readouterr().out
    assert status == 2
    assert out.startswith("Could not measure the setup.")
    assert "  - Stand behind the middle" in out


def test_readings_that_disagree_say_not_confirmed_rather_than_not_measured(
    tmp_path, capsys, monkeypatch
):
    # Review 2026-12-10: a court found in two places was headed "Could not
    # measure the setup", although every reading but one measured a court.
    confirmation = check_setup.setup_check.Confirmation(
        "samplings",
        ("all 9 frames", "frames 1, 3, 5, 7, 9", "frames 2, 4, 6, 8"),
        ("all 9 frames", "frames 2, 4, 6, 8"),
        (("frames 1, 3, 5, 7, 9", 140.0),),
        (),
        2,
        False,
        "Two courts may be in view.",
    )
    disagreed = check_setup.setup_check.SetupCheck(
        reason="The court could not be confirmed. Two courts may be in view.",
        hints=("Frame only the court you will play on.",),
        confirmation=confirmation,
    )
    monkeypatch.setattr(check_setup.setup_check, "check_setup", lambda *a, **k: disagreed)

    status = check_setup.main([str(_photo(tmp_path))])

    out = capsys.readouterr().out
    assert status == 2
    assert out.startswith("Could not confirm the court. The court could not be confirmed.")


def test_an_unreadable_file_exits_3(tmp_path, capsys):
    bad = tmp_path / "x.jpg"
    bad.write_bytes(b"nope")

    assert check_setup.main([str(bad)]) == 3
    assert "HEIC" in capsys.readouterr().err


def test_unknown_recording_modes_are_refused():
    with pytest.raises(SystemExit):
        check_setup.parse_args(["x.jpg", "--record", "8k"])
