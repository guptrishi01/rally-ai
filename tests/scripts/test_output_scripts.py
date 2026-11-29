"""The export and render CLIs, run on the synthetic staged match."""

from __future__ import annotations

import json

from outputs import raw_export
from scripts import export_match, render_highlights
from swingvision_import.review import save_pending
from tests.outputs.conftest import build_record


def test_export_match_writes_a_valid_export(tmp_path, capsys):
    pending = save_pending(build_record(), tmp_path / "pending")
    code = export_match.main(["--pending", str(pending), "--out", str(tmp_path / "out")])
    assert code == 0
    document = json.loads(
        (tmp_path / "out" / f"{pending.stem}.export.json").read_text(encoding="utf-8")
    )
    assert document["schema_version"] == raw_export.SCHEMA_VERSION
    assert (tmp_path / "out" / f"{pending.stem}.export_csv" / "points.csv").is_file()
    printed = capsys.readouterr().out
    assert "suggestion 1" in printed and "unknown 1" in printed


def test_render_refuses_a_match_without_its_own_tracking(tmp_path, capsys):
    record = build_record()
    record.tracking = None
    pending = save_pending(record, tmp_path)
    video = tmp_path / "rec.mp4"
    video.write_bytes(b"not really")
    code = render_highlights.main(
        [
            "clip",
            str(pending),
            "--video",
            str(video),
            "--start",
            "1",
            "--end",
            "2",
            "--out",
            str(tmp_path / "c.mp4"),
        ]
    )
    assert code == 2
    assert "own tracking" in capsys.readouterr().out
