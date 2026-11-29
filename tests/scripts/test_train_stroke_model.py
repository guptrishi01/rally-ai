"""Tests for scripts/train_stroke_model.py, on synthetic hits and rows only.

No checkpoint, export or real model file is read; the model is written to
a temporary folder.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import train_stroke_model as train
from tests.tracking.test_strokes import context, hit
from tracking import stroke_model as sm
from tracking.config import StrokeModelConfig


def synthetic_match(count=90):
    """Hits whose ball side and position make their stroke obvious, with rows."""
    contexts, rows = [], []
    for k in range(count):
        pts = 10.0 + 5.0 * k
        kind = ("Serve", "Forehand", "Backhand Volley" if k == 5 else "Backhand")[k % 3]
        if kind == "Serve":
            the_hit = hit(pts=pts, position=(0.5, -0.8), image_xy=(442.0, 195.0))
            quiet = float("inf")
        else:
            x = 520.0 if kind == "Forehand" else 360.0
            the_hit = hit(pts=pts, position=(1.0, 2.0), image_xy=(x, 330.0))
            quiet = 1.5
        contexts.append(context(the_hit, index=k, rival_quiet_before=quiet))
        rows.append(SimpleNamespace(video_time=pts - 1.99, stroke=kind, shot_type="rally"))
    rows.append(SimpleNamespace(video_time=2000.0, stroke="Overhead", shot_type="rally"))
    contexts.append(context(hit(pts=2001.99), index=count))
    return contexts, rows


CHOICE = StrokeModelConfig(folds=3)


def test_the_training_set_pairs_hits_with_rows_and_marks_unlearnable_strokes():
    contexts, rows = synthetic_match()

    data = train.build_training_set(contexts, rows, 1.99, CHOICE)

    assert len(data.times) == 91 and list(data.times) == sorted(data.times)
    assert data.features.shape == (91, len(sm.FEATURES))
    assert data.targets[-1] == -1 and data.reference[-1] == "Overhead"
    assert int(data.learnable.sum()) == 90


def test_measuring_compares_every_classifier_on_the_same_held_out_shots():
    contexts, rows = synthetic_match()
    data = train.build_training_set(contexts, rows, 1.99, CHOICE)

    report = train.measure(data, CHOICE)

    held = report["held_out"]
    assert set(held) >= {"rules", "learned", "hybrid_groundstrokes", "learned_calibration"}
    assert {held[name]["shots"] for name in ("rules", "learned", "hybrid_learned_first")} == {30}
    assert held["train_shots"] == 61 and held["split_at_seconds"] is not None
    assert held["learned"]["agreement"] >= 0.9
    pooled = report["blocked_cv"]["pooled"]
    assert pooled["learned"]["shots"] == 91 and len(report["blocked_cv"]["folds"]) == 3


def test_the_ridge_penalty_comes_from_the_grid():
    contexts, rows = synthetic_match()
    data = train.build_training_set(contexts, rows, 1.99, CHOICE)

    use = data.learnable
    assert train.choose_l2(data.features[use], data.targets[use], 3) in train.L2_GRID


def test_main_writes_the_model_and_the_report_and_says_it_is_a_weak_reference(
    monkeypatch, tmp_path, capsys
):
    contexts, rows = synthetic_match()
    monkeypatch.setattr(train, "load_contexts", lambda work, config: contexts)
    from swingvision_import import parse

    class Parser:
        def __init__(self, config):
            pass

        def parse(self, path):
            return SimpleNamespace(shots=rows)

    monkeypatch.setattr(parse, "SwingVisionParser", Parser)
    out, report = tmp_path / "model.json", tmp_path / "report.json"

    code = train.main(
        [str(tmp_path), "--reference", "x.xlsx", "--clock-offset", "1.99", "--folds", "3",
         "--out", str(out), "--report", str(report)]
    )

    printed = capsys.readouterr().out
    assert code == 0 and "WEAK reference" in printed and "SHA-256" in printed
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["model"]["sha256"] == sm.models.weights_checksum(out)
    assert "never accuracy" in saved["caveat"]
    model = sm.StrokeModel.from_dict(json.loads(out.read_text(encoding="utf-8")))
    assert model.meta["examples"] == 90


def test_main_refuses_too_few_paired_shots(monkeypatch, tmp_path):
    contexts, rows = synthetic_match(6)
    monkeypatch.setattr(train, "load_contexts", lambda work, config: contexts)
    from swingvision_import import parse

    monkeypatch.setattr(
        parse, "SwingVisionParser",
        lambda config: SimpleNamespace(parse=lambda path: SimpleNamespace(shots=rows)),
    )

    with pytest.raises(SystemExit, match="too few"):
        train.main([str(tmp_path), "--reference", "x", "--clock-offset", "1.99", "--no-save"])


def test_a_folder_without_a_manifest_or_with_missing_chunks_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="manifest"):
        train.load_contexts(tmp_path, None)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"plan": [{"index": 0}]}), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match=r"\[0\]"):
        train.load_contexts(tmp_path, None)


def test_summary_lines_label_every_rate_as_agreement():
    contexts, rows = synthetic_match()
    data = train.build_training_set(contexts, rows, 1.99, CHOICE)
    report = {"dataset": {"paired": 91, "learnable": 90, "by_class": {}}}
    report.update(train.measure(data, CHOICE))

    lines = train.summary_lines(report)

    assert lines[0].startswith("Agreement with a WEAK reference")
    assert any("hybrid_groundstrokes" in line for line in lines)
    assert np.isfinite(report["held_out"]["learned_calibration"]["ece"])
