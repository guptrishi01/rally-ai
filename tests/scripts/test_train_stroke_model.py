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
from tracking import benchmark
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


TRAIN_SHA = "a" * 64


def _train_run(tmp_path, checksum=TRAIN_SHA, split="train"):
    """A work folder whose recording is registered in `split`; returns --labels-dir args."""
    (tmp_path / "manifest.json").write_text(
        json.dumps({"video_checksum": checksum, "plan": []}), encoding="utf-8"
    )
    bench = benchmark.BenchmarkConfig(labels_dir=tmp_path / "bench")
    if checksum is not None:
        benchmark.register_video(bench, checksum, split, "m")
    else:  # the manifest exists; only the run's recording is unknown
        benchmark.register_video(bench, "f" * 64, "test", "another")
    return ["--labels-dir", str(tmp_path / "bench")]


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
         "--out", str(out), "--report", str(report), *_train_run(tmp_path)]
    )

    printed = capsys.readouterr().out
    assert code == 0 and "WEAK reference" in printed and "SHA-256" in printed
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert saved["model"]["sha256"] == sm.models.weights_checksum(out)
    assert "never accuracy" in saved["caveat"]
    model = sm.StrokeModel.from_dict(json.loads(out.read_text(encoding="utf-8")))
    assert model.meta["examples"] == 90
    assert model.meta["recording_sha256"] == TRAIN_SHA and model.meta["split"] == "train"
    assert saved["dataset"]["recording_sha256"] == TRAIN_SHA


def test_main_names_the_model_and_writes_it_under_that_name_by_default(
    monkeypatch, tmp_path, capsys
):
    contexts, rows = synthetic_match()
    monkeypatch.setattr(train, "load_contexts", lambda work, config: contexts)
    monkeypatch.setattr(train.models, "default_weights_dir", lambda: tmp_path / "weights")
    from swingvision_import import parse

    class Parser:
        def __init__(self, config):
            pass

        def parse(self, path):
            return SimpleNamespace(shots=rows)

    monkeypatch.setattr(parse, "SwingVisionParser", Parser)

    code = train.main(
        [str(tmp_path), "--reference", "x.xlsx", "--clock-offset", "1.99", "--folds", "3",
         "--name", "stroke-logreg-v9", *_train_run(tmp_path)]
    )

    out = tmp_path / "weights" / "stroke-logreg-v9.json"
    assert code == 0 and "stroke-logreg-v9" in capsys.readouterr().out
    model = sm.StrokeModel.from_dict(json.loads(out.read_text(encoding="utf-8")))
    assert model.name == "stroke-logreg-v9"


def test_main_refuses_too_few_paired_shots(monkeypatch, tmp_path):
    contexts, rows = synthetic_match(6)
    monkeypatch.setattr(train, "load_contexts", lambda work, config: contexts)
    from swingvision_import import parse

    monkeypatch.setattr(
        parse, "SwingVisionParser",
        lambda config: SimpleNamespace(parse=lambda path: SimpleNamespace(shots=rows)),
    )

    with pytest.raises(SystemExit, match="too few"):
        train.main(
            [str(tmp_path), "--reference", "x", "--clock-offset", "1.99", "--no-save",
             *_train_run(tmp_path)]
        )


@pytest.mark.parametrize(
    ("checksum", "split", "message"),
    [
        ("b" * 64, "test", "held out for testing"),
        ("b" * 64, "val", "a match never moves between splits"),
        (None, None, "SHA-256 is not known"),
    ],
)
def test_training_on_a_recording_not_registered_as_train_is_refused(
    monkeypatch, tmp_path, capsys, checksum, split, message
):
    def never(work, config):
        raise AssertionError("checkpoints must not be read before the split guard")

    monkeypatch.setattr(train, "load_contexts", never)
    labels_dir = _train_run(tmp_path, checksum, split)
    code = train.main(
        [str(tmp_path), "--reference", "x", "--clock-offset", "1.99", "--no-save", *labels_dir]
    )
    err = capsys.readouterr().err
    assert code == 2 and "Stroke training" in err and message in err


def test_an_unregistered_recording_or_no_manifest_is_refused(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(train, "load_contexts", lambda work, config: pytest.fail("read"))
    labels_dir = _train_run(tmp_path)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"video_checksum": "c" * 64}), encoding="utf-8"
    )
    args = [str(tmp_path), "--reference", "x", "--clock-offset", "1.99"]
    assert train.main([*args, *labels_dir]) == 2
    assert "not in the split manifest" in capsys.readouterr().err
    # No --labels-dir: the default folder has no manifest, which is a refusal.
    assert train.main(args) == 2
    assert "No split manifest" in capsys.readouterr().err
    # A folder with no manifest.json at all has no recording to look up.
    (tmp_path / "manifest.json").unlink()
    assert train.main([*args, *labels_dir]) == 2
    assert "SHA-256 is not known" in capsys.readouterr().err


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
