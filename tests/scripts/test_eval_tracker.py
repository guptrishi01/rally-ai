"""Tests for the eval_tracker CLI: a staged tracked match scored against references."""

from __future__ import annotations

import json
from dataclasses import asdict
from types import SimpleNamespace

from scripts import eval_tracker
from swingvision_import import reconstruct, review
from swingvision_import.raw import RawShotRow
from swingvision_import.records import MatchRecord


def _row(point, shot, t, player, side, stroke, shot_type, result="In"):
    return RawShotRow(point, shot, player, shot_type, stroke, result, t, side)


ROWS = [
    _row(1, 1, 10.0, "Me", "near", "Serve", "first_serve"),
    _row(1, 2, 11.4, "Them", "far", "Forehand", "first_return", "Net"),
    _row(2, 1, 40.0, "Me", "near", "Serve", "first_serve"),
    _row(2, 2, 41.3, "Them", "far", "Backhand", "first_return"),
]


def _stage(tmp_path, tracking=True, confirm=False):
    result = reconstruct.reconstruct_all(ROWS, "Me")
    record = MatchRecord(date="2026-08-21", opponent="Them", result="W", sets=result.sets)
    if tracking:
        record.tracking = {
            "shots": [asdict(r) for r in ROWS],
            "settings": {"host_name": "Me"},
            "range": [0.0, 60.0],
            "attempts": [],
        }
    if confirm:
        record.sets[0].points[0].confirmed_by = "human"
    record.pending_name = "2026-08-21_Them.json"
    return review.save_pending(record, tmp_path)


class FakeParser:
    """Stands in for SwingVisionParser: the same shots, 2s behind the video."""

    def __init__(self, _config):
        pass

    def parse(self, _path):
        shots = [
            RawShotRow(**{**asdict(r), "video_time": r.video_time - 2.0, "player": "Ref"})
            for r in ROWS
        ]
        return SimpleNamespace(shots=shots, settings=SimpleNamespace(host_name="Ref"))


def test_a_staged_match_is_scored_against_an_export_and_written_as_json(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(eval_tracker, "SwingVisionParser", FakeParser)
    staged = _stage(tmp_path, confirm=True)
    out = tmp_path / "results.json"
    code = eval_tracker.main(
        [str(staged), "--reference", "x.xlsx", "--clock-offset", "2.0", "--json", str(out)]
    )
    printed = capsys.readouterr().out
    assert code == 0
    assert "weak reference, not ground truth" in printed
    assert "shot recall      4/4 (100%)" in printed
    assert "Against the reviewer's confirmations" in printed
    data = json.loads(out.read_text())
    assert data["reference"]["window"] == [0.0, 60.0]
    assert data["reference"]["serve_recall"]["hits"] == 2
    assert data["confirmed"]["confirmed_points"] == 1


def test_an_explicit_window_overrides_the_tracked_range(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(eval_tracker, "SwingVisionParser", FakeParser)
    staged = _stage(tmp_path)
    assert eval_tracker.main([str(staged), "--reference", "x.xlsx", "--start", "30"]) == 0
    assert "over 30-60s" in capsys.readouterr().out


def test_without_an_export_only_the_confirmations_are_scored(tmp_path, capsys):
    staged = _stage(tmp_path)
    assert eval_tracker.main([str(staged)]) == 0
    printed = capsys.readouterr().out
    assert "SwingVision" not in printed and "0 point(s) confirmed by a person" in printed


def test_a_match_not_staged_by_the_tracker_is_refused(tmp_path, capsys):
    staged = _stage(tmp_path, tracking=False)
    assert eval_tracker.main([str(staged)]) == 2
    assert "was not staged by the tracker" in capsys.readouterr().err


def test_points_and_footage_labels_are_scored_too(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(eval_tracker, "SwingVisionParser", FakeParser)
    staged = _stage(tmp_path)
    record = review.load_pending(staged)
    record.tracking["ends"] = {"swaps": [{"pts": 25.0}]}
    review.save_pending(record, tmp_path)
    labels = tmp_path / "labels.json"
    labels.write_text(
        json.dumps(
            {
                "points": [
                    {"start": 10.0, "end": 11.4, "real": True, "server": "host", "host_won": True}
                ],
                "ends": [{"start": 12.0, "end": 39.0, "changed": True}],
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "score.json"
    code = eval_tracker.main(
        [
            str(staged),
            "--reference",
            "export.xlsx",
            "--clock-offset",
            "2.0",
            "--footage-labels",
            str(labels),
            "--json",
            str(out),
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "one_to_one    2 group(s)" in printed
    assert "real points found as one point   1/1 (100%)" in printed
    assert "changes of ends                  1/1 (100%)" in printed
    results = json.loads(out.read_text(encoding="utf-8"))
    assert results["points"]["groups"]["one_to_one"] == [2, 2, 2]
    assert results["footage"]["file"] == "labels.json"


def test_a_benchmark_label_file_is_scored(tmp_path, capsys):
    from tests.swingvision_import.tracked_match import tracked_record
    from tracking import benchmark

    staged = review.save_pending(tracked_record(), tmp_path)
    record = review.load_pending(staged)
    tracker = benchmark.tracker_view(record, read_checkpoints=False)
    settings = benchmark.BenchmarkConfig(labels_dir=tmp_path / "labels", ball_frames=4)
    data = benchmark.new_label_file(
        record, tracker, benchmark.sample_match(tracker, settings), split="test", config=settings
    )
    rally = next(s for s in data["samples"] if s["kind"] == "rally")
    filled = benchmark.prefill(tracker, rally)
    benchmark.set_window_labels(
        data,
        tracker,
        rally["id"],
        events=[dict(e, real=True) for e in filled["events"]],
        point=filled["point"],
        complete=True,
        by="me",
    )
    data["match"]["key"] = "another"
    labels = benchmark.save_labels(tmp_path / "m.labels.json", data)
    out = tmp_path / "score.json"
    code = eval_tracker.main(
        [
            str(staged),
            "--benchmark",
            str(labels),
            "--no-checkpoints",
            "--event-tolerance",
            "0.1",
            "--json",
            str(out),
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "labels another, scored against m" in printed
    assert "Against the human benchmark" in printed
    assert "matched within 5 frame(s) (0.10 s)" in printed
    results = json.loads(out.read_text(encoding="utf-8"))
    assert results["benchmark"]["events"]["hit"]["true_positives"] == 4
    assert results["benchmark"]["events"]["bounce"]["available"] is False


def _benchmark_labels(tmp_path):
    """A staged synthetic match and a label file with four complete windows."""
    from tests.swingvision_import.tracked_match import tracked_record
    from tracking import benchmark

    staged = review.save_pending(tracked_record(), tmp_path)
    record = review.load_pending(staged)
    tracker = benchmark.tracker_view(record, read_checkpoints=False)
    settings = benchmark.BenchmarkConfig(labels_dir=tmp_path / "labels", ball_frames=4)
    data = benchmark.new_label_file(
        record, tracker, benchmark.sample_match(tracker, settings), split="test", config=settings
    )
    windows = {
        "w1": ((9.5, 10.5), [{"kind": "hit", "pts": 10.0, "hitter": "host"}]),
        "w2": ((10.8, 11.5), [{"kind": "hit", "pts": 11.3, "hitter": "guest"}]),
        "w3": ((11.9, 13.2), [{"kind": "hit", "pts": 12.0, "hitter": "host"}]),
        "w4": ((19.5, 20.5), [{"kind": "hit", "pts": 20.0, "hitter": "host"}]),
    }
    for name, ((start, end), events) in windows.items():
        data["samples"].append(
            {"id": name, "kind": "rally", "start": start, "end": end, "stratum": {}}
        )
        benchmark.set_window_labels(
            data, tracker, name, events=events, point=None, complete=True, by="me"
        )
    return staged, benchmark.save_labels(tmp_path / "m.labels.json", data)


def test_benchmark_events_are_split_by_end_with_seeded_intervals(tmp_path, capsys):
    staged, labels = _benchmark_labels(tmp_path)
    outs = []
    for run in ("a", "b"):
        out = tmp_path / f"score-{run}.json"
        argv = [str(staged), "--benchmark", str(labels), "--no-checkpoints", "--json", str(out)]
        argv += ["--bootstrap-resamples", "300", "--bootstrap-seed", "5"]
        assert eval_tracker.main(argv) == 0
        outs.append(json.loads(out.read_text(encoding="utf-8"))["benchmark"]["events_by_end"])
    printed = capsys.readouterr().out
    assert outs[0] == outs[1]
    near, far = outs[0]["hit"]["near"], outs[0]["hit"]["far"]
    assert (near["true_positives"], near["false_positives"], near["false_negatives"]) == (3, 0, 0)
    # w2 has the tracker's 11.0 far hit and a far label at 11.3, too far apart to match;
    # w3 has the tracker's 13.0 far hit with no label.
    assert (far["true_positives"], far["false_positives"], far["false_negatives"]) == (0, 2, 1)
    assert far["recall"] == {"hits": 0, "total": 1, "value": 0.0}
    recall = near["ci95"]["recall"]
    assert (recall["of"], recall["windows"], recall["complete_windows"]) == (300, 3, 4)
    assert "300/300 resamples, 3 windows]" in printed
    # Far events sit in only two of the four windows: no interval is claimed.
    assert far["ci95"] is None and "precision has events in 2 of 4" in far["note"]
    assert "no 95% interval for precision has events in 2 of 4" in printed


def test_a_bad_bootstrap_setting_is_a_usage_error(tmp_path, capsys):
    staged, labels = _benchmark_labels(tmp_path)
    argv = [str(staged), "--benchmark", str(labels), "--no-checkpoints"]
    assert eval_tracker.main(argv + ["--bootstrap-resamples", "0"]) == 2
    assert "at least one resample" in capsys.readouterr().err
    # Checked even when no benchmark is scored, so a typo is never silently accepted.
    assert eval_tracker.main([str(staged), "--bootstrap-resamples", "0"]) == 2
    assert "at least one resample" in capsys.readouterr().err


class UntypedParser(FakeParser):
    """An export whose Type column is empty on every shot (the 2026-12-01 one)."""

    def parse(self, path):
        export = super().parse(path)
        shots = [RawShotRow(**{**asdict(r), "shot_type": "none"}) for r in export.shots]
        return SimpleNamespace(shots=shots, settings=export.settings)


def test_an_export_with_no_shot_type_is_said_plainly_not_scored_as_zero(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(eval_tracker, "SwingVisionParser", UntypedParser)
    staged = _stage(tmp_path)
    out = tmp_path / "results.json"
    code = eval_tracker.main(
        [str(staged), "--reference", "x.xlsx", "--clock-offset", "2.0", "--json", str(out)]
    )
    printed = capsys.readouterr().out
    assert code == 0
    assert "The export's 4 shot(s) carry no usable Type" in printed
    assert "Points: NOT MEASURED against the export" in printed
    assert "host won point   not measured" in printed
    assert "Points: 0 in the reference" not in printed
    data = json.loads(out.read_text())
    assert data["reference_types"] == "missing"
    assert data["points"]["reference_points"] is None and data["points"]["host_won"] is None
    assert data["reference"]["host_won"] is None
    assert data["reference"]["shot_recall"]["hits"] == 4


def test_types_from_stroke_scores_a_labelled_derived_reference(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(eval_tracker, "SwingVisionParser", UntypedParser)
    staged = _stage(tmp_path)
    out = tmp_path / "results.json"
    code = eval_tracker.main(
        [
            str(staged),
            "--reference",
            "x.xlsx",
            "--clock-offset",
            "2.0",
            "--types-from-stroke",
            "--json",
            str(out),
        ]
    )
    printed = capsys.readouterr().out
    assert code == 0
    assert printed.count("DERIVED REFERENCE") == 2  # once per section, before its figures
    assert "2 in the reference (reconstructed from DERIVED types)" in printed
    data = json.loads(out.read_text())
    assert data["reference_types"] == "derived_from_stroke"
    assert data["points"]["reference_types"] == "derived_from_stroke"
    assert "over-counts" in data["points"]["reference_caveat"]
    assert "over-counts" in data["reference"]["reference_caveat"]
    assert data["points"]["reference_points"] == 2


def test_types_from_stroke_is_ignored_for_an_export_that_has_types(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(eval_tracker, "SwingVisionParser", FakeParser)
    staged = _stage(tmp_path)
    out = tmp_path / "results.json"
    assert (
        eval_tracker.main(
            [str(staged), "--reference", "x.xlsx", "--types-from-stroke", "--json", str(out)]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "--types-from-stroke is not needed and was ignored" in printed
    assert "DERIVED" not in printed
    assert json.loads(out.read_text())["reference_types"] == "export"


PART_1 = "a" * 64
PART_2 = "b" * 64


def _bind(tmp_path, record_sha, label_sha):
    """The synthetic benchmark, its match tracked from `record_sha` and labels naming `label_sha`.

    Both keep the same staged name, as 2026-08-18 part 1 and part 2 do.
    """
    staged, labels = _benchmark_labels(tmp_path)
    record = review.load_pending(staged)
    record.tracking["video"]["checksum"] = record_sha
    staged = review.save_pending(record, tmp_path)
    data = json.loads(labels.read_text(encoding="utf-8"))
    data["match"]["video"]["sha256"] = label_sha
    labels.write_text(json.dumps(data), encoding="utf-8")
    return staged, labels


def test_labels_of_another_recording_with_the_same_name_are_refused(tmp_path, capsys):
    staged, labels = _bind(tmp_path, PART_1, PART_2)
    out = tmp_path / "score.json"
    argv = [str(staged), "--benchmark", str(labels), "--no-checkpoints", "--json", str(out)]
    assert eval_tracker.main(argv) == 2
    captured = capsys.readouterr()
    assert "labels another recording (bbbbbbbbbbbbbbbb" in captured.err
    assert "Traceback" not in captured.err
    assert "Against the human benchmark" not in captured.out
    assert not out.exists()


def test_labels_of_this_recording_are_scored_without_a_note(tmp_path, capsys):
    staged, labels = _bind(tmp_path, PART_1, PART_1)
    argv = [str(staged), "--benchmark", str(labels), "--no-checkpoints"]
    assert eval_tracker.main(argv) == 0
    printed = capsys.readouterr().out
    assert "Against the human benchmark" in printed
    assert "Note:" not in printed


def test_an_older_label_file_naming_no_recording_is_scored_with_a_note(tmp_path, capsys):
    staged, labels = _bind(tmp_path, PART_1, None)
    argv = [str(staged), "--benchmark", str(labels), "--no-checkpoints"]
    assert eval_tracker.main(argv) == 0
    printed = capsys.readouterr().out
    assert "Against the human benchmark" in printed
    assert "does not say which recording it labels" in printed
