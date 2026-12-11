"""Label files are bound to their recording's SHA-256, not to the staged file's name.

08-18 part 1 (train) and part 2 (test) stage under the same name, so a label
file found by name alone could be part 2's opened for part 1. These tests
pin the binding: `label_path` keys a file by the video's SHA-256 when the
plain name belongs to another recording, `open_labels` refuses a file of
another recording and notes one it cannot check, and the training checks
(`check_label_file_split`, `check_recording_split`) take a split only from
the manifest, by SHA-256.
"""

from __future__ import annotations

import json

import pytest

from tests.swingvision_import.tracked_match import tracked_record
from tests.tracking.benchmark_helpers import config
from tracking import benchmark

PART1 = "a" * 64  # train
PART2 = "b" * 64  # test


def _record(checksum=PART1):
    record = tracked_record(pending_name="2026-08-18_Elangovan_Shanmugam.json")
    record.tracking["video"]["checksum"] = checksum
    return record


def _label_file(settings, record, *, sha=None, name=None) -> dict:
    """A label file for `record` (optionally claiming another recording) on disk."""
    data = benchmark.new_label_file(
        record, benchmark.TrackerView(rows=[], host="H", guest="G"), [], split="test",
        config=settings,
    )
    if sha is not None:
        data["match"]["video"]["sha256"] = sha
    path = settings.labels_dir / (name or f"{benchmark.match_key(record)}.labels.json")
    benchmark.save_labels(path, data)
    return data


def test_the_record_and_file_checksums_are_read_only_when_valid():
    assert benchmark.record_checksum(_record()) == PART1
    assert benchmark.record_checksum(_record("abc123")) is None
    assert benchmark.record_checksum(object()) is None
    assert benchmark.label_recording({"match": {"video": {"sha256": PART2}}}) == PART2
    assert benchmark.label_recording({"match": {"video": {"sha256": "x"}}}) is None
    assert benchmark.label_recording({"match": "not a mapping"}) is None
    assert benchmark.label_recording({"match": {"video": None}}) is None


def test_a_free_name_or_this_recordings_own_file_keeps_the_plain_name(tmp_path):
    settings = config(tmp_path)
    plain = settings.labels_dir / "2026-08-18_Elangovan_Shanmugam.labels.json"
    assert benchmark.label_path(settings, _record()) == plain  # nothing there yet
    _label_file(settings, _record())
    assert benchmark.label_path(settings, _record()) == plain  # it is part 1's own


def test_a_name_taken_by_another_recording_gives_a_file_keyed_by_sha(tmp_path):
    settings = config(tmp_path)
    _label_file(settings, _record(PART2))  # part 2's blind file has the plain name
    keyed = settings.labels_dir / f"2026-08-18_Elangovan_Shanmugam.{PART1[:12]}.labels.json"
    assert benchmark.label_path(settings, _record(PART1)) == keyed
    # Part 2 still finds its own file under the plain name.
    assert benchmark.label_path(settings, _record(PART2)).name == (
        "2026-08-18_Elangovan_Shanmugam.labels.json"
    )
    # Once the keyed file exists it is always the one used.
    _label_file(settings, _record(PART1), name=keyed.name)
    assert benchmark.label_path(settings, _record(PART1)) == keyed


def test_a_plain_file_naming_no_recording_or_unreadable_keeps_the_plain_name(tmp_path):
    settings = config(tmp_path)
    plain = settings.labels_dir / "2026-08-18_Elangovan_Shanmugam.labels.json"
    _label_file(settings, _record(), sha="")
    assert benchmark.label_path(settings, _record()) == plain
    plain.write_text("{broken", encoding="utf-8")
    assert benchmark.label_path(settings, _record()) == plain
    plain.write_text("[1, 2]", encoding="utf-8")
    assert benchmark.label_path(settings, _record()) == plain
    # A record with no SHA-256 can only be given the plain name.
    assert benchmark.label_path(settings, _record("abc123")) == plain


def test_opening_another_recordings_file_is_refused(tmp_path):
    settings = config(tmp_path)
    data = _label_file(settings, _record(PART2))
    with pytest.raises(benchmark.LabelFileError, match="labels another recording"):
        benchmark.check_label_file_for(data, _record(PART1))
    # Even if the keyed name were made to hold it.
    keyed = f"2026-08-18_Elangovan_Shanmugam.{PART1[:12]}.labels.json"
    (settings.labels_dir / keyed).write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(benchmark.LabelFileError, match="staged names collide"):
        benchmark.open_labels(settings, _record(PART1))


def test_opening_confirms_or_notes_the_recording(tmp_path):
    settings = config(tmp_path)
    path, data, note = benchmark.open_labels(settings, _record())
    assert data is None and note is None and not path.exists()
    _label_file(settings, _record())
    path, data, note = benchmark.open_labels(settings, _record())
    assert data["match"]["video"]["sha256"] == PART1 and note is None
    # An older file naming no recording: opened, with a note, refused for training.
    data = _label_file(settings, _record(), sha="")
    _, _, note = benchmark.open_labels(settings, _record())
    assert "does not say which recording" in note and "refused for training" in note
    # A record with no SHA-256 cannot be checked against a file that names one.
    note = benchmark.check_label_file_for({"match": {"video": {"sha256": PART2}}}, _record(""))
    assert "carries no SHA-256" in note and PART2[:16] in note


def _manifest(settings):
    benchmark.register_video(settings, PART1, "train", "2026-08-18_part1")
    benchmark.register_video(settings, PART2, "test", "2026-08-18_part2")
    benchmark.register_video(settings, "c" * 64, "val", "a val match")


def test_a_label_files_training_split_comes_from_the_manifest_by_sha(tmp_path):
    settings = config(tmp_path)
    _manifest(settings)
    part1 = {"split": "train", "match": {"video": {"sha256": PART1}}}
    assert benchmark.check_label_file_split(settings, part1, "train") == PART1
    # Part 2's labels claiming "train" in their own field are still refused.
    part2 = {"split": "train", "match": {"video": {"sha256": PART2}}}
    with pytest.raises(benchmark.LabelFileError, match="held out for testing"):
        benchmark.check_label_file_split(settings, part2, "train")
    with pytest.raises(benchmark.LabelFileError, match="never moves between splits"):
        benchmark.check_label_file_split(settings, part1, "val")
    with pytest.raises(benchmark.LabelFileError, match="does not say which recording"):
        benchmark.check_label_file_split(settings, {"match": {}}, "train")
    unknown = {"match": {"video": {"sha256": "d" * 64}}}
    with pytest.raises(benchmark.LabelFileError, match="not in the split manifest"):
        benchmark.check_label_file_split(settings, unknown, "train")


def test_a_recording_known_only_by_sha_must_be_registered_in_the_split(tmp_path):
    settings = config(tmp_path)
    with pytest.raises(benchmark.LabelFileError, match="split must be one of"):
        benchmark.check_recording_split(settings, PART1, "holdout", what="X")
    with pytest.raises(benchmark.LabelFileError, match="No split manifest"):
        benchmark.check_recording_split(settings, PART1, "train", what="X")
    _manifest(settings)
    assert benchmark.check_recording_split(settings, PART1, "train", what="X")["split"] == "train"
    with pytest.raises(benchmark.LabelFileError, match="X: .*held out for testing"):
        benchmark.check_recording_split(settings, PART2, "train", what="X")
    with pytest.raises(benchmark.LabelFileError, match="never moves between splits"):
        benchmark.check_recording_split(settings, "c" * 64, "train", what="X")
    with pytest.raises(benchmark.LabelFileError, match="SHA-256 is not known"):
        benchmark.check_recording_split(settings, None, "train", what="X")
    with pytest.raises(benchmark.LabelFileError, match="Refused"):
        benchmark.check_recording_split(settings, "d" * 64, "train", what="X")
