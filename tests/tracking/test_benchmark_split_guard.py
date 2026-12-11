"""The training-export split guard fails closed.

`benchmark.check_export_split` is what keeps a test-split recording out of a
training export. Every way it could not be sure - no manifest, an unreadable
one, a recording not listed in it, a recording known only by its staged
file's name, two identities for one export - is a refusal, never "not
recorded, so go ahead". Non-training uses (the labelling tool's
`assign_split`, `lookup_split`) still read a missing manifest as empty.
"""

from __future__ import annotations

import json

import pytest

from tests.swingvision_import.tracked_match import tracked_record
from tests.tracking.benchmark_helpers import config
from tracking import benchmark

PART1 = "a" * 64
PART2 = "b" * 64


def _record(checksum=PART1, pending_name="m.json"):
    record = tracked_record(pending_name=pending_name)
    record.tracking["video"]["checksum"] = checksum
    return record


def _write(settings, matches):
    path = benchmark.manifest_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"format": benchmark.MANIFEST_FORMAT, "rule": "r", "matches": matches}),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("split", benchmark.SPLITS)
def test_a_missing_manifest_refuses_every_export_and_writes_nothing(tmp_path, split):
    settings = config(tmp_path)
    with pytest.raises(benchmark.LabelFileError) as caught:
        benchmark.check_export_split(settings, _record(), split)
    message = str(caught.value)
    assert "No split manifest" in message
    assert str(benchmark.manifest_path(settings)) in message
    assert "register_split.py" in message and "--labels-dir" in message
    assert not benchmark.manifest_path(settings).exists()
    assert not benchmark.manifest_path(settings).parent.exists()


def test_an_unreadable_manifest_refuses_the_export(tmp_path):
    settings = config(tmp_path)
    path = benchmark.manifest_path(settings)
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(benchmark.LabelFileError, match="could not be read"):
        benchmark.check_export_split(settings, _record(), "train")
    # The plain reader fails closed too, with the same kind of error.
    with pytest.raises(benchmark.LabelFileError, match="could not be read"):
        benchmark.read_manifest(settings)
    path.write_text('{"format": "rally-ai-benchmark-manifest", "matches": []}', encoding="utf-8")
    with pytest.raises(benchmark.LabelFileError, match="matches"):
        benchmark.check_export_split(settings, _record(), "train")
    path.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(benchmark.LabelFileError, match="could not be read"):
        benchmark.check_export_split(settings, _record(), "train")


@pytest.mark.parametrize("split", benchmark.SPLITS)
def test_a_recording_not_in_the_manifest_is_refused(tmp_path, split):
    settings = config(tmp_path)
    path = _write(settings, {PART2: {"split": "test", "match": "other"}})
    before = path.read_bytes()
    with pytest.raises(benchmark.LabelFileError) as caught:
        benchmark.check_export_split(settings, _record(), split)
    message = str(caught.value)
    assert "not in the split manifest" in message and PART1[:16] in message
    assert f"--split {split}" in message and "register_split.py" in message
    assert path.read_bytes() == before  # never recorded by an export


def test_a_recording_known_only_by_its_staged_name_is_refused(tmp_path):
    settings = config(tmp_path)
    _write(settings, {"m": {"split": "train", "match": "m"}})
    with pytest.raises(benchmark.LabelFileError, match="only by its staged file's name"):
        benchmark.check_export_split(settings, _record(), "train")
    # With no SHA-256 at all the recording cannot be identified.
    with pytest.raises(benchmark.LabelFileError, match="no SHA-256"):
        benchmark.check_export_split(settings, _record(checksum=None), "train")
    with pytest.raises(benchmark.LabelFileError, match="no SHA-256"):
        benchmark.check_export_split(settings, _record(checksum="abc123"), "train")


def test_two_different_checksums_for_one_export_are_refused(tmp_path):
    settings = config(tmp_path)
    _write(settings, {PART1: {"split": "train", "match": "p1"}})
    with pytest.raises(benchmark.LabelFileError, match="two different recordings"):
        benchmark.check_export_split(settings, _record(), "train", checksum=PART2)
    # A caller-hashed checksum is used when the record has none.
    assert benchmark.check_export_split(
        settings, _record(checksum=None), "train", checksum=PART1
    ) == "train"


def test_a_registered_recording_exports_only_as_its_own_split(tmp_path):
    settings = config(tmp_path)
    _write(
        settings,
        {PART1: {"split": "train", "match": "p1"}, PART2: {"split": "test", "match": "p2"}},
    )
    assert benchmark.check_export_split(settings, _record(), "train") == "train"
    with pytest.raises(benchmark.LabelFileError, match="never moves"):
        benchmark.check_export_split(settings, _record(), "val")
    with pytest.raises(benchmark.LabelFileError, match="leaks the test set"):
        benchmark.check_export_split(settings, _record(PART2), "train")
    assert benchmark.check_export_split(settings, _record(PART2), "test") == "test"


def test_a_name_shared_with_another_recording_is_refused(tmp_path):
    """The 08-18 hazard: part 2's labels share a stem with part 1's staged file."""
    settings = config(tmp_path)
    _write(
        settings,
        {
            PART1: {"split": "train", "match": "p1", "label_file": None},
            PART2: {"split": "test", "match": "p2", "label_file": "m.labels.json"},
        },
    )
    with pytest.raises(benchmark.LabelFileError, match="ambiguous") as caught:
        benchmark.check_export_split(settings, _record(), "train")
    assert PART2[:16] in str(caught.value)
    _write(
        settings,
        {PART1: {"split": "train", "match": "p1"}, PART2: {"split": "test", "match": "m"}},
    )
    with pytest.raises(benchmark.LabelFileError, match="ambiguous"):
        benchmark.check_export_split(settings, _record(), "train")
    # A stem key in a different split is the old "more than one split" refusal.
    _write(
        settings,
        {PART1: {"split": "train", "match": "p1"}, "m": {"split": "test", "match": "m"}},
    )
    with pytest.raises(benchmark.LabelFileError, match="more than one split"):
        benchmark.check_export_split(settings, _record(), "train")


def test_non_training_uses_still_work_with_no_manifest(tmp_path):
    settings = config(tmp_path)
    record = _record()
    assert benchmark.read_manifest(settings)["matches"] == {}
    assert benchmark.lookup_split(settings, record) is None
    assert benchmark.assign_split(settings, record) == "test"  # the labelling tool's path


def test_a_label_file_must_be_of_the_exported_recording(tmp_path):
    data = {"match": {"key": "m", "video": {"sha256": PART2}}}
    with pytest.raises(benchmark.LabelFileError, match="another recording"):
        benchmark.check_label_file_recording(data, PART1)
    for video in ({}, {"sha256": None}, {"sha256": "abc"}):
        with pytest.raises(benchmark.LabelFileError, match="does not say which recording"):
            benchmark.check_label_file_recording({"match": {"video": video}}, PART1)
    with pytest.raises(benchmark.LabelFileError, match="does not say which recording"):
        benchmark.check_label_file_recording({}, PART1)
    with pytest.raises(benchmark.LabelFileError, match="no SHA-256"):
        benchmark.check_label_file_recording(data, None)
    benchmark.check_label_file_recording(data, PART2)
