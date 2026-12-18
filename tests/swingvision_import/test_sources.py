"""Tests for swingvision_import.sources: re-reading a staged match's exports."""

from __future__ import annotations

import os
import shutil

from swingvision_import import sources
from swingvision_import.config import ImportConfig
from swingvision_import.parse import SwingVisionParser
from swingvision_import.records import MatchRecord


class _CountingParser(SwingVisionParser):
    """Counts the workbooks it actually opens."""

    def __init__(self) -> None:
        super().__init__(ImportConfig())
        self.opened = 0

    def parse(self, source):
        self.opened += 1
        return super().parse(source)


def _record(path) -> MatchRecord:
    return MatchRecord(
        date="2026-08-06", opponent="Alex", result="W", sets=[], source_file=str(path)
    )


def test_an_unchanged_export_is_parsed_once_however_often_it_is_asked_for(
    synthetic_non_pro_xlsx,
):
    """Review, Games & sets, placement and the shot map each re-read the
    export; on a real one that is about a second of openpyxl per request."""
    parser = _CountingParser()
    record = _record(synthetic_non_pro_xlsx)

    first = sources.parse_sources(record, parser)
    again = sources.parse_sources(record, parser)

    assert parser.opened == 1
    assert again == first
    # Each caller gets its own copy: changing one cannot change another's.
    again[0].shots.clear()
    assert sources.parse_sources(record, parser)[0].shots == first[0].shots


def test_an_export_changed_on_disk_is_read_again(synthetic_non_pro_xlsx, tmp_path):
    parser = _CountingParser()
    copy = tmp_path / "copy.xlsx"
    shutil.copy(synthetic_non_pro_xlsx, copy)
    record = _record(copy)
    sources.parse_sources(record, parser)

    stat = copy.stat()
    os.utime(copy, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))
    sources.parse_sources(record, parser)

    assert parser.opened == 2


def test_an_archived_export_is_cached_too(synthetic_non_pro_xlsx, tmp_path):
    import zipfile

    archive = tmp_path / "exports.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.write(synthetic_non_pro_xlsx, "match.xlsx")
    record = _record("match.xlsx")
    record.source_archive = str(archive)
    parser = _CountingParser()

    sources.parse_sources(record, parser)
    sources.parse_sources(record, parser)

    assert parser.opened == 1
