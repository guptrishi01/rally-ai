"""Re-opening a staged match's original export(s), wherever they now live.

A staged record points at its exports one of two ways: loose paths on
disk (how ingest() leaves them, and how the CLI keeps them, since those
are the user's own files), or member names inside a zip once
pipeline.archive_sources() has packed them. Every consumer that re-parses
a match - the suggestion pass, the shot map - needs to handle both, so
the handling lives here once rather than being copied per caller.
"""

from __future__ import annotations

import copy
import io
import threading
import zipfile
from pathlib import Path

from .corrections import corrected_rows
from .parse import SwingVisionParser
from .raw import RawMatchExport, RawSettings, RawShotRow
from .records import MatchRecord


def source_names(record: MatchRecord) -> list[str]:
    """Lists a record's export references, in play order.

    Args:
        record: The staged match record.

    Returns:
        Paths (unarchived) or archive member names (archived); empty if
        the record has no source reference at all.
    """
    if record.source_files:
        return list(record.source_files)
    if record.source_file:
        return [record.source_file]
    return []


def tracker_export(record: MatchRecord) -> RawMatchExport | None:
    """Gives back the shots the independent tracker staged a match from.

    A match staged by `tracking.pipeline` has no export: its source is a
    video, and the shot rows the tracker emitted are kept in the record's
    `tracking` block. They are what every re-reading consumer - the
    suggestion pass, the footage check - needs, so they stand in for the
    export here.

    Args:
        record: The staged match record.

    Returns:
        The tracker's rows and names, or None for a match imported from a
        SwingVision export. Event corrections a reviewer made
        (`corrections.corrected_rows`) are applied, so every consumer sees
        the shots as corrected; the tracker's own rows stay untouched in
        the block for scoring the tracker.
    """
    block = record.tracking
    if not block or block.get("shots") is None:
        return None
    names = block.get("settings") or {}
    settings = None
    if names.get("host_name") and names.get("guest_name"):
        settings = RawSettings(host_name=names["host_name"], guest_name=names["guest_name"])
    rows = corrected_rows(block)
    return RawMatchExport(settings=settings, shots=[RawShotRow(**row) for row in rows])


def parse_sources(record: MatchRecord, parser: SwingVisionParser) -> list[RawMatchExport]:
    """Re-parses every export a staged record was built from, in play order.

    Args:
        record: The staged match record.
        parser: The parser to re-read with.

    Returns:
        One RawMatchExport per source file, in play order - or, for a
        match the independent tracker staged, its own rows
        (`tracker_export`), never the video re-read. Empty if the
        record has nothing to re-parse - callers treat that as "nothing
        usable here", not an error, exactly as before.
    """
    tracked = tracker_export(record)
    if tracked is not None:
        return [tracked]
    names = source_names(record)
    if not names:
        return []
    key = _cache_key(record, names, parser)
    if key is not None:
        with _parsed_lock:
            cached = _parsed.get(key)
        if cached is not None:
            # A copy per caller: one caller's changes never reach another's.
            return copy.deepcopy(cached)
    if record.source_archive:
        # Members are read wholly into memory rather than extracted: an
        # export is tens of KB, and it keeps re-parsing free of temp files.
        with zipfile.ZipFile(record.source_archive) as archive:
            parsed = [parser.parse(io.BytesIO(archive.read(name))) for name in names]
    else:
        parsed = [parser.parse(Path(name)) for name in names]
    if key is not None:
        with _parsed_lock:
            if len(_parsed) >= _PARSED_LIMIT:
                _parsed.pop(next(iter(_parsed)))  # the oldest entry
            _parsed[key] = copy.deepcopy(parsed)
    return parsed


# Parsed exports by the files they came from, each with its (mtime, size):
# review's payload, the Games & sets view, placement and the shot map all
# re-read the same export, and opening a real one with openpyxl takes about
# a second (measured on the 2026-08-21 export) - per request, per decision.
# A file changed on disk has a new stamp and is parsed again.
_PARSED_LIMIT = 8
_parsed: dict[tuple, list[RawMatchExport]] = {}
_parsed_lock = threading.Lock()


def _cache_key(record: MatchRecord, names: list[str], parser: SwingVisionParser) -> tuple | None:
    """What a parse depends on: the parser's settings and each file's stamp.

    Args:
        record: The staged record (for its archive, if any).
        names: Its export names, in play order.
        parser: The parser that would read them.

    Returns:
        A hashable key, or None when a file cannot be stat'ed (the parse
        then runs, and reports the problem, as it always has).
    """
    files = [Path(record.source_archive)] if record.source_archive else [Path(n) for n in names]
    try:
        stamps = tuple(
            (str(path.resolve()), path.stat().st_mtime_ns, path.stat().st_size) for path in files
        )
    except OSError:
        return None
    return (repr(getattr(parser, "_config", None)), type(parser).__qualname__, tuple(names), stamps)
