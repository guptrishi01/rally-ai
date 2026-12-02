"""Stretches of a recording kept out of a training export.

**Off by default, and not used yet.** This is the mechanism for a possible
later decision by the owner: train the ball model on one match *minus* the
stretches people labelled for its benchmark. The exclusion manifest names
the recording by SHA-256 and lists the reserved stretches:

    {
      "video_sha256": "<64 hex>",
      "spans": [
        {"start_seconds": 5250.0, "end_seconds": 5400.0,
         "reason": "blind ball-label task", "reserved_by": "owner",
         "reserved_on": "2026-12-02"}
      ]
    }

Times are on the video's own clock (PTS, seconds), the clock every label
row carries. `apply` drops every row within `[start - margin, end + margin]`
of a span: adjacent frames leak, so a margin of context around a reserved
stretch goes with it.

It fails closed: a manifest for another recording, a recording with no
known SHA-256, or a malformed span (start after end, negative or
non-finite times, missing who/why/when) is an error, never a silent "no
exclusions". It **never** unlocks a match the split manifest records as
test - `scripts/export_ball_dataset.py` refuses that before exclusions are
even read. Training on part of a test match would need a separate,
explicit owner action in the split manifest; nothing here does it.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .dataset import LabelRow


class ExclusionError(ValueError):
    """Raised for a malformed exclusion manifest or one for another recording."""


@dataclass(frozen=True)
class ExcludedSpan:
    """One reserved stretch of a recording.

    Attributes:
        start_seconds: Where it starts, video PTS seconds.
        end_seconds: Where it ends, video PTS seconds (>= start).
        reason: Why it is reserved (e.g. the label task it is for).
        reserved_by: Who reserved it.
        reserved_on: When, as an ISO date.
    """

    start_seconds: float
    end_seconds: float
    reason: str
    reserved_by: str
    reserved_on: str

    def covers(self, pts: float, margin: float) -> bool:
        """Whether a moment falls within the span widened by a margin.

        Args:
            pts: Video PTS seconds.
            margin: Seconds of context added on each side.

        Returns:
            True when `start - margin <= pts <= end + margin`.
        """
        return self.start_seconds - margin <= pts <= self.end_seconds + margin


@dataclass(frozen=True)
class Exclusions:
    """An exclusion manifest: one recording, its reserved stretches.

    Attributes:
        video_sha256: The recording's SHA-256 (lowercase hex).
        spans: The reserved stretches.
    """

    video_sha256: str
    spans: tuple[ExcludedSpan, ...]


def _seconds(value, what: str) -> float:
    """A finite, non-negative number of seconds, or an error."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExclusionError(f"{what} must be a number of seconds.")
    if not math.isfinite(value) or value < 0:
        raise ExclusionError(f"{what} must be a finite, non-negative number of seconds.")
    return float(value)


def _text(value, what: str) -> str:
    """A non-empty string, or an error."""
    if not isinstance(value, str) or not value.strip():
        raise ExclusionError(f"{what} must be given.")
    return value.strip()


def parse(data: Mapping) -> Exclusions:
    """Validates an exclusion manifest.

    Args:
        data: The manifest as read from JSON.

    Returns:
        The exclusions.

    Raises:
        ExclusionError: For any malformed field.
    """
    if not isinstance(data, Mapping):
        raise ExclusionError("An exclusion manifest is a JSON object.")
    sha = data.get("video_sha256")
    if not isinstance(sha, str) or len(sha) != 64 or any(
        c not in "0123456789abcdef" for c in sha
    ):
        raise ExclusionError("video_sha256 must be a lowercase hex SHA-256 (64 characters).")
    raw = data.get("spans")
    if not isinstance(raw, list) or not raw:
        raise ExclusionError("spans must be a non-empty list.")
    spans = []
    for index, item in enumerate(raw):
        what = f"spans[{index}]"
        if not isinstance(item, Mapping):
            raise ExclusionError(f"{what} must be an object.")
        start = _seconds(item.get("start_seconds"), f"{what}.start_seconds")
        end = _seconds(item.get("end_seconds"), f"{what}.end_seconds")
        if start > end:
            raise ExclusionError(f"{what} starts after it ends ({start} > {end}).")
        on = _text(item.get("reserved_on"), f"{what}.reserved_on")
        try:
            date.fromisoformat(on[:10])
        except ValueError as error:
            raise ExclusionError(f"{what}.reserved_on must be an ISO date.") from error
        spans.append(
            ExcludedSpan(
                start_seconds=start,
                end_seconds=end,
                reason=_text(item.get("reason"), f"{what}.reason"),
                reserved_by=_text(item.get("reserved_by"), f"{what}.reserved_by"),
                reserved_on=on,
            )
        )
    return Exclusions(video_sha256=sha, spans=tuple(spans))


def load(path: Path | str) -> Exclusions:
    """Reads and validates an exclusion manifest.

    Args:
        path: The JSON file.

    Returns:
        The exclusions.

    Raises:
        ExclusionError: For unreadable JSON or a malformed manifest.
        OSError: If the file cannot be read.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ExclusionError(f"{Path(path).name} is not valid JSON: {error}") from error
    return parse(data)


def apply(
    rows: Sequence[LabelRow],
    exclusions: Exclusions,
    *,
    video_sha256: str | None,
    margin_seconds: float,
) -> tuple[list[LabelRow], list[LabelRow]]:
    """Drops every row inside a reserved stretch, widened by a margin.

    Run it after every label source has been merged, so no source can put
    a reserved frame back.

    Args:
        rows: The merged label rows.
        exclusions: The exclusion manifest.
        video_sha256: The exported recording's SHA-256.
        margin_seconds: Context dropped on each side of every span.

    Returns:
        `(kept, dropped)`, each in the order given.

    Raises:
        ExclusionError: If the recording's SHA-256 is unknown or is not the
            one the manifest names, or the margin is negative.
    """
    if not video_sha256:
        raise ExclusionError(
            "The recording's SHA-256 is unknown, so the exclusions cannot be checked against "
            "it; nothing was exported."
        )
    if video_sha256 != exclusions.video_sha256:
        raise ExclusionError(
            f"The exclusions are for recording {exclusions.video_sha256[:16]}..., not this one "
            f"({video_sha256[:16]}...); nothing was exported."
        )
    margin = _seconds(margin_seconds, "The context margin")
    kept: list[LabelRow] = []
    dropped: list[LabelRow] = []
    for row in rows:
        inside = any(span.covers(row.pts, margin) for span in exclusions.spans)
        (dropped if inside else kept).append(row)
    return kept, dropped


def summary(exclusions: Exclusions, margin_seconds: float, dropped: Iterable[LabelRow]) -> dict:
    """What was excluded, for the export's manifest.

    Args:
        exclusions: The exclusion manifest.
        margin_seconds: The margin used.
        dropped: The rows dropped.

    Returns:
        The spans, the margin and how many rows were dropped.
    """
    return {
        "video_sha256": exclusions.video_sha256,
        "context_margin_seconds": float(margin_seconds),
        "spans": [
            {
                "start_seconds": s.start_seconds,
                "end_seconds": s.end_seconds,
                "reason": s.reason,
                "reserved_by": s.reserved_by,
                "reserved_on": s.reserved_on,
            }
            for s in exclusions.spans
        ],
        "rows_dropped": sum(1 for _ in dropped),
    }
