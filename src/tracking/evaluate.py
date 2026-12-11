"""Scoring tracker output against a reference - how accuracy work gets measured.

Two references are supported, and neither is called ground truth unless it
is one:

* **A SwingVision export of the same match** (`compare_shots`). A *weak*
  reference: SwingVision's own tracking has errors, gaps and its own
  clock. Agreement with it is reported as agreement, never as accuracy.
* **The reviewer's own confirmations** (`compare_confirmed`). When a
  person confirms a tracked point in the review modal, the confirmed
  outcome is a human judgement; the tracker's original guess is still
  recoverable from the shot rows staged with the match, so every
  confirmed point is a free labelled example. This is the correction loop:
  review feeds evaluation without any new storage.

Everything is reported with its denominator (`Ratio`), so "90%" never
appears without "of how many", and a metric with nothing to measure says
`n/a` rather than 0% or 100%.

Matching. A reference shot and a tracker shot are the same shot when their
times (the reference's moved onto the video clock by `clock_offset`) are
within `tolerance` seconds; pairs are made closest-first, one-to-one.
`estimate_clock_offset` finds the offset that pairs the most shots when it
is not known - an estimate, and reported as one.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from swingvision_import import reconstruct
from swingvision_import.raw import RawShotRow

SERVE = "serve"
_SERVE_TYPES = {"first_serve", "second_serve"}
_NET_Y_M = 11.885
CONFIDENCE_BINS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0001)

# The shot roles reconstruction plays a point from - held equal to
# `reconstruct._RALLY_SHOT_TYPES` by a test. A point with none of them is
# dropped as non-match activity, so an export whose `Type` column is empty
# reconstructs to no points at all.
RALLY_SHOT_TYPES = frozenset(
    {
        "first_serve",
        "second_serve",
        "first_return",
        "second_return",
        "serve_plus_one",
        "return_plus_one",
        "in_play",
    }
)

# Where the reference's shot roles came from (`ShotComparison` and
# `PointComparison.reference_types`).
TYPES_FROM_EXPORT = "export"
TYPES_MISSING = "missing"
TYPES_FROM_STROKE = "derived_from_stroke"
DERIVED_TYPES_CAVEAT = (
    "DERIVED REFERENCE: the export's shots carry no Type, so their roles were derived from "
    "Stroke (Serve -> first_serve, Feed -> none, anything else -> in_play). With no "
    "second_serve label, faults fold only on server, serving side and the first serve's "
    "result, so this reference probably over-counts points (161 on the 2026-12-01 export). "
    "Every point, server and winner figure against it is agreement with a derived weak "
    "reference, not a measurement."
)
MISSING_TYPES_NOTE = (
    "NOT MEASURED: the export's shots carry no usable Type (every row is empty or 'none'), "
    "so reconstruction finds no reference points and who served or won cannot be read from "
    "it. Shot timing, hitter end, stroke and serve-end figures do not depend on Type."
)
# The shot-comparison measures that read the reference's shot roles.
_TYPE_DEPENDENT = ("shot_type", "server_identity", "winner", "host_won")


def has_shot_types(rows: Iterable[RawShotRow]) -> bool:
    """Whether any shot carries a role reconstruction can play a point from.

    Args:
        rows: A reference export's shot rows.

    Returns:
        True when at least one row's `shot_type` is in `RALLY_SHOT_TYPES`;
        False for an export whose `Type` column is empty (it parses as
        "none" or "None" on every row) - and for no rows at all.
    """
    return any(row.shot_type in RALLY_SHOT_TYPES for row in rows)


def derive_shot_types(rows: Iterable[RawShotRow]) -> list[RawShotRow]:
    """Fills every shot's role from its Stroke - a fallback, and a weaker one.

    Serve -> "first_serve", Feed -> "none" (a ball fed between points, which
    reconstruction leaves out as it would a typed Feed), anything else ->
    "in_play". No shot becomes "second_serve" or a return role, so a fault
    is folded into the serve after it only on the server, the serving side
    and the first serve's own result: expect more points than were played.

    Args:
        rows: Shot rows whose `shot_type` is unusable.

    Returns:
        Copies with `shot_type` replaced; everything else unchanged.
    """
    out = []
    for row in rows:
        family = stroke_family(row.stroke)
        if family == SERVE:
            role = "first_serve"
        elif family == "feed":
            role = "none"
        else:
            role = "in_play"
        out.append(replace(row, shot_type=role))
    return out


@dataclass(frozen=True)
class Ratio:
    """A count out of a denominator.

    Attributes:
        hits: How many satisfied the measure.
        total: How many it was measured on.
    """

    hits: int
    total: int

    @property
    def value(self) -> float | None:
        """The fraction, or None when there was nothing to measure."""
        return self.hits / self.total if self.total else None

    def __str__(self) -> str:
        """Reads as "7/9 (78%)", or "0/0 (n/a)"."""
        value = self.value
        shown = "n/a" if value is None else f"{value:.0%}"
        return f"{self.hits}/{self.total} ({shown})"

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            hits, total and the fraction (None when undefined).
        """
        value = self.value
        return {"hits": self.hits, "total": self.total, "value": value}


@dataclass(frozen=True)
class Distribution:
    """A spread of errors.

    Attributes:
        count: How many values.
        mean: Their mean, or None when there are none.
        median: Their median.
        p90: Their 90th percentile.
    """

    count: int
    mean: float | None
    median: float | None
    p90: float | None

    @classmethod
    def of(cls, values: Iterable[float]) -> Distribution:
        """Summarises values.

        Args:
            values: The values; may be empty.

        Returns:
            Their spread; None statistics when empty.
        """
        data = np.asarray(list(values), dtype=float)
        if not len(data):
            return cls(0, None, None, None)
        return cls(
            len(data),
            round(float(data.mean()), 3),
            round(float(np.median(data)), 3),
            round(float(np.percentile(data, 90)), 3),
        )

    def __str__(self) -> str:
        """Reads as "median 0.40, p90 1.10, mean 0.52 (n=12)"."""
        if not self.count:
            return "n/a (n=0)"
        return (
            f"median {self.median:.2f}, p90 {self.p90:.2f}, mean {self.mean:.2f} (n={self.count})"
        )

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field.
        """
        return dict(self.__dict__)


def stroke_family(stroke: str | None) -> str | None:
    """Reduces a stroke name to its family, so both vocabularies compare.

    Args:
        stroke: A stroke as either source writes it, e.g. "Forehand Volley".

    Returns:
        "serve", "forehand", "backhand", "volley", "overhead", "feed", or
        None for no stroke or the tracker's "Unclear".
    """
    if not stroke:
        return None
    text = stroke.strip().lower()
    if text in ("unclear", "unknown", "none"):
        return None
    for family in ("volley", "overhead", "serve", "feed", "forehand", "backhand"):
        if family in text:
            return family
    return text


def is_serve(row: RawShotRow) -> bool:
    """Whether a row is a serve, by role or by stroke.

    Args:
        row: The row.

    Returns:
        True for a first or second serve.
    """
    return row.shot_type in _SERVE_TYPES or stroke_family(row.stroke) == SERVE


def in_window(rows: Iterable[RawShotRow], start: float | None, end: float | None, offset: float):
    """Rows whose time, plus `offset`, lies in [start, end].

    Args:
        rows: The rows.
        start: First moment on the video clock; open when None.
        end: Last moment; open when None.
        offset: Added to each row's `video_time`.

    Returns:
        The rows inside, in time order; rows without a time are left out.
    """
    kept = []
    for row in rows:
        if row.video_time is None:
            continue
        moment = row.video_time + offset
        if (start is None or moment >= start) and (end is None or moment <= end):
            kept.append(row)
    return sorted(kept, key=lambda r: r.video_time)


def match_shots(
    reference: Sequence[RawShotRow],
    tracker: Sequence[RawShotRow],
    clock_offset: float,
    tolerance: float,
) -> list[tuple[int, int]]:
    """Pairs reference shots with tracker shots by time, closest first.

    Args:
        reference: Reference rows.
        tracker: Tracker rows (their `video_time` is the video clock).
        clock_offset: Added to a reference time to put it on the video
            clock.
        tolerance: Largest time difference a pair may have, seconds.

    Returns:
        (reference index, tracker index) pairs, one-to-one.
    """
    ref = np.array([r.video_time + clock_offset for r in reference], dtype=float)
    ours = np.array([t.video_time for t in tracker], dtype=float)
    if not len(ref) or not len(ours):
        return []
    candidates = []
    for i, moment in enumerate(ref):
        low = int(np.searchsorted(ours, moment - tolerance, side="left"))
        high = int(np.searchsorted(ours, moment + tolerance, side="right"))
        candidates.extend((abs(ours[j] - moment), i, j) for j in range(low, high))
    used_ref, used_ours, pairs = set(), set(), []
    for _, i, j in sorted(candidates):
        if i not in used_ref and j not in used_ours:
            used_ref.add(i)
            used_ours.add(j)
            pairs.append((i, j))
    return sorted(pairs)


def estimate_clock_offset(
    reference: Sequence[RawShotRow],
    tracker: Sequence[RawShotRow],
    search: float = 6.0,
    step: float = 0.01,
    tolerance: float = 0.15,
) -> tuple[float, int]:
    """Finds the clock offset that pairs the most shots.

    Among offsets pairing equally many shots, the one whose pairs sit
    closest in time is chosen.

    Args:
        reference: Reference rows with times.
        tracker: Tracker rows with times.
        search: Offsets from -search to +search seconds are tried.
        step: Spacing of the offsets tried.
        tolerance: Pairing tolerance.

    Returns:
        (offset, pairs at that offset), and (0.0, 0) when either side has
        no shots.
    """
    ref = in_window(reference, None, None, 0.0)
    ours = in_window(tracker, None, None, 0.0)
    if not ref or not ours:
        return 0.0, 0
    best = (0.0, -1, math.inf)
    count = int(round(search / step))
    for k in range(-count, count + 1):
        offset = round(k * step, 6)
        pairs = match_shots(ref, ours, offset, tolerance)
        spread = sum(abs(ours[j].video_time - ref[i].video_time - offset) for i, j in pairs)
        if len(pairs) > best[1] or (len(pairs) == best[1] and spread < best[2]):
            best = (offset, len(pairs), spread)
    return best[0], best[1]


CONFIDENT = "confident"
SUGGESTION = "suggestion"
UNKNOWN = "unknown"
# What a confident call can rest on (owner's decisions of 2026-11-27: T4/T6
# and option A), with how the report describes each.
CALL_BASES = {
    "seen": "the ending was seen",
    "not_arrived": "far-end shot not seen to arrive, taken as net",
    "estimated": "landing estimated from the flight, >= the wide margin",
}


def winner_calls(record) -> dict[int, dict]:
    """Reads each staged tracker point's winner call.

    The tracker stages a winner only where it is confident; a likely
    winner it is not confident of is a suggestion, and the rest are
    unknown (`assemble.WinnerCall`). Scoring must keep the three apart:
    the rows alone cannot, because reconstruction gives every point a
    winner.

    Args:
        record: A `swingvision_import.records.MatchRecord`.

    Returns:
        source_point_number -> `{"call", "host_won", "basis"}` (`host_won`
        the called or suggested winner, None when unknown; `basis` what
        the call rests on, see `assemble.WinnerCall`) for every point
        whose block carries a call; empty for a match staged before
        calls existed, or not staged by the tracker.
    """
    found = {}
    for set_record in record.sets:
        for point in set_record.points:
            ending = (point.tracking or {}).get("ending") or {}
            if ending.get("call") and point.source_point_number is not None:
                found[point.source_point_number] = {
                    "call": ending["call"],
                    "host_won": ending.get("host_won"),
                    "basis": ending.get("basis"),
                }
    return found


def _point_facts(point_number: int, rows: list[RawShotRow], host: str) -> tuple[bool, bool]:
    """(the host served, the host won) for a point, by one rule for both sources."""
    point = reconstruct.reconstruct_point(point_number, rows, host)
    return point.is_serving, point.point_won


@dataclass(frozen=True)
class ShotComparison:
    """How tracker shots compare with a reference export over one stretch.

    Attributes:
        clock_offset: Offset added to reference times.
        offset_estimated: Whether it was estimated rather than given.
        tolerance: Pairing tolerance, seconds.
        window: (start, end) on the video clock, or None for all of it.
        reference_shots: Reference shots in the window.
        tracker_shots: Tracker shots in the window.
        shot_recall: Reference shots paired with a tracker shot.
        shot_precision: Tracker shots paired with a reference shot.
        recall_by_side: Shot recall split by the reference's hitter end.
        hitter_side: Paired shots whose hitter end agrees.
        stroke: Paired shots, both with a named stroke, whose stroke
            family agrees.
        stroke_abstained: Paired shots the tracker could not name a
            stroke for, out of all paired shots.
        stroke_confusion: "reference->tracker" family pairs and counts.
        shot_type: Paired shots whose role (first_serve, first_return,
            in_play...) agrees.
        serve_recall: Reference serves paired with a tracker serve.
        server_side: Paired serves whose server end agrees.
        winner: Points (paired by their serve) where both say the same
            thing about whether the server won.
        bounce_error_m: Bounce distance error, metres, over paired shots
            that both placed; also split by landing half.
        bounce_error_by_half: Per landing half ("near"/"far").
        speed_difference_mph: Tracker minus reference speed, over paired
            shots with both speeds (signed).
        speed_abs_difference_mph: The same, as absolute differences.
        confidence_calibration: Per tracker-confidence bin, how many of
            its shots were paired with a reference shot.
        notes: Plain caveats.
        precision_by_side: Shot precision split by the tracker's hitter
            end.
        server_identity: Points (paired by their serve) where both name
            the same person - host or guest - as the server. The server's
            *end* can agree while this does not: that is a missed change
            of ends.
        winner / host_won are counted over the points the tracker
            called with confidence when its calls are given (see
            `winner_calls`), and over every paired serve otherwise.
        host_won: Points (paired by their serve) where both say the same
            thing about whether the host won. `winner` compares "the
            server won", which a host/guest mix-up leaves untouched; this
            does not.
        reference_types: Where the reference's shot roles came from:
            `TYPES_FROM_EXPORT`, `TYPES_MISSING` (the export has none, so
            the measures in `_TYPE_DEPENDENT` are not measured and are
            written as None) or `TYPES_FROM_STROKE` (derived, see
            `derive_shot_types`; those measures are against a derived
            reference, except the shot role, which would only compare
            the derivation and is written as None).
    """

    clock_offset: float
    offset_estimated: bool
    tolerance: float
    window: tuple[float, float] | None
    reference_shots: int
    tracker_shots: int
    shot_recall: Ratio
    shot_precision: Ratio
    recall_by_side: dict[str, Ratio]
    hitter_side: Ratio
    stroke: Ratio
    stroke_abstained: Ratio
    stroke_confusion: dict[str, int]
    shot_type: Ratio
    serve_recall: Ratio
    server_side: Ratio
    winner: Ratio
    bounce_error_m: Distribution
    bounce_error_by_half: dict[str, Distribution]
    speed_difference_mph: Distribution
    speed_abs_difference_mph: Distribution
    confidence_calibration: list[dict]
    notes: tuple[str, ...] = ()
    precision_by_side: dict[str, Ratio] = field(default_factory=dict)
    server_identity: Ratio = Ratio(0, 0)
    host_won: Ratio = Ratio(0, 0)
    reference_types: str = TYPES_FROM_EXPORT

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field; a measure that needs the reference's shot roles is
            None when the export has none, and a derived reference carries
            its caveat as "reference_caveat".
        """
        out = {}
        for name, value in self.__dict__.items():
            if isinstance(value, (Ratio, Distribution)):
                out[name] = value.to_dict()
            elif isinstance(value, dict):
                out[name] = {
                    k: v.to_dict() if isinstance(v, (Ratio, Distribution)) else v
                    for k, v in value.items()
                }
            elif isinstance(value, tuple):
                out[name] = list(value)
            else:
                out[name] = value
        if self.reference_types == TYPES_MISSING:
            for name in _TYPE_DEPENDENT:
                out[name] = None
            out["reference_caveat"] = MISSING_TYPES_NOTE
        elif self.reference_types == TYPES_FROM_STROKE:
            out["shot_type"] = None
            out["reference_caveat"] = DERIVED_TYPES_CAVEAT
        return out

    def lines(self) -> list[str]:
        """The comparison as lines for a person.

        Returns:
            One line per measure, each with its denominator; a measure
            the reference cannot support says so instead of "0/0".
        """
        missing = self.reference_types == TYPES_MISSING
        derived = "  [derived reference]" if self.reference_types == TYPES_FROM_STROKE else ""

        def typed(ratio: Ratio) -> str:
            """A Type-dependent measure, or why it is not measured."""
            return "not measured (no shot Type in the export)" if missing else f"{ratio}{derived}"

        window = (
            "the whole recording"
            if self.window is None
            else (f"{self.window[0]:.0f}-{self.window[1]:.0f}s")
        )
        how = "estimated" if self.offset_estimated else "given"
        out = [
            f"Against a SwingVision export (a weak reference, not ground truth) over {window}; "
            f"clock offset {self.clock_offset:+.2f}s ({how}), pairing tolerance "
            f"{self.tolerance:.2f}s.",
            f"Shots: {self.reference_shots} in the reference, {self.tracker_shots} from the "
            "tracker.",
            f"  shot recall      {self.shot_recall}",
            f"  shot precision   {self.shot_precision}",
        ]
        for side, ratio in sorted(self.recall_by_side.items()):
            out.append(f"  recall, {side:4s} end {ratio}")
        for side, ratio in sorted(self.precision_by_side.items()):
            out.append(f"  precision, {side:4s} {ratio}")
        out += [
            f"  hitter end       {self.hitter_side}",
            f"  stroke family    {self.stroke}  (tracker abstained on {self.stroke_abstained})",
            "  shot role        "
            + (
                "not measured (roles derived from Stroke, not the export's)"
                if derived
                else typed(self.shot_type)
            ),
            f"  serve recall     {self.serve_recall}",
            f"  server end       {self.server_side}",
            f"  server is host   {typed(self.server_identity)}  (who served, not which end)",
            f"  server won point {typed(self.winner)}",
            f"  host won point   {typed(self.host_won)}",
            f"  bounce error, m  {self.bounce_error_m}",
        ]
        for half, spread in sorted(self.bounce_error_by_half.items()):
            out.append(f"    landing {half:4s}   {spread}")
        out += [
            f"  speed diff, mph  {self.speed_difference_mph}  (tracker minus reference)",
            f"  |speed diff|     {self.speed_abs_difference_mph}",
        ]
        if self.stroke_confusion:
            shown = ", ".join(f"{k} {v}" for k, v in sorted(self.stroke_confusion.items()))
            out.append(f"  stroke pairs     {shown}")
        if self.confidence_calibration:
            out.append("  confidence calibration (tracker shots paired with a reference shot):")
            for row in self.confidence_calibration:
                out.append(f"    {row['bin']:>9s}  {Ratio(row['paired'], row['shots'])}")
        out.extend(f"Note: {note}" for note in self.notes)
        if missing:
            out.append(f"Note: {MISSING_TYPES_NOTE}")
        elif derived:
            out.insert(0, DERIVED_TYPES_CAVEAT)
        return out


def _calibration(
    tracker: Sequence[RawShotRow],
    paired: set[int],
    confidence: Mapping[tuple[int, int], float],
) -> list[dict]:
    """Paired share per tracker-confidence bin."""
    rows = []
    edges = CONFIDENCE_BINS
    for low, high in zip(edges[:-1], edges[1:]):
        inside = [
            j
            for j, row in enumerate(tracker)
            if (row.point_number, row.shot_number) in confidence
            and low <= confidence[(row.point_number, row.shot_number)] < high
        ]
        if inside:
            rows.append(
                {
                    "bin": f"{low:.1f}-{min(high, 1.0):.1f}",
                    "shots": len(inside),
                    "paired": sum(j in paired for j in inside),
                }
            )
    return rows


def compare_shots(
    reference: Sequence[RawShotRow],
    tracker: Sequence[RawShotRow],
    *,
    reference_host: str,
    tracker_host: str,
    clock_offset: float | None = None,
    tolerance: float = 0.15,
    serve_tolerance: float = 0.3,
    window: tuple[float, float] | None = None,
    confidence: Mapping[tuple[int, int], float] | None = None,
    calls: Mapping[int, Mapping] | None = None,
    reference_types: str = TYPES_FROM_EXPORT,
) -> ShotComparison:
    """Scores tracker shot rows against a reference export's.

    Args:
        reference: The export's shot rows.
        tracker: The tracker's shot rows (video-clock times).
        reference_host: The export's host name, for reconstructing its
            points.
        tracker_host: The tracker's host name.
        clock_offset: Added to reference times to put them on the video
            clock; estimated from the shots when None.
        tolerance: Pairing tolerance for shots, seconds.
        serve_tolerance: Pairing tolerance for serves - a serve's moment of
            contact is harder to time than a groundstroke's.
        window: (start, end) on the video clock to score over; the
            tracker's own span when None.
        confidence: (point, shot) -> the tracker's hit confidence, for the
            calibration table; omitted when None.
        calls: The tracker's winner calls (`winner_calls`). When given,
            who won is scored only over the points it called with
            confidence - the rows give every point a winner, called or
            not.
        reference_types: Where `reference`'s shot roles came from
            (`TYPES_FROM_EXPORT`, `TYPES_MISSING`, `TYPES_FROM_STROKE`),
            carried into the result so its report labels or withholds the
            measures that read them.

    Returns:
        The comparison.
    """
    notes = []
    estimated = clock_offset is None
    tracker_all = in_window(tracker, None, None, 0.0)
    if window is None and tracker_all:
        window = (tracker_all[0].video_time - 1.0, tracker_all[-1].video_time + 1.0)
    if estimated:
        nearby = in_window(reference, None, None, 0.0)
        clock_offset, _ = estimate_clock_offset(nearby, tracker_all, tolerance=tolerance)
        notes.append(
            "The clock offset was estimated by pairing as many shots as possible; with few "
            "shots it can lock onto a wrong offset - pass the known one when there is one."
        )
    start, end = window if window is not None else (None, None)
    ref = in_window(reference, start, end, clock_offset)
    ours = in_window(tracker, start, end, 0.0)
    pairs = match_shots(ref, ours, clock_offset, tolerance)
    paired_ref = {i for i, _ in pairs}
    paired_ours = {j for _, j in pairs}

    sides: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for i, row in enumerate(ref):
        tally = sides[row.hit_side or "unknown"]
        tally[1] += 1
        tally[0] += i in paired_ref

    side_ok = side_n = stroke_ok = stroke_n = abstained = role_ok = role_n = 0
    confusion: Counter = Counter()
    bounce, bounce_half, speed = [], defaultdict(list), []
    for i, j in pairs:
        a, b = ref[i], ours[j]
        if a.hit_side and b.hit_side:
            side_n += 1
            side_ok += a.hit_side == b.hit_side
        fa, fb = stroke_family(a.stroke), stroke_family(b.stroke)
        if fb is None:
            abstained += 1
        elif fa is not None:
            stroke_n += 1
            stroke_ok += fa == fb
            confusion[f"{fa}->{fb}"] += 1
        if a.shot_type and b.shot_type and a.shot_type != "none":
            role_n += 1
            role_ok += a.shot_type == b.shot_type
        if None not in (a.bounce_x, a.bounce_y, b.bounce_x, b.bounce_y):
            error = math.hypot(a.bounce_x - b.bounce_x, a.bounce_y - b.bounce_y)
            bounce.append(error)
            bounce_half["far" if a.bounce_y > _NET_Y_M else "near"].append(error)
        if a.speed_mph and b.speed_mph is not None:
            speed.append(b.speed_mph - a.speed_mph)

    ref_serves = [i for i, row in enumerate(ref) if is_serve(row)]
    our_serves = [j for j, row in enumerate(ours) if is_serve(row)]
    serve_pairs = match_shots(
        [ref[i] for i in ref_serves], [ours[j] for j in our_serves], clock_offset, serve_tolerance
    )
    server_ok = sum(
        ref[ref_serves[a]].hit_side == ours[our_serves[b]].hit_side for a, b in serve_pairs
    )
    winner_ok = identity_ok = host_ok = called = 0
    ref_points = reconstruct.group_shots_by_point(ref)
    our_points = reconstruct.group_shots_by_point(ours)
    for a, b in serve_pairs:
        ref_row, our_row = ref[ref_serves[a]], ours[our_serves[b]]
        mine = _point_facts(ref_row.point_number, ref_points[ref_row.point_number], reference_host)
        theirs = _point_facts(our_row.point_number, our_points[our_row.point_number], tracker_host)
        identity_ok += mine[0] == theirs[0]
        call = (calls or {}).get(our_row.point_number, {}).get("call")
        if calls is not None and call != CONFIDENT:
            continue
        called += 1
        winner_ok += (mine[0] == mine[1]) == (theirs[0] == theirs[1])
        host_ok += mine[1] == theirs[1]
    our_sides: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for j, row in enumerate(ours):
        tally = our_sides[row.hit_side or "unknown"]
        tally[1] += 1
        tally[0] += j in paired_ours
    if not ref:
        notes.append("No reference shots fall in the window: nothing could be scored.")
    if bounce and len(bounce) < 10:
        notes.append(f"Only {len(bounce)} paired bounce(s): the error spread is not reliable.")
    return ShotComparison(
        clock_offset=float(clock_offset),
        offset_estimated=estimated,
        tolerance=tolerance,
        window=None if window is None else (float(window[0]), float(window[1])),
        reference_shots=len(ref),
        tracker_shots=len(ours),
        shot_recall=Ratio(len(paired_ref), len(ref)),
        shot_precision=Ratio(len(paired_ours), len(ours)),
        recall_by_side={side: Ratio(*tally) for side, tally in sides.items()},
        hitter_side=Ratio(side_ok, side_n),
        stroke=Ratio(stroke_ok, stroke_n),
        stroke_abstained=Ratio(abstained, len(pairs)),
        stroke_confusion=dict(confusion),
        shot_type=Ratio(role_ok, role_n),
        serve_recall=Ratio(len(serve_pairs), len(ref_serves)),
        server_side=Ratio(server_ok, len(serve_pairs)),
        winner=Ratio(winner_ok, called),
        bounce_error_m=Distribution.of(bounce),
        bounce_error_by_half={half: Distribution.of(v) for half, v in bounce_half.items()},
        speed_difference_mph=Distribution.of(speed),
        speed_abs_difference_mph=Distribution.of(abs(v) for v in speed),
        confidence_calibration=_calibration(ours, paired_ours, confidence or {}),
        notes=tuple(notes),
        precision_by_side={side: Ratio(*tally) for side, tally in our_sides.items()},
        server_identity=Ratio(identity_ok, len(serve_pairs)),
        host_won=Ratio(host_ok, called),
        reference_types=reference_types,
    )


# --------------------------------------------------------------------------
# Points: which of the reference's points the tracker found, and as what
# --------------------------------------------------------------------------

# How `pipeline.TrackerPipeline` reconstructs the tracker's own rows.
# The same options the tracker reconstructs with (assemble.RECONSTRUCTION).
TRACKER_RULES = {
    "fold_chains": True,
    "boundaries": "serve",
    "trust_serve_labels": True,
    "unknown_result_loses": True,
}

# How a SwingVision import reconstructs since the 2026-11-27 owner decision
# (C1): games from changes of server. The reference is read the same way.
REFERENCE_RULES = {"boundaries": "serve"}

ONE_TO_ONE = "one_to_one"
MISSED = "missed"
SPLIT = "split"
MERGED = "merged"
COMPLEX = "complex"
EXTRA = "extra"
ALIGNMENTS = (ONE_TO_ONE, MISSED, SPLIT, MERGED, COMPLEX, EXTRA)


@dataclass(frozen=True)
class PointSpan:
    """One reconstructed point, placed in time.

    Attributes:
        number: Its `source_point_number` (the second attempt's, when a
            first-serve fault was folded into it).
        start: Its first shot's time on the video clock - the folded
            fault's serve when there is one.
        end: Its last shot's time.
        host_serving: Whether the host served it.
        host_won: Whether the host won it; None for a tracker point the
            tracker did not call with confidence.
        call: The tracker's winner call for it ("confident",
            "suggestion", "unknown"); None for a reference point, or
            when no calls were given.
        suggested: For a suggestion, whether the host is the suggested
            winner.
        basis: What the tracker's call rests on ("seen", "not_arrived",
            "estimated", "rules", ...); None when not known.
        server_side: The end the serve was struck from, or None.
        shots: Shot rows in it (the folded fault's not counted).
        fault_number: The (earliest) folded first-serve fault's point number,
            or None.
        zone: The side it was served from, "deuce" or "ad", or None.
        attempts: Serve attempts it took - 1, or more when earlier
            attempts were folded into it.
    """

    number: int
    start: float
    end: float
    host_serving: bool
    host_won: bool | None
    server_side: str | None
    shots: int
    fault_number: int | None = None
    zone: str | None = None
    attempts: int = 1
    call: str | None = None
    suggested: bool | None = None
    basis: str | None = None

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field.
        """
        return dict(self.__dict__)


def set_scores(result: reconstruct.ReconstructionResult) -> list[tuple[int, int]]:
    """A reconstruction's set scores, host's (your) games first.

    Args:
        result: The reconstruction.

    Returns:
        (games won, games lost) per set, in order.
    """
    return [(s.games_won, s.games_lost) for s in result.sets]


def point_spans(
    rows: Sequence[RawShotRow],
    host: str,
    offset: float = 0.0,
    tracker: bool = False,
    calls: Mapping[int, Mapping] | None = None,
) -> tuple[list[PointSpan], reconstruct.ReconstructionResult]:
    """Reconstructs rows into points and places each in time.

    Args:
        rows: Shot rows with times, from either source.
        host: That source's host name.
        offset: Added to every time (the reference's clock offset).
        tracker: True for the tracker's rows, which are reconstructed as
            `pipeline.TrackerPipeline` stages them (`TRACKER_RULES`); a
            reference export is reconstructed as an import is
            (`REFERENCE_RULES`).
        calls: The tracker's winner calls (`winner_calls`). When given,
            a point not called with confidence has no `host_won`.

    Returns:
        (the points in time order, the reconstruction they came from).
    """
    rows = [row for row in rows if row.video_time is not None]
    rules = TRACKER_RULES if tracker else REFERENCE_RULES
    result = reconstruct.reconstruct_all(list(rows), host, **rules)
    grouped = reconstruct.group_shots_by_point(list(rows))
    merged = set(result.merged_fault_points)
    played = sorted(number for number in grouped if number not in result.excluded_points)
    spans = []
    for point in result.points:
        shots = grouped[point.point_number]
        at = played.index(point.point_number)
        fault = None
        attempts = 1
        while at and played[at - 1] in merged:
            at -= 1
            fault = played[at]
            attempts += 1
        first = shots[0] if fault is None else grouped[fault][0]
        serve = next((s for s in shots if s.shot_type in _SERVE_TYPES), None)
        call = None if calls is None else calls.get(point.point_number, {})
        tier = None if call is None else call.get("call", UNKNOWN)
        spans.append(
            PointSpan(
                number=point.point_number,
                start=first.video_time + offset,
                end=shots[-1].video_time + offset,
                host_serving=point.is_serving,
                host_won=point.point_won if tier in (None, CONFIDENT) else None,
                call=tier,
                suggested=call.get("host_won") if tier == SUGGESTION else None,
                basis=None if call is None else call.get("basis"),
                server_side=None if serve is None else serve.hit_side,
                shots=len(shots),
                fault_number=fault,
                zone=None if serve is None else serve.hit_zone,
                attempts=attempts,
            )
        )
    return sorted(spans, key=lambda span: span.start), result


def align_points(
    reference: Sequence[PointSpan], tracker: Sequence[PointSpan], pad: float = 0.75
) -> list[tuple[str, list[int], list[int]]]:
    """Groups reference and tracker points that overlap in time.

    Two points overlap when their spans, each grown by `pad` seconds on
    both sides, share a moment. Overlap is followed transitively, so a
    group is everything connected.

    Args:
        reference: The reference's points.
        tracker: The tracker's points.
        pad: Seconds each span is grown by.

    Returns:
        (category, reference indexes, tracker indexes) per group, in time
        order: `one_to_one`; `missed` (a reference point with nothing from
        the tracker); `split` (one reference point, several tracker
        points); `merged` (several reference points, one tracker point);
        `complex` (several of each); `extra` (a tracker point with no
        reference point).
    """
    links: dict[tuple[str, int], set[tuple[str, int]]] = defaultdict(set)
    for i, a in enumerate(reference):
        for j, b in enumerate(tracker):
            if min(a.end, b.end) + pad > max(a.start, b.start) - pad:
                links[("r", i)].add(("t", j))
                links[("t", j)].add(("r", i))
    nodes = [("r", i) for i in range(len(reference))] + [("t", j) for j in range(len(tracker))]
    seen: set[tuple[str, int]] = set()
    groups = []
    for node in nodes:
        if node in seen:
            continue
        stack, members = [node], {node}
        while stack:
            for other in links[stack.pop()] - members:
                members.add(other)
                stack.append(other)
        seen |= members
        refs = sorted(i for kind, i in members if kind == "r")
        ours = sorted(j for kind, j in members if kind == "t")
        if not refs:
            category = EXTRA
        elif not ours:
            category = MISSED
        elif len(refs) == 1 and len(ours) == 1:
            category = ONE_TO_ONE
        elif len(refs) == 1:
            category = SPLIT
        else:
            category = MERGED if len(ours) == 1 else COMPLEX
        when = min([reference[i].start for i in refs] + [tracker[j].start for j in ours])
        groups.append((when, category, refs, ours))
    return [(category, refs, ours) for _, category, refs, ours in sorted(groups)]


@dataclass(frozen=True)
class PointComparison:
    """How the tracker's points line up with a reference export's.

    Agreement with a weak reference, never accuracy: where the two differ
    the footage decides (`compare_footage`).

    Attributes:
        reference_points: Points the reference reconstructs to.
        tracker_points: Points the tracker's rows reconstruct to.
        groups: Per alignment category, (groups, reference points in
            them, tracker points in them).
        server_end: One-to-one points whose server's end agrees.
        server_identity: One-to-one points where both name the same
            person (host or guest) as server.
        host_won: One-to-one points where both say the same about whether
            the host won - over the points the tracker called with
            confidence, when its calls are given.
        suggested: One-to-one points the tracker only has a suggestion
            for, where the suggestion and the reference agree.
        suggested_by_rules: The same, for the suggestions that are the
            rules' only possible winner (basis "rules") - staged before
            the owner's decision of 2026-11-27, suggestions since.
        unknown: One-to-one points the tracker has no winner and no
            suggestion for.
        called_by_basis: The confident calls split by what they rest on
            ("seen", "not_arrived", "estimated" - the landing estimated
            from the ball's flight with room to spare): agreement among
            each.
        staged_sets: Whether `tracker_sets` is the staged score (given
            by the caller) rather than one replayed from the rows, which
            would count every uncalled point for somebody.
        staged_sources: Per staged set, how its tally was obtained
            ("entered": the score the user typed in, not anything the
            tracker measured; "known_winners": counted from the games the
            tracker called). Empty when not known.
        server_won: The same about whether the server won - untouched by
            a host/guest mix-up, so read it beside `host_won`.
        reference_sets: The reference's reconstructed set scores.
        tracker_sets: The tracker's.
        table: One row per group: category, and both sides' points with
            their numbers, times, and who each says served and won.
        reference_types: Where the reference's shot roles came from
            (`TYPES_FROM_EXPORT`, `TYPES_MISSING`, `TYPES_FROM_STROKE`).
            Missing: nothing here is measured - the report says so and
            the JSON's reference-side figures are None. Derived: every
            figure is labelled as against a derived reference.
    """

    reference_points: int
    tracker_points: int
    groups: dict[str, tuple[int, int, int]]
    server_end: Ratio
    server_identity: Ratio
    host_won: Ratio
    server_won: Ratio
    reference_sets: list[tuple[int, int]]
    tracker_sets: list[tuple[int, int]]
    table: list[dict]
    suggested: Ratio = Ratio(0, 0)
    suggested_by_rules: Ratio = Ratio(0, 0)
    unknown: int = 0
    called_by_basis: dict[str, Ratio] = field(default_factory=dict)
    staged_sets: bool = False
    staged_sources: tuple[str, ...] = ()
    reference_types: str = TYPES_FROM_EXPORT

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field. With no shot Type in the export, the reference
            points, the agreement measures and the reference sets are None
            and "reference_caveat" says why; a derived reference carries
            its caveat there too.
        """
        out = dict(self.__dict__)
        for name in (
            "server_end",
            "server_identity",
            "host_won",
            "server_won",
            "suggested",
            "suggested_by_rules",
        ):
            out[name] = out[name].to_dict()
        out["called_by_basis"] = {
            name: ratio.to_dict() for name, ratio in self.called_by_basis.items()
        }
        out["groups"] = {name: list(counts) for name, counts in self.groups.items()}
        out["reference_sets"] = [list(score) for score in self.reference_sets]
        out["tracker_sets"] = [list(score) for score in self.tracker_sets]
        if self.reference_types == TYPES_MISSING:
            for name in (
                "reference_points",
                "server_end",
                "server_identity",
                "host_won",
                "server_won",
                "suggested",
                "suggested_by_rules",
                "unknown",
                "called_by_basis",
                "reference_sets",
                "groups",
                "table",
            ):
                out[name] = None
            out["reference_caveat"] = MISSING_TYPES_NOTE
        elif self.reference_types == TYPES_FROM_STROKE:
            out["reference_caveat"] = DERIVED_TYPES_CAVEAT
        return out

    def lines(self) -> list[str]:
        """The comparison as lines for a person.

        Returns:
            One line per measure, each with its denominator.
        """

        def score(sets: list[tuple[int, int]]) -> str:
            """Set scores as "7-6, 6-2"."""
            return ", ".join(f"{won}-{lost}" for won, lost in sets) or "none"

        if self.reference_types == TYPES_MISSING:
            return [
                f"Points: NOT MEASURED against the export - {self.tracker_points} from the "
                "tracker, but no reference points could be reconstructed.",
                MISSING_TYPES_NOTE,
                "  Run again with --types-from-stroke to score against a reference derived "
                "from Stroke (weaker; it probably over-counts points).",
            ]
        out = [
            f"Points: {self.reference_points} in the reference (reconstructed), "
            f"{self.tracker_points} from the tracker. Overlapping in time:"
        ]
        for name in ALIGNMENTS:
            groups, refs, ours = self.groups[name]
            out.append(f"  {name:11s} {groups:3d} group(s): {refs} reference, {ours} tracker")
        if not self.staged_sets:
            how = " (from its rows)."
        elif self.staged_sources and all(s == "entered" for s in self.staged_sources):
            how = " (the score you entered, not measured by the tracker)."
        elif self.staged_sources:
            how = (
                " (as staged: "
                + ", ".join(
                    f"set {n} {'entered' if s == 'entered' else 'from called games'}"
                    for n, s in enumerate(self.staged_sources, start=1)
                )
                + ")."
            )
        else:
            how = " (as staged)."
        derived = self.reference_types == TYPES_FROM_STROKE
        if derived:
            out[0] = out[0].replace("(reconstructed)", "(reconstructed from DERIVED types)")
            out.insert(0, DERIVED_TYPES_CAVEAT)
        out += [
            "On the one-to-one points (agreement with a "
            + ("DERIVED " if derived else "")
            + "weak reference, not accuracy):",
            f"  server end       {self.server_end}",
            f"  server is host   {self.server_identity}",
            f"  host won point   {self.host_won}  (points the tracker called)",
            f"  server won point {self.server_won}  (the same points)",
            *(
                f"    {name.replace('_', ' '):13s}{ratio}  (called: {CALL_BASES.get(name, name)})"
                for name, ratio in self.called_by_basis.items()
            ),
            f"  suggestions      {self.suggested}  (a suggested winner, not staged)",
            f"    by the rules   {self.suggested_by_rules}  (the rules' only possible winner)",
            f"  no winner given  {self.unknown} point(s)",
            f"Set scores (host first): reference {score(self.reference_sets)}"
            + (" (derived)" if derived else "")
            + "; "
            f"tracker {score(self.tracker_sets)}" + how,
        ]
        return out


def compare_points(
    reference: Sequence[RawShotRow],
    tracker: Sequence[RawShotRow],
    *,
    reference_host: str,
    tracker_host: str,
    clock_offset: float,
    window: tuple[float, float] | None = None,
    pad: float = 0.75,
    calls: Mapping[int, Mapping] | None = None,
    staged_sets: Sequence[tuple[int, int]] | None = None,
    staged_sources: Sequence[str] = (),
    reference_types: str = TYPES_FROM_EXPORT,
) -> PointComparison:
    """Lines the tracker's points up with a reference export's.

    Args:
        reference: The export's shot rows.
        tracker: The tracker's shot rows (video-clock times).
        reference_host: The export's host name.
        tracker_host: The tracker's host name.
        clock_offset: Added to reference times to put them on the video
            clock.
        window: (start, end) on the video clock; everything when None.
        pad: Seconds each point's span is grown by before overlap is
            tested.
        calls: The tracker's winner calls (`winner_calls`); when given,
            confident calls, suggestions and unknowns are scored apart.
        staged_sets: The staged set scores, shown instead of a score
            replayed from the rows.
        staged_sources: How each staged set's tally was obtained (the
            record's `tracking["score"]["sets"][i]["source"]`), so an
            entered score is labelled as entered.
        reference_types: Where `reference`'s shot roles came from
            (`TYPES_FROM_EXPORT`, `TYPES_MISSING`, `TYPES_FROM_STROKE`);
            see `PointComparison.reference_types`. The caller derives the
            roles (`derive_shot_types`) - this only labels the result.

    Returns:
        The comparison, with a row per group of overlapping points.
    """
    start, end = window if window is not None else (None, None)
    ref, ref_result = point_spans(
        in_window(reference, start, end, clock_offset), reference_host, clock_offset
    )
    ours, our_result = point_spans(
        in_window(tracker, start, end, 0.0), tracker_host, tracker=True, calls=calls
    )
    counts = {name: [0, 0, 0] for name in ALIGNMENTS}
    end_ok = identity_ok = host_ok = server_ok = called = hinted = hint_ok = unknown = 0
    ruled = rule_ok = 0
    by_basis: dict[str, list[int]] = {name: [0, 0] for name in CALL_BASES}
    table = []
    for category, refs, mine in align_points(ref, ours, pad):
        tally = counts[category]
        tally[0] += 1
        tally[1] += len(refs)
        tally[2] += len(mine)
        table.append(
            {
                "category": category,
                "reference": [ref[i].to_dict() for i in refs],
                "tracker": [ours[j].to_dict() for j in mine],
            }
        )
        if category == ONE_TO_ONE:
            a, b = ref[refs[0]], ours[mine[0]]
            end_ok += a.server_side == b.server_side
            identity_ok += a.host_serving == b.host_serving
            if b.call == SUGGESTION:
                hinted += 1
                hint_ok += a.host_won == b.suggested
                if b.basis == "rules":
                    ruled += 1
                    rule_ok += a.host_won == b.suggested
            elif b.host_won is None:
                unknown += 1
            else:
                called += 1
                host_ok += a.host_won == b.host_won
                if b.basis is not None:
                    tally = by_basis.setdefault(b.basis, [0, 0])
                    tally[0] += a.host_won == b.host_won
                    tally[1] += 1
                server_ok += (a.host_serving == a.host_won) == (b.host_serving == b.host_won)
    paired = counts[ONE_TO_ONE][0]
    return PointComparison(
        reference_points=len(ref),
        tracker_points=len(ours),
        groups={name: tuple(tally) for name, tally in counts.items()},
        server_end=Ratio(end_ok, paired),
        server_identity=Ratio(identity_ok, paired),
        host_won=Ratio(host_ok, called),
        server_won=Ratio(server_ok, called),
        reference_sets=set_scores(ref_result),
        tracker_sets=set_scores(our_result) if staged_sets is None else list(staged_sets),
        table=table,
        suggested=Ratio(hint_ok, hinted),
        suggested_by_rules=Ratio(rule_ok, ruled),
        unknown=unknown,
        called_by_basis={
            name: Ratio(ok, total) for name, (ok, total) in by_basis.items() if total
        },
        staged_sets=staged_sets is not None,
        staged_sources=tuple(staged_sources),
        reference_types=reference_types,
    )


# --------------------------------------------------------------------------
# Footage: labels made by looking at the video itself
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FootageComparison:
    """How the tracker compares with labels checked against the footage.

    The footage is the truth; the labels are a hand-checked sample of it.
    Every ratio's denominator is the number of labels that state the thing
    measured, so a file with few labels reads as few.

    Attributes:
        labelled_points: Stretches labelled as a real point.
        labelled_non_points: Stretches labelled as not a point (a ball
            sent back, a let replayed, warm-up).
        points_found: Real points the tracker has exactly one point for.
        points_missed: Real points it has no point for.
        points_split: Real points it has more than one point for.
        non_points_clean: Labelled non-points the tracker has no point in.
        server: Found points, with a labelled server, where the tracker
            names the same server.
        host_won: Found points, with a labelled winner, where it names
            the same winner - over the points it called with confidence,
            when its calls are given.
        suggested: The same for points it only has a suggestion for.
        unknown_winner: Found points with a labelled winner for which it
            has neither.
        ends: Labelled stretches between points where the tracker's
            count of changes of ends (odd or even) matches whether the
            players changed ends.
        side: Found points, with a labelled serving side, where the
            tracker names the same side.
        attempts: Found points, with a labelled number of serve
            attempts (a fault or a let before the serve that was played
            makes two), where the tracker has the same number.
        games: Labelled games (a stretch one player served, with its
            number of points) where the tracker has that many points.
        rows: One row per label with what the tracker had there.
        notes: Plain caveats.
    """

    labelled_points: int
    labelled_non_points: int
    points_found: Ratio
    points_missed: Ratio
    points_split: Ratio
    non_points_clean: Ratio
    server: Ratio
    host_won: Ratio
    ends: Ratio
    rows: list[dict] = field(default_factory=list)
    notes: tuple[str, ...] = ()
    side: Ratio = Ratio(0, 0)
    attempts: Ratio = Ratio(0, 0)
    games: Ratio = Ratio(0, 0)
    suggested: Ratio = Ratio(0, 0)
    unknown_winner: int = 0

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field.
        """
        out = dict(self.__dict__)
        for name, value in self.__dict__.items():
            if isinstance(value, Ratio):
                out[name] = value.to_dict()
        out["notes"] = list(self.notes)
        return out

    def lines(self) -> list[str]:
        """The comparison as lines for a person.

        Returns:
            One line per measure, each with its denominator.
        """
        out = [
            "Against labels checked on the footage (the truth, as far as it was sampled): "
            f"{self.labelled_points} real point(s), {self.labelled_non_points} stretch(es) "
            "labelled as not a point.",
            f"  real points found as one point   {self.points_found}",
            f"  real points missed               {self.points_missed}",
            f"  real points split in two or more {self.points_split}",
            f"  non-points left out              {self.non_points_clean}",
            f"  server                           {self.server}",
            f"  host won point (called)          {self.host_won}",
            f"  host won point (suggested only)  {self.suggested}",
            f"  host won point (no winner given) {self.unknown_winner} point(s)",
            f"  changes of ends                  {self.ends}",
            f"  serving side                     {self.side}",
            f"  serve attempts in the point      {self.attempts}",
            f"  points in a game                 {self.games}",
        ]
        out.extend(f"Note: {note}" for note in self.notes)
        return out


def compare_footage(
    labels: Mapping,
    tracker: Sequence[RawShotRow],
    tracker_host: str,
    swap_times: Sequence[float] = (),
    pad: float = 0.75,
    window: tuple[float, float] | None = None,
    calls: Mapping[int, Mapping] | None = None,
) -> FootageComparison:
    """Scores the tracker against labels made by looking at the footage.

    `labels` is a JSON-shaped mapping on the **video's own clock**:

    * `"points"`: a list of `{"start", "end", "real", "server",
      "host_won", "side", "attempts", "note"}`. `real` false marks a
      stretch that is not a point. `server` is "host" or "guest";
      `side` is "deuce" or "ad", the side served from; `attempts` is
      how many serve attempts the point took (2 for a fault or a let
      and then the serve that was played). Each may be null or absent
      when the footage did not show it.
    * `"ends"`: a list of `{"start", "end", "changed"}` - a stretch
      between points and whether the players changed ends in it.
    * `"games"`: a list of `{"start", "end", "points"}` - a stretch one
      player served and how many points it had, counted on the footage.

    Args:
        labels: The labels.
        tracker: The tracker's shot rows.
        tracker_host: The tracker's host name.
        swap_times: When the tracker says the players changed ends.
        pad: Seconds each span is grown by before overlap is tested.
        window: (start, end) the tracker covered; a label not wholly
            inside it is left out rather than scored as missed.
        calls: The tracker's winner calls (`winner_calls`); when given,
            confident calls, suggestions and unknowns are scored apart.

    Returns:
        The comparison.
    """
    ours, _ = point_spans(tracker, tracker_host, tracker=True, calls=calls)

    def covered(label: Mapping) -> bool:
        """Whether a label lies in the stretch that was tracked."""
        return window is None or (
            float(label["start"]) >= window[0] and float(label["end"]) <= window[1]
        )

    found = missed = split = clean = server_ok = server_n = won_ok = won_n = 0
    real = fake = side_ok = side_n = tries_ok = tries_n = hint_ok = hint_n = unknown = 0
    rows = []
    for label in filter(covered, labels.get("points") or []):
        low, high = float(label["start"]) - pad, float(label["end"]) + pad
        inside = [span for span in ours if span.end + pad > low and span.start - pad < high]
        rows.append({**label, "tracker": [span.to_dict() for span in inside]})
        if not label.get("real", True):
            fake += 1
            clean += not inside
            continue
        real += 1
        missed += not inside
        split += len(inside) > 1
        if len(inside) != 1:
            continue
        found += 1
        if label.get("server") in ("host", "guest"):
            server_n += 1
            server_ok += inside[0].host_serving == (label["server"] == "host")
        if label.get("host_won") is not None and inside[0].call == SUGGESTION:
            hint_n += 1
            hint_ok += inside[0].suggested == bool(label["host_won"])
        elif label.get("host_won") is not None and inside[0].host_won is None:
            unknown += 1
        elif label.get("host_won") is not None:
            won_n += 1
            won_ok += inside[0].host_won == bool(label["host_won"])
        if label.get("side") in ("deuce", "ad"):
            side_n += 1
            side_ok += inside[0].zone == label["side"]
        if label.get("attempts") is not None:
            tries_n += 1
            tries_ok += inside[0].attempts == int(label["attempts"])
    games = list(filter(covered, labels.get("games") or []))
    games_ok = 0
    for label in games:
        low, high = float(label["start"]) - pad, float(label["end"]) + pad
        counted = sum(low <= span.start <= high for span in ours)
        games_ok += counted == int(label["points"])
        rows.append({**label, "tracker_points": counted})
    ends = list(filter(covered, labels.get("ends") or []))
    ends_ok = 0
    for label in ends:
        swaps = sum(float(label["start"]) <= t <= float(label["end"]) for t in swap_times)
        agrees = (swaps % 2 == 1) == bool(label["changed"])
        ends_ok += agrees
        rows.append({**label, "tracker_swaps": swaps, "agrees": agrees})
    notes = []
    if real + fake + len(ends) + len(games) < 30:
        notes.append(
            f"Only {real + fake + len(ends) + len(games)} label(s): a sample of the footage, "
            "not the match."
        )
    return FootageComparison(
        labelled_points=real,
        labelled_non_points=fake,
        points_found=Ratio(found, real),
        points_missed=Ratio(missed, real),
        points_split=Ratio(split, real),
        non_points_clean=Ratio(clean, fake),
        server=Ratio(server_ok, server_n),
        host_won=Ratio(won_ok, won_n),
        ends=Ratio(ends_ok, len(ends)),
        rows=rows,
        notes=tuple(notes),
        side=Ratio(side_ok, side_n),
        attempts=Ratio(tries_ok, tries_n),
        games=Ratio(games_ok, len(games)),
        suggested=Ratio(hint_ok, hint_n),
        unknown_winner=unknown,
    )


@dataclass(frozen=True)
class ConfirmedComparison:
    """How the tracker's own guesses compare with what a reviewer confirmed.

    Attributes:
        confirmed_points: Points a person confirmed (`confirmed_by` is
            "human").
        traced_points: Of those, points whose tracker guess could be
            recovered from the staged shot rows.
        point_won: Points the tracker called with confidence where its
            winner agrees.
        end_type: The same points where its `point_end_type` agrees.
        end_type_pairs: "tracker->confirmed" counts, over those points.
        notes: Plain caveats.
        suggested: Points it only had a suggestion for, where the
            suggested winner agrees.
        unknown: Points it staged with no winner and no suggestion.
    """

    confirmed_points: int
    traced_points: int
    point_won: Ratio
    end_type: Ratio
    end_type_pairs: dict[str, int] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    suggested: Ratio = Ratio(0, 0)
    unknown: int = 0

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field.
        """
        return {
            "confirmed_points": self.confirmed_points,
            "traced_points": self.traced_points,
            "point_won": self.point_won.to_dict(),
            "end_type": self.end_type.to_dict(),
            "end_type_pairs": dict(self.end_type_pairs),
            "notes": list(self.notes),
            "suggested": self.suggested.to_dict(),
            "unknown": self.unknown,
        }

    def lines(self) -> list[str]:
        """The comparison as lines for a person.

        Returns:
            One line per measure.
        """
        out = [
            f"Against the reviewer's confirmations (human judgements): {self.confirmed_points} "
            f"point(s) confirmed by a person, {self.traced_points} traceable to the tracker's "
            "guess.",
            f"  who won          {self.point_won}  (points the tracker called)",
            f"  how it ended     {self.end_type}",
            f"  suggestions      {self.suggested}  (a suggested winner, not staged)",
            f"  no winner given  {self.unknown} point(s)",
        ]
        if self.end_type_pairs:
            shown = ", ".join(f"{k} {v}" for k, v in sorted(self.end_type_pairs.items()))
            out.append(f"  pairs            {shown}")
        out.extend(f"Note: {note}" for note in self.notes)
        return out


def compare_confirmed(record) -> ConfirmedComparison:
    """Scores a staged tracked match's original guesses against its confirmations.

    The staged points carry the confirmed values; the tracker's original
    guess is rebuilt from the shot rows staged with the match
    (`MatchRecord.tracking["shots"]`) by the same reconstruction that
    produced it, matched by `source_point_number`.

    Args:
        record: A `swingvision_import.records.MatchRecord`.

    Returns:
        The comparison; empty counts for a match with no tracking block
        or no confirmed points.
    """
    confirmed = [
        point
        for set_record in record.sets
        for point in set_record.points
        if point.confirmed_by == "human"
    ]
    notes = []
    shots = (record.tracking or {}).get("shots") or []
    host = ((record.tracking or {}).get("settings") or {}).get("host_name", "")
    rows = [RawShotRow(**row) for row in shots]
    guesses = {}
    if rows:
        result = reconstruct.reconstruct_all(rows, host, **TRACKER_RULES)
        guesses = {
            point.source_point_number: point
            for set_record in result.sets
            for point in set_record.points
        }
    elif record.tracking is None:
        notes.append("This match was not staged by the tracker: there is no guess to compare.")
    won_ok = end_ok = traced = called = hinted = hint_ok = unknown = 0
    pairs: Counter = Counter()
    for point in confirmed:
        guess = guesses.get(point.source_point_number)
        if guess is None:
            continue
        traced += 1
        ending = (point.tracking or {}).get("ending") or {}
        tier = ending.get("call", CONFIDENT)
        if tier == SUGGESTION:
            hinted += 1
            hint_ok += ending.get("host_won") == point.point_won
        elif tier == UNKNOWN:
            unknown += 1
        else:
            called += 1
            won_ok += guess.point_won == point.point_won
            end_ok += guess.point_end_type == point.point_end_type
            pairs[f"{guess.point_end_type}->{point.point_end_type}"] += 1
    if confirmed and traced < len(confirmed):
        notes.append(
            f"{len(confirmed) - traced} confirmed point(s) could not be traced to a tracker guess."
        )
    return ConfirmedComparison(
        confirmed_points=len(confirmed),
        traced_points=traced,
        point_won=Ratio(won_ok, called),
        end_type=Ratio(end_ok, called),
        end_type_pairs=dict(pairs),
        notes=tuple(notes),
        suggested=Ratio(hint_ok, hinted),
        unknown=unknown,
    )


def tracker_confidence(tracking: Mapping | None) -> dict[tuple[int, int], float]:
    """Reads each staged tracker shot's hit confidence.

    Args:
        tracking: `MatchRecord.tracking`.

    Returns:
        (point number, shot number) -> confidence, from every serve
        attempt's shot traces (folded faults included).
    """
    found = {}
    for attempt in (tracking or {}).get("attempts") or []:
        traces = list(attempt.get("shots") or [])
        folded = attempt.get("folded_fault")
        if folded:
            traces += list(folded.get("shots") or [])
        for trace in traces:
            found[(int(trace["point_number"]), int(trace["shot_number"]))] = float(
                trace["confidence"]
            )
    return found
