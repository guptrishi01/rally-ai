"""Changes of ends, checked against the serving pattern the rules require.

`players.PlayerTracker` decides a change of ends from what the players
look like, as the frames go by. That is the only evidence it has, and it
is weak: on the real recording one of eleven changes was missed, and
from then on host and guest were swapped for the rest of the match.

Once the points are known there is a second, independent kind of
evidence, and it needs no identity at all - only **which end each point
was served from**, which the tracker reads right 99 times in 100:

* The server changes every game and the players change ends after every
  odd game. So two games running are served from the *same* end exactly
  when the players changed ends between them, and the serving end flips
  exactly when they did not.
* So the points fall into *runs* served from one end, each run two games
  with one change of ends inside it. A run of eight points or more - too
  long to be a turn of serve in a tiebreak - with **no** change of ends
  recorded inside it cannot happen: one was missed. (A set that ends on
  an odd game gives a run of three games with two changes; never one
  with none. The match's last run may be a single game, so it is not
  judged.)
* A change of ends takes time, so the missed one sits in the run's
  longest break.

`review_ends` applies that. It is **corroboration, never the only
evidence**: a change the rules call for is added only when the players'
appearance, logged for that break (`players.SwapCandidate`), also leaned
toward a change - short of the margin a change needs on appearance
alone. When appearance leaned the other way, or was not logged, nothing
is changed and the notes say plainly that a change of ends was probably
missed, where, and that host and guest may be swapped from there on.

It also moves each recorded change into the break between points it
belongs to. The tracker dates a change to when the new arrangement
"began", which can fall a few seconds into the next point, giving that
point's shots to the wrong people.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace

from .config import EndsConfig
from .players import EndSwap, SwapCandidate
from .provenance import Provenance

logger = logging.getLogger(__name__)

SOURCE = "ends-v1"


@dataclass(frozen=True)
class ServedPoint:
    """One serve attempt, as far as changes of ends are concerned.

    Attributes:
        start: Its first hit's time, seconds.
        end: Its last hit's time.
        server_side: The end it was served from, "near" or "far".
        server: Who served it ("A" or "B"); None when unknown.
        fault: Whether it was a fault folded into the next attempt - an
            attempt, not a point, so it does not count toward a game.
    """

    start: float
    end: float
    server_side: str
    server: str | None = None
    fault: bool = False


@dataclass(frozen=True)
class EndsReview:
    """What the review of the changes of ends concluded.

    Attributes:
        swaps: Every change of ends to label the players by, in time
            order - the tracker's, each moved into its break, plus any
            the rules called for and appearance did not contradict.
        candidates: Every arrangement the tracker judged across a break
            long enough for a change of ends (and every one it accepted),
            with its appearance margin - so a reader can see why a change
            was or was not made.
        findings: One entry per thing the rules had to say: a run with
            no change of ends, and what was done about it.
        notes: Sentences for the reviewer; empty when nothing is in
            doubt.
        changed: Whether `swaps` differs from what the tracker recorded
            in a way that relabels anyone.
    """

    swaps: tuple[EndSwap, ...]
    candidates: tuple[dict, ...] = ()
    findings: tuple[dict, ...] = ()
    notes: tuple[str, ...] = ()
    changed: bool = False

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            The swaps, the logged candidates, the findings and the notes.
        """
        return {
            "source": SOURCE,
            "swaps": [swap.to_dict() for swap in self.swaps],
            "candidates": list(self.candidates),
            "findings": list(self.findings),
            "notes": list(self.notes),
        }


def serve_runs(points: Sequence[ServedPoint]) -> list[tuple[int, int]]:
    """Splits the points into runs served from one end.

    A single point served from the other end with the same end on both
    sides of it is a misread (or a ball knocked back taken for a point),
    not a game, and does not break the run.

    Args:
        points: The serve attempts, in time order.

    Returns:
        (first, last) indexes of each run, in order.
    """
    sides = [point.server_side for point in points]
    for i in range(1, len(sides) - 1):
        if sides[i - 1] == sides[i + 1] != sides[i]:
            sides[i] = sides[i - 1]
    runs: list[tuple[int, int]] = []
    for i, side in enumerate(sides):
        if runs and sides[runs[-1][0]] == side:
            runs[-1] = (runs[-1][0], i)
        else:
            runs.append((i, i))
    return runs


def _breaks(points: Sequence[ServedPoint]) -> list[tuple[float, float]]:
    """The silences between consecutive points, as (start, end)."""
    return [(a.end, b.start) for a, b in zip(points, points[1:])]


def snap_swaps(swaps: Sequence[EndSwap], points: Sequence[ServedPoint]) -> tuple[EndSwap, ...]:
    """Moves each change of ends into the break between points it belongs to.

    The players changed ends somewhere between the last time the old
    arrangement was confirmed (`last_settled_pts`) and the moment the
    new one began (`pts`). Of the breaks between points that overlap
    that stretch the longest is where they walked; the change is dated
    to its middle. A change with no such break is left as it was.

    Args:
        swaps: The changes of ends.
        points: The serve attempts, in time order.

    Returns:
        The changes, re-dated where a break was found, in time order.
    """
    moved = []
    for swap in swaps:
        overlapping = [
            (end - start, start, end)
            for start, end in _breaks(points)
            if end >= swap.last_settled_pts and start <= swap.pts
        ]
        if overlapping:
            _, start, end = max(overlapping)
            swap = replace(swap, pts=(start + end) / 2)
        moved.append(swap)
    return tuple(sorted(moved, key=lambda swap: swap.pts))


def review_ends(
    swaps: Sequence[EndSwap],
    candidates: Sequence[SwapCandidate],
    points: Sequence[ServedPoint],
    config: EndsConfig | None = None,
) -> EndsReview:
    """Checks the recorded changes of ends against the serving pattern.

    Args:
        swaps: The changes of ends the player tracker recorded.
        candidates: Every arrangement it judged, with margins; empty for
            checkpoints written before they were logged.
        points: The serve attempts (faults included, play between points
            left out), in time order.
        config: Thresholds; see `EndsConfig`.

    Returns:
        The swaps to use, what was logged, what the rules found, and
        notes for the reviewer.
    """
    config = config or EndsConfig()
    points = sorted(points, key=lambda point: point.start)
    final = list(snap_swaps(swaps, points))
    moved = [round(swap.pts, 3) for swap in final] != [round(swap.pts, 3) for swap in swaps]
    breaks = [gap for gap in _breaks(points) if gap[1] - gap[0] >= config.min_changeover_seconds]
    logged = []
    for candidate in candidates:
        inside = next(
            (
                gap
                for gap in breaks
                if gap[0] <= candidate.judged_pts <= gap[1] + config.candidate_grace_seconds
                and candidate.pts >= gap[0]
            ),
            None,
        )
        if inside is not None or candidate.accepted:
            entry = candidate.to_dict()
            entry["break"] = None if inside is None else [round(v, 2) for v in inside]
            logged.append(entry)
    findings, notes, added = [], [], False
    runs = serve_runs(points)
    for first, last in runs[:-1]:
        inside = points[first : last + 1]
        # Points, not attempts: a fault and its second serve are one point,
        # and one deuce game alone can have eight attempts or more.
        count = sum(1 for point in inside if not point.fault)
        low, high = points[first].start, points[last].end
        if count < config.min_run_points or any(low < swap.pts < high for swap in final):
            continue
        servers = {point.server for point in inside if point.server is not None}
        if len(servers) == 1:
            # One server throughout is one game (however long), not two
            # games served from one end: no change of ends is called for.
            continue
        gaps = [(b.start - a.end, a.end, b.start) for a, b in zip(inside, inside[1:])]
        length, start, end = max(gaps)
        finding = {
            "kind": "run_without_change",
            "run": [round(low, 2), round(high, 2)],
            "points": count,
            "server_side": points[first].server_side,
            "break": [round(start, 2), round(end, 2)],
            "break_seconds": round(length, 1),
        }
        where = (
            f"{count} points running, {low:.0f}-{high:.0f}s, were served from the "
            f"{points[first].server_side} end with no change of ends recorded among them. By the "
            "rules that cannot happen: the server changes every game, so two games running are "
            "served from the same end only when the players changed ends between them."
        )
        margins = [
            entry["margin"]
            for entry in logged
            if entry["break"] == [round(start, 2), round(end, 2)] and not entry["accepted"]
        ]
        if length < config.min_changeover_seconds:
            finding["action"] = "none: no break long enough"
            notes.append(
                f"UNDETERMINED - a change of ends may have been missed: {where} But the longest "
                f"break in that stretch is {length:.0f}s, too short to change ends in, so more "
                "likely a serve's end was misread there. Nothing was changed. What would resolve "
                "it: look at who is at each end around those times."
            )
        elif margins and max(margins) > config.lean_margin:
            margin = max(margins)
            finding["action"] = "change of ends added"
            finding["margin"] = margin
            reason = (
                f"The serving pattern requires a change of ends here ({count} points running "
                f"served from the {points[first].server_side} end), the players were away from "
                f"their ends for the {length:.0f}s break at {start:.0f}-{end:.0f}s, and their "
                f"appearance leaned toward a change (margin {margin:+.2f}, which on its own the "
                "tracker had not taken for one)."
            )
            final.append(
                EndSwap(
                    pts=(start + end) / 2,
                    frame=-1,
                    provenance=Provenance.INFERRED,
                    confidence=float(min(1.0, max(0.05, margin))),
                    reason=reason,
                    last_settled_pts=start,
                )
            )
            added = True
            notes.append(
                f"A change of ends at {start:.0f}-{end:.0f}s was concluded from the rules and the "
                f"players' appearance together, not seen outright: {reason} If it is wrong, host "
                "and guest are swapped from there on - check who is at each end after "
                f"{end:.0f}s."
            )
        else:
            seen = (
                f"their appearance leaned against a change (margin {max(margins):+.2f})"
                if margins
                else "the players' appearance was not recorded for that break (these checkpoints "
                "were tracked before it was logged)"
            )
            finding["action"] = "none: appearance did not support it"
            finding["margin"] = max(margins) if margins else None
            notes.append(
                f"UNDETERMINED - a change of ends was probably missed: {where} It would have been "
                f"in the {length:.0f}s break at {start:.0f}-{end:.0f}s, but {seen}, and the rules "
                "alone are not taken as proof. Nothing was changed: if the players did change "
                f"ends there, host and guest are swapped in everything after {end:.0f}s. What "
                f"would resolve it: look at who is at each end after {end:.0f}s, or track again."
            )
        findings.append(finding)
    final.sort(key=lambda swap: swap.pts)
    logger.info(
        "Ends review: %d change(s) of ends (%d from the tracker), %d finding(s)",
        len(final),
        len(swaps),
        len(findings),
    )
    return EndsReview(tuple(final), tuple(logged), tuple(findings), tuple(notes), moved or added)
