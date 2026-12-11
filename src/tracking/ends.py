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
* But one long deuce game is also eight points or more from one end.
  Who served each point is no help in telling the two apart: it is
  named from the end it was served from and the changes of ends already
  recorded, so a run with none inside always shows one server. Such a
  run is reported, never changed; only a run whose points name two
  servers can have a change added.

`review_ends` applies that. It is **corroboration, never the only
evidence**: a change the rules call for is added only when the players'
appearance, logged for that break (`players.SwapCandidate`), also leaned
toward a change - short of the margin a change needs on appearance
alone. When appearance leaned the other way, or was not logged, nothing
is changed and the notes say plainly that a change of ends was probably
missed, where, and that host and guest may be swapped from there on.

One change is taken on appearance alone, at a lower margin than the
tracker's: the recording's **first** (`first_change`). Until a change
is recorded nobody has been seen at the other end, so "they changed" can
only be scored across ends and starts at a disadvantage; when it still
wins, after a break long enough to change ends and with the tracks not
seen to stay, it is a change. On 2026-08-18 part 2 the tracker missed
exactly that (a tiebreak's change of ends after six points, margin
+0.10), and the serving pattern could not catch it: the rules had read
the far serves after it as near ones, assuming no change.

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


def _snap_breaks(
    swaps: Sequence[EndSwap], points: Sequence[ServedPoint]
) -> list[tuple[float, float] | None]:
    """The break between points each change of ends belongs to, or None.

    The players changed ends somewhere between the last time the old
    arrangement was confirmed (`last_settled_pts`) and the moment the
    new one began (`pts`). Of the breaks between points that overlap
    that stretch the longest is where they walked.

    Args:
        swaps: The changes of ends.
        points: The serve attempts, in time order.

    Returns:
        One (start, end) break per change, in the changes' order; None
        for a change with no break in its stretch.
    """
    found: list[tuple[float, float] | None] = []
    for swap in swaps:
        overlapping = [
            (end - start, start, end)
            for start, end in _breaks(points)
            if end >= swap.last_settled_pts and start <= swap.pts
        ]
        found.append(max(overlapping)[1:] if overlapping else None)
    return found


def _shared_breaks(targets: Sequence[tuple[float, float] | None]) -> set[tuple[float, float]]:
    """The breaks that more than one change of ends was found to belong to."""
    return {gap for gap in targets if gap is not None and targets.count(gap) > 1}


def snap_swaps(swaps: Sequence[EndSwap], points: Sequence[ServedPoint]) -> tuple[EndSwap, ...]:
    """Moves each change of ends into the break between points it belongs to.

    Each change is dated to the middle of its break (`_snap_breaks`). A
    change with no such break is left as it was - and so is every change
    when two or more belong to the **same** break: the tracker then saw
    the players cross and cross back with no point between, and dating
    them all to one instant would record the same change twice, the two
    cancelling each other (who is who follows from how many changes came
    before, so two at one moment are none). Left where the tracker dated
    them, they still cancel for every point outside the break, and a
    point later found between them is named the way the tracker saw it.

    Args:
        swaps: The changes of ends.
        points: The serve attempts, in time order.

    Returns:
        The changes, re-dated where a break of their own was found, in
        time order.
    """
    targets = _snap_breaks(swaps, points)
    shared = _shared_breaks(targets)
    moved = [
        swap if gap is None or gap in shared else replace(swap, pts=(gap[0] + gap[1]) / 2)
        for swap, gap in zip(swaps, targets)
    ]
    return tuple(sorted(moved, key=lambda swap: swap.pts))


def _appearance(
    margins: Sequence[float], candidates: Sequence[SwapCandidate], config: EndsConfig
) -> str:
    """Says what the players' appearance showed across one break.

    Args:
        margins: Appearance margins of the arrangements judged, and not
            accepted, in that break.
        candidates: Every arrangement logged in the run (empty for
            checkpoints written before they were logged).
        config: Supplies `lean_margin`.

    Returns:
        A clause for a reviewer's note.
    """
    if margins and max(margins) > config.lean_margin:
        return f"their appearance leaned toward a change (margin {max(margins):+.2f})"
    if margins and max(margins) > 0:
        return (
            f"their appearance leaned toward a change only faintly (margin {max(margins):+.2f}, "
            f"not over {config.lean_margin:.2f})"
        )
    if margins:
        return f"their appearance leaned against a change (margin {max(margins):+.2f})"
    if candidates:
        return "the tracker judged no arrangement of the players in that break"
    return (
        "the players' appearance was not recorded for that break (these checkpoints were "
        "tracked before it was logged)"
    )


def first_change(
    swaps: Sequence[EndSwap],
    candidates: Sequence[SwapCandidate],
    breaks: Sequence[tuple[float, float]],
    config: EndsConfig,
) -> tuple[EndSwap, dict, str] | None:
    """Finds a first change of ends the tracker judged across ends and let pass.

    Until the tracker records a change of ends, nobody has been seen at
    the other end, so the reading "they changed" is scored against how
    each person looked at the other end and starts at a disadvantage
    (`EndsConfig.first_change_margin`). The first arrangement judged
    that way, before the tracker's first change, whose "changed" reading
    still won - with the tracks not seen to stay, after a break long
    enough to change ends in - is taken for a change of ends, dated to
    the middle of that break. At most one: after it, the tracker's
    stored looks were learned under the old labels.

    Args:
        swaps: The changes of ends the tracker recorded.
        candidates: Every arrangement it judged.
        breaks: The breaks between points long enough to change ends in.
        config: Supplies the margin and the shortest changeover.

    Returns:
        (the change, its finding, a note for the reviewer), or None.
    """
    before = min((swap.pts for swap in swaps), default=float("inf"))
    for candidate in sorted(candidates, key=lambda c: c.pts):
        if candidate.pts >= before:
            return None
        if (
            candidate.accepted
            or candidate.same_end
            or candidate.stayed
            or candidate.away < config.min_changeover_seconds
            or candidate.margin <= config.first_change_margin
        ):
            continue
        gap = next(
            (
                gap
                for gap in breaks
                if gap[0] <= candidate.judged_pts <= gap[1] + config.candidate_grace_seconds
                and candidate.pts >= gap[0]
            ),
            None,
        )
        if gap is None:
            continue
        start, end = gap
        reason = (
            f"Before any change of ends was recorded, the players' appearance after the "
            f"{end - start:.0f}s break at {start:.0f}-{end:.0f}s favoured a change (margin "
            f"{candidate.margin:+.2f}) although it could only compare each of them with how they "
            "had looked at the other end, which handicaps that reading; the tracks did not "
            "show them staying."
        )
        swap = EndSwap(
            pts=(start + end) / 2,
            frame=-1,
            provenance=Provenance.INFERRED,
            confidence=float(min(1.0, max(0.05, candidate.margin))),
            reason=reason,
            last_settled_pts=start,
        )
        finding = {
            "kind": "first_change_across_ends",
            "break": [round(start, 2), round(end, 2)],
            "margin": round(candidate.margin, 3),
            "action": "change of ends added",
        }
        note = (
            f"A change of ends at {start:.0f}-{end:.0f}s was concluded from the players' "
            f"appearance, not seen outright: {reason} The tracker itself needs a margin of "
            "0.15, which a first change judged this way often cannot reach. If it is wrong, host "
            f"and guest are swapped from there on - check who is at each end after {end:.0f}s."
        )
        return swap, finding, note
    return None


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
    targets = _snap_breaks(swaps, points)
    for start, end in sorted(_shared_breaks(targets)):
        times = ", ".join(
            f"{swap.pts:.0f}s"
            for swap, gap in sorted(zip(swaps, targets), key=lambda pair: pair[0].pts)
            if gap == (start, end)
        )
        findings.append(
            {
                "kind": "changes_in_one_break",
                "break": [round(start, 2), round(end, 2)],
                "action": "left where the tracker dated them",
            }
        )
        notes.append(
            f"The tracker recorded more than one change of ends ({times}) in the "
            f"{end - start:.0f}s break at {start:.0f}-{end:.0f}s, with no point found between "
            "them. They were left where it dated them, not moved to the break's middle, where "
            "they would cancel each other. Points outside that break are named the same either "
            "way; any point found between them is named as the tracker saw it. What would "
            f"resolve it: look at who is at each end during {start:.0f}-{end:.0f}s."
        )
    found = first_change(swaps, candidates, breaks, config)
    if found is not None:
        final.append(found[0])
        findings.append(found[1])
        notes.append(found[2])
        added = True
    runs = serve_runs(points)
    for first, last in runs[:-1]:
        inside = points[first : last + 1]
        # Points, not attempts: a fault and its second serve are one point,
        # and one deuce game alone can have eight attempts or more.
        count = sum(1 for point in inside if not point.fault)
        low, high = points[first].start, points[last].end
        if count < config.min_run_points or any(low < swap.pts < high for swap in final):
            continue
        # Who served is named from the end and the changes of ends recorded,
        # so a run with no change inside it always shows one server: that
        # cannot tell one long deuce game from two games with a missed
        # change, and is never taken as proof of either.
        servers = {point.server for point in inside if point.server is not None}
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
        elif len(servers) == 1:
            # The appearance lean is reported, but a change is never added
            # here: the run may be one long game, which needs no change.
            finding["action"] = "none: may be one long game"
            finding["margin"] = max(margins) if margins else None
            notes.append(
                f"UNDETERMINED - a change of ends may have been missed: {count} points running, "
                f"{low:.0f}-{high:.0f}s, were served from the {points[first].server_side} end "
                "with no change of ends recorded among them. That is either one long deuce game "
                "or two games with a change of ends missed between them. Who served each point "
                "is named from the end it was served from and the changes already recorded, so "
                "it cannot tell the two apart; nothing was changed. If it was two games, the "
                f"change was most likely in the {length:.0f}s break at {start:.0f}-{end:.0f}s "
                f"({_appearance(margins, candidates, config)}), and host and guest are swapped "
                f"in everything after {end:.0f}s. What would resolve it: look at who serves "
                f"before and after {start:.0f}-{end:.0f}s."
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
            seen = _appearance(margins, candidates, config)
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
