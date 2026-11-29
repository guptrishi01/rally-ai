"""Scoring the tracker against the human-labelled benchmark (`tracking.benchmark`).

Every number comes with its denominator (`evaluate.Ratio`), and a measure
with nothing to measure reads n/a. Labels marked uncertain are left out of
every score and counted, so a reader knows how many were set aside.

What is measured:

* **Ball localisation** - on frames a person labelled: the pixel error
  where both the person and the tracker placed the ball (median / P90,
  overall, by image half and by how the tracker had it), how often the
  tracker had a ball the person saw (detection), and how often it had one
  where the person said there was none (false ball).
* **Events** - hits, bounces and net contacts in *complete* windows only
  (a person confirmed every event there), matched one-to-one nearest
  first within `round(tolerance x fps)` frames. Hits and bounces are
  matched together, as the public tennis bounce/hit benchmark does: a
  tracker bounce on a labelled hit is a *confusion* - a false bounce and a
  missed hit - and is counted as such. Precision, recall and F1 per kind,
  and the timing error of matched events.
* **Hitter, stroke, result** - on matched hits: accuracy over the hits
  the tracker gave an answer for, and its abstain rate ("Unclear", or no
  hitter). Corrections made in review are scored **apart**: a reviewer
  corrects what they saw was wrong, so those numbers are biased low and
  never mixed with the sampled ones.
* **Points** - the labelled points through `evaluate.compare_footage`
  (found / missed / split, false points, server, side, attempts, winner
  in its three tiers), plus how far the tracker's point boundaries are
  from the labelled ones.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from .benchmark import TrackerView
from .evaluate import Distribution, Ratio, compare_footage, stroke_family

_JOINT = ("hit", "bounce")


def _frame(pts: float, fps: float) -> int:
    """A moment as a frame count, for frame-tolerance matching."""
    return int(round(float(pts) * fps))


def match_events(
    labels: Sequence[Mapping], tracker: Sequence[Mapping], tolerance_frames: int, fps: float
) -> list[tuple[int, int]]:
    """Pairs labelled and tracker events, nearest first, one-to-one, ignoring kind.

    Args:
        labels: Labelled events (`pts`).
        tracker: Tracker events (`pts`).
        tolerance_frames: Largest frame difference a pair may have.
        fps: Frames per second.

    Returns:
        (label index, tracker index) pairs.
    """
    candidates = []
    for i, label in enumerate(labels):
        for j, event in enumerate(tracker):
            gap = abs(_frame(label["pts"], fps) - _frame(event["pts"], fps))
            if gap <= tolerance_frames:
                candidates.append((gap, i, j))
    used_l, used_t, pairs = set(), set(), []
    for _, i, j in sorted(candidates):
        if i not in used_l and j not in used_t:
            used_l.add(i)
            used_t.add(j)
            pairs.append((i, j))
    return sorted(pairs)


@dataclass(frozen=True)
class EventScore:
    """Detection of one event kind.

    Attributes:
        kind: "hit", "bounce" or "net".
        true_positives: Labelled events matched by a tracker event of the
            same kind.
        false_positives: Tracker events of this kind with no labelled
            event of this kind (confusions included).
        false_negatives: Labelled events of this kind with no tracker
            event of this kind (confusions included).
        timing_ms: Timing error of the true positives, milliseconds.
        available: False when the tracker's events of this kind could not
            be read (no checkpoints), so nothing is claimed.
    """

    kind: str
    true_positives: int
    false_positives: int
    false_negatives: int
    timing_ms: Distribution
    available: bool = True

    @property
    def precision(self) -> Ratio:
        """Tracker events of this kind that were real."""
        return Ratio(self.true_positives, self.true_positives + self.false_positives)

    @property
    def recall(self) -> Ratio:
        """Labelled events of this kind the tracker found."""
        return Ratio(self.true_positives, self.true_positives + self.false_negatives)

    @property
    def f1(self) -> float | None:
        """Harmonic mean of precision and recall; None when undefined."""
        denominator = 2 * self.true_positives + self.false_positives + self.false_negatives
        return None if not denominator else 2 * self.true_positives / denominator

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Counts, precision, recall, F1 and timing.
        """
        return {
            "kind": self.kind,
            "available": self.available,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "precision": self.precision.to_dict(),
            "recall": self.recall.to_dict(),
            "f1": self.f1,
            "timing_ms": self.timing_ms.to_dict(),
        }


@dataclass(frozen=True)
class AttributeScore:
    """How often the tracker's answer for one attribute of a shot was right.

    Attributes:
        name: "hitter", "stroke" or "result".
        correct: Answers that matched the label.
        answered: Shots with a labelled value where the tracker answered.
        abstained: Shots with a labelled value where it did not.
        confusion: "tracker->label" counts.
    """

    name: str
    correct: int
    answered: int
    abstained: int
    confusion: dict = field(default_factory=dict)

    @property
    def accuracy(self) -> Ratio:
        """Right answers over answers given."""
        return Ratio(self.correct, self.answered)

    @property
    def abstain_rate(self) -> Ratio:
        """Shots it gave no answer for, over shots with a labelled value."""
        return Ratio(self.abstained, self.answered + self.abstained)

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Accuracy, abstain rate and confusion counts.
        """
        return {
            "name": self.name,
            "accuracy": self.accuracy.to_dict(),
            "abstain_rate": self.abstain_rate.to_dict(),
            "confusion": dict(self.confusion),
        }


def _attributes(pairs: Sequence[tuple[Mapping, Mapping]], view: TrackerView) -> dict:
    """Scores hitter, stroke and result over (label, tracker hit) pairs."""
    tallies = {name: [0, 0, 0, Counter()] for name in ("hitter", "stroke", "result")}
    for label, event in pairs:
        readings = {
            "hitter": (label.get("hitter"), event.get("hitter")),
            "stroke": (stroke_family(label.get("stroke")), stroke_family(event.get("stroke"))),
            "result": (label.get("result"), event.get("result")),
        }
        for name, (truth, said) in readings.items():
            if truth is None:
                continue
            tally = tallies[name]
            if said is None:
                tally[2] += 1
                continue
            tally[1] += 1
            tally[0] += said == truth
            tally[3][f"{said}->{truth}"] += 1
    return {
        name: AttributeScore(name, t[0], t[1], t[2], dict(sorted(t[3].items())))
        for name, t in tallies.items()
    }


def _tracker_events(view: TrackerView, low: float, high: float) -> list[dict]:
    """The tracker's hits, bounces and nets in a window, as event dicts."""
    events = []
    for row in view.rows:
        if row.video_time is not None and low <= row.video_time <= high:
            result = (row.result or "").lower() or None
            events.append(
                {
                    "kind": "hit",
                    "pts": float(row.video_time),
                    "hitter": view.side_of(row.player),
                    "stroke": row.stroke,
                    "result": result if result in ("in", "out", "net") else None,
                }
            )
    for kind, found in (("bounce", view.bounces), ("net", view.nets)):
        for event in found or []:
            if low <= event["pts"] <= high:
                events.append({"kind": kind, "pts": float(event["pts"])})
    return sorted(events, key=lambda e: e["pts"])


@dataclass(frozen=True)
class BenchmarkReport:
    """The tracker scored against one match's benchmark labels.

    Attributes:
        match: The match key.
        split: Its split.
        tolerance_frames: Event matching tolerance, frames.
        tolerance_s: The same in seconds, as configured.
        ball: Ball-localisation measures.
        events: One `EventScore` per kind.
        confusions: "tracker->label" counts between hit and bounce.
        attributes: Hitter / stroke / result on sampled matched hits.
        correction_attributes: The same on review corrections (biased).
        rejected: Tracker hits a person said were no event or a bounce.
        points: `evaluate.FootageComparison.to_dict()`, or None.
        boundaries: Start / end error of found points, seconds.
        set_aside: Labels left out as uncertain, per kind.
        notes: Plain caveats.
    """

    match: str
    split: str
    tolerance_frames: int
    tolerance_s: float
    ball: dict
    events: dict
    confusions: dict
    attributes: dict
    correction_attributes: dict
    rejected: dict
    points: dict | None
    boundaries: dict
    set_aside: dict
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            Every field.
        """

        def plain(value):
            """Nested Ratio / Distribution / score objects as dicts."""
            if hasattr(value, "to_dict"):
                return value.to_dict()
            if isinstance(value, dict):
                return {k: plain(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [plain(v) for v in value]
            return value

        return {name: plain(getattr(self, name)) for name in self.__dataclass_fields__}

    def lines(self) -> list[str]:
        """The report as lines for a person.

        Returns:
            One line per measure, each with its denominator.
        """
        ball = self.ball
        out = [
            f"Against the human benchmark for {self.match} ({self.split} split) - labels made "
            "by looking at the video, prefilled from the tracker:",
            "  Ball",
            f"    seen by person, tracker had a ball  {ball['detected']}",
            f"    person saw none, tracker had one    {ball['false_ball']}",
            f"    error px, all                       {ball['error_px']['all']}",
        ]
        for name in ("near", "far", "unknown"):
            if ball["error_px"]["by_end"].get(name) is not None:
                out.append(f"    error px, {name:<26}{ball['error_px']['by_end'][name]}")
        for name, dist in ball["error_px"]["by_tracker"].items():
            out.append(f"    error px, tracker {name:<18}{dist}")
        out.append(f"    within {ball['within_px']} px                     {ball['within']}")
        out.append(
            f"  Events in {self.events['windows']} complete window(s), matched within "
            f"{self.tolerance_frames} frame(s) ({self.tolerance_s:.2f} s)"
        )
        for kind in ("hit", "bounce", "net"):
            score = self.events[kind]
            if not score.available:
                out.append(f"    {kind:<7} n/a - the tracker's {kind}s could not be read")
                continue
            f1 = "n/a" if score.f1 is None else f"{score.f1:.2f}"
            out.append(
                f"    {kind:<7} precision {score.precision}  recall {score.recall}  F1 {f1}  "
                f"timing ms {score.timing_ms}"
            )
        if self.confusions:
            shown = ", ".join(f"{k} {v}" for k, v in sorted(self.confusions.items()))
            out.append(f"    hit/bounce confusions  {shown}")
        out.append("  Shots (matched hits in complete windows)")
        for name, score in self.attributes.items():
            out.append(f"    {name:<7} accuracy {score.accuracy}  abstained {score.abstain_rate}")
        if any(s.answered + s.abstained for s in self.correction_attributes.values()):
            out.append("  Shots a reviewer corrected (biased low: only shots seen to be wrong)")
            for name, score in self.correction_attributes.items():
                out.append(
                    f"    {name:<7} accuracy {score.accuracy}  abstained {score.abstain_rate}"
                )
        out.append(
            f"  Tracker hits rejected by a person: {self.rejected['none']} no event, "
            f"{self.rejected['bounce']} a bounce, {self.rejected['other']} other"
        )
        if self.points is not None:
            p = self.points
            out.extend(
                [
                    "  Points",
                    f"    real points found as one   {Ratio(**_hits(p['points_found']))}",
                    f"    missed                     {Ratio(**_hits(p['points_missed']))}",
                    f"    split                      {Ratio(**_hits(p['points_split']))}",
                    f"    non-points left out        {Ratio(**_hits(p['non_points_clean']))}",
                    f"    server                     {Ratio(**_hits(p['server']))}",
                    f"    serving side               {Ratio(**_hits(p['side']))}",
                    f"    serve attempts             {Ratio(**_hits(p['attempts']))}",
                    f"    winner (called)            {Ratio(**_hits(p['host_won']))}",
                    f"    winner (suggestion only)   {Ratio(**_hits(p['suggested']))}",
                    f"    winner (none given)        {p['unknown_winner']} point(s)",
                    f"    start error s              {self.boundaries['start']}",
                    f"    end error s                {self.boundaries['end']}",
                ]
            )
        if any(self.set_aside.values()):
            shown = ", ".join(f"{k} {v}" for k, v in self.set_aside.items() if v)
            out.append(f"  Set aside as uncertain: {shown}")
        out.extend(f"Note: {note}" for note in self.notes)
        return out


def _hits(ratio: Mapping) -> dict:
    """A Ratio's dict back to constructor arguments."""
    return {"hits": ratio["hits"], "total": ratio["total"]}


def _score_ball(data: Mapping, view: TrackerView, within_px: float) -> dict:
    """The ball-localisation section."""
    errors, by_end, by_tracker = [], {}, {}
    seen = detected = none_said = false_ball = not_covered = close = 0
    for label in data["ball"]:
        if label.get("uncertain"):
            continue
        tracker = view.ball.at(label.get("frame"), label["pts"]) if view.ball else None
        if tracker is None:
            not_covered += 1
            continue
        has = tracker["state"] != "none"
        if label["visibility"] == "visible":
            seen += 1
            if not has:
                continue
            detected += 1
            error = ((tracker["x"] - label["x"]) ** 2 + (tracker["y"] - label["y"]) ** 2) ** 0.5
            errors.append(error)
            close += error <= within_px
            by_end.setdefault(label.get("end") or "unknown", []).append(error)
            by_tracker.setdefault(tracker["state"], []).append(error)
        else:
            none_said += 1
            false_ball += has
    return {
        "labelled": seen + none_said,
        "not_covered": not_covered,
        "detected": Ratio(detected, seen),
        "false_ball": Ratio(false_ball, none_said),
        "within_px": within_px,
        "within": Ratio(close, detected),
        "error_px": {
            "all": Distribution.of(errors),
            "by_end": {k: Distribution.of(v) for k, v in sorted(by_end.items())},
            "by_tracker": {k: Distribution.of(v) for k, v in sorted(by_tracker.items())},
        },
    }


def score(
    data: Mapping,
    view: TrackerView,
    *,
    tolerance_s: float = 0.15,
    within_px: float = 10.0,
) -> BenchmarkReport:
    """Scores the tracker against a match's benchmark labels.

    Args:
        data: The label file (`benchmark.load_labels`).
        view: The tracker's output for the same match
            (`benchmark.tracker_view`) - its own rows, never corrected ones.
        tolerance_s: Event matching tolerance; frames = round(tolerance x
            fps), 0.15 s being the public bounce/hit benchmark's rule.
        within_px: The "close enough" ball distance reported as a ratio.

    Returns:
        The report.
    """
    fps = view.fps
    tolerance_frames = int(round(tolerance_s * fps))
    samples = {s["id"]: s for s in data["samples"]}
    set_aside = Counter()
    for kind in ("ball", "events", "points"):
        set_aside[kind] = sum(bool(label.get("uncertain")) for label in data[kind])

    ball = _score_ball(data, view, within_px)

    counts = {kind: Counter() for kind in ("hit", "bounce", "net")}
    timing = {kind: [] for kind in counts}
    confusions = Counter()
    sampled_pairs = []
    complete = [w["sample"] for w in data["windows"] if w.get("complete")]
    for sample_id in complete:
        sample = samples[sample_id]
        low, high = float(sample["start"]), float(sample["end"])
        labels = [e for e in data["events"] if e.get("sample") == sample_id and e.get("real", True)]
        ours = _tracker_events(view, low, high)
        for group in (_JOINT, ("net",)):
            group_labels = [e for e in labels if e["kind"] in group]
            group_ours = [e for e in ours if e["kind"] in group]
            pairs = match_events(group_labels, group_ours, tolerance_frames, fps)
            matched_l = {i for i, _ in pairs}
            matched_t = {j for _, j in pairs}
            for i, j in pairs:
                label, event = group_labels[i], group_ours[j]
                if label.get("uncertain"):
                    continue  # an excluded label: neither found nor missed, its match ignored
                if label["kind"] == event["kind"]:
                    counts[label["kind"]]["tp"] += 1
                    timing[label["kind"]].append(abs(label["pts"] - event["pts"]) * 1000)
                    if label["kind"] == "hit":
                        sampled_pairs.append((label, event))
                else:
                    counts[event["kind"]]["fp"] += 1
                    counts[label["kind"]]["fn"] += 1
                    confusions[f"{event['kind']}->{label['kind']}"] += 1
            for i, label in enumerate(group_labels):
                if i not in matched_l and not label.get("uncertain"):
                    counts[label["kind"]]["fn"] += 1
            for j, event in enumerate(group_ours):
                if j not in matched_t:
                    counts[event["kind"]]["fp"] += 1
    available = {"hit": True, "bounce": view.bounces is not None, "net": view.nets is not None}
    events = {
        kind: EventScore(
            kind,
            counts[kind]["tp"],
            counts[kind]["fp"],
            counts[kind]["fn"],
            Distribution.of(timing[kind]),
            available[kind],
        )
        for kind in counts
    }
    events["windows"] = len(complete)

    correction_pairs = []
    rejected = Counter({"none": 0, "bounce": 0, "other": 0})
    for label in data["events"]:
        if label.get("uncertain"):
            continue
        if not label.get("real", True):
            if label["kind"] == "hit":
                really = label.get("really")
                rejected[really if really in ("none", "bounce") else "other"] += 1
            continue
        if label.get("source") == "correction" and label.get("prefill"):
            correction_pairs.append((label, label["prefill"]))

    points = None
    boundaries = {"start": Distribution.of([]), "end": Distribution.of([])}
    notes = []
    if data["points"]:
        from .benchmark import to_footage_labels

        footage = to_footage_labels(data)
        footage["points"] = [p for p in footage["points"] if not p.get("uncertain")]
        comparison = compare_footage(
            footage,
            view.rows,
            view.host,
            view.swaps,
            window=view.range,
            calls=view.calls or None,
        )
        points = comparison.to_dict()
        starts, ends = [], []
        for row in comparison.rows:
            if row.get("real", True) and "tracker" in row and len(row["tracker"]) == 1:
                starts.append(abs(row["tracker"][0]["start"] - float(row["start"])))
                ends.append(abs(row["tracker"][0]["end"] - float(row["end"])))
        boundaries = {"start": Distribution.of(starts), "end": Distribution.of(ends)}
        notes.extend(comparison.notes)
    if not complete:
        notes.append("No complete window yet: event detection is not measured.")
    if ball["not_covered"]:
        notes.append(
            f"{ball['not_covered']} ball label(s) fall on frames the tracker's ball track does "
            "not cover (no checkpoints, or outside the tracked range); left out."
        )
    if correction_pairs:
        notes.append(
            "Correction labels come from shots a reviewer chose to fix, so their accuracy is "
            "biased low and is reported apart from the sampled windows."
        )
    return BenchmarkReport(
        match=data["match"]["key"],
        split=data["split"],
        tolerance_frames=tolerance_frames,
        tolerance_s=tolerance_s,
        ball=ball,
        events=events,
        confusions=dict(confusions),
        attributes=_attributes(sampled_pairs, view),
        correction_attributes=_attributes(correction_pairs, view),
        rejected=dict(rejected),
        points=points,
        boundaries=boundaries,
        set_aside=dict(set_aside),
        notes=tuple(notes),
    )
