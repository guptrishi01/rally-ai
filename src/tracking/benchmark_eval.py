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
* **Events by court end** (`events_by_end`) - the same matching, its
  true positives, false positives and misses split near / far (unknown
  when neither the label nor the tracker says which), with timing median
  / P90 per end and labels set aside as uncertain per end. Each precision,
  recall and F1 carries a 95% **cluster-bootstrap** interval: the complete
  windows, not the events, are resampled, because neighbouring frames and
  shots of one rally are not independent. A statistic with events in fewer
  than `BootstrapConfig.min_windows` windows gets no interval, with a note.
* **Event timing, tolerance mAP** (`timing_map`) - beside the one-to-one
  matching, SoccerNet-style average precision per class (hit, bounce) at
  several tolerances (default 1, 2, 4 and 8 frames), ranked by the
  tracker's confidence, and its mean over tolerances; split near / far
  where the labels (or the hitter's end) say which.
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

import numpy as np

from .benchmark import TrackerView, end_of, is_hidden
from .evaluate import Distribution, Ratio, compare_footage, stroke_family

_JOINT = ("hit", "bounce")
MAP_TOLERANCES_FRAMES = (1, 2, 4, 8)
MAP_CLASSES = ("hit", "bounce")
EVENT_KINDS = ("hit", "bounce", "net")
ENDS = ("near", "far", "unknown")
_STATISTICS = ("precision", "recall", "f1")


@dataclass(frozen=True)
class BootstrapConfig:
    """How the per-end event intervals are resampled.

    Attributes:
        resamples: Bootstrap resamples of the complete windows.
        seed: Seed of the resampling, so a report can be reproduced.
        level: Coverage of the percentile interval (0.95 = 95%).
        min_windows: Fewest windows holding a statistic's events that an
            interval is given for; with fewer, resampling them says little
            and none is claimed.
    """

    resamples: int = 2000
    seed: int = 0
    level: float = 0.95
    min_windows: int = 3

    def __post_init__(self) -> None:
        """Checks the settings.

        Raises:
            ValueError: For fewer than one resample, a level outside (0, 1)
                or fewer than two windows as the minimum.
        """
        if self.resamples < 1:
            raise ValueError("The bootstrap needs at least one resample.")
        if not 0 < self.level < 1:
            raise ValueError("The bootstrap's interval level must be between 0 and 1.")
        if self.min_windows < 2:
            raise ValueError("A bootstrap interval needs at least two windows to resample.")


def _ratio_values(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """A ratio per resample, NaN where its denominator is 0 (undefined)."""
    out = np.full(numerator.shape, np.nan)
    defined = denominator > 0
    out[defined] = numerator[defined] / denominator[defined]
    return out


def _informative_windows(table: np.ndarray) -> dict[str, int]:
    """How many windows can move each statistic: those holding its terms.

    A window with no tracker event says nothing about precision, one with
    no labelled event nothing about recall, and an empty one nothing about
    F1; resampling such windows only changes how often the others are
    drawn, so they are not counted towards an interval's windows.
    """
    tp, fp, fn = table[:, 0], table[:, 1], table[:, 2]
    return {
        "precision": int(((tp + fp) > 0).sum()),
        "recall": int(((tp + fn) > 0).sum()),
        "f1": int(((tp + fp + fn) > 0).sum()),
    }


def cluster_bootstrap(
    counts: Sequence[tuple[int, int, int]],
    config: BootstrapConfig = BootstrapConfig(),
) -> tuple[dict | None, str | None]:
    """Cluster-bootstrap intervals of precision, recall and F1 (95% by default).

    Each cluster is one complete labelled window, given as its (true
    positives, false positives, false negatives). Windows are drawn with
    replacement, their counts summed, and the statistic recomputed; the
    interval is the percentile interval, at `config.level`, of the
    resamples where the statistic is defined (a resample with no tracker
    event has no precision, for instance).

    A statistic gets an interval only when at least `config.min_windows`
    windows hold its terms (`_informative_windows`): one window with
    events among several empty ones would otherwise give a zero-width
    interval that claims a certainty the labels do not have.

    Args:
        counts: (tp, fp, fn) per window, in a fixed order.
        config: Resampling settings.

    Returns:
        (intervals, note). `intervals` maps "precision", "recall" and
        "f1" to `{"low", "high", "level", "resamples", "of", "windows",
        "complete_windows"}` (`resamples` defined out of `of` drawn;
        `windows` the windows holding the statistic's terms, out of
        `complete_windows`), or to None when it has no interval. It is
        None altogether when no statistic has one. `note` says plainly
        why each missing interval is missing, or is None.
    """
    windows = len(counts)
    table = np.asarray(counts, dtype=float).reshape(windows, 3)
    informative = _informative_windows(table)
    level = f"{config.level:.0%}"
    reasons = [
        f"{name} has events in {informative[name]} of {windows} complete window(s)"
        for name in _STATISTICS
        if informative[name] < config.min_windows
    ]
    note = (
        (
            f"no {level} interval for " + "; ".join(reasons) + f" - it needs events in at "
            f"least {config.min_windows} windows, because windows, not events, are resampled"
        )
        if reasons
        else None
    )
    if len(reasons) == len(_STATISTICS):
        return None, note + "."
    rng = np.random.default_rng(config.seed)
    draws = rng.integers(0, windows, size=(config.resamples, windows))
    tp, fp, fn = (table[draws, k].sum(axis=1) for k in range(3))
    values = {
        "precision": _ratio_values(tp, tp + fp),
        "recall": _ratio_values(tp, tp + fn),
        "f1": _ratio_values(2 * tp, 2 * tp + fp + fn),
    }
    tail = (1.0 - config.level) / 2 * 100
    intervals: dict = {}
    undefined = []
    for name in _STATISTICS:
        defined = values[name][~np.isnan(values[name])]
        if informative[name] < config.min_windows:
            intervals[name] = None
            continue
        if not len(defined):
            intervals[name] = None
            undefined.append(name)
            continue
        low, high = np.percentile(defined, [tail, 100 - tail])
        intervals[name] = {
            "low": round(float(low), 4),
            "high": round(float(high), 4),
            "level": config.level,
            "resamples": int(len(defined)),
            "of": config.resamples,
            "windows": informative[name],
            "complete_windows": windows,
        }
    if undefined:
        missing = f"no {level} interval for " + ", ".join(undefined) + ": no resample defined it"
        note = missing if note is None else f"{note}; {missing}"
    return intervals, None if note is None else note + "."


def _interval_text(interval: Mapping | None) -> str:
    """An interval for a person, with how many resamples and windows made it.

    E.g. " [95% CI 0.40-0.90; 1385/2000 resamples, 3 windows]".
    """
    if interval is None:
        return ""
    return (
        f" [{interval['level']:.0%} CI {interval['low']:.2f}-{interval['high']:.2f};"
        f" {interval['resamples']}/{interval['of']} resamples, {interval['windows']} windows]"
    )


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


def average_precision(
    labels: Sequence[float],
    predictions: Sequence[tuple[float, float]],
    tolerance_frames: int,
    fps: float,
) -> float | None:
    """Average precision of event spotting at one frame tolerance.

    Predictions are taken in falling confidence (ties: earlier first); each
    takes the nearest labelled event within the tolerance not yet taken (a
    true positive) or is a false positive. AP is the area under the
    precision-recall curve with precision made non-increasing (all-point
    interpolation), computed per tolerance as SoccerNet's action spotting
    does.

    Args:
        labels: Labelled moments (PTS seconds).
        predictions: (moment, confidence) pairs.
        tolerance_frames: Largest frame difference a match may have.
        fps: Frames per second.

    Returns:
        AP in [0, 1]; None when there is no labelled event (undefined).
    """
    if not labels:
        return None
    truth = sorted(_frame(t, fps) for t in labels)
    taken = [False] * len(truth)
    hits = []
    for moment, _ in sorted(predictions, key=lambda p: (-float(p[1]), float(p[0]))):
        at = _frame(moment, fps)
        best = None
        for k, frame in enumerate(truth):
            gap = abs(frame - at)
            if not taken[k] and gap <= tolerance_frames and (best is None or gap < best[0]):
                best = (gap, k)
        if best is not None:
            taken[best[1]] = True
        hits.append(best is not None)
    tp = 0
    precision, recall = [], []
    for n, hit in enumerate(hits, start=1):
        tp += hit
        precision.append(tp / n)
        recall.append(tp / len(truth))
    for k in range(len(precision) - 2, -1, -1):
        precision[k] = max(precision[k], precision[k + 1])
    area, last = 0.0, 0.0
    for p, r in zip(precision, recall, strict=True):
        area += p * (r - last)
        last = r
    return area


def tolerance_map(
    labels: Sequence[Mapping],
    predictions: Sequence[Mapping],
    fps: float,
    *,
    tolerances_frames: Sequence[int] = MAP_TOLERANCES_FRAMES,
    classes: Sequence[str] = MAP_CLASSES,
) -> dict:
    """Tolerance mAP per class, and split by court end, for event spotting.

    Args:
        labels: Labelled events `{"kind", "pts", "end"?}` (`end` "near" /
            "far" when known).
        predictions: Tracker events `{"kind", "pts", "confidence"?,
            "end"?}`; a missing confidence ranks as 1.0.
        fps: Frames per second (tolerances are frames of this video).
        tolerances_frames: The tolerances.
        classes: Event kinds scored.

    Returns:
        `{"fps", "tolerances_frames", "tolerances_s", "classes": {kind:
        {"labels", "predictions", "ap": {tolerance: AP}, "map", "by_end":
        {end: same}}}, "map"}`. A class's `map` is its mean AP over the
        tolerances; the top-level `map` the mean over classes with labels.
        For an end, labels of that end are scored against predictions of
        that end or of no stated end (an unplaced prediction can only
        count against).
    """

    def scored(kind_labels: Sequence[Mapping], kind_preds: Sequence[Mapping]) -> dict:
        moments = [float(e["pts"]) for e in kind_labels]
        ranked = [
            (float(e["pts"]), 1.0 if e.get("confidence") is None else float(e["confidence"]))
            for e in kind_preds
        ]
        ap = {str(t): average_precision(moments, ranked, int(t), fps) for t in tolerances_frames}
        known = [v for v in ap.values() if v is not None]
        return {
            "labels": len(moments),
            "predictions": len(ranked),
            "ap": ap,
            "map": sum(known) / len(known) if known else None,
        }

    out = {
        "fps": fps,
        "tolerances_frames": [int(t) for t in tolerances_frames],
        "tolerances_s": [round(int(t) / fps, 4) if fps else None for t in tolerances_frames],
        "classes": {},
    }
    for kind in classes:
        kind_labels = [e for e in labels if e.get("kind") == kind]
        kind_preds = [e for e in predictions if e.get("kind") == kind]
        entry = scored(kind_labels, kind_preds)
        entry["by_end"] = {}
        for end in ("near", "far"):
            end_labels = [e for e in kind_labels if e.get("end") == end]
            if end_labels:
                entry["by_end"][end] = scored(
                    end_labels, [e for e in kind_preds if e.get("end") in (None, end)]
                )
        out["classes"][kind] = entry
    known = [c["map"] for c in out["classes"].values() if c["map"] is not None]
    out["map"] = sum(known) / len(known) if known else None
    return out


def _map_text(value: float | None) -> str:
    """An AP or mAP for a person."""
    return "n/a" if value is None else f"{value:.2f}"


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
class EndEventScore:
    """Detection of one event kind at one court end, with its intervals.

    A matched pair takes the label's end (the tracker's when the label's
    is unknown), a miss the label's, and a false event the tracker's.

    Attributes:
        end: "near", "far" or "unknown".
        score: Counts, precision, recall, F1 and timing at this end.
        windows: Complete windows the counts come from.
        set_aside: Labels of this kind at this end in those windows left
            out as uncertain - neither found nor missed.
        ci95: `cluster_bootstrap` intervals, or None. Named for the
            default level; each interval records its own `level`.
        note: Why an interval is missing, when one is.
    """

    end: str
    score: EventScore
    windows: int
    set_aside: int = 0
    ci95: dict | None = None
    note: str | None = None

    def to_dict(self) -> dict:
        """Serialises to plain JSON-ready types.

        Returns:
            The score's own fields plus end, windows, set_aside, ci95 and
            note.
        """
        return {
            **self.score.to_dict(),
            "end": self.end,
            "windows": self.windows,
            "set_aside": self.set_aside,
            "ci95": self.ci95,
            "note": self.note,
        }

    def line(self) -> str:
        """The end's scores as one line, every figure with its denominator.

        Returns:
            The line.
        """
        score, ci = self.score, self.ci95 or {}
        f1 = "n/a" if score.f1 is None else f"{score.f1:.2f}"
        shown = (
            f"      {self.end:<8} precision {score.precision}{_interval_text(ci.get('precision'))}"
            f"  recall {score.recall}{_interval_text(ci.get('recall'))}"
            f"  F1 {f1}{_interval_text(ci.get('f1'))}  timing ms {score.timing_ms}"
            f"  complete windows {self.windows}"
        )
        if self.set_aside:
            shown += f"  set aside {self.set_aside}"
        if self.note:
            shown += f"  ({self.note})"
        return shown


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
                    "end": row.hit_side if row.hit_side in ("near", "far") else None,
                }
            )
    for kind, found in (("bounce", view.bounces), ("net", view.nets)):
        for event in found or []:
            if low <= event["pts"] <= high:
                half = event.get("half")
                events.append(
                    {
                        "kind": kind,
                        "pts": float(event["pts"]),
                        "confidence": event.get("confidence"),
                        "end": half if half in ("near", "far") else None,
                    }
                )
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
        timing_map: `tolerance_map` over the complete windows' hits and
            bounces (empty when there are no complete windows).
        events_by_end: `{kind: {end: EndEventScore}}` over the complete
            windows; an end appears when it has a count or a set-aside
            label (empty when there are no complete windows).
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
    timing_map: dict = field(default_factory=dict)
    events_by_end: dict = field(default_factory=dict)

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
            f"    hidden (there, not seen), not scored {ball['hidden']} "
            f"(tracker had a ball on {ball['hidden_tracker_ball']})",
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
        for kind, entry in ((self.timing_map or {}).get("classes") or {}).items():
            if not entry["labels"]:
                continue
            aps = ", ".join(f"{t}f {_map_text(v)}" for t, v in entry["ap"].items())
            ends = "".join(f"; {end} {_map_text(e['map'])}" for end, e in entry["by_end"].items())
            out.append(
                f"    {kind:<7} tolerance AP {aps}; mAP {_map_text(entry['map'])} "
                f"({entry['labels']} labelled){ends}"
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
            out.extend(e.line() for e in (self.events_by_end.get(kind) or {}).values())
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


def _label_end(label: Mapping, view: TrackerView) -> str | None:
    """The court end of a labelled event: its own, else (a hit) its hitter's."""
    end = label.get("end")
    if end is None and label.get("kind") == "hit":
        end = end_of(view, label.get("hitter"), float(label["pts"]))
    return end if end in ("near", "far") else None


def _by_end(
    per_window: Sequence[Counter],
    timing: Mapping[tuple[str, str], list[float]],
    set_aside: Counter,
    available: Mapping[str, bool],
    config: BootstrapConfig,
) -> dict:
    """Per kind and end: the scores and their cluster-bootstrap intervals."""
    out = {}
    for kind in EVENT_KINDS:
        ends = {}
        for end in ENDS:
            rows = [
                tuple(window[(kind, end, what)] for what in ("tp", "fp", "fn"))
                for window in per_window
            ]
            tp, fp, fn = (sum(row[k] for row in rows) for k in range(3))
            aside = set_aside[(kind, end)]
            if not (tp or fp or fn or aside):
                continue
            ci95, note = cluster_bootstrap(rows, config)
            ends[end] = EndEventScore(
                end=end,
                score=EventScore(
                    kind, tp, fp, fn, Distribution.of(timing[(kind, end)]), available[kind]
                ),
                windows=len(per_window),
                set_aside=aside,
                ci95=ci95,
                note=note,
            )
        out[kind] = ends
    return out


def _hits(ratio: Mapping) -> dict:
    """A Ratio's dict back to constructor arguments."""
    return {"hits": ratio["hits"], "total": ratio["total"]}


def _score_ball(data: Mapping, view: TrackerView, within_px: float) -> dict:
    """The ball-localisation section.

    A label saying the ball is there but hidden (tier "hidden") is neither
    a position nor a no-ball frame: it is counted under `hidden` (and how
    many of those the tracker placed a ball on under `hidden_tracker_ball`)
    and kept out of both the detection and the false-ball rates.
    """
    errors, by_end, by_tracker = [], {}, {}
    seen = detected = none_said = false_ball = not_covered = close = 0
    hidden = hidden_has = 0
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
        elif is_hidden(label):
            hidden += 1
            hidden_has += has
        else:
            none_said += 1
            false_ball += has
    return {
        "labelled": seen + none_said + hidden,
        "not_covered": not_covered,
        "hidden": hidden,
        "hidden_tracker_ball": hidden_has,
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
    map_tolerances_frames: Sequence[int] = MAP_TOLERANCES_FRAMES,
    bootstrap: BootstrapConfig | None = None,
) -> BenchmarkReport:
    """Scores the tracker against a match's benchmark labels.

    Args:
        data: The label file (`benchmark.load_labels`).
        view: The tracker's output for the same match
            (`benchmark.tracker_view`) - its own rows, never corrected ones.
        tolerance_s: Event matching tolerance; frames = round(tolerance x
            fps), 0.15 s being the public bounce/hit benchmark's rule.
        within_px: The "close enough" ball distance reported as a ratio.
        map_tolerances_frames: Tolerances (frames of this video) for the
            tolerance mAP of hits and bounces.
        bootstrap: Resampling of the per-end intervals; the defaults
            (2000 resamples, seed 0, at least 3 windows) when omitted.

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

    counts = {kind: Counter() for kind in EVENT_KINDS}
    timing = {kind: [] for kind in counts}
    end_timing = {(kind, end): [] for kind in EVENT_KINDS for end in ENDS}
    end_set_aside = Counter()
    per_window = []
    confusions = Counter()
    sampled_pairs = []
    map_labels, map_predictions = [], []
    complete = [w["sample"] for w in data["windows"] if w.get("complete")]
    for sample_id in complete:
        sample = samples[sample_id]
        low, high = float(sample["start"]), float(sample["end"])
        labels = [e for e in data["events"] if e.get("sample") == sample_id and e.get("real", True)]
        ours = _tracker_events(view, low, high)
        map_predictions += ours
        window = Counter()
        per_window.append(window)

        def tally(kind: str, end: str | None, what: str, window: Counter = window) -> None:
            """Counts one outcome overall, at its end and in its window."""
            end = end if end in ("near", "far") else "unknown"
            counts[kind][what] += 1
            window[(kind, end, what)] += 1

        for label in labels:
            label_end = _label_end(label, view)
            if label.get("uncertain"):
                if label["kind"] in EVENT_KINDS:
                    end_set_aside[(label["kind"], label_end or "unknown")] += 1
                continue
            if label["kind"] in MAP_CLASSES:
                map_labels.append(
                    {"kind": label["kind"], "pts": float(label["pts"]), "end": label_end}
                )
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
                label_end = _label_end(label, view)
                if label["kind"] == event["kind"]:
                    end = label_end or event.get("end")
                    end = end if end in ("near", "far") else "unknown"
                    tally(label["kind"], end, "tp")
                    error = abs(label["pts"] - event["pts"]) * 1000
                    timing[label["kind"]].append(error)
                    end_timing[(label["kind"], end)].append(error)
                    if label["kind"] == "hit":
                        sampled_pairs.append((label, event))
                else:
                    tally(event["kind"], event.get("end"), "fp")
                    tally(label["kind"], label_end, "fn")
                    confusions[f"{event['kind']}->{label['kind']}"] += 1
            for i, label in enumerate(group_labels):
                if i not in matched_l and not label.get("uncertain"):
                    tally(label["kind"], _label_end(label, view), "fn")
            for j, event in enumerate(group_ours):
                if j not in matched_t:
                    tally(event["kind"], event.get("end"), "fp")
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
    events_by_end = _by_end(
        per_window, end_timing, end_set_aside, available, bootstrap or BootstrapConfig()
    )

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
        timing_map=(
            tolerance_map(map_labels, map_predictions, fps, tolerances_frames=map_tolerances_frames)
            if complete
            else {}
        ),
        events_by_end=events_by_end,
    )
