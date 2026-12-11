"""A blind ball-labelling task: chosen frames, hidden predictions, scored per detector.

`benchmark.sample_match` samples one tracked match and prefills the
tracker's answer, so labelling there is confirming or adjusting. That is
the wrong design for *comparing ball detectors*: whichever detector's
answer is shown anchors the labeller. This module builds the other kind of
task, for the same labelling tool:

* **Frames from chosen stretches only** - typically the stretches no
  learned model trained on - picked from several detectors' tracks at
  once (`choose_runs`), weighted toward the hard cases (`STRATA`): frames
  where two detectors disagree, a ball in the far half, frames around a
  hit or bounce, frames a tracker interpolated (bridged), a fast ball in
  the near half, and a uniform random control so the results are not
  biased only toward hard cases.
* **Short runs of nearby frames** (`TaskConfig.run_length` frames,
  `run_stride` apart), so the labeller has context, **ordered so every
  prefix is a balanced mix** (`choose_runs`): stopping after half an hour
  still leaves a usable benchmark.
* **Blind** (`blind: true` in the label file): the labelling tool shows no
  detector's answer and no stratum. Why each frame was chosen and what
  each detector said there live in a separate task file
  (`<match>.task.json`), never sent to the labelling page.
* **Scored afterwards** (`score_task`) for any number of detectors -
  including one trained later - read from their tracks by timestamp, by
  stratum, by stretch and by the image half the person put the ball in,
  every figure with its denominator; detector pairs are compared with a
  cluster bootstrap over runs (never frame-level independence), false
  balls are reported only above a minimum of no-ball frames, labels on a
  stepped-to frame are scored apart, and a version-2 task
  (`blind_task`, any test recording) is also weighted back to its
  population by each frame's sampling probability.

A frame is identified by its presentation timestamp (PTS); the tracker's
frame numbers are positions in the video's PTS index (not `pts x fps`: the
recording drops frames), and every detector run on the same video shares
them.
"""

from __future__ import annotations

import json
import math
import os
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .benchmark import BallLookup, LabelFileError, utc_now
from .evaluate import Distribution, Ratio

TASK_FORMAT = "rally-ai-ball-task"
TASK_VERSION = 2  # 2: `blind_task`'s sampling design (run ids, probabilities); 1 still reads
STRATA = ("disagree", "far", "event", "bridged", "near_fast", "random")
# Every stratum name a task may use (version 1's, then `blind_task`'s), for ordering reports.
_STRATUM_ORDER = STRATA + (
    "control",
    "presence_disagree",
    "position_disagree",
    "no_ball",
    "other",
)
_EXACT_S = 0.002  # a frame is "the same frame" within 2 ms (frames are >= 16.7 ms apart)


@dataclass(frozen=True)
class TaskConfig:
    """How a blind ball task is chosen.

    Attributes:
        frames: Frames to choose in all (whole runs, so it may run a few
            over).
        run_length: Frames per run.
        run_stride: Frames between the frames of a run (1 = consecutive).
        disagree_px: Two detectors that both have a ball disagree when
            their positions are further apart than this (full-size pixels).
        fast_px_per_frame: A near-half ball moving at least this far from
            the previous frame counts as fast (likely blurred).
        event_frames: A frame within this many frames of a hit or bounce
            is an event frame.
        min_gap_s: Runs of one stratum start at least this far apart, so
            no one rally dominates a stratum.
        weights: (stratum, runs per round). Each round takes this many
            runs of each stratum, so any prefix of the order is a mix.
        block_weights: (block, turns) - how many runs a block gives per
            turn of a stratum (1 for a block not named). Lets a block whose
            detectors can be scored now come before one awaiting runs.
        seed: Seeds the choice, so the same inputs choose the same frames.
    """

    frames: int = 1100
    run_length: int = 4
    run_stride: int = 2
    disagree_px: float = 10.0
    fast_px_per_frame: float = 20.0
    event_frames: int = 3
    min_gap_s: float = 1.0
    weights: tuple[tuple[str, int], ...] = (
        ("disagree", 3),
        ("far", 2),
        ("event", 2),
        ("random", 2),
        ("bridged", 1),
        ("near_fast", 1),
    )
    block_weights: tuple[tuple[str, int], ...] = ()
    seed: int = 11


@dataclass(frozen=True)
class Stretch:
    """A stretch of play frames may be chosen from.

    Attributes:
        block: Which held-out block it belongs to (reported by).
        start: First moment, PTS seconds.
        end: Last moment.
        name: Its own name (e.g. the rally's clip), for the record.
    """

    block: str
    start: float
    end: float
    name: str = ""


@dataclass
class FrameTable:
    """Every candidate frame of one stretch, with each detector's reading aligned.

    Attributes:
        stretch: The stretch.
        frames: (N,) frame numbers, ascending.
        pts: (N,) their timestamps.
        has: detector -> (N,) bool, a ball (measured or bridged) there.
        covered: detector -> (N,) bool, the detector's track has the frame.
        xy: detector -> (N, 2) positions (NaN without a ball).
        bridged: detector -> (N,) bool, the ball there was interpolated.
        tags: stratum -> (N,) bool (every stratum but "random").
    """

    stretch: Stretch
    frames: np.ndarray
    pts: np.ndarray
    has: dict = field(default_factory=dict)
    covered: dict = field(default_factory=dict)
    xy: dict = field(default_factory=dict)
    bridged: dict = field(default_factory=dict)
    tags: dict = field(default_factory=dict)

    def tags_at(self, i: int) -> list[str]:
        """The strata frame i falls in (in `STRATA` order)."""
        return [name for name in STRATA if name in self.tags and bool(self.tags[name][i])]


def merge_lookups(lookups: Sequence[BallLookup]) -> BallLookup:
    """One lookup from several runs' (on the same video), frame numbers deduplicated.

    Args:
        lookups: The runs' lookups; earlier ones win a frame both cover.

    Returns:
        The merged lookup.

    Raises:
        ValueError: If no lookup is given, or two runs give one frame
            number different timestamps (they are not the same video).
    """
    if not lookups:
        raise ValueError("No ball tracks to merge.")
    frames = np.concatenate([np.asarray(k.frame_numbers) for k in lookups])
    pts = np.concatenate([np.asarray(k.frame_pts, dtype=float) for k in lookups])
    order = np.argsort(frames, kind="stable")
    frames, pts = frames[order], pts[order]
    same = np.flatnonzero(np.diff(frames) == 0)
    if len(same) and np.max(np.abs(pts[same] - pts[same + 1])) > _EXACT_S:
        raise ValueError("Two tracks give one frame different timestamps: not the same video.")
    keep = np.ones(len(frames), dtype=bool)
    keep[same + 1] = False
    order = order[keep]

    def joined(name):
        return np.concatenate([np.asarray(getattr(k, name)) for k in lookups])[order]

    return BallLookup(
        joined("frame_numbers"),
        joined("frame_pts").astype(float),
        joined("state"),
        joined("confidence").astype(float),
        joined("image_xy").astype(float),
    )


def exact_reading(lookup: BallLookup, pts: float) -> dict | None:
    """A detector's ball on the frame shown at exactly `pts` (never a neighbour).

    `BallLookup.at(pts=...)` takes the nearest frame within 25 ms, which
    at 60 fps can be the frame next door. Scoring must not do that.

    Args:
        lookup: The detector's track.
        pts: The frame's timestamp.

    Returns:
        `BallLookup.at`'s dict, or None when the track lacks that frame.
    """
    times = np.asarray(lookup.frame_pts, dtype=float)
    if not len(times):
        return None
    order = getattr(lookup, "_pts_order", None)
    if order is None or len(order) != len(times):
        order = np.argsort(times, kind="stable")
        lookup._pts_order = order
    sorted_times = times[order]
    at = int(np.searchsorted(sorted_times, pts))
    best = None
    for k in (at - 1, at):
        if 0 <= k < len(sorted_times) and abs(sorted_times[k] - pts) <= _EXACT_S:
            if best is None or abs(sorted_times[k] - pts) < abs(sorted_times[best] - pts):
                best = k
    if best is None:
        return None
    return lookup.at(frame=int(lookup.frame_numbers[order[best]]))


def has_ball(reading: Mapping | None) -> bool:
    """Whether a reading places a ball (measured or bridged)."""
    return bool(reading) and reading.get("state") in ("measured", "bridged")


def frame_table(
    stretch: Stretch,
    lookups: Mapping[str, BallLookup],
    *,
    end_of: Callable[[float, float], str | None],
    events: Sequence[float] = (),
    pairs: Sequence[tuple[str, str]] = (),
    config: TaskConfig | None = None,
) -> FrameTable:
    """Aligns every detector's ball over one stretch and tags each frame.

    Args:
        stretch: The stretch.
        lookups: detector name -> its (merged) track.
        end_of: (x, y) -> "far" / "near" / None, the image half.
        events: Moments of hits and bounces (PTS seconds).
        pairs: Detector pairs whose disagreement makes a "disagree" frame;
            a pair counts only on frames both cover.
        config: Thresholds.

    Returns:
        The table; empty when no detector covers the stretch.
    """
    config = config or TaskConfig()
    found = [
        np.asarray(k.frame_numbers)[
            (np.asarray(k.frame_pts) >= stretch.start) & (np.asarray(k.frame_pts) <= stretch.end)
        ]
        for k in lookups.values()
    ]
    frames = np.unique(np.concatenate(found)) if found else np.array([], dtype=int)
    n = len(frames)
    table = FrameTable(stretch, frames, np.full(n, np.nan))
    if not n:
        return table
    for name, lookup in lookups.items():
        numbers = np.asarray(lookup.frame_numbers)
        covered = np.zeros(n, dtype=bool)
        state = np.zeros(n, dtype=int)
        xy = np.full((n, 2), np.nan)
        if len(numbers):
            at = np.clip(np.searchsorted(numbers, frames), 0, len(numbers) - 1)
            covered = numbers[at] == frames
            state = np.where(covered, np.asarray(lookup.state)[at], 0)
            xy = np.where(covered[:, None], np.asarray(lookup.image_xy, dtype=float)[at], np.nan)
            fill = covered & np.isnan(table.pts)
            table.pts[fill] = np.asarray(lookup.frame_pts, dtype=float)[at][fill]
        has = covered & np.isin(state, (1, 2)) & np.isfinite(xy).all(axis=1)
        table.covered[name] = covered
        table.has[name] = has
        table.xy[name] = np.where(has[:, None], xy, np.nan)
        table.bridged[name] = has & (state == 2)
    ends = {
        name: np.array(
            [end_of(*table.xy[name][i]) if table.has[name][i] else None for i in range(n)],
            dtype=object,
        )
        for name in lookups
    }
    tags = {name: np.zeros(n, dtype=bool) for name in STRATA if name != "random"}
    for name in lookups:
        tags["far"] |= ends[name] == "far"
        tags["bridged"] |= table.bridged[name]
        step = np.zeros(n)
        step[1:] = np.hypot(*(table.xy[name][1:] - table.xy[name][:-1]).T)
        consecutive = np.zeros(n, dtype=bool)
        consecutive[1:] = (np.diff(frames) == 1) & table.has[name][1:] & table.has[name][:-1]
        tags["near_fast"] |= (
            consecutive & (np.nan_to_num(step) >= config.fast_px_per_frame) & (ends[name] == "near")
        )
    for a, b in pairs:
        if a not in lookups or b not in lookups:
            continue
        both = table.covered[a] & table.covered[b]
        apart = np.hypot(*(table.xy[a] - table.xy[b]).T)
        tags["disagree"] |= both & (
            (table.has[a] != table.has[b])
            | (table.has[a] & table.has[b] & (np.nan_to_num(apart) > config.disagree_px))
        )
    for moment in events:
        if not (stretch.start - 1.0 <= moment <= stretch.end + 1.0):
            continue
        centre = int(np.argmin(np.abs(table.pts - moment)))
        if abs(table.pts[centre] - moment) > 0.05:
            continue
        low = max(0, centre - config.event_frames)
        tags["event"][low : centre + config.event_frames + 1] = True
    table.tags = tags
    return table


def _run_at(table: FrameTable, i: int, config: TaskConfig) -> list[int] | None:
    """The frame indices of a run anchored at i, or None if it leaves the stretch."""
    first = i - config.run_stride
    run = [first + k * config.run_stride for k in range(config.run_length)]
    if run[0] < 0 or run[-1] >= len(table.frames):
        run = [i + k * config.run_stride for k in range(config.run_length)]
        if run[-1] >= len(table.frames):
            return None
    return run


def choose_runs(tables: Sequence[FrameTable], config: TaskConfig | None = None) -> list[dict]:
    """Picks and orders the runs: weighted rounds over strata, and over blocks within each.

    Each round takes `weights` runs of each stratum, so every prefix of
    the result holds the strata in about those proportions (a stratum
    that runs out leaves its places to the rest), and stops once
    `config.frames` frames are taken. Within a stratum, anchors are
    shuffled (seeded) and blocks take turns, `block_weights` times each
    per turn. A run is kept only if none of its frames is near a run
    already kept (any stratum) and it starts at least `min_gap_s` from
    another run of its own stratum in the same stretch.

    Args:
        tables: One per stretch.
        config: Sizes, thresholds, weights and seed.

    Returns:
        The runs, most valuable first; a run is `{"stratum", "table",
        "frames": [indices], "anchor"}`.
    """
    config = config or TaskConfig()
    rng = random.Random(config.seed)
    used: dict[int, set[int]] = {k: set() for k in range(len(tables))}
    block_weight = dict(config.block_weights)
    pools: dict[str, dict] = {}
    for stratum, _ in config.weights:
        by_block: dict[str, list[tuple[int, int]]] = {}
        for t, table in enumerate(tables):
            if not len(table.frames):
                continue
            mask = (
                np.ones(len(table.frames), dtype=bool)
                if stratum == "random"
                else table.tags.get(stratum, np.zeros(len(table.frames), dtype=bool))
            )
            by_block.setdefault(table.stretch.block, []).extend(
                (t, int(i)) for i in np.flatnonzero(mask)
            )
        for anchors in by_block.values():
            rng.shuffle(anchors)
        blocks = sorted(by_block)
        most = max([block_weight.get(b, 1) for b in blocks], default=0)
        cycle = [b for r in range(most) for b in blocks if block_weight.get(b, 1) > r]
        pools[stratum] = {
            "anchors": by_block,
            "cursor": dict.fromkeys(blocks, 0),
            "cycle": cycle,
            "turn": 0,
            "starts": [],
        }

    def next_run(stratum: str) -> dict | None:
        """The stratum's next acceptable run, the blocks taking turns; None when spent."""
        pool = pools[stratum]
        cycle = pool["cycle"]
        for step in range(len(cycle)):
            block = cycle[(pool["turn"] + step) % len(cycle)]
            anchors = pool["anchors"][block]
            while pool["cursor"][block] < len(anchors):
                t, i = anchors[pool["cursor"][block]]
                pool["cursor"][block] += 1
                table = tables[t]
                run = _run_at(table, i, config)
                if run is None:
                    continue
                span = set(range(run[0] - config.run_stride, run[-1] + config.run_stride + 1))
                if span & used[t]:
                    continue
                moment = float(table.pts[run[0]])
                if any(s == t and abs(m - moment) < config.min_gap_s for s, m in pool["starts"]):
                    continue
                used[t] |= set(run)
                pool["starts"].append((t, moment))
                pool["turn"] = (pool["turn"] + step + 1) % len(cycle)
                return {"stratum": stratum, "table": t, "frames": run, "anchor": i}
        return None

    picked: list[dict] = []
    frames = 0
    while frames < config.frames:
        took = False
        for stratum, weight in config.weights:
            for _ in range(weight):
                if frames >= config.frames:
                    break
                run = next_run(stratum)
                if run is None:
                    break
                picked.append(run)
                frames += len(run["frames"])
                took = True
        if not took:
            break
    return picked


def build_task(
    tables: Sequence[FrameTable],
    lookups: Mapping[str, BallLookup],
    config: TaskConfig | None = None,
) -> tuple[list[dict], list[dict]]:
    """Chooses and orders the frames, and writes down why and what each detector said.

    Args:
        tables: One per stretch, from `frame_table`.
        lookups: The detectors, for the predictions snapshot.
        config: Sizes, thresholds, weights and seed.

    Returns:
        (samples, entries). Samples go in the label file the labeller sees:
        `{"id", "kind": "ball_frame", "pts", "frame", "point_number":
        None, "stratum": {}}` - nothing about why it was chosen. Entries
        go in the task file: `{"id", "run", "position", "stratum", "tags",
        "block", "stretch", "pts", "frame", "predictions": {detector:
        reading or None}}`.
    """
    config = config or TaskConfig()
    runs = choose_runs(tables, config)
    samples, entries = [], []
    for r, run in enumerate(runs, start=1):
        table = tables[run["table"]]
        for position, i in enumerate(run["frames"]):
            ident = f"b{len(samples) + 1:04d}"
            pts = round(float(table.pts[i]), 6)
            frame = int(table.frames[i])
            samples.append(
                {
                    "id": ident,
                    "kind": "ball_frame",
                    "pts": pts,
                    "frame": frame,
                    "point_number": None,
                    "stratum": {},
                }
            )
            entries.append(
                {
                    "id": ident,
                    "run": r,
                    "position": position,
                    "stratum": run["stratum"],
                    "tags": table.tags_at(i),
                    "block": table.stretch.block,
                    "stretch": table.stretch.name,
                    "pts": pts,
                    "frame": frame,
                    "predictions": {
                        name: lookup.at(frame=frame) for name, lookup in lookups.items()
                    },
                }
            )
    return samples, entries


def counts(entries: Iterable[Mapping]) -> dict:
    """Frames and runs per stratum and per block, and frames per stratum x block.

    Args:
        entries: Task entries.

    Returns:
        `{"frames", "runs", "by_stratum", "by_block", "by_stratum_block",
        "tagged"}` (tagged: frames carrying each tag, overlapping).
    """
    entries = list(entries)
    out = {
        "frames": len(entries),
        "runs": len({e["run"] for e in entries}),
        "by_stratum": {},
        "by_block": {},
        "by_stratum_block": {},
        "tagged": {},
    }
    for e in entries:
        out["by_stratum"][e["stratum"]] = out["by_stratum"].get(e["stratum"], 0) + 1
        out["by_block"][e["block"]] = out["by_block"].get(e["block"], 0) + 1
        key = f"{e['stratum']}@{e['block']}"
        out["by_stratum_block"][key] = out["by_stratum_block"].get(key, 0) + 1
        for tag in e["tags"]:
            out["tagged"][tag] = out["tagged"].get(tag, 0) + 1
    for name in ("by_stratum", "by_block", "by_stratum_block", "tagged"):
        out[name] = dict(sorted(out[name].items()))
    return out


def new_task_file(
    *,
    match_key: str,
    label_file: str,
    entries: list[dict],
    sources: Mapping[str, Sequence[str]],
    stretches: Sequence[Stretch],
    config: TaskConfig,
    notes: Sequence[str] = (),
    created: str | None = None,
) -> dict:
    """The task file: why each frame was chosen and what each detector said there.

    Args:
        match_key: The label file's match key.
        label_file: The label file's name.
        entries: From `build_task`.
        sources: detector -> the run folders its track was read from.
        stretches: The stretches frames were chosen from.
        config: The settings used.
        notes: Plain caveats to keep with the task.
        created: ISO time; now when omitted.

    Returns:
        The task file as a dict.
    """
    return {
        "format": TASK_FORMAT,
        "version": 1,  # `blind_task.task_file` raises it to 2 for its own design
        "created": created or utc_now(),
        "match_key": match_key,
        "label_file": label_file,
        "hidden_from_labeller": True,
        "clock": "the video's own presentation time (PTS), seconds",
        "config": asdict(config),
        "sources": {name: [str(p) for p in paths] for name, paths in sources.items()},
        "stretches": [asdict(s) for s in stretches],
        "counts": counts(entries),
        "notes": list(notes),
        "entries": entries,
    }


def load_task(path: Path | str) -> dict:
    """Reads a task file.

    Args:
        path: The file.

    Returns:
        The task.

    Raises:
        LabelFileError: If it is not a ball task file this code reads.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != TASK_FORMAT:
        raise LabelFileError(f"{Path(path).name} is not a Rally AI ball task file.")
    if int(data.get("version", 0)) > TASK_VERSION:
        raise LabelFileError(f"{Path(path).name} is a newer ball task file than this code reads.")
    return data


def save_json(path: Path | str, data: Mapping) -> Path:
    """Writes JSON atomically.

    Args:
        path: The file.
        data: What to write.

    Returns:
        The path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return path


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


@dataclass
class _Tally:
    """Counts for one detector in one group of labelled frames.

    A frame labelled not visible with tier "hidden" (the ball is there but
    behind something) is neither a no-ball frame nor a visible one: it is
    counted apart in `hidden` / `hidden_ball` and kept out of every other
    count, so a ball the detector placed there is not a false ball and is
    not in the precision denominator either (where it truly was is not
    known).
    """

    visible: int = 0
    not_visible: int = 0
    hidden: int = 0
    had_ball: int = 0
    hidden_ball: int = 0
    missed: int = 0
    false_ball: int = 0
    not_covered: int = 0
    errors: list = field(default_factory=list)

    def add(
        self,
        visible: bool,
        reading: Mapping | None,
        truth: tuple | None,
        hidden: bool = False,
    ) -> None:
        """Adds one labelled frame.

        Args:
            visible: The person saw the ball.
            reading: The detector's reading on the frame (None: not covered).
            truth: The person's click, for a visible ball.
            hidden: Labelled not visible with tier "hidden"; counted apart
                (the caller passes it only for a frame not labelled visible).
        """
        if reading is None:
            self.not_covered += 1
            return
        has = has_ball(reading)
        if hidden:
            self.hidden += 1
            self.hidden_ball += has
            return
        self.had_ball += has
        if visible:
            self.visible += 1
            if has:
                self.errors.append(math.hypot(reading["x"] - truth[0], reading["y"] - truth[1]))
            else:
                self.missed += 1
        else:
            self.not_visible += 1
            self.false_ball += has

    def to_dict(self, within: Sequence[float]) -> dict:
        """The tally's measures, each with its denominator.

        `labelled_frames` counts hidden frames too; `ball_not_visible` and
        `false_ball` do not (`ball_hidden`, `ball_placed_while_hidden`).
        """
        out = {
            "labelled_frames": self.visible + self.not_visible + self.hidden,
            "ball_visible": self.visible,
            "ball_not_visible": self.not_visible,
            "ball_hidden": self.hidden,
            "not_covered": self.not_covered,
            "missed": Ratio(self.missed, self.visible).to_dict(),
            "false_ball": Ratio(self.false_ball, self.not_visible).to_dict(),
            "ball_placed_while_hidden": Ratio(self.hidden_ball, self.hidden).to_dict(),
            "error_px": Distribution.of(self.errors).to_dict(),
        }
        for radius in within:
            close = sum(e <= radius for e in self.errors)
            out[f"within_{radius:g}px"] = {
                "recall": Ratio(close, self.visible).to_dict(),
                "precision": Ratio(close, self.had_ball).to_dict(),
                "placed_wrong": Ratio(len(self.errors) - close, self.visible).to_dict(),
            }
        return out


MIN_NO_BALL_FRAMES = 50  # below this many no-ball labels a false-ball rate is not reported
HIDDEN = "hidden"  # a `visibility_tier`: the ball is there but cannot be seen


def _hit(reading: Mapping | None, truth: tuple | None, radius: float) -> bool:
    """Whether a reading places a ball within `radius` of the person's click."""
    if not has_ball(reading) or truth is None:
        return False
    return math.hypot(reading["x"] - truth[0], reading["y"] - truth[1]) <= radius


def cluster_bootstrap(
    a: Sequence[bool],
    b: Sequence[bool],
    clusters: Sequence,
    *,
    resamples: int = 2000,
    seed: int = 0,
) -> dict:
    """Paired difference of two rates with a cluster bootstrap 95% interval.

    Frames of one cluster (a run of nearby frames) are not independent, so
    whole clusters are resampled with replacement, and each resample's
    difference is sum(a - b) / frames over the clusters drawn. The interval
    is the 2.5th-97.5th percentile of those differences.

    Args:
        a: Per frame, detector A got it right.
        b: Per frame, detector B got it right (same frames, same order).
        clusters: Per frame, its cluster (run) id.
        resamples: Bootstrap resamples.
        seed: Seeds the resampling, so the interval is reproducible.

    Returns:
        `{"frames", "clusters", "a", "b", "difference", "ci95", "a_only",
        "b_only", "resamples", "seed", "note"}`: `a`/`b` are Ratio dicts,
        `difference` a - b; `ci95` is None (with a note) when fewer than
        two clusters were labelled.
    """
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    ids = [str(c) for c in clusters]
    out = {
        "frames": int(len(a)),
        "clusters": len(set(ids)),
        "a": Ratio(int(a.sum()), int(len(a))).to_dict(),
        "b": Ratio(int(b.sum()), int(len(b))).to_dict(),
        "difference": None if not len(a) else float(a.mean() - b.mean()),
        "ci95": None,
        "a_only": int((a & ~b).sum()),
        "b_only": int((b & ~a).sum()),
        "resamples": resamples,
        "seed": seed,
        "note": None,
    }
    if out["clusters"] < 2:
        out["note"] = "fewer than two clusters labelled: no interval"
        return out
    keys = sorted(set(ids))
    where = {k: i for i, k in enumerate(keys)}
    index = np.array([where[k] for k in ids])
    diff = np.bincount(index, weights=a.astype(float) - b.astype(float), minlength=len(keys))
    size = np.bincount(index, minlength=len(keys)).astype(float)
    draws = np.random.default_rng(seed).integers(0, len(keys), size=(resamples, len(keys)))
    values = diff[draws].sum(axis=1) / size[draws].sum(axis=1)
    low, high = np.percentile(values, [2.5, 97.5])
    out["ci95"] = [round(float(low), 6), round(float(high), 6)]
    return out


def _weighted(rows: Sequence[Mapping], name: str, radius: float) -> dict:
    """Hajek-weighted population rates for one detector (weights 1 / sampling probability)."""
    seen = [r for r in rows if r["visible"] and r["readings"][name] is not None]
    none = [r for r in rows if r["no_ball"] and r["readings"][name] is not None]

    def rate(group, right) -> dict:
        total = sum(r["weight"] for r in group)
        value = None if not total else sum(r["weight"] for r in group if right(r)) / total
        return {"frames": len(group), "value": value}

    return {
        "recall": rate(seen, lambda r: _hit(r["readings"][name], r["truth"], radius)),
        "missed": rate(seen, lambda r: not has_ball(r["readings"][name])),
        "false_ball": rate(none, lambda r: has_ball(r["readings"][name])),
    }


def score_task(
    labels: Mapping,
    task: Mapping,
    lookups: Mapping[str, BallLookup],
    *,
    within_px: Sequence[float] = (5.0, 10.0),
    end_of: Callable[[float, float], str | None] | None = None,
    compare_px: float | None = None,
    resamples: int = 2000,
    seed: int = 0,
    min_no_ball: int = MIN_NO_BALL_FRAMES,
) -> dict:
    """Scores each detector against the person's ball labels, by group, with paired comparisons.

    Each detector's ball is read on exactly the frame labelled. A label
    made on a **stepped-to frame** (its `pts` is not the sample's: the
    labeller stepped away from the frame chosen) is scored only in the
    separate `stepped` section - it was not chosen by the design, so it
    stays out of every other figure. A detector whose track lacks the
    frame counts it as `not_covered` and leaves it out of its own
    denominators.

    Groups: "all"; "stratum:<why chosen>" ("random" in version 1 and
    "control" in version 2 are the unbiased controls); "primary:<stratum>"
    (version 2: the population stratum, control frames included);
    "block:<block>"; "half:far|near" (where the person put the ball);
    "tier:<visibility tier>" when labels carry one; "tag:<tag>".

    Beyond the groups:

    * `comparisons` - every detector pair on the same on-sample frames:
      hit rate (ball within `compare_px` of the click, visible frames) and
      false-ball rate (no-ball frames), each with a cluster bootstrap 95%
      interval of the difference over run ids (`cluster_bootstrap`),
      replacing a frame-level z that treated a run's frames as independent.
    * `false_positive` - per detector, false balls over no-ball frames
      (labelled not visible, and not tier "hidden": a ball known to be
      behind something is not "no ball"), refused below `min_no_ball`.
    * `population` - per detector, rates weighted by 1 / the frame's
      `sampling_probability` (version-2 tasks), estimating the whole
      population the design sampled; None for a task without
      probabilities.

    Args:
        labels: The label file (`benchmark.load_labels`).
        task: The task file (`load_task`).
        lookups: detector -> its track.
        within_px: Radii a placed ball counts as right within.
        end_of: (x, y) -> "far"/"near"/None; "half:" groups are left out
            without it.
        compare_px: The radius for comparisons and the population; the
            largest of `within_px` when omitted.
        resamples: Bootstrap resamples.
        seed: Bootstrap seed.
        min_no_ball: No-ball frames a false-ball rate needs to be reported.

    Returns:
        `{"labelled", "set_aside_uncertain", "not_in_task",
        "moved_off_sample", "within_px", "compare_px", "min_no_ball",
        "detectors", "stepped", "comparisons", "false_positive",
        "population"}`.
    """
    compare_px = float(compare_px if compare_px is not None else max(within_px))
    entries = {e["id"]: e for e in task["entries"]}
    tallies: dict[str, dict[str, _Tally]] = {name: {} for name in lookups}
    stepped: dict[str, _Tally] = {name: _Tally() for name in lookups}
    rows: list[dict] = []
    uncertain = outside = moved = used = 0
    for label in labels.get("ball", []):
        entry = entries.get(label.get("sample"))
        if entry is None:
            outside += 1
            continue
        if label.get("uncertain"):
            uncertain += 1
            continue
        pts = float(label["pts"])
        visible = label["visibility"] == "visible"
        tier = label.get("visibility_tier")
        hidden = not visible and tier == HIDDEN
        truth = (float(label["x"]), float(label["y"])) if visible else None
        readings = {name: exact_reading(lookup, pts) for name, lookup in lookups.items()}
        if abs(pts - float(entry["pts"])) > _EXACT_S:
            moved += 1
            for name in lookups:
                stepped[name].add(visible, readings[name], truth, hidden)
            continue
        used += 1
        groups = ["all", f"stratum:{entry['stratum']}", f"block:{entry['block']}"]
        if entry.get("primary_stratum"):
            groups.append(f"primary:{entry['primary_stratum']}")
        if tier:
            groups.append(f"tier:{tier}")
        groups += [f"tag:{t}" for t in entry["tags"]]
        if visible and end_of is not None:
            half = end_of(*truth)
            if half:
                groups.append(f"half:{half}")
        for name in lookups:
            for group in groups:
                tallies[name].setdefault(group, _Tally()).add(
                    visible, readings[name], truth, hidden
                )
        probability = entry.get("sampling_probability")
        rows.append(
            {
                "cluster": entry.get("run_id", entry.get("run", label.get("sample"))),
                "visible": visible,
                "no_ball": not visible and not hidden,
                "hidden": hidden,
                "truth": truth,
                "readings": readings,
                "weight": 1.0 / float(probability) if probability else None,
            }
        )
    names = list(lookups)
    comparisons = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            both = [r for r in rows if None not in (r["readings"][a], r["readings"][b])]
            seen = [r for r in both if r["visible"]]
            none = [r for r in both if r["no_ball"]]
            comparisons.append(
                {
                    "a": a,
                    "b": b,
                    "hit_rate": cluster_bootstrap(
                        [_hit(r["readings"][a], r["truth"], compare_px) for r in seen],
                        [_hit(r["readings"][b], r["truth"], compare_px) for r in seen],
                        [r["cluster"] for r in seen],
                        resamples=resamples,
                        seed=seed,
                    ),
                    "false_ball": cluster_bootstrap(
                        [has_ball(r["readings"][a]) for r in none],
                        [has_ball(r["readings"][b]) for r in none],
                        [r["cluster"] for r in none],
                        resamples=resamples,
                        seed=seed,
                    ),
                }
            )
    false_positive = {}
    for name in names:
        none = [r for r in rows if r["no_ball"] and r["readings"][name] is not None]
        hidden = [r for r in rows if r["hidden"] and r["readings"][name] is not None]
        count = sum(has_ball(r["readings"][name]) for r in none)
        enough = len(none) >= min_no_ball
        false_positive[name] = {
            "false_ball": count,
            "no_ball_frames": len(none),
            "rate": count / len(none) if enough else None,
            "refused": None
            if enough
            else f"only {len(none)} no-ball frame(s) labelled; at least {min_no_ball} needed",
            "hidden_frames": len(hidden),
            "ball_placed_while_hidden": sum(has_ball(r["readings"][name]) for r in hidden),
        }
    weighted = bool(rows) and all(r["weight"] is not None for r in rows)
    return {
        "labelled": used,
        "set_aside_uncertain": uncertain,
        "not_in_task": outside,
        "moved_off_sample": moved,
        "within_px": list(within_px),
        "compare_px": compare_px,
        "min_no_ball": min_no_ball,
        "detectors": {
            name: {
                group: tally.to_dict(within_px)
                for group, tally in sorted(groups.items(), key=lambda kv: _group_order(kv[0]))
            }
            for name, groups in tallies.items()
        },
        "stepped": {name: {"stepped:all": t.to_dict(within_px)} for name, t in stepped.items()},
        "comparisons": comparisons,
        "false_positive": false_positive,
        "population": (
            {name: _weighted(rows, name, compare_px) for name in names} if weighted else None
        ),
    }


def _group_order(group: str) -> tuple:
    """Sorts groups: all, strata, population strata, blocks, halves, tiers, tags."""
    kind, _, value = group.partition(":")
    rank = {
        "all": 0,
        "stratum": 1,
        "primary": 2,
        "block": 3,
        "half": 4,
        "tier": 5,
        "tag": 6,
    }.get(kind, 7)
    sub = _STRATUM_ORDER.index(value) if value in _STRATUM_ORDER else 99
    return (rank, sub, value)


def _ratio(d: Mapping) -> str:
    """A Ratio dict as "h/t (p%)"."""
    return f"{d['hits']}/{d['total']}" + ("" if d["value"] is None else f" ({d['value']:.0%})")


def _detector_line(name: str, m: Mapping, key: str) -> str:
    """One detector's row of the group table."""
    err = m["error_px"]
    median = "n/a" if err["median"] is None else f"{err['median']:.1f}"
    p90 = "n/a" if err["p90"] is None else f"{err['p90']:.1f}"
    return (
        f"  {name:<14} recall {_ratio(m[key]['recall']):<16} "
        f"precision {_ratio(m[key]['precision']):<16} "
        f"false ball {_ratio(m['false_ball']):<14} "
        f"err med {median} p90 {p90}"
        + (f"  [not covered: {m['not_covered']}]" if m["not_covered"] else "")
    )


def _hidden_line(m: Mapping) -> list[str]:
    """The hidden-ball frames of one detector's row, on their own line (none when there are none).

    Args:
        m: One group's measures (`_Tally.to_dict`).

    Returns:
        Zero or one line.
    """
    if not m.get("ball_hidden"):
        return []
    placed = m["ball_placed_while_hidden"]
    return [
        f"    hidden ball: {m['ball_hidden']} frame(s), not in the figures above; "
        f"ball placed on {placed['hits']}/{placed['total']}"
    ]


def _shown(m: Mapping) -> str:
    """A weighted rate with its frame count."""
    return "n/a" if m["value"] is None else f"{m['value']:.1%} ({m['frames']} fr)"


def report_lines(result: Mapping, radius: float | None = None) -> list[str]:
    """A plain-text report of `score_task`'s result.

    Args:
        result: From `score_task`.
        radius: The radius shown in the group table (the largest scored
            when omitted).

    Returns:
        The lines.
    """
    radius = radius if radius is not None else max(result["within_px"])
    key = f"within_{radius:g}px"
    lines = [
        f"Ball detectors vs human labels: {result['labelled']} labelled frames scored "
        f"({result['set_aside_uncertain']} marked unsure set aside, "
        f"{result['moved_off_sample']} labelled on a stepped-to frame - scored apart).",
        f"recall/precision: ball within {radius:g} px of the person's click.",
        "",
    ]
    groups = sorted({g for d in result["detectors"].values() for g in d}, key=_group_order)
    for group in groups:
        lines.append(group)
        for name, by_group in result["detectors"].items():
            lines.append(_detector_line(name, by_group[group], key))
            lines += _hidden_line(by_group[group])
    if result.get("moved_off_sample"):
        lines += ["", "stepped-to frames (not chosen by the design; apart from everything above)"]
        for name, by_group in result["stepped"].items():
            lines.append(_detector_line(name, by_group["stepped:all"], key))
            lines += _hidden_line(by_group["stepped:all"])
    compare = result.get("compare_px", radius)
    if result.get("comparisons"):
        lines += [
            "",
            f"Paired comparisons (same frames; cluster bootstrap over run ids, "
            f"hit = within {compare:g} px):",
        ]
        for c in result["comparisons"]:
            for measure in ("hit_rate", "false_ball"):
                m = c[measure]
                if not m["frames"]:
                    continue
                ci = (
                    m["note"]
                    if m["ci95"] is None
                    else f"95% CI [{m['ci95'][0]:+.3f}, {m['ci95'][1]:+.3f}]"
                )
                lines.append(
                    f"  {c['a']} - {c['b']} {measure:<10} {_ratio(m['a'])} vs {_ratio(m['b'])}: "
                    f"{m['difference']:+.3f}, {ci} ({m['frames']} frames, "
                    f"{m['clusters']} clusters; {m['a_only']} only {c['a']}, "
                    f"{m['b_only']} only {c['b']})"
                )
    if result.get("false_positive"):
        lines += ["", f"False balls on no-ball frames (reported from {result['min_no_ball']}):"]
        for name, fp in result["false_positive"].items():
            shown = (
                fp["refused"]
                if fp["rate"] is None
                else f"{fp['false_ball']}/{fp['no_ball_frames']} ({fp['rate']:.1%})"
            )
            extra = (
                f"; ball placed on {fp['ball_placed_while_hidden']}/{fp['hidden_frames']} "
                "frames where the ball was hidden"
                if fp["hidden_frames"]
                else ""
            )
            lines.append(f"  {name:<14} {shown}{extra}")
    if result.get("population"):
        lines += ["", "Population estimate (weighted by 1 / sampling probability):"]
        for name, pop in result["population"].items():
            lines.append(
                f"  {name:<14} recall {_shown(pop['recall'])}  missed {_shown(pop['missed'])}  "
                f"false ball {_shown(pop['false_ball'])}"
            )
    return lines
