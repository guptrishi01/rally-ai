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
  every figure with its denominator.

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
TASK_VERSION = 1
STRATA = ("disagree", "far", "event", "bridged", "near_fast", "random")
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
        "version": TASK_VERSION,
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
    """Counts for one detector in one group of labelled frames."""

    visible: int = 0
    not_visible: int = 0
    had_ball: int = 0
    missed: int = 0
    false_ball: int = 0
    not_covered: int = 0
    errors: list = field(default_factory=list)

    def add(self, visible: bool, reading: Mapping | None, truth: tuple | None) -> None:
        """Adds one labelled frame."""
        if reading is None:
            self.not_covered += 1
            return
        has = has_ball(reading)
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
        """The tally's measures, each with its denominator."""
        out = {
            "labelled_frames": self.visible + self.not_visible,
            "ball_visible": self.visible,
            "ball_not_visible": self.not_visible,
            "not_covered": self.not_covered,
            "missed": Ratio(self.missed, self.visible).to_dict(),
            "false_ball": Ratio(self.false_ball, self.not_visible).to_dict(),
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


def score_task(
    labels: Mapping,
    task: Mapping,
    lookups: Mapping[str, BallLookup],
    *,
    within_px: Sequence[float] = (5.0, 10.0),
    end_of: Callable[[float, float], str | None] | None = None,
) -> dict:
    """Scores each detector against the person's ball labels, by group.

    A label is read on the frame actually shown when it was saved (its own
    `pts`, which can differ from the sample's if the labeller stepped
    frames), and each detector's ball is read on exactly that frame. A
    detector whose track lacks the frame counts it as `not_covered` and
    leaves it out of its own denominators - so compare detectors on
    groups where none is uncovered, or read `not_covered` first.

    Groups: "all"; "stratum:<why chosen>" (the "random" stratum is the
    unbiased control); "block:<held-out block>"; "half:far|near" (where
    the *person* put the ball; visible labels only); "tag:<tag>" (every
    frame carrying the tag, overlapping).

    Args:
        labels: The label file (`benchmark.load_labels`).
        task: The task file (`load_task`).
        lookups: detector -> its track.
        within_px: Radii a placed ball counts as right within.
        end_of: (x, y) -> "far"/"near"/None; "half:" groups are left out
            without it.

    Returns:
        `{"labelled", "set_aside_uncertain", "not_in_task",
        "moved_off_sample", "detectors": {name: {group: measures}}}`.
    """
    entries = {e["id"]: e for e in task["entries"]}
    tallies: dict[str, dict[str, _Tally]] = {name: {} for name in lookups}
    uncertain = outside = moved = used = 0
    for label in labels.get("ball", []):
        entry = entries.get(label.get("sample"))
        if entry is None:
            outside += 1
            continue
        if label.get("uncertain"):
            uncertain += 1
            continue
        used += 1
        pts = float(label["pts"])
        moved += abs(pts - float(entry["pts"])) > _EXACT_S
        visible = label["visibility"] == "visible"
        truth = (float(label["x"]), float(label["y"])) if visible else None
        groups = ["all", f"stratum:{entry['stratum']}", f"block:{entry['block']}"]
        groups += [f"tag:{t}" for t in entry["tags"]]
        if visible and end_of is not None:
            half = end_of(*truth)
            if half:
                groups.append(f"half:{half}")
        for name, lookup in lookups.items():
            reading = exact_reading(lookup, pts)
            for group in groups:
                tallies[name].setdefault(group, _Tally()).add(visible, reading, truth)
    return {
        "labelled": used,
        "set_aside_uncertain": uncertain,
        "not_in_task": outside,
        "moved_off_sample": moved,
        "within_px": list(within_px),
        "detectors": {
            name: {
                group: tally.to_dict(within_px)
                for group, tally in sorted(groups.items(), key=lambda kv: _group_order(kv[0]))
            }
            for name, groups in tallies.items()
        },
    }


def _group_order(group: str) -> tuple:
    """Sorts groups: all, strata in `STRATA` order, blocks, halves, tags."""
    kind, _, value = group.partition(":")
    rank = {"all": 0, "stratum": 1, "block": 2, "half": 3, "tag": 4}.get(kind, 5)
    sub = STRATA.index(value) if value in STRATA else 99
    return (rank, sub, value)


def report_lines(result: Mapping, radius: float | None = None) -> list[str]:
    """A plain-text table of `score_task`'s result, one row per group per detector.

    Args:
        result: From `score_task`.
        radius: The radius shown (the largest scored when omitted).

    Returns:
        The lines.
    """
    radius = radius if radius is not None else max(result["within_px"])
    key = f"within_{radius:g}px"
    lines = [
        f"Ball detectors vs human labels: {result['labelled']} labelled frames scored "
        f"({result['set_aside_uncertain']} marked unsure set aside, "
        f"{result['moved_off_sample']} labelled on a stepped-to frame).",
        f"recall/precision: ball within {radius:g} px of the person's click.",
        "",
    ]

    def ratio(d):
        return f"{d['hits']}/{d['total']}" + ("" if d["value"] is None else f" ({d['value']:.0%})")

    groups = sorted({g for d in result["detectors"].values() for g in d}, key=_group_order)
    for group in groups:
        lines.append(group)
        for name, by_group in result["detectors"].items():
            m = by_group[group]  # every detector is tallied on every labelled frame
            err = m["error_px"]
            median = "n/a" if err["median"] is None else f"{err['median']:.1f}"
            p90 = "n/a" if err["p90"] is None else f"{err['p90']:.1f}"
            lines.append(
                f"  {name:<14} recall {ratio(m[key]['recall']):<16} "
                f"precision {ratio(m[key]['precision']):<16} "
                f"false ball {ratio(m['false_ball']):<14} "
                f"err med {median} p90 {p90}"
                + (f"  [not covered: {m['not_covered']}]" if m["not_covered"] else "")
            )
    return lines
