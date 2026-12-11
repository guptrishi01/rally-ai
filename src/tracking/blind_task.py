"""A blind ball-label task for any held-out (test) recording, as a sampling design.

`ball_task` built the first blind task around one match: frames from three
named held-out stretches, chosen in weighted rounds of overlapping hard
cases. Afterwards it showed three weaknesses this module is built to avoid:
too few frames with no ball to judge false balls (26-31), runs of four
nearby frames scored as if independent, and no way to weight the hard-case
oversampling back to what a whole match looks like.

The design here, for any recording registered in the **test** split and
tracked by several detectors (one run each):

* **Population.** Frames on a fixed lattice - every `run_stride`-th frame
  number - inside the stretches of play, that *every* detector's track
  covers. Lattice frames are grouped into **clusters** of `run_length`
  consecutive lattice frames (`run_length * run_stride` frames apart at
  most); a cluster is the sampling unit, and every label carries its
  cluster's `run_id`, so scoring can resample clusters, never frames.
* **Strata, disjoint.** Each frame gets one primary stratum by priority
  (`PRIORITY`): detectors disagree on whether there is a ball; all have a
  ball but disagree on where; near a hit or bounce; a ball in the far
  half; a bridged (interpolated) ball; a fast ball in the near half; no
  detector has a ball; anything else. A cluster takes the highest priority
  among its frames.
* **Control.** A systematic sample over *all* clusters in time order
  (`control_fraction` of the frames), drawn independently of the strata,
  so the plain mean over control frames is an unbiased reading of the
  population.
* **Hard cases.** A systematic sample within each stratum (time order,
  random start), sized by `weights`. Systematic sampling gives every
  cluster of a stratum the same inclusion probability, n_h / N_h, and
  spreads the sample across the match.
* **No-ball minimum.** At least `min_no_ball_frames` frames where some
  detector says there is no ball (so a false ball can be judged), topped
  up from the `no_ball` and then `presence_disagree` strata when short.
* **Recorded probability.** Control and strata are independent draws, so
  a cluster's inclusion probability is 1 - (1 - p_control)(1 - p_stratum),
  stored on every frame (`sampling_probability`) for weighted estimates
  (`ball_task.score_task`'s population section).

The label file the tool opens stays exactly what `ball_task` writes
(`blind: true`, samples with no stratum); everything above lives in the
hidden task file (`TASK_VERSION` 2 of `ball_task.TASK_FORMAT`).
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from . import ball_task, benchmark
from .ball_task import FrameTable

CONTROL = "control"
PRIORITY = (
    "presence_disagree",
    "position_disagree",
    "event",
    "far",
    "bridged",
    "near_fast",
    "no_ball",
    "other",
)


class NotATestRecording(ValueError):
    """Raised when a blind task is asked for a recording not registered as test."""


def require_test_split(config: benchmark.BenchmarkConfig, record) -> str:
    """The recording's SHA-256, once its split is confirmed to be test.

    Read-only: nothing is recorded in the split manifest. A blind task is a
    test benchmark; making one from a train or val recording (or one never
    registered) would put labels where a model may already have learned
    the frames, so it is refused rather than recorded as test.

    Args:
        config: The benchmark settings (the manifest's folder).
        record: A staged match tracked from the recording.

    Returns:
        The video's SHA-256.

    Raises:
        NotATestRecording: If the record has no SHA-256, the recording is
            not in the manifest, or it is in another split.
        benchmark.LabelFileError: If the manifest is malformed or
            contradicts itself.
    """
    checksum = ((record.tracking or {}).get("video") or {}).get("checksum")
    if not benchmark.is_sha256(checksum):
        raise NotATestRecording(
            f"{benchmark.match_key(record)} carries no SHA-256 of its video, so its split "
            "cannot be checked."
        )
    found = benchmark.lookup_split(config, record)
    if found is None:
        raise NotATestRecording(
            f"Recording {checksum[:16]}... is not in the split manifest "
            f"{benchmark.manifest_path(config)}; register it as test first "
            "(scripts/register_split.py <video> --split test --name ...)."
        )
    if found[1].get("split") != "test":
        raise NotATestRecording(
            f"Recording {checksum[:16]}... ({found[1].get('match')!r}) is in the "
            f"{found[1].get('split')} split; blind tasks are made only from test recordings."
        )
    return checksum


@dataclass(frozen=True)
class DesignConfig:
    """How a blind task's frames are sampled.

    Attributes:
        frames: Frames to choose (the no-ball minimum may add a few).
        run_length: Labelled frames per cluster.
        run_stride: Frame numbers between a cluster's frames.
        control_fraction: Share of `frames` given to the uniform control.
        min_no_ball_frames: Frames where at least one detector says there
            is no ball that the task must hold (control included).
        weights: (stratum, weight) for the hard-case frames left after
            the control; a stratum with weight 0 is reached only through
            the control.
        disagree_px: Two balls further apart than this disagree on where.
        fast_px_per_frame: Near-half movement counted as fast.
        event_frames: Frames either side of a hit or bounce that count as
            an event frame.
        blocks: The match is cut into this many equal time blocks, for
            reporting (`block` on each frame: q1, q2, ...).
        seed: Seeds every draw, so the same inputs give the same task.
    """

    frames: int = 600
    run_length: int = 3
    run_stride: int = 3
    control_fraction: float = 0.25
    min_no_ball_frames: int = 150
    weights: tuple[tuple[str, int], ...] = (
        ("presence_disagree", 3),
        ("position_disagree", 2),
        ("event", 2),
        ("far", 2),
        ("no_ball", 2),
        ("bridged", 1),
        ("near_fast", 1),
        ("other", 0),
    )
    disagree_px: float = 10.0
    fast_px_per_frame: float = 20.0
    event_frames: int = 3
    blocks: int = 4
    seed: int = 2026

    def table_config(self) -> ball_task.TaskConfig:
        """The thresholds `ball_task.frame_table` tags frames with."""
        return ball_task.TaskConfig(
            disagree_px=self.disagree_px,
            fast_px_per_frame=self.fast_px_per_frame,
            event_frames=self.event_frames,
        )


def frame_strata(
    table: FrameTable, detectors: Sequence[str], config: DesignConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each frame's primary stratum, whether it is a no-ball candidate, and full coverage.

    Args:
        table: From `ball_task.frame_table` over every detector.
        detectors: The detectors compared (all must be in the table).
        config: Thresholds.

    Returns:
        (primary stratum per frame (object array), no-ball candidate per
        frame - at least one detector has no ball - and whether every
        detector's track covers the frame).
    """
    n = len(table.frames)
    covered = np.ones(n, dtype=bool)
    for name in detectors:
        covered &= table.covered[name]
    has = np.array([table.has[name] for name in detectors]).reshape(len(detectors), n)
    any_has, all_has = has.any(axis=0), has.all(axis=0)
    apart = np.zeros(n)
    for i, a in enumerate(detectors):
        for b in detectors[i + 1 :]:
            gap = np.hypot(*(table.xy[a] - table.xy[b]).T)
            apart = np.maximum(apart, np.nan_to_num(gap))
    found = {
        "presence_disagree": any_has & ~all_has,
        "position_disagree": all_has & (apart > config.disagree_px),
        "no_ball": ~any_has,
    }
    for name in ("event", "far", "bridged", "near_fast"):
        found[name] = table.tags.get(name, np.zeros(n, dtype=bool))
    primary = np.full(n, "other", dtype=object)
    for name in reversed(PRIORITY[:-1]):
        primary[found[name]] = name
    return primary, ~all_has, covered


def clusters_of(
    tables: Sequence[FrameTable], detectors: Sequence[str], config: DesignConfig
) -> list[dict]:
    """The sampling units: full clusters of lattice frames every detector covers.

    A lattice frame has a frame number divisible by `run_stride`; cluster
    k holds lattice frames k*L .. k*L + L - 1 (L = `run_length`), so a
    cluster's id is fixed by the recording, not by where a stretch starts.
    A cluster missing any of its frames (a stretch edge, a frame some
    detector's track lacks) is left out of the population.

    Args:
        tables: One per stretch.
        detectors: The detectors compared.
        config: Lattice and thresholds.

    Returns:
        Clusters in time order: `{"id", "table", "indices", "frames",
        "pts", "stratum", "strata", "no_ball"}` (indices into the table;
        `pts` of the first frame; `strata` per frame; `no_ball` per frame).
    """
    stride, length = config.run_stride, config.run_length
    out: dict[int, dict] = {}
    for t, table in enumerate(tables):
        if not len(table.frames):
            continue
        primary, candidate, covered = frame_strata(table, detectors, config)
        on_lattice = (table.frames % stride == 0) & covered
        groups: dict[int, list[int]] = {}
        for i in np.flatnonzero(on_lattice):
            groups.setdefault(int(table.frames[i]) // (stride * length), []).append(int(i))
        for key, indices in groups.items():
            if len(indices) != length or key in out:
                continue
            strata = [str(primary[i]) for i in indices]
            out[key] = {
                "id": f"c{key:07d}",
                "table": t,
                "indices": indices,
                "frames": [int(table.frames[i]) for i in indices],
                "pts": float(table.pts[indices[0]]),
                "stratum": min(strata, key=PRIORITY.index),
                "strata": strata,
                "no_ball": [bool(candidate[i]) for i in indices],
            }
    return sorted(out.values(), key=lambda c: c["pts"])


def systematic(count: int, n: int, rng: random.Random) -> list[int]:
    """A systematic sample: n of `count` positions, each included with probability n/count.

    Args:
        count: Units, in the order to spread over (time).
        n: Units wanted.
        rng: The random start.

    Returns:
        Sorted positions; all of them when n >= count.
    """
    if n <= 0 or count <= 0:
        return []
    if n >= count:
        return list(range(count))
    step = count / n
    start = rng.random() * step
    return [int(math.floor(start + k * step)) for k in range(n)]


def allocate(sizes: Mapping[str, int], weights: Mapping[str, int], runs: int) -> dict[str, int]:
    """Shares clusters among strata by weight, never more than a stratum holds.

    Largest remainders break ties, then `PRIORITY` order; what a full
    stratum cannot take goes to the others.

    Args:
        sizes: Stratum -> clusters in the population.
        weights: Stratum -> weight (0 or missing: none).
        runs: Clusters to share.

    Returns:
        Stratum -> clusters to draw.
    """
    n = dict.fromkeys(sizes, 0)
    active = [h for h in PRIORITY if sizes.get(h, 0) > 0 and weights.get(h, 0) > 0]
    remaining = runs
    while remaining > 0 and active:
        total = sum(weights[h] for h in active)
        share = {h: remaining * weights[h] / total for h in active}
        base = {h: int(share[h]) for h in active}
        rest = remaining - sum(base.values())
        for h in sorted(active, key=lambda h: (base[h] - share[h], PRIORITY.index(h)))[:rest]:
            base[h] += 1
        given = 0
        for h in active:
            take = min(base[h], sizes[h] - n[h])
            n[h] += take
            given += take
        remaining -= given  # every round gives at least one: the shares sum to `remaining`
        active = [h for h in active if n[h] < sizes[h]]
    return n


def design(clusters: Sequence[dict], config: DesignConfig) -> tuple[list[dict], dict]:
    """Draws the control and the strata, tops up no-ball frames, records probabilities.

    Args:
        clusters: From `clusters_of`, in time order.
        config: Sizes, weights and seed.

    Returns:
        (chosen clusters, each a copy with `selected_by`, `why`
        ("control" when the control drew it, else its stratum) and
        `probability`; and the design summary for the task file).
    """
    rng = random.Random(config.seed)
    length = config.run_length
    total = len(clusters)
    by_stratum = {h: [c for c in clusters if c["stratum"] == h] for h in PRIORITY}
    sizes = {h: len(v) for h, v in by_stratum.items()}
    control_n = min(total, round(config.frames * config.control_fraction / length))
    control = {clusters[i]["id"] for i in systematic(total, control_n, rng)}
    hard_runs = max(0, math.ceil((config.frames - control_n * length) / length))
    wanted = allocate(sizes, dict(config.weights), hard_runs)
    seeds = {h: rng.random() for h in PRIORITY}

    def draw(h: str) -> set[str]:
        """Stratum h's systematic sample (its own seeded start)."""
        pool = by_stratum[h]
        return {pool[i]["id"] for i in systematic(len(pool), wanted[h], random.Random(seeds[h]))}

    drawn = {h: draw(h) for h in PRIORITY}
    by_id = {c["id"]: c for c in clusters}

    def no_ball_frames() -> int:
        """No-ball candidate frames over everything chosen."""
        chosen = control.union(*drawn.values())
        return sum(sum(by_id[k]["no_ball"]) for k in chosen)

    topped_up = 0
    for h in ("no_ball", "presence_disagree"):
        while no_ball_frames() < config.min_no_ball_frames and wanted[h] < sizes[h]:
            short = config.min_no_ball_frames - no_ball_frames()
            more = min(sizes[h] - wanted[h], max(1, math.ceil(short / length)))
            wanted[h] += more
            topped_up += more
            drawn[h] = draw(h)
    p_control = control_n / total if total else 0.0
    p_stratum = {h: (wanted[h] / sizes[h] if sizes[h] else 0.0) for h in PRIORITY}
    chosen = []
    for c in clusters:
        selected_by = ([CONTROL] if c["id"] in control else []) + (
            [c["stratum"]] if c["id"] in drawn[c["stratum"]] else []
        )
        if not selected_by:
            continue
        chosen.append(
            {
                **c,
                "selected_by": selected_by,
                "why": selected_by[0],
                "probability": 1.0 - (1.0 - p_control) * (1.0 - p_stratum[c["stratum"]]),
            }
        )
    achieved = no_ball_frames()
    summary = {
        "population": {
            "clusters": total,
            "frames": total * length,
            "lattice": f"frame numbers divisible by {config.run_stride}, "
            f"{length} per cluster, covered by every detector",
        },
        "control": {"clusters": control_n, "probability": p_control},
        "strata": {
            h: {"clusters": sizes[h], "drawn": wanted[h], "probability": p_stratum[h]}
            for h in PRIORITY
        },
        "no_ball": {
            "minimum": config.min_no_ball_frames,
            "achieved": achieved,
            "topped_up_clusters": topped_up,
            "met": achieved >= config.min_no_ball_frames,
        },
        "chosen_clusters": len(chosen),
        "chosen_frames": len(chosen) * length,
    }
    return chosen, summary


def _order(chosen: Sequence[dict], seed: int) -> list[dict]:
    """Orders clusters so every prefix mixes the groups (control and each stratum).

    Each group's clusters are shuffled and spaced evenly over [0, 1); the
    merge by position makes a half-finished task a half-sized mix.
    """
    rng = random.Random(seed + 1)
    groups: dict[str, list[dict]] = {}
    for c in chosen:
        groups.setdefault(c["why"], []).append(c)
    keyed = []
    for name in sorted(groups):
        members = groups[name]
        rng.shuffle(members)
        offset = rng.random()
        keyed += [((k + offset) / len(members), name, c["id"], c) for k, c in enumerate(members)]
    return [c for *_, c in sorted(keyed, key=lambda item: item[:3])]


def _block(pts: float, low: float, high: float, blocks: int) -> str:
    """The time block (q1..qN) a moment falls in."""
    if high <= low:
        return "q1"
    return f"q{min(blocks, 1 + int(blocks * (pts - low) / (high - low)))}"


def build(
    tables: Sequence[FrameTable],
    lookups: Mapping[str, ball_task.BallLookup],
    *,
    video_sha256: str,
    config: DesignConfig | None = None,
) -> tuple[list[dict], list[dict], dict]:
    """Chooses the frames and writes down how, and what each detector said.

    Args:
        tables: One per stretch, from `ball_task.frame_table` over every
            detector in `lookups`.
        lookups: detector -> its track.
        video_sha256: The recording's SHA-256, kept on every frame.
        config: The design.

    Returns:
        (samples for the label file - no reason, no prediction; entries
        for the hidden task file; the design summary).
    """
    config = config or DesignConfig()
    detectors = list(lookups)
    clusters = clusters_of(tables, detectors, config)
    chosen, summary = design(clusters, config)
    low = clusters[0]["pts"] if clusters else 0.0
    high = clusters[-1]["pts"] if clusters else 0.0
    samples, entries = [], []
    for r, cluster in enumerate(_order(chosen, config.seed), start=1):
        table = tables[cluster["table"]]
        block = _block(cluster["pts"], low, high, config.blocks)
        for position, i in enumerate(cluster["indices"]):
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
                    "run_id": cluster["id"],
                    "position": position,
                    "stratum": cluster["why"],
                    "selected_by": cluster["selected_by"],
                    "primary_stratum": cluster["stratum"],
                    "frame_stratum": cluster["strata"][position],
                    "no_ball_candidate": cluster["no_ball"][position],
                    "sampling_probability": round(cluster["probability"], 9),
                    "tags": table.tags_at(i),
                    "block": block,
                    "stretch": table.stretch.name,
                    "pts": pts,
                    "frame": frame,
                    "video_sha256": video_sha256,
                    "predictions": {
                        name: lookup.at(frame=frame) for name, lookup in lookups.items()
                    },
                }
            )
    return samples, entries, summary


def task_file(
    *,
    match_key: str,
    label_file: str,
    video_sha256: str,
    split: str,
    entries: list[dict],
    summary: Mapping,
    sources: Mapping[str, Sequence[str]],
    runs: Mapping[str, str],
    stretches: Sequence[ball_task.Stretch],
    config: DesignConfig,
    notes: Sequence[str] = (),
    created: str | None = None,
) -> dict:
    """The hidden task file (version 2): the design, every frame's why, every detector's answer.

    Args:
        match_key: The label file's match key.
        label_file: The label file's name.
        video_sha256: The recording.
        split: Its split (always "test" here).
        entries: From `build`.
        summary: The design summary from `build`.
        sources: detector -> run work folders its track was read from.
        runs: detector -> the staged match of its run.
        stretches: Where frames were chosen from.
        config: The design settings.
        notes: Plain caveats.
        created: ISO time; now when omitted.

    Returns:
        The task file as a dict (`ball_task.load_task` reads it).
    """
    task = ball_task.new_task_file(
        match_key=match_key,
        label_file=label_file,
        entries=entries,
        sources=sources,
        stretches=stretches,
        config=ball_task.TaskConfig(),
        notes=notes,
        created=created,
    )
    task["version"] = 2
    task["config"] = asdict(config)
    task["video_sha256"] = video_sha256
    task["split"] = split
    task["runs"] = {name: str(path) for name, path in runs.items()}
    task["design"] = dict(summary)
    return task
