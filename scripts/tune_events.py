"""CLI: sweep a few event-rule settings over a tracked run's saved candidates.

Usage:
    # Link every chunk once (minutes a chunk) and keep the result:
    python scripts/tune_events.py link <work folder> --cache DIR

    # Sweep the declared grid on the TRAINING recording, with blocked
    # cross-validation, and write the table and the chosen overrides:
    python scripts/tune_events.py sweep <work folder> --cache DIR \\
        --reference export.xlsx --clock-offset 1.99 --out DIR

    # Score frozen overrides against the shipped settings on any recording
    # (no selection is made - this is the one-time check on test recordings):
    python scripts/tune_events.py score <work folder> --cache DIR \\
        --reference export.xlsx --clock-offset 1.96 --overrides chosen.json --out DIR

    # Write a COPY of the work folder whose checkpoints carry the events
    # the overrides give, to re-stage from (`track_match.py --restage
    # --work-dir`); the run's own folder is never written:
    python scripts/tune_events.py rewrite <work folder> --cache DIR \\
        --overrides chosen.json --dest DIR

The event rules (`tracking.events`, `EventConfig`) were tuned on tracks from
the classic ball detector. Each tracked chunk keeps its ball candidates
(`tracking.replay`), so the rules can be run again on a run's tracks with
other settings in seconds a chunk once the ball is linked - and linking
depends only on ball and player settings, which this script never changes,
so each chunk is linked once and cached (`link`).

**What is swept** (`GRID`, declared here before any run): the three
settings that decide what counts as a kink in the ball's image path -
`min_kink_mps`, `min_kink_ratio` and `fit_seconds`. They are the ones that
read the detector's own output most directly: how noisy its positions are
(a heatmap peak and a blob centroid wobble differently) and how densely it
sees the ball (the hybrid sees more far-court frames). Everything after a
kink is found (who hit it, bounce or net) reads the court and the players,
which do not change with the detector. The shipped values are in the grid,
so "keep them" is always a possible answer.

**How it is scored.** Against a SwingVision export - a weak reference, so
every figure is agreement, never accuracy. Hits (each chunk's own stretch,
`ChunkWindow.owns`) pair one-to-one with the export's shots within
`--tolerance` seconds after `--clock-offset`, as `scripts/eval_tracker.py`
pairs shots (`evaluate.match_shots`); recall is counted by the export's
hitter end, precision by the tracker's. Bounces are read per export shot
that has a bounce: found when the tracker has a bounce on the same half
between that shot and the next (at most `BOUNCE_WINDOW_SECONDS`); a tracker
bounce is supported when it falls in such an interval on its half. Near
and far, hits and bounces, are kept apart throughout. These are event
counts, not the staged match's shots: staging adds inferred serves and
folds attempts, so stage (`rewrite`, then `track_match.py --restage`) and
run `eval_tracker.py` for the full picture.

**Selection.** The run's range is cut into `--folds` contiguous time
blocks (never shuffled). For each block, the setting with the best pooled
hit F1 on the *other* blocks is chosen and scored on the held-out block,
beside the shipped settings on the same block. The candidate written is
the setting with the best hit F1 over the whole training run (ties go to
the shipped settings, then to the grid's order); the cross-validation says
whether choosing that way beats the shipped settings on data it did not
choose on. Use `sweep` on the training recording only; `score` makes no
choice.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import pickle
import shutil
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from logging_config import configure_logging  # noqa: E402
from swingvision_import.config import ImportConfig  # noqa: E402
from swingvision_import.parse import SwingVisionParser  # noqa: E402
from swingvision_import.raw import RawShotRow  # noqa: E402
from tracking import evaluate, replay  # noqa: E402
from tracking.config import EventConfig, TrackerConfig  # noqa: E402

# Declared before any sweep was run; the shipped value of each is included.
GRID: dict[str, tuple[float, ...]] = {
    "min_kink_mps": (3.5, 4.5, 5.5),
    "min_kink_ratio": (0.25, 0.35, 0.45),
    "fit_seconds": (0.13, 0.17, 0.21),
}
SIDES = ("near", "far")
NET_Y_M = 11.885
BOUNCE_WINDOW_SECONDS = 3.0
LINKED_NAME = "chunk_{:04d}_linked.pkl"
# Files a re-stage reads from a work folder (candidate sidecars are not needed).
_RESTAGE_FILES = ("manifest.json", "calibration.json")


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------


def grid_settings(grid: Mapping[str, Sequence[float]] = GRID) -> list[dict[str, float]]:
    """Every combination of the grid, the shipped settings first.

    Args:
        grid: Setting name -> values to try.

    Returns:
        Override dicts; the first is the shipped values of every name.

    Raises:
        ValueError: When a name is not an `EventConfig` setting, or a
            shipped value is missing from its list.
    """
    shipped = EventConfig()
    baseline = {}
    for name, values in grid.items():
        if not hasattr(shipped, name):
            raise ValueError(f"{name} is not an EventConfig setting.")
        if getattr(shipped, name) not in values:
            raise ValueError(f"The grid for {name} leaves out its shipped value.")
        baseline[name] = getattr(shipped, name)
    names = list(grid)
    combos = [dict(zip(names, values)) for values in itertools.product(*grid.values())]
    return [baseline] + [combo for combo in combos if combo != baseline]


def config_with(overrides: Mapping[str, float], base: TrackerConfig | None = None) -> TrackerConfig:
    """The tracker settings with some event settings replaced.

    Args:
        overrides: `EventConfig` setting -> value.
        base: Settings to start from; the shipped ones when omitted.

    Returns:
        The settings.
    """
    base = base or TrackerConfig()
    return replace(base, events=replace(base.events, **dict(overrides)))


def label(overrides: Mapping[str, float]) -> str:
    """A short name for a setting, e.g. "min_kink_mps=4.5 fit_seconds=0.17"."""
    return " ".join(f"{name}={value:g}" for name, value in overrides.items())


def read_overrides(path: Path) -> dict[str, float]:
    """Reads the overrides a `sweep` wrote (or any {"events": {...}} file).

    Args:
        path: The JSON file.

    Returns:
        `EventConfig` setting -> value.

    Raises:
        ValueError: When the file has no "events" object or names an
            unknown setting.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    overrides = data.get("events") if isinstance(data, dict) else None
    if not isinstance(overrides, dict):
        raise ValueError(f"{path} has no 'events' object of overrides.")
    for name in overrides:
        if not hasattr(EventConfig(), name):
            raise ValueError(f"{path} names {name}, which is not an EventConfig setting.")
    return dict(overrides)


# --------------------------------------------------------------------------
# Linking, once
# --------------------------------------------------------------------------


def linked_chunks(work_dir: Path, cache: Path, log=print) -> list[replay.LinkedChunk]:
    """Every chunk of a run, linked - from the cache, linking what is missing.

    Args:
        work_dir: The run's work folder.
        cache: Where linked chunks are kept (`LINKED_NAME`); created.
        log: Called with a line per chunk linked.

    Returns:
        The linked chunks, in order.

    Raises:
        tracking.replay.SidecarError: When a chunk cannot be replayed.
        ValueError: When the work folder has no sidecars.
    """
    indexes = replay.sidecar_indexes(work_dir)
    if not indexes:
        raise ValueError(f"No candidate sidecars in {work_dir}.")
    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for index in indexes:
        path = cache / LINKED_NAME.format(index)
        key = _source_key(work_dir, index)
        linked = _cached(path, key)
        if linked is None:
            linked = replay.link_chunk(work_dir, index, TrackerConfig())
            path.write_bytes(pickle.dumps((key, linked), protocol=pickle.HIGHEST_PROTOCOL))
            log(f"Linked chunk {index}.")
        out.append(linked)
    return out


def _source_key(work_dir: Path, index: int) -> tuple:
    """What a cached linked chunk was made from: the run's folder and its sidecar's version.

    A cache pointed at another run, or at this run tracked again, must not
    hand back the old run's tracks under the same chunk number.
    """
    sidecar = replay.candidates_path(work_dir, index)
    stat = sidecar.stat()
    return (str(Path(work_dir).resolve()), index, stat.st_size, stat.st_mtime_ns)


def _cached(path: Path, key: tuple) -> replay.LinkedChunk | None:
    """The cached linked chunk at `path` if it was made from `key`, else None."""
    if not path.is_file():
        return None
    stored = pickle.loads(path.read_bytes())  # noqa: S301 - written by linked_chunks
    if isinstance(stored, tuple) and len(stored) == 2 and stored[0] == key:
        return stored[1]
    return None


# --------------------------------------------------------------------------
# Events under a setting
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Found:
    """A run's events under one setting, each in the chunk that owns it.

    Attributes:
        hits: (time, end) of every hit.
        bounces: (time, half, x, y) of every bounce.
    """

    hits: tuple[tuple[float, str], ...]
    bounces: tuple[tuple[float, str, float, float], ...]


def run_events(chunks: Sequence[replay.LinkedChunk], overrides: Mapping[str, float]) -> Found:
    """Runs the event rules on every linked chunk under one setting.

    Args:
        chunks: From `linked_chunks`.
        overrides: Event settings to replace.

    Returns:
        The hits and bounces each chunk owns.
    """
    config = config_with(overrides)
    hits, bounces = [], []
    for chunk in chunks:
        result = replay.replay_linked(chunk, config)
        window = result.window
        hits += [(h.pts, h.side) for h in result.events.hits if window.owns(h.pts)]
        bounces += [
            (b.pts, b.half, float(b.court_xy[0]), float(b.court_xy[1]))
            for b in result.events.bounces
            if window.owns(b.pts)
        ]
    return Found(tuple(sorted(hits)), tuple(sorted(bounces)))


# --------------------------------------------------------------------------
# Scoring, per time block and end
# --------------------------------------------------------------------------


def blocks(start: float, end: float, count: int) -> list[tuple[float, float]]:
    """Cuts [start, end] into `count` contiguous blocks of equal length.

    Args:
        start: First moment.
        end: Last moment.
        count: How many blocks (at least 1).

    Returns:
        (start, end) per block, in order.
    """
    count = max(1, int(count))
    step = (end - start) / count
    return [(start + k * step, start + (k + 1) * step) for k in range(count)]


def block_of(moment: float, edges: Sequence[tuple[float, float]]) -> int | None:
    """Which block a moment is in (the last block includes its end)."""
    for number, (low, high) in enumerate(edges):
        if low <= moment < high or (number == len(edges) - 1 and moment == high):
            return number
    return None


def _empty() -> dict[str, int]:
    """Zeroed counts for one block and end (internal)."""
    return {
        "ref_shots": 0,
        "ref_matched": 0,
        "hits": 0,
        "hits_matched": 0,
        "ref_bounces": 0,
        "ref_bounces_found": 0,
        "bounces": 0,
        "bounces_supported": 0,
    }


def side_of_y(y: float) -> str:
    """The court half a court y lies in."""
    return "far" if y > NET_Y_M else "near"


def score(
    reference: Sequence[RawShotRow],
    found: Found,
    edges: Sequence[tuple[float, float]],
    clock_offset: float,
    tolerance: float,
) -> dict:
    """Counts agreement with the reference, per block and per end.

    Args:
        reference: The export's shot rows (times on the export's clock).
        found: The tracker's events.
        edges: The time blocks (video clock); events outside them are not
            counted.
        clock_offset: Added to the export's times.
        tolerance: Hit pairing tolerance, seconds.

    Returns:
        {"blocks": [{end: counts}], "bounce_errors_m": {end: [...]}}:
        counts per block and end (see `_empty`), and the position error of
        every found bounce, by half.
    """
    low, high = edges[0][0], edges[-1][1]
    ref = evaluate.in_window(reference, low, high, clock_offset)
    ours = [
        RawShotRow(
            point_number=0,
            shot_number=n,
            player="",
            shot_type="",
            stroke=None,
            result=None,
            video_time=pts,
            hit_side=side,
        )
        for n, (pts, side) in enumerate(found.hits)
        if low <= pts <= high
    ]
    pairs = evaluate.match_shots(ref, ours, clock_offset, tolerance)
    matched_ref = {i for i, _ in pairs}
    matched_ours = {j for _, j in pairs}
    counts = [{side: _empty() for side in SIDES} for _ in edges]
    for i, row in enumerate(ref):
        number = block_of(row.video_time + clock_offset, edges)
        if number is None or row.hit_side not in SIDES:
            continue
        counts[number][row.hit_side]["ref_shots"] += 1
        counts[number][row.hit_side]["ref_matched"] += i in matched_ref
    for j, row in enumerate(ours):
        number = block_of(row.video_time, edges)
        if number is None or row.hit_side not in SIDES:
            continue
        counts[number][row.hit_side]["hits"] += 1
        counts[number][row.hit_side]["hits_matched"] += j in matched_ours
    # Bounces: each reference shot's flight, from it to the next shot.
    flights = []
    for i, row in enumerate(ref):
        if row.bounce_x is None or row.bounce_y is None:
            continue
        begin = row.video_time + clock_offset
        after = ref[i + 1].video_time + clock_offset if i + 1 < len(ref) else math.inf
        flights.append((begin, min(after, begin + BOUNCE_WINDOW_SECONDS), row))
    ours_bounces = [b for b in found.bounces if low <= b[0] <= high]
    supported = set()
    errors: dict[str, list[float]] = {side: [] for side in SIDES}
    for begin, finish, row in flights:
        half = side_of_y(row.bounce_y)
        number = block_of(begin, edges)
        if number is None:
            continue
        counts[number][half]["ref_bounces"] += 1
        inside = [k for k, b in enumerate(ours_bounces) if begin < b[0] <= finish and b[1] == half]
        supported.update(inside)
        if inside:
            counts[number][half]["ref_bounces_found"] += 1
            first = ours_bounces[inside[0]]
            errors[half].append(math.hypot(first[2] - row.bounce_x, first[3] - row.bounce_y))
    for k, b in enumerate(ours_bounces):
        number = block_of(b[0], edges)
        if number is None or b[1] not in SIDES:
            continue
        counts[number][b[1]]["bounces"] += 1
        counts[number][b[1]]["bounces_supported"] += k in supported
    return {"blocks": counts, "bounce_errors_m": errors}


def pooled(scored: Mapping, which: Iterable[int], sides: Iterable[str] = SIDES) -> dict[str, int]:
    """Adds up counts over some blocks and ends.

    Args:
        scored: From `score`.
        which: Block numbers.
        sides: Ends.

    Returns:
        The summed counts.
    """
    total = _empty()
    sides = tuple(sides)
    for number in which:
        for side in sides:
            for key, value in scored["blocks"][number][side].items():
                total[key] += value
    return total


def ratio(hits: int, total: int) -> float | None:
    """hits / total, or None when there is nothing to measure."""
    return hits / total if total else None


def measures(counts: Mapping[str, int]) -> dict:
    """Recall, precision and F1 of hits and bounces, with their counts.

    Args:
        counts: From `pooled`.

    Returns:
        Each measure as {"hits": n, "total": d, "value": n/d or None},
        and the hit and bounce F1 (None when undefined).
    """

    def part(n: int, d: int) -> dict:
        return {"hits": n, "total": d, "value": ratio(n, d)}

    out = {
        "hit_recall": part(counts["ref_matched"], counts["ref_shots"]),
        "hit_precision": part(counts["hits_matched"], counts["hits"]),
        "bounce_recall": part(counts["ref_bounces_found"], counts["ref_bounces"]),
        "bounce_precision": part(counts["bounces_supported"], counts["bounces"]),
    }
    for kind in ("hit", "bounce"):
        r, p = out[f"{kind}_recall"]["value"], out[f"{kind}_precision"]["value"]
        out[f"{kind}_f1"] = None if not r or not p else 2 * r * p / (r + p)
    return out


def summary(scored: Mapping, which: Iterable[int]) -> dict:
    """Measures over some blocks: both ends together, then each end.

    Args:
        scored: From `score`.
        which: Block numbers.

    Returns:
        {"all": measures, "near": measures, "far": measures}.
    """
    which = tuple(which)
    out = {"all": measures(pooled(scored, which))}
    for side in SIDES:
        out[side] = measures(pooled(scored, which, (side,)))
    return out


def _f1(scored: Mapping, which: Iterable[int]) -> float:
    """Pooled hit F1 over some blocks, 0 when undefined (internal)."""
    return measures(pooled(scored, which))["hit_f1"] or 0.0


def best(table: Sequence[Mapping], which: Iterable[int]) -> int:
    """The row with the highest pooled hit F1 over some blocks.

    Ties go to the earliest row - the shipped settings are row 0.

    Args:
        table: Rows with a "scored" entry, in grid order.
        which: Block numbers.

    Returns:
        The row's position.
    """
    which = tuple(which)
    scores = [_f1(row["scored"], which) for row in table]
    top = max(scores)
    return next(k for k, value in enumerate(scores) if value >= top - 1e-12)


def cross_validate(table: Sequence[Mapping], folds: int) -> dict:
    """Blocked cross-validation of choosing by hit F1.

    Args:
        table: Rows with "settings" and "scored", the shipped settings
            first.
        folds: How many blocks the run was cut into.

    Returns:
        "folds": per held-out block, the setting chosen on the others and
        both its and the shipped settings' measures there; "pooled": the
        held-out counts added up over the folds, chosen vs shipped;
        "folds_better" / "folds_worse": folds whose held-out hit F1 rose or
        fell.
    """
    rows, chosen_total, shipped_total = [], _empty(), _empty()
    better = worse = 0
    for held in range(folds):
        train = [k for k in range(folds) if k != held]
        pick = best(table, train)
        chosen, shipped = table[pick]["scored"], table[0]["scored"]
        for key, value in pooled(chosen, (held,)).items():
            chosen_total[key] += value
        for key, value in pooled(shipped, (held,)).items():
            shipped_total[key] += value
        mine, theirs = _f1(chosen, (held,)), _f1(shipped, (held,))
        better += mine > theirs + 1e-12
        worse += mine < theirs - 1e-12
        rows.append(
            {
                "held_out_block": held,
                "chosen": table[pick]["settings"],
                "chosen_is_shipped": pick == 0,
                "chosen_held_out": summary(chosen, (held,)),
                "shipped_held_out": summary(shipped, (held,)),
            }
        )
    return {
        "folds": rows,
        "pooled": {"chosen": measures(chosen_total), "shipped": measures(shipped_total)},
        "folds_better": better,
        "folds_worse": worse,
    }


# --------------------------------------------------------------------------
# Reading the inputs
# --------------------------------------------------------------------------


def run_range(chunks: Sequence[replay.LinkedChunk]) -> tuple[float, float]:
    """The run's tracked range: first chunk's start to last chunk's end."""
    return chunks[0].checkpoint.window.start, chunks[-1].checkpoint.window.end


def reference_rows(path: Path) -> list[RawShotRow]:
    """The export's shot rows."""
    return SwingVisionParser(ImportConfig()).parse(path).shots


def code_version() -> str | None:
    """The repository's commit and whether the tree has changes, or None."""
    try:
        head = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return head + ("+changes" if dirty else "")


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


@dataclass
class _Job:
    """One setting to replay in a worker (internal)."""

    cache: Path
    indexes: list[int]
    settings: dict = field(default_factory=dict)


def _replay_job(job: _Job) -> Found:
    """Replays one setting from the cache (runs in a worker process)."""
    chunks = [
        pickle.loads((job.cache / LINKED_NAME.format(i)).read_bytes())[1]  # noqa: S301
        for i in job.indexes
    ]
    return run_events(chunks, job.settings)


def replay_settings(
    chunks: Sequence[replay.LinkedChunk],
    cache: Path,
    settings: Sequence[Mapping[str, float]],
    workers: int,
) -> list[Found]:
    """Replays every setting, in worker processes when asked.

    Args:
        chunks: The linked chunks (already in `cache`).
        cache: Their cache folder.
        settings: The settings to try.
        workers: Processes to use; 1 runs here, one after another.

    Returns:
        The events, in the order of `settings`.
    """
    if workers <= 1:
        return [run_events(chunks, one) for one in settings]
    indexes = [chunk.checkpoint.window.index for chunk in chunks]
    jobs = [_Job(cache, indexes, dict(one)) for one in settings]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_replay_job, jobs))


def _bounce_spread(scored: Mapping) -> dict:
    """Median bounce position error per half (internal)."""
    return {
        side: {
            "n": len(values),
            "median_m": None if not values else round(sorted(values)[len(values) // 2], 3),
        }
        for side, values in scored["bounce_errors_m"].items()
    }


def sweep(args: argparse.Namespace) -> dict:
    """The `sweep` command: grid, cross-validation, the chosen overrides.

    Args:
        args: Parsed arguments.

    Returns:
        The results written to `<out>/sweep.json`.
    """
    chunks = linked_chunks(args.work_dir, args.cache)
    start, end = run_range(chunks)
    edges = blocks(start, end, args.folds)
    reference = reference_rows(args.reference)
    settings = grid_settings()
    found = replay_settings(chunks, args.cache, settings, args.workers)
    table = []
    for one, events in zip(settings, found):
        scored = score(reference, events, edges, args.clock_offset, args.tolerance)
        table.append(
            {
                "settings": one,
                "scored": scored,
                "whole_run": summary(scored, range(len(edges))),
                "bounce_error_m": _bounce_spread(scored),
            }
        )
    pick = best(table, range(len(edges)))
    validation = cross_validate(table, len(edges))
    results = {
        "work_dir": str(args.work_dir),
        "reference": str(args.reference),
        "clock_offset": args.clock_offset,
        "tolerance": args.tolerance,
        "range": [start, end],
        "blocks": edges,
        "grid": {name: list(values) for name, values in GRID.items()},
        "code": code_version(),
        "table": [
            {key: row[key] for key in ("settings", "whole_run", "bounce_error_m")}
            | {"blocks": row["scored"]["blocks"]}
            for row in table
        ],
        "chosen": table[pick]["settings"],
        "chosen_is_shipped": pick == 0,
        "cross_validation": validation,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sweep.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (args.out / "chosen_overrides.json").write_text(
        json.dumps(
            {
                "events": table[pick]["settings"],
                "note": (
                    "Chosen by tune_events.py sweep on the training recording; not a "
                    "shipped default."
                ),
                "source": str(args.work_dir),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    for line in sweep_lines(results):
        print(line)
    return results


def _fmt(part: Mapping) -> str:
    """One measure as "n/d (p%)" (internal)."""
    value = part["value"]
    shown = "n/a" if value is None else f"{value:.0%}"
    return f"{part['hits']}/{part['total']} ({shown})"


def measure_lines(name: str, scored_summary: Mapping) -> list[str]:
    """Printable lines for one setting's measures, both ends then each end.

    Args:
        name: What it is.
        scored_summary: From `summary`.

    Returns:
        The lines.
    """
    lines = [f"{name}:"]
    for side in ("all", *SIDES):
        m = scored_summary[side]
        lines.append(
            f"  {side:4} hits recall {_fmt(m['hit_recall'])}, precision "
            f"{_fmt(m['hit_precision'])}; bounces recall {_fmt(m['bounce_recall'])}, "
            f"precision {_fmt(m['bounce_precision'])}"
        )
    return lines


def sweep_lines(results: Mapping) -> list[str]:
    """Printable lines for a sweep.

    Args:
        results: From `sweep`.

    Returns:
        The table's top rows by hit F1, the cross-validation and the choice.
    """
    lines = [
        "Agreement with a SwingVision export (a weak reference, not accuracy).",
        f"{len(results['table'])} settings; blocks: "
        + ", ".join(f"{a:.0f}-{b:.0f}s" for a, b in results["blocks"]),
    ]
    ranked = sorted(results["table"], key=lambda row: -(row["whole_run"]["all"]["hit_f1"] or 0.0))
    for row in ranked[:5]:
        lines += measure_lines(label(row["settings"]), row["whole_run"])
    shipped = results["table"][0]
    lines += measure_lines("shipped " + label(shipped["settings"]), shipped["whole_run"])
    validation = results["cross_validation"]
    lines.append(
        f"Blocked cross-validation: held-out hit F1 rose in {validation['folds_better']} and "
        f"fell in {validation['folds_worse']} of {len(validation['folds'])} folds."
    )
    for fold in validation["folds"]:
        lines.append(f"  block {fold['held_out_block']}: chose {label(fold['chosen'])}")
    lines += _pooled_lines(validation)
    lines.append(f"Chosen over the whole run: {label(results['chosen'])}.")
    return lines


def _pooled_lines(validation: Mapping) -> list[str]:
    """Printable held-out totals (internal)."""
    out = []
    for name in ("chosen", "shipped"):
        m = validation["pooled"][name]
        out.append(
            f"  held out, {name}: hits recall {_fmt(m['hit_recall'])}, precision "
            f"{_fmt(m['hit_precision'])}; bounces recall {_fmt(m['bounce_recall'])}, "
            f"precision {_fmt(m['bounce_precision'])}"
        )
    return out


def score_command(args: argparse.Namespace) -> dict:
    """The `score` command: shipped settings vs frozen overrides, no choice.

    Args:
        args: Parsed arguments.

    Returns:
        The results written to `<out>/score.json`.
    """
    overrides = read_overrides(args.overrides)
    chunks = linked_chunks(args.work_dir, args.cache)
    start, end = run_range(chunks)
    edges = blocks(start, end, 1)
    reference = reference_rows(args.reference)
    shipped = {name: getattr(EventConfig(), name) for name in overrides}
    found = replay_settings(chunks, args.cache, [shipped, overrides], args.workers)
    results = {
        "work_dir": str(args.work_dir),
        "reference": str(args.reference),
        "clock_offset": args.clock_offset,
        "tolerance": args.tolerance,
        "range": [start, end],
        "code": code_version(),
        "overrides": overrides,
    }
    for name, events in zip(("shipped", "candidate"), found):
        scored = score(reference, events, edges, args.clock_offset, args.tolerance)
        results[name] = {
            "measures": summary(scored, (0,)),
            "bounce_error_m": _bounce_spread(scored),
        }
        for line in measure_lines(name, results[name]["measures"]):
            print(line)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "score.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def rewrite(args: argparse.Namespace) -> Path:
    """The `rewrite` command: a work-folder copy with replayed checkpoints.

    Args:
        args: Parsed arguments.

    Returns:
        The new work folder (`<dest>/<the run's folder name>`).

    Raises:
        ValueError: When the destination is the run's own folder or already
            holds checkpoints.
    """
    from tracking.pipeline import CheckpointStore

    overrides = read_overrides(args.overrides) if args.overrides else {}
    source = Path(args.work_dir).resolve()
    target = (Path(args.dest) / source.name).resolve()
    if target == source:
        raise ValueError("The destination is the run's own work folder; give another.")
    if target.exists() and any(target.glob("chunk_*.pkl")):
        raise ValueError(f"{target} already holds checkpoints; give an empty destination.")
    target.mkdir(parents=True, exist_ok=True)
    for name in _RESTAGE_FILES:
        if (source / name).is_file():
            shutil.copy2(source / name, target / name)
    store = CheckpointStore(target)
    config = config_with(overrides)
    for chunk in linked_chunks(source, args.cache):
        store.save_chunk(replay.replayed_checkpoint(replay.replay_linked(chunk, config)))
    (target / "tune_events.json").write_text(
        json.dumps({"source": str(source), "events": overrides}, indent=2), encoding="utf-8"
    )
    print(f"Wrote {target} ({label(overrides) or 'shipped settings'}).")
    return target


def build_parser() -> argparse.ArgumentParser:
    """Builds the argument parser.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("work_dir", type=Path, help="The tracking run's checkpoint folder.")
        sub.add_argument("--cache", type=Path, required=True, help="Where linked chunks live.")

    def scoring(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--reference", type=Path, required=True, help="SwingVision .xlsx")
        sub.add_argument("--clock-offset", type=float, required=True)
        sub.add_argument("--tolerance", type=float, default=0.15, help="hit pairing, seconds")
        sub.add_argument("--out", type=Path, required=True, help="Folder for the results.")
        sub.add_argument("--workers", type=int, default=1, help="Processes for replays.")

    common(commands.add_parser("link", help="Link every chunk once and cache it."))
    one = commands.add_parser("sweep", help="Sweep GRID with blocked cross-validation.")
    common(one)
    scoring(one)
    one.add_argument("--folds", type=int, default=5, help="Contiguous time blocks.")
    two = commands.add_parser("score", help="Shipped vs frozen overrides; no choice.")
    common(two)
    scoring(two)
    two.add_argument("--overrides", type=Path, required=True)
    three = commands.add_parser("rewrite", help="A work-folder copy with replayed events.")
    common(three)
    three.add_argument("--overrides", type=Path, default=None, help="Shipped when omitted.")
    three.add_argument("--dest", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Runs a command.

    Args:
        argv: Arguments; the process's own when omitted.

    Returns:
        0 on success, 2 on a problem the user can fix.
    """
    args = build_parser().parse_args(argv)
    configure_logging()
    try:
        if args.command == "link":
            chunks = linked_chunks(args.work_dir, args.cache)
            print(f"{len(chunks)} chunk(s) linked in {args.cache}.")
        elif args.command == "sweep":
            sweep(args)
        elif args.command == "score":
            score_command(args)
        else:
            rewrite(args)
    except (ValueError, OSError, replay.SidecarError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
