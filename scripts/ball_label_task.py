"""Make a blind ball-labelling task for the labelling tool, and score detectors on it.

    # Choose frames from held-out stretches, reading several detectors' runs:
    python scripts/ball_label_task.py make <staged match.json> \
        --labels-dir C:/somewhere/outside/the/repo \
        --stretches stretches.json \
        --source classic=<run work folder> --source v2_learned=<run work folder> ... \
        --pair classic,v2_learned --pair classic,v2_hybrid \
        [--export match.xlsx --clock-offset 1.99] [--frames 1100]

    # Any recording registered as TEST, from one tracked run per detector
    # (`tracking.blind_task`: clusters, a uniform control, hard-case strata,
    # a no-ball minimum, sampling probabilities):
    python scripts/ball_label_task.py make-test \
        --run hybrid=<hybrid staged.json> --run learned=<learned staged.json> \
        --run classic=<classic staged.json> \
        --labels-dir C:/somewhere/outside/the/repo \
        [--work hybrid=<work folder> ...] [--label-run hybrid] \
        [--frames 600] [--min-no-ball 150] [--control-fraction 0.25]

    # After labelling: score every detector (or any run made later) by stratum:
    python scripts/ball_label_task.py score <labels.json> [--task <task.json>] \
        [--source v3=<run work folder> ...] [--json results.json]

`make` writes two files into --labels-dir: the label file the labelling tool
opens (`<match>.labels.json`, or `<match>.<sha256[:12]>.labels.json` when
another recording's file already has the plain name - label files are bound
to the recording's SHA-256, not to the staged file's name; marked `blind`,
so the tool shows no detector's answer and no reason a frame was chosen), and the task file
(`<match>.task.json`) holding why each frame was chosen and what every
detector said there - never sent to the labelling page. It refuses to
overwrite a label file that already holds labels.

The staged match only ties the label file to the recording (its video path,
calibration and match key); the frames come from the stretches and the runs
given here. `--stretches` is a JSON list of `{"block", "start", "end",
"name"}` (PTS seconds); `--source NAME=FOLDER` may repeat a name to join
runs of one detector over different stretches. Hits come from a SwingVision
export (`--export`, its times shifted by `--clock-offset` onto the video's
clock) and bounces from every run's own checkpoints.

`score` refuses a task file for another recording than the label file's,
and, with `--pending`, a label file for another recording than that staged
match's; a label file that names no recording is scored with a note.
`score` reads each detector's ball from its run folders by timestamp, so a
detector run after labelling (a future model) is scored the same way:
`--source v3=<folder>` adds it, or replaces a name the task already has.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from logging_config import configure_logging  # noqa: E402
from swingvision_import.config import ImportConfig  # noqa: E402
from swingvision_import.parse import SwingVisionParser  # noqa: E402
from swingvision_import.review import load_pending  # noqa: E402
from tracking import ball_task, benchmark, blind_task  # noqa: E402


def _sources(values: Sequence[str]) -> dict[str, list[str]]:
    """`NAME=FOLDER` arguments as name -> folders, in the order given."""
    out: dict[str, list[str]] = {}
    for value in values:
        name, sep, folder = value.partition("=")
        if not sep or not name or not folder:
            raise ValueError(f"--source wants NAME=FOLDER, not {value!r}.")
        out.setdefault(name.strip(), []).append(folder.strip())
    return out


def _pairs(values: Sequence[str]) -> list[tuple[str, str]]:
    """`A,B` arguments as pairs."""
    out = []
    for value in values:
        parts = [p.strip() for p in value.split(",")]
        if len(parts) != 2 or not all(parts):
            raise ValueError(f"--pair wants A,B, not {value!r}.")
        out.append((parts[0], parts[1]))
    return out


def load_sources(sources: dict[str, list[str]], loader=None):
    """Reads every detector's ball and bounces from its run folders.

    Args:
        sources: detector -> run work folders (the folder holding
            `chunk_*.pkl`, or a folder whose only subfolder holds them).
        loader: folder -> (ball lookup, bounces, nets); the checkpoint
            reader by default.

    Returns:
        (detector -> merged lookup, every bounce moment).

    Raises:
        ValueError: If a folder has no readable checkpoints.
    """
    loader = loader or benchmark.load_checkpoint_events
    lookups, bounces = {}, []
    for name, folders in sources.items():
        found = []
        for folder in folders:
            path = Path(folder)
            if path.is_dir() and not list(path.glob("chunk_*.pkl")):
                inner = [p for p in path.iterdir() if p.is_dir() and list(p.glob("chunk_*.pkl"))]
                if len(inner) == 1:
                    path = inner[0]
            ball, found_bounces, _ = loader(path)
            if ball is None:
                raise ValueError(f"No readable ball checkpoints in {folder}.")
            found.append(ball)
            bounces.extend(b["pts"] for b in found_bounces)
        lookups[name] = ball_task.merge_lookups(found)
    return lookups, sorted(bounces)


def _end_of(record):
    """(x, y) -> image half, from the staged match's calibration."""
    view = benchmark.tracker_view(record, read_checkpoints=False)
    return view.image_end


def make(args: argparse.Namespace, loader=None) -> int:
    """The `make` command.

    Args:
        args: Parsed arguments.
        loader: Checkpoint reader; tests inject one.

    Returns:
        0.

    Raises:
        ValueError: On a problem with the inputs, or an existing label
            file that already holds labels.
    """
    record = load_pending(args.pending)
    if not record.tracking or record.tracking.get("shots") is None:
        raise ValueError(f"{args.pending.name} was not staged by the tracker.")
    config = benchmark.BenchmarkConfig(labels_dir=args.labels_dir)
    # Bound to the recording: a file of the same staged name for another
    # recording is never reused or overwritten (`benchmark.label_path`).
    label_path, existing, _ = benchmark.open_labels(config, record)
    task_path = label_path.with_name(label_path.name.replace(".labels.json", ".task.json"))
    if existing is not None:
        if existing["ball"] or existing["events"] or existing["points"]:
            raise ValueError(
                f"{label_path} already holds labels; move it aside to make a new task."
            )
    stretches = [
        ball_task.Stretch(
            block=str(s["block"]),
            start=float(s["start"]),
            end=float(s["end"]),
            name=str(s.get("name", "")),
        )
        for s in json.loads(Path(args.stretches).read_text(encoding="utf-8"))
    ]
    lookups, bounces = load_sources(_sources(args.source), loader)
    events = list(bounces)
    if args.export is not None:
        export = SwingVisionParser(ImportConfig()).parse(args.export)
        events += [
            float(shot.video_time) + args.clock_offset
            for shot in export.shots
            if shot.video_time is not None
        ]
    task_config = ball_task.TaskConfig(
        frames=args.frames,
        seed=args.seed,
        block_weights=tuple(
            (name, int(folders[-1])) for name, folders in _sources(args.block_weight).items()
        ),
    )
    end_of = _end_of(record)
    tables = [
        ball_task.frame_table(
            stretch,
            lookups,
            end_of=end_of,
            events=events,
            pairs=_pairs(args.pair),
            config=task_config,
        )
        for stretch in stretches
    ]
    samples, entries = ball_task.build_task(tables, lookups, task_config)
    split = benchmark.assign_split(config, record, "test")
    data = benchmark.new_label_file(
        record,
        benchmark.TrackerView(
            rows=[],
            host=(record.tracking.get("settings") or {}).get("host_name", ""),
            guest=(record.tracking.get("settings") or {}).get("guest_name", ""),
        ),
        samples,
        split=split,
        config=config,
    )
    data["blind"] = True
    data["sampling"]["strata"] = {}  # why frames were chosen stays in the task file
    data["sampling"]["config"] = {"task_file": task_path.name}
    benchmark.save_labels(label_path, data)
    task = ball_task.new_task_file(
        match_key=benchmark.match_key(record),
        label_file=label_path.name,
        entries=entries,
        sources=_sources(args.source),
        stretches=stretches,
        config=task_config,
        notes=args.note or [],
    )
    task["video_sha256"] = benchmark.record_checksum(record)
    ball_task.save_json(task_path, task)
    summary = task["counts"]
    print(f"Label file: {label_path}")
    print(f"Task file (hidden from the labeller): {task_path}")
    print(f"{summary['frames']} frames in {summary['runs']} runs.")
    print("By stratum: " + ", ".join(f"{k} {v}" for k, v in summary["by_stratum"].items()))
    print("By block:   " + ", ".join(f"{k} {v}" for k, v in summary["by_block"].items()))
    return 0


def _runs(values: Sequence[str]) -> dict[str, Path]:
    """`NAME=STAGED_JSON` arguments as name -> path, each name once."""
    out: dict[str, Path] = {}
    for value in values:
        name, sep, path = value.partition("=")
        name, path = name.strip(), path.strip()
        if not sep or not name or not path:
            raise ValueError(f"--run wants NAME=STAGED_JSON, not {value!r}.")
        if name in out:
            raise ValueError(f"--run {name} is given twice; one run per detector.")
        out[name] = Path(path)
    return out


def _stretches_of(record, path: Path | None) -> list[ball_task.Stretch]:
    """The stretches to sample: a --stretches file, else the run's stretches of play."""
    if path is not None:
        return [
            ball_task.Stretch(
                block=str(s.get("block", "match")),
                start=float(s["start"]),
                end=float(s["end"]),
                name=str(s.get("name", "")),
            )
            for s in json.loads(Path(path).read_text(encoding="utf-8"))
        ]
    tracking = record.tracking or {}
    active = (tracking.get("dead_time") or {}).get("active") or []
    if not active and tracking.get("range"):
        active = [tracking["range"]]
    if not active:
        raise ValueError("The staged match has no stretches of play; pass --stretches.")
    return [
        ball_task.Stretch("match", float(a), float(b), f"play{k:04d}")
        for k, (a, b) in enumerate(active, start=1)
    ]


def make_test(args: argparse.Namespace, loader=None) -> int:
    """The `make-test` command: a blind task for any test recording (`blind_task`).

    Args:
        args: Parsed arguments.
        loader: Checkpoint reader; tests inject one.

    Returns:
        0.

    Raises:
        ValueError: On a problem with the inputs (including a recording
            that is not in the test split), or an existing label file that
            already holds labels.
    """
    runs = _runs(args.run)
    if len(runs) < 2:
        raise ValueError("A blind task compares detectors: give two or more --run NAME=STAGED.")
    records = {name: load_pending(path) for name, path in runs.items()}
    for name, record in records.items():
        if not record.tracking or record.tracking.get("shots") is None:
            raise ValueError(f"--run {name}: {runs[name].name} was not staged by the tracker.")
    config = benchmark.BenchmarkConfig(labels_dir=args.labels_dir)
    checksums = {
        name: blind_task.require_test_split(config, record) for name, record in records.items()
    }
    if len(set(checksums.values())) != 1:
        shown = ", ".join(f"{n} {c[:12]}" for n, c in checksums.items())
        raise ValueError(f"The runs are not of one recording ({shown}).")
    label_name = args.label_run or next(iter(runs))
    if label_name not in records:
        raise ValueError(f"--label-run {label_name} is not one of the --run names.")
    record = records[label_name]
    sha = checksums[label_name]
    # Bound to the recording: a file of the same staged name for another
    # recording is never reused or overwritten (`benchmark.label_path`).
    label_path, existing, _ = benchmark.open_labels(config, record)
    task_path = label_path.with_name(label_path.name.replace(".labels.json", ".task.json"))
    if existing is not None:
        if existing["ball"] or existing["events"] or existing["points"]:
            raise ValueError(
                f"{label_path} already holds labels; move it aside to make a new task."
            )
    overrides = _sources(args.work)
    sources = {}
    for name, run_record in records.items():
        folder = (run_record.tracking.get("run") or {}).get("work_folder")
        sources[name] = overrides.get(name) or ([folder] if folder else [])
        if not sources[name]:
            raise ValueError(f"--run {name} names no work folder; pass --work {name}=FOLDER.")
    unknown = set(overrides) - set(records)
    if unknown:
        raise ValueError(f"--work names a detector with no --run: {', '.join(sorted(unknown))}.")
    lookups, bounces = load_sources(sources, loader)
    hits = [
        float(row["video_time"])
        for run_record in records.values()
        for row in run_record.tracking["shots"]
        if row.get("video_time") is not None
    ]
    design = blind_task.DesignConfig(
        frames=args.frames,
        min_no_ball_frames=args.min_no_ball,
        control_fraction=args.control_fraction,
        run_length=args.run_length,
        run_stride=args.run_stride,
        seed=args.seed,
    )
    stretches = _stretches_of(record, args.stretches)
    end_of = _end_of(record)
    tables = [
        ball_task.frame_table(
            stretch,
            lookups,
            end_of=end_of,
            events=sorted(bounces + hits),
            config=design.table_config(),
        )
        for stretch in stretches
    ]
    samples, entries, summary = blind_task.build(tables, lookups, video_sha256=sha, config=design)
    if not samples:
        raise ValueError("No frame is covered by every run inside the stretches; nothing to label.")
    data = benchmark.new_label_file(
        record,
        benchmark.TrackerView(
            rows=[],
            host=(record.tracking.get("settings") or {}).get("host_name", ""),
            guest=(record.tracking.get("settings") or {}).get("guest_name", ""),
        ),
        samples,
        split="test",
        config=config,
    )
    data["blind"] = True
    data["sampling"]["strata"] = {}  # why frames were chosen stays in the task file
    data["sampling"]["config"] = {"task_file": task_path.name}
    benchmark.save_labels(label_path, data)
    notes = list(args.note or [])
    if not summary["no_ball"]["met"]:
        notes.append(
            f"Only {summary['no_ball']['achieved']} no-ball candidate frames could be chosen "
            f"(minimum {summary['no_ball']['minimum']}): the population holds no more."
        )
    task = blind_task.task_file(
        match_key=benchmark.match_key(record),
        label_file=label_path.name,
        video_sha256=sha,
        split="test",
        entries=entries,
        summary=summary,
        sources=sources,
        runs={name: str(path) for name, path in runs.items()},
        stretches=stretches,
        config=design,
        notes=notes,
    )
    ball_task.save_json(task_path, task)
    counted = task["counts"]
    print(f"Label file: {label_path}")
    print(f"Task file (hidden from the labeller): {task_path}")
    print(
        f"{counted['frames']} frames in {counted['runs']} clusters from "
        f"{summary['population']['clusters']} in the population."
    )
    print(
        f"No-ball candidate frames: {summary['no_ball']['achieved']} "
        f"(minimum {summary['no_ball']['minimum']})."
    )
    print("By stratum: " + ", ".join(f"{k} {v}" for k, v in counted["by_stratum"].items()))
    print(f"Open {runs[label_name].name} from the pending folder in the labelling tool (#/label).")
    return 0


def score(args: argparse.Namespace, loader=None) -> dict:
    """The `score` command.

    Args:
        args: Parsed arguments.
        loader: Checkpoint reader; tests inject one.

    Returns:
        The result (`ball_task.score_task`), also printed.
    """
    labels = benchmark.load_labels(args.labels)
    labelled = benchmark.label_recording(labels)
    if labelled is None:
        print(
            f"Note: {args.labels.name} does not say which recording it labels (an older "
            "file); it is scored by its name only, and it is never used for training."
        )
    record = load_pending(args.pending) if args.pending is not None else None
    if record is not None:
        note = benchmark.check_label_file_for(labels, record, name=args.labels.name)
        if note and labelled is not None:
            print(f"Note: {note}")
    task_path = args.task or args.labels.with_name(
        args.labels.name.replace(".labels.json", ".task.json")
    )
    task = ball_task.load_task(task_path)
    tasked = task.get("video_sha256")
    if labelled is not None and benchmark.is_sha256(tasked) and tasked != labelled:
        raise ValueError(
            f"The task file {task_path.name} is for another recording ({tasked[:16]}...) than "
            f"the label file ({labelled[:16]}...); nothing was scored."
        )
    sources = {name: list(paths) for name, paths in task["sources"].items()}
    sources.update(_sources(args.source))
    lookups, _ = load_sources(sources, loader)
    end_of = None
    if record is not None:
        end_of = _end_of(record)
    result = ball_task.score_task(
        labels,
        task,
        lookups,
        end_of=end_of,
        compare_px=args.compare_px,
        resamples=args.resamples,
        seed=args.seed,
        min_no_ball=args.min_no_ball,
    )
    result["sources"] = sources
    print("\n".join(ball_task.report_lines(result)))
    if args.json is not None:
        args.json.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"Results written to {args.json}")
    return result


def build_parser() -> argparse.ArgumentParser:
    """The command line.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    m = commands.add_parser("make", help="choose frames and write the label and task files")
    m.add_argument("pending", type=Path, help="the staged match the labelling tool opens")
    m.add_argument("--labels-dir", type=Path, required=True, help="where to write (not the repo)")
    m.add_argument("--stretches", type=Path, required=True, help="JSON list of stretches")
    m.add_argument("--source", action="append", default=[], help="NAME=RUN_FOLDER (repeatable)")
    m.add_argument("--pair", action="append", default=[], help="A,B: disagreement pair")
    m.add_argument("--export", type=Path, help="SwingVision .xlsx, for hit times")
    m.add_argument("--clock-offset", type=float, default=0.0, help="added to the export's times")
    m.add_argument("--frames", type=int, default=1100, help="frames to choose")
    m.add_argument("--seed", type=int, default=11)
    m.add_argument(
        "--block-weight", action="append", default=[], help="BLOCK=N: runs per turn (default 1)"
    )
    m.add_argument("--note", action="append", help="a caveat kept in the task file")
    t = commands.add_parser(
        "make-test", help="a blind task for any test recording, from one tracked run per detector"
    )
    t.add_argument(
        "--run", action="append", default=[], help="NAME=STAGED_JSON, one per detector (2+)"
    )
    t.add_argument("--labels-dir", type=Path, required=True, help="where to write (not the repo)")
    t.add_argument(
        "--work", action="append", default=[], help="NAME=WORK_FOLDER: where its checkpoints are"
    )
    t.add_argument("--label-run", help="the run whose staged match the tool opens (first --run)")
    t.add_argument("--stretches", type=Path, help="JSON list of stretches (default: play)")
    t.add_argument("--frames", type=int, default=600, help="frames to choose")
    t.add_argument("--min-no-ball", type=int, default=150, help="no-ball candidate frames, least")
    t.add_argument("--control-fraction", type=float, default=0.25, help="uniform control share")
    t.add_argument("--run-length", type=int, default=3, help="labelled frames per cluster")
    t.add_argument("--run-stride", type=int, default=3, help="frames between a cluster's frames")
    t.add_argument("--seed", type=int, default=2026)
    t.add_argument("--note", action="append", help="a caveat kept in the task file")
    s = commands.add_parser("score", help="score detectors against the labels")
    s.add_argument("labels", type=Path, help="the label file")
    s.add_argument("--task", type=Path, help="the task file (beside the labels by default)")
    s.add_argument("--source", action="append", default=[], help="NAME=RUN_FOLDER: add/replace")
    s.add_argument("--pending", type=Path, help="staged match, for the far/near split")
    s.add_argument("--json", type=Path, help="also write the results here")
    s.add_argument("--compare-px", type=float, help="hit radius for comparisons (largest scored)")
    s.add_argument("--resamples", type=int, default=2000, help="cluster bootstrap resamples")
    s.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    s.add_argument(
        "--min-no-ball",
        type=int,
        default=ball_task.MIN_NO_BALL_FRAMES,
        help="no-ball labels a false-ball rate needs",
    )
    return parser


def main(argv: list[str] | None = None, loader=None) -> int:
    """Runs a command.

    Args:
        argv: Arguments; the process's own when omitted.
        loader: Checkpoint reader; tests inject one.

    Returns:
        0 on success, 2 on a problem the user can fix.
    """
    args = build_parser().parse_args(argv)
    configure_logging()
    try:
        if args.command == "make":
            return make(args, loader)
        if args.command == "make-test":
            return make_test(args, loader)
        score(args, loader)
        return 0
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
