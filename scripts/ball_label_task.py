"""Make a blind ball-labelling task for the labelling tool, and score detectors on it.

    # Choose frames from held-out stretches, reading several detectors' runs:
    python scripts/ball_label_task.py make <staged match.json> \
        --labels-dir C:/somewhere/outside/the/repo \
        --stretches stretches.json \
        --source classic=<run work folder> --source v2_learned=<run work folder> ... \
        --pair classic,v2_learned --pair classic,v2_hybrid \
        [--export match.xlsx --clock-offset 1.99] [--frames 1100]

    # After labelling: score every detector (or any run made later) by stratum:
    python scripts/ball_label_task.py score <labels.json> [--task <task.json>] \
        [--source v3=<run work folder> ...] [--json results.json]

`make` writes two files into --labels-dir: the label file the labelling tool
opens (`<match>.labels.json`, marked `blind`, so the tool shows no detector's
answer and no reason a frame was chosen), and the task file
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
from tracking import ball_task, benchmark  # noqa: E402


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
    label_path = benchmark.label_path(config, record)
    task_path = label_path.with_name(label_path.name.replace(".labels.json", ".task.json"))
    if label_path.exists():
        existing = benchmark.load_labels(label_path)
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
    ball_task.save_json(task_path, task)
    summary = task["counts"]
    print(f"Label file: {label_path}")
    print(f"Task file (hidden from the labeller): {task_path}")
    print(f"{summary['frames']} frames in {summary['runs']} runs.")
    print("By stratum: " + ", ".join(f"{k} {v}" for k, v in summary["by_stratum"].items()))
    print("By block:   " + ", ".join(f"{k} {v}" for k, v in summary["by_block"].items()))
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
    task_path = args.task or args.labels.with_name(
        args.labels.name.replace(".labels.json", ".task.json")
    )
    task = ball_task.load_task(task_path)
    sources = {name: list(paths) for name, paths in task["sources"].items()}
    sources.update(_sources(args.source))
    lookups, _ = load_sources(sources, loader)
    end_of = None
    if args.pending is not None:
        end_of = _end_of(load_pending(args.pending))
    result = ball_task.score_task(labels, task, lookups, end_of=end_of)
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
    s = commands.add_parser("score", help="score detectors against the labels")
    s.add_argument("labels", type=Path, help="the label file")
    s.add_argument("--task", type=Path, help="the task file (beside the labels by default)")
    s.add_argument("--source", action="append", default=[], help="NAME=RUN_FOLDER: add/replace")
    s.add_argument("--pending", type=Path, help="staged match, for the far/near split")
    s.add_argument("--json", type=Path, help="also write the results here")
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
        score(args, loader)
        return 0
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
