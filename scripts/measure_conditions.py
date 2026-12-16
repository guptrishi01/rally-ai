"""CLI: measure a recording's court conditions, and build the ball detector's reference.

The "retraining recommended" note compares a tracked match's court
brightness and colour with the conditions the ball detector was tuned or
trained on (`tracking.conditions`). This script measures those
conditions on a reference recording, cheaply - one seek per sample, never
a full decode - and writes the reference file.

Usage:
    # 1. Sample a stretch (repeat over several ranges; samples are appended,
    #    so a long match can be done in short, separate processes):
    python scripts/measure_conditions.py sample match.mp4 samples.jsonl \\
        --calibration calibration.json --start 0 --end 1200 --every 30

    # 2. Measure crispness (motion smear) on bursts of consecutive frames,
    #    appended to the same file (also repeatable over separate ranges):
    python scripts/measure_conditions.py crispness match.mp4 samples.jsonl \\
        --start 0 --end 5740 --bursts 96 [--seconds 1]

    # 3. Build the reference from every sample collected:
    python scripts/measure_conditions.py build samples.jsonl match.mp4 \\
        --detector motion-ball [--tracking-baseline baseline.json] \\
        [--out src/tracking/models/ball_conditions_reference.json]

`build` writes the `crispness` spread (and its method under
`extra.crispness`) whenever the samples file holds crispness bursts; the
smear warning (`conditions.compare(..., crispness=)`) judges a run only
against a reference that has one, so leaving step 2 out silently turns
that warning off - `build` says so when it happens.

After retraining the learned ball model (docs/ball-model-training.md), run
every step over the recordings it was trained on, with `--detector` set to
the new model's registry name, so the note describes the model in use.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date as dates
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from logging_config import configure_logging  # noqa: E402
from tracking import conditions  # noqa: E402
from tracking import video as video_stage  # noqa: E402
from tracking.calibrate import Calibration, calibrate_video  # noqa: E402


def _load_calibration(args: argparse.Namespace) -> Calibration | None:
    """The court calibration the samples are taken over.

    Args:
        args: Parsed arguments.

    Returns:
        The calibration from `--calibration`, else one made at
        `--calibrate-at`, else None (the whole frame is summarised).

    Raises:
        ValueError: If automatic calibration abstains.
    """
    if args.calibration:
        return Calibration.from_dict(json.loads(Path(args.calibration).read_text("utf-8")))
    if args.calibrate_at is None:
        return None
    result = calibrate_video(args.video, args.calibrate_at)
    if not result.ok:
        raise ValueError(f"Calibration abstained: {result.reason}")
    return result.calibration


def sample(args: argparse.Namespace) -> int:
    """Samples one stretch and appends the samples to a JSON-lines file.

    Args:
        args: Parsed arguments.

    Returns:
        The exit status.
    """
    calibration = _load_calibration(args)
    times = conditions.sample_times(args.start, args.end, args.every)
    samples, failed = conditions.sample_video(args.video, times, calibration)
    args.samples.parent.mkdir(parents=True, exist_ok=True)
    with args.samples.open("a", encoding="utf-8") as handle:
        for item in samples:
            handle.write(json.dumps(item.to_dict()) + "\n")
        for moment in failed:
            handle.write(json.dumps({"failed": moment}) + "\n")
    print(f"{len(samples)} sample(s) written to {args.samples}; {len(failed)} undecodable.")
    return 0


def read_samples(path: Path) -> tuple[list[conditions.ConditionSample], int]:
    """Reads a samples file's court samples (crispness lines are skipped).

    Args:
        path: The JSON-lines file `sample` appends to.

    Returns:
        (samples in time order, duplicates removed; count of failed
        moments).
    """
    found: dict[float, conditions.ConditionSample] = {}
    failed = set()
    for data in _lines(path):
        if "failed" in data:
            failed.add(float(data["failed"]))
        elif "crispness_start" not in data:
            item = conditions.ConditionSample.from_dict(data)
            found[round(item.pts, 3)] = item
    return [found[key] for key in sorted(found)], len(failed)


def _lines(path: Path) -> list[dict]:
    """A JSON-lines file's records, blank lines skipped."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def burst_starts(start: float, end: float, bursts: int, seconds: float) -> list[float]:
    """Where `bursts` bursts of `seconds` begin, evenly spaced over [start, end].

    The same spacing staging uses on a run (`TrackingPipeline._crispness`):
    each burst centred in its own equal share of the span, so none runs
    past `end`.

    Args:
        start: First second of the stretch.
        end: Last second of the stretch.
        bursts: How many bursts.
        seconds: Each burst's length.

    Returns:
        The burst starts, in order; empty when `bursts` is not positive.

    Raises:
        ValueError: If the stretch is shorter than one burst.
    """
    if end - start < seconds:
        raise ValueError(f"The stretch {start:g}-{end:g}s is shorter than one {seconds:g}s burst.")
    span = end - start - seconds
    count = max(0, bursts)
    return [start + span * (k + 0.5) / count for k in range(count)]


def crisp(args: argparse.Namespace) -> int:
    """Measures crispness on bursts and appends them to the samples file.

    Args:
        args: Parsed arguments.

    Returns:
        The exit status.
    """
    starts = burst_starts(args.start, args.end, args.bursts, args.seconds)
    reading = conditions.sample_crispness(args.video, starts, args.seconds)
    by_start = dict(zip(_measured_starts(starts, reading), reading.values))
    args.samples.parent.mkdir(parents=True, exist_ok=True)
    with args.samples.open("a", encoding="utf-8") as handle:
        for moment in starts:
            item = {"crispness_start": round(moment, 3), "seconds": args.seconds}
            if moment in by_start:
                item["crispness"] = round(by_start[moment], 4)
            elif moment in reading.failed:
                item["failed_burst"] = True
            else:
                item["quiet"] = True
            handle.write(json.dumps(item) + "\n")
    print(
        f"{len(reading.values)} crispness burst(s) written to {args.samples}; "
        f"{len(reading.quiet)} too quiet to say, {len(reading.failed)} undecodable."
    )
    return 0


def _measured_starts(starts: list[float], reading: conditions.CrispnessReading) -> list[float]:
    """The starts of the bursts that gave a value, in order (the reading keeps order)."""
    left_out = set(reading.quiet) | set(reading.failed)
    return [moment for moment in starts if moment not in left_out]


def read_crispness(path: Path) -> tuple[list[float], int, int, set[float]]:
    """Reads a samples file's crispness bursts.

    Args:
        path: The JSON-lines file `crispness` appends to.

    Returns:
        (one value per measured burst in start order, duplicates removed;
        quiet bursts; undecodable bursts; the burst lengths seen).
    """
    values: dict[float, float] = {}
    quiet: set[float] = set()
    failed: set[float] = set()
    seconds: set[float] = set()
    for data in _lines(path):
        if "crispness_start" not in data:
            continue
        moment = round(float(data["crispness_start"]), 3)
        seconds.add(float(data.get("seconds", 1.0)))
        if "crispness" in data:
            values[moment] = float(data["crispness"])
        elif data.get("failed_burst"):
            failed.add(moment)
        else:
            quiet.add(moment)
    measured = set(values)
    ordered = [values[key] for key in sorted(values)]
    return ordered, len(quiet - measured), len(failed - measured), seconds


def build(args: argparse.Namespace) -> int:
    """Builds and writes the reference from a samples file.

    Args:
        args: Parsed arguments.

    Returns:
        The exit status.
    """
    samples, failed = read_samples(args.samples)
    info = video_stage.probe(args.video)
    identity = {
        "name": args.video.name,
        "sha256": args.sha256 or video_stage.file_checksum(args.video),
        "duration": info.duration,
        "width": info.width,
        "height": info.height,
    }
    # Its frame rate, so footage recorded at a much lower one can be named.
    if getattr(info, "nominal_fps", None):
        identity["nominal_fps"] = info.nominal_fps
    tracking = None
    if args.tracking_baseline:
        tracking = json.loads(Path(args.tracking_baseline).read_text(encoding="utf-8"))
    span = (samples[0].pts, samples[-1].pts) if samples else (0.0, 0.0)
    smear, quiet, failed_bursts, lengths = read_crispness(args.samples)
    extra = {}
    if smear:
        lengths_text = "/".join(f"{v:g}" for v in sorted(lengths))
        extra["crispness"] = {
            "measured": args.measured or dates.today().isoformat(),
            "method": (
                f"conditions.sample_crispness: {len(smear) + quiet + failed_bursts} burst(s) "
                f"of {lengths_text} s (reduced to {conditions.CRISPNESS_WIDTH} px wide); the "
                f"spread is over the {len(smear)} per-burst values ({quiet} too quiet to say, "
                f"{failed_bursts} undecodable). Same file as 'video'."
            ),
            "bursts": len(smear),
        }
    reference = conditions.build_reference(
        samples,
        video=identity,
        detector=args.detector,
        measured=args.measured or dates.today().isoformat(),
        method=(
            f"{len(samples)} single frames, one seek each, from {span[0]:.0f}s to "
            f"{span[1]:.0f}s; court surface (near half, through the calibration) only."
        ),
        failed_samples=failed,
        tracking=tracking,
        extra=extra,
        crispness=smear or None,
    )
    path = reference.save(args.out)
    if not smear:
        print(
            "Warning: no crispness bursts in the samples file, so the reference has no "
            "crispness spread and the smear warning will not judge any run against it. "
            "Run the `crispness` step first."
        )
    print(f"Reference written to {path}:")
    print(json.dumps(reference.to_dict(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The command line.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("sample", help="sample a stretch of a recording")
    one.add_argument("video", type=Path)
    one.add_argument("samples", type=Path, help="JSON-lines file samples are appended to")
    one.add_argument("--calibration", type=Path, help="a Calibration.to_dict JSON file")
    one.add_argument("--calibrate-at", type=float, help="calibrate automatically here")
    one.add_argument("--start", type=float, default=0.0)
    one.add_argument("--end", type=float, required=True)
    one.add_argument("--every", type=float, default=30.0, help="seconds between samples")
    one.set_defaults(handler=sample)
    smear = commands.add_parser("crispness", help="measure motion smear on bursts of frames")
    smear.add_argument("video", type=Path)
    smear.add_argument("samples", type=Path, help="JSON-lines file bursts are appended to")
    smear.add_argument("--start", type=float, default=0.0)
    smear.add_argument("--end", type=float, required=True)
    smear.add_argument("--bursts", type=int, default=96, help="bursts, evenly spaced")
    smear.add_argument("--seconds", type=float, default=1.0, help="each burst's length")
    smear.set_defaults(handler=crisp)
    two = commands.add_parser("build", help="build the reference file from samples")
    two.add_argument("samples", type=Path)
    two.add_argument("video", type=Path, help="the reference recording, for its identity")
    two.add_argument("--detector", required=True, help="the ball detector it describes")
    two.add_argument("--sha256", help="the recording's SHA-256, if already known")
    two.add_argument("--tracking-baseline", type=Path, help="JSON of measured ball coverage")
    two.add_argument("--measured", help="ISO date of the measurement (today by default)")
    two.add_argument("--out", type=Path, default=conditions.REFERENCE_PATH)
    two.set_defaults(handler=build)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Runs the chosen step.

    Args:
        argv: Arguments; the process's own when omitted.

    Returns:
        The exit status: 0 on success, 2 on a problem the user can fix.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging()
    try:
        return args.handler(args)
    except (ValueError, OSError, video_stage.VideoError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
