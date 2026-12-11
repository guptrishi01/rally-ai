"""CLI: score a tracked match against a SwingVision export and the reviewer's confirmations.

Usage:
    python scripts/eval_tracker.py <pending.json> --reference export.xlsx \\
        [--clock-offset 1.99] [--start 355 --end 600] [--tolerance 0.15] \\
        [--json results.json]

    # No export? Score against the points a person has confirmed in review:
    python scripts/eval_tracker.py <pending.json>

`<pending.json>` is a match staged by `scripts/track_match.py` - a whole
match, or a `--start/--end` stretch of one. The export is a *weak*
reference: SwingVision's own tracking has errors and gaps, so its numbers
are reported as agreement, never as accuracy. Confirmed points (the review
modal's "confirm") are human judgements and are always scored when there
are any.

Against the export the output has two parts: shots (recall and precision by
end, who served, who won) and **points** - which reference points the
tracker found one-to-one, missed, split, merged or added, with host-won and
server-identity agreement on the one-to-one ones and both set scores. The
full point-alignment table goes into `--json`.

`--footage-labels` is the scorer that matters most: a small JSON file of
points and changes of ends that somebody checked **against the video
itself** (see `tracking.evaluate.compare_footage` for its shape; times are
on the video's own clock). The footage is the truth; the export is only a
convenient index of where to look.

`--benchmark labels.json` scores against a benchmark label file made in the
labelling tool (`tracking.benchmark`): ball localisation (median / P90
pixels, by image half and tracker state), hit / bounce / net F1 at
`--event-tolerance` seconds in complete windows, hitter / stroke / result
accuracy with abstain rates, and point boundaries and winners - every
number with its denominator. Review corrections in the file are scored
apart (they are biased towards shots that were wrong). Events are also
split by court end (near / far), each precision, recall and F1 with a 95%
cluster-bootstrap interval over the complete windows (`--bootstrap-resamples`,
`--bootstrap-seed`); a statistic with events in fewer than three of those
windows gets no interval, and the output says so. A label file that names
another recording (by SHA-256) than the staged match's is refused with exit
status 2 - staged names collide, so the name alone proves nothing; an older
file that names no recording is scored with a note.

`--clock-offset` is added to the export's `Video Time` to put it on the
video's clock (1.99s on the 2026-08-21 recording, measured from its audio).
Without it the offset is estimated by pairing shots, and the output says
so.

An export whose shots carry no `Type` (the 2026-12-01 export: empty on all
841 rows) reconstructs to no points. That is detected and said plainly:
points, and the shot measures that need a shot's role (who served, who
won), are reported as NOT MEASURED - never as 0/0 - and are None in the
JSON. `--types-from-stroke` opts into a fallback that derives each role
from Stroke (`tracking.evaluate.derive_shot_types`). It is a flag rather
than automatic because the derived reference is weaker - with no second
serve labelled, faults fold on server, side and result alone and it
probably over-counts points - and a number from it must never land in a
results table unasked, beside numbers from a typed export. Every figure it
produces is labelled DERIVED in the text and carries "reference_types":
"derived_from_stroke" and a "reference_caveat" in the JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from logging_config import configure_logging  # noqa: E402
from swingvision_import.config import ImportConfig  # noqa: E402
from swingvision_import.parse import SwingVisionParser  # noqa: E402
from swingvision_import.raw import RawShotRow  # noqa: E402
from swingvision_import.review import load_pending  # noqa: E402
from tracking import benchmark, benchmark_eval, evaluate  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """The command line.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pending", type=Path, help="a match staged by the tracker")
    parser.add_argument("--reference", type=Path, help="a SwingVision .xlsx of the same match")
    parser.add_argument("--clock-offset", type=float, help="added to the export's times")
    parser.add_argument("--start", type=float, help="score from here (video clock, seconds)")
    parser.add_argument("--end", type=float, help="score up to here")
    parser.add_argument("--tolerance", type=float, default=0.15, help="shot pairing, seconds")
    parser.add_argument("--serve-tolerance", type=float, default=0.3, help="serve pairing")
    parser.add_argument(
        "--footage-labels", type=Path, help="JSON labels checked against the video itself"
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        help="a benchmark label file made in the labelling tool (tracking.benchmark)",
    )
    parser.add_argument(
        "--event-tolerance",
        type=float,
        default=0.15,
        help="benchmark event matching tolerance, seconds (frames = round(t x fps))",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=2000,
        help="benchmark: resamples of the complete windows for the per-end 95%% intervals",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=0,
        help="benchmark: seed of that resampling, so a report can be reproduced",
    )
    parser.add_argument(
        "--no-checkpoints",
        action="store_true",
        help="score the benchmark without reading the run's checkpoints (no ball/bounces)",
    )
    parser.add_argument(
        "--types-from-stroke",
        action="store_true",
        help=(
            "when the export's shots carry no Type, derive it from Stroke (a weaker, "
            "labelled reference that probably over-counts points)"
        ),
    )
    parser.add_argument("--json", type=Path, help="also write the results here as JSON")
    return parser


def reference_shots(shots: list[RawShotRow], from_stroke: bool) -> tuple[list[RawShotRow], str]:
    """The export's shots to score against, and where their roles came from.

    Prints what it found when the export's shots carry no usable Type, so
    the reader sees it before any figure.

    Args:
        shots: The export's shot rows.
        from_stroke: Whether `--types-from-stroke` was given.

    Returns:
        (shots, `evaluate.TYPES_FROM_EXPORT` / `TYPES_MISSING` /
        `TYPES_FROM_STROKE`). The shots are the export's own unless the
        roles were derived.
    """
    if not shots or evaluate.has_shot_types(shots):
        if from_stroke:
            print(
                "Note: the export's shots carry their own Type; --types-from-stroke is not "
                "needed and was ignored."
            )
        return shots, evaluate.TYPES_FROM_EXPORT
    print(
        f"The export's {len(shots)} shot(s) carry no usable Type (empty or 'none' on every "
        "row), so it reconstructs to no points."
    )
    if not from_stroke:
        print(
            "Points and who served or won are NOT MEASURED against it. Run again with "
            "--types-from-stroke for a derived, weaker reference."
        )
        return shots, evaluate.TYPES_MISSING
    return evaluate.derive_shot_types(shots), evaluate.TYPES_FROM_STROKE


def evaluate_staged(args: argparse.Namespace) -> dict:
    """Runs every comparison the inputs allow and prints them.

    Args:
        args: Parsed arguments.

    Returns:
        The results, JSON-ready: "reference" (or None), "points" and
        "footage" when asked for, and "confirmed". With a reference,
        "reference_types" says where its shot roles came from.

    Raises:
        ValueError: If the staged match was not made by the tracker, or a
            bootstrap setting is invalid (checked first, benchmark or not).
            `tracking.benchmark.LabelFileError` (a ValueError) when the
            benchmark label file labels another recording.
    """
    bootstrap = benchmark_eval.BootstrapConfig(
        resamples=args.bootstrap_resamples, seed=args.bootstrap_seed
    )
    record = load_pending(args.pending)
    if not record.tracking or record.tracking.get("shots") is None:
        raise ValueError(f"{args.pending.name} was not staged by the tracker: nothing to score.")
    tracking = record.tracking
    rows = [RawShotRow(**row) for row in tracking["shots"]]
    host = (tracking.get("settings") or {}).get("host_name", "")
    results: dict = {"pending": str(args.pending), "reference": None}
    # Who won is scored in three rows - called, suggested, no winner -
    # for a match staged with calls; None for one staged before them.
    calls = evaluate.winner_calls(record) or None
    if args.reference is not None:
        export = SwingVisionParser(ImportConfig()).parse(args.reference)
        shots, types = reference_shots(export.shots, args.types_from_stroke)
        results["reference_types"] = types
        tracked_range = tracking.get("range")
        window = None
        if args.start is not None or args.end is not None or tracked_range:
            low = args.start if args.start is not None else (tracked_range or [None, None])[0]
            high = args.end if args.end is not None else (tracked_range or [None, None])[1]
            window = (float(low), float(high))
        comparison = evaluate.compare_shots(
            shots,
            rows,
            reference_host=export.settings.host_name,
            tracker_host=host,
            clock_offset=args.clock_offset,
            tolerance=args.tolerance,
            serve_tolerance=args.serve_tolerance,
            window=window,
            confidence=evaluate.tracker_confidence(tracking),
            calls=calls,
            reference_types=types,
        )
        print("\n".join(comparison.lines()))
        results["reference"] = {"file": args.reference.name, **comparison.to_dict()}
        points = evaluate.compare_points(
            shots,
            rows,
            reference_host=export.settings.host_name,
            tracker_host=host,
            clock_offset=comparison.clock_offset,
            window=window,
            calls=calls,
            staged_sets=[(one.games_won, one.games_lost) for one in record.sets],
            staged_sources=[
                str(one.get("source", ""))
                for one in (tracking.get("score") or {}).get("sets") or []
            ],
            reference_types=types,
        )
        print("\n".join(points.lines()))
        results["points"] = points.to_dict()
    if args.footage_labels is not None:
        labels = json.loads(args.footage_labels.read_text(encoding="utf-8"))
        swaps = [swap["pts"] for swap in (tracking.get("ends") or {}).get("swaps") or []]
        covered = tracking.get("range")
        footage = evaluate.compare_footage(
            labels, rows, host, swaps, window=tuple(covered) if covered else None, calls=calls
        )
        print("\n".join(footage.lines()))
        results["footage"] = {"file": args.footage_labels.name, **footage.to_dict()}
    if args.benchmark is not None:
        labels = benchmark.load_labels(args.benchmark)
        # Staged names collide (08-18 part 1 and part 2), so the recording is
        # checked by SHA-256: labels of another recording are refused, and an
        # older file naming no recording is scored with a note.
        unverified = benchmark.check_label_file_for(labels, record, name=args.benchmark.name)
        if unverified is not None:
            print(f"Note: {unverified}")
        if labels["match"].get("key") != benchmark.match_key(record):
            print(
                f"Note: {args.benchmark.name} labels {labels['match'].get('key')}, scored "
                f"against {benchmark.match_key(record)}."
            )
        view = benchmark.tracker_view(record, read_checkpoints=not args.no_checkpoints)
        report = benchmark_eval.score(
            labels,
            view,
            tolerance_s=args.event_tolerance,
            bootstrap=bootstrap,
        )
        print("\n".join(report.lines()))
        results["benchmark"] = {"file": args.benchmark.name, **report.to_dict()}
    confirmed = evaluate.compare_confirmed(record)
    print("\n".join(confirmed.lines()))
    results["confirmed"] = confirmed.to_dict()
    return results


def main(argv: list[str] | None = None) -> int:
    """Scores the staged match and reports.

    Args:
        argv: Arguments; the process's own when omitted.

    Returns:
        The exit status: 0 when scored, 2 on a problem the user can fix.
    """
    args = build_parser().parse_args(argv)
    configure_logging()
    try:
        results = evaluate_staged(args)
    except (ValueError, OSError, KeyError, zipfile.BadZipFile, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.json is not None:
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Results written to {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
