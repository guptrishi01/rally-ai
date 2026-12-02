"""CLI: export a tracked match's ball labels (and frames) for training the ball model.

Usage:
    python scripts/export_ball_dataset.py <pending.json> <out_dir> \\
        [--split train] [--min-confidence 0.4] [--frames labelled|all|none] \\
        [--corrections corrected_labels.csv] [--confirmed-only] [--labels-dir DIR] \\
        [--exclusions exclusions.json --context-margin-seconds S]

`<pending.json>` is a match staged by `scripts/track_match.py`; its
checkpoint folder (kept by default) supplies the ball's per-frame track,
and the video named in it supplies the frames. Writes:

    <out_dir>/labels.csv      one row per frame (tracking.dataset.LABEL_COLUMNS)
    <out_dir>/manifest.json   source video SHA-256, detector, split, counts
    <out_dir>/frames/<clip>/<frame>.jpg

`--human-labels labels.json` merges the ball labels a person made in the
benchmark labelling tool: each replaces the tracker's row for that frame
(label_source "human", including "not visible" as a real negative), and a
test-split match's labels are refused for train/val so the benchmark never
leaks into training. `--tracknet-csv` also writes them as TrackNet-style
`Frame,Visibility,X,Y`.

**Split guard.** Before any row or image is made, the match is looked up in
the benchmark's split manifest (`splits.json`, `--labels-dir`) by its
video's SHA-256 - hashing the recording when the staged record has none -
and by its staged file's stem. A match recorded in another split is
refused: above all, a test match is never exported for train or val, not
even the tracker's pseudo-labels, which come from its held-out footage.
The merged rows are checked again just before writing. A match not yet in
the manifest is exported as before and recorded under the split asked for.
Register held-out matches before tracking them (`scripts/register_split.py`).

`--exclusions file --context-margin-seconds S` (off by default) drops every
row within S seconds of a stretch an exclusion manifest reserves
(`tracking.exclusions`), after all sources are merged; it fails closed on
another recording's manifest and never unlocks a test-split match.

Labels from the tracker are pseudo-labels, marked as such. To correct them,
edit labels.csv in a labelling tool (or by hand): set label_source to
"human" on every row you checked or fixed, then re-export with
`--corrections` to merge them. Nothing is trained here - training runs on a
cloud GPU (docs/ball-model-training.md). The output folder holds frames of
the user's own footage: keep it out of the repository.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date as dates
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

import cv2  # noqa: E402

from logging_config import configure_logging  # noqa: E402
from swingvision_import.review import load_pending  # noqa: E402
from tracking import benchmark, dataset, exclusions  # noqa: E402
from tracking import video as video_stage  # noqa: E402
from tracking.pipeline import CheckpointStore  # noqa: E402
from tracking.stitch import CompactBallTrack  # noqa: E402


def load_ball_track(work_folder: Path) -> CompactBallTrack:
    """Joins the ball track of every chunk checkpoint in a run's folder.

    Args:
        work_folder: The run's checkpoint folder.

    Returns:
        The whole run's ball state.

    Raises:
        ValueError: If no readable chunk checkpoint is there.
    """
    store = CheckpointStore(work_folder)
    chunks = []
    for path in sorted(Path(work_folder).glob("chunk_*.pkl")):
        chunk = store.load_chunk(int(path.stem.split("_")[1]))
        if chunk is not None:
            chunks.append(chunk)
    if not chunks:
        raise ValueError(
            f"No chunk checkpoints in {work_folder}: the ball track is needed to label frames. "
            "Track the match again with checkpoints kept (the default)."
        )
    return CompactBallTrack.concatenate([chunk.ball for chunk in chunks])


def write_frames(
    video: Path, rows: list[dataset.LabelRow], out_dir: Path, which: str, reader=None
) -> int:
    """Decodes the clips and saves the frames the labels name.

    Args:
        video: The recording.
        rows: The labels.
        out_dir: The dataset folder.
        which: "labelled" (frames with a position), "all", or "none".
        reader: (video, start, end) -> frames; `video.iter_frames` by
            default. Tests inject one.

    Returns:
        How many images were written.
    """
    if which == "none":
        return 0
    # A person's "no ball here" is a real negative, so its image is needed too.
    wanted = [
        r for r in rows if which == "all" or r.visibility == 1 or r.label_source == dataset.HUMAN
    ]
    read = reader or (lambda path, start, end: video_stage.iter_frames(path, start, end))
    written = 0
    by_clip: dict[str, list[dataset.LabelRow]] = {}
    for row in wanted:
        by_clip.setdefault(row.clip, []).append(row)
    for clip_rows in by_clip.values():
        files = {round(r.pts, 6): out_dir / r.file for r in clip_rows}
        low, high = min(r.pts for r in clip_rows), max(r.pts for r in clip_rows)
        for frame in read(video, low - 0.05, high + 0.05):
            target = files.get(round(frame.pts, 6))
            if target is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target), cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR))
            written += 1
    return written


def build_parser() -> argparse.ArgumentParser:
    """The command line.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pending", type=Path, help="a match staged by the tracker")
    parser.add_argument("out_dir", type=Path, help="the dataset folder (outside the repo)")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--min-confidence", type=float, default=0.4)
    parser.add_argument("--frames", choices=("labelled", "all", "none"), default="labelled")
    parser.add_argument("--corrections", type=Path, help="a labels.csv with human rows")
    parser.add_argument(
        "--human-labels",
        type=Path,
        help="a benchmark label file from the labelling tool; its ball labels outrank the "
        "tracker's (refused for a test-split match unless --split test)",
    )
    parser.add_argument(
        "--tracknet-csv",
        action="store_true",
        help="also write the human ball labels as TrackNet-style human_tracknet.csv",
    )
    parser.add_argument("--confirmed-only", action="store_true", help="only reviewed points")
    parser.add_argument("--work-folder", type=Path, help="the run's checkpoints, if moved")
    parser.add_argument("--video", type=Path, help="the recording, if moved")
    parser.add_argument(
        "--labels-dir",
        type=Path,
        help="the benchmark folder holding the split manifest (splits.json); "
        "%%LOCALAPPDATA%%\\rally-ai\\benchmark by default",
    )
    parser.add_argument(
        "--exclusions",
        type=Path,
        help="an exclusion manifest (tracking.exclusions): drop rows in its stretches. Off by "
        "default; never unlocks a test-split match",
    )
    parser.add_argument(
        "--context-margin-seconds",
        type=float,
        help="seconds dropped either side of each excluded stretch (required with --exclusions)",
    )
    return parser


def video_checksum(video_info: dict, video: Path) -> tuple[str | None, bool]:
    """The recording's SHA-256, for looking the match up in the split manifest.

    The staged record's own checksum (computed by the tracker) is used when
    there is one. When there is none but the recording is on disk, the
    file is hashed here with the tracker's own `video.file_checksum`
    (streamed in chunks; about a minute for a 7.8 GB file) - otherwise a
    recording registered by SHA-256 before tracking would be missed and
    looked up by its staged file's name alone.

    Args:
        video_info: The record's `tracking["video"]`.
        video: Where the recording is.

    Returns:
        `(sha256 or None, whether it was hashed here)`.
    """
    known = video_info.get("checksum")
    if known:
        return known, False
    if str(video) and Path(video).is_file():
        return video_stage.file_checksum(video), True
    return None, False


def check_final_rows(
    config: benchmark.BenchmarkConfig,
    record,
    rows: list[dataset.LabelRow],
    split: str,
    *,
    checksum: str | None,
    human: dict | None,
) -> None:
    """Defence in depth: checks the merged rows just before anything is written.

    The split manifest is read again (it may have changed since the first
    check), every row must carry the split being exported - a corrections
    CSV from a test export carries "test" in its rows - and a human label
    file must belong to the same split.

    Args:
        config: The benchmark settings.
        record: The staged match.
        rows: Every row about to be written, all sources merged.
        split: The split being exported.
        checksum: The recording's SHA-256, if known.
        human: The benchmark label file merged, if any.

    Raises:
        benchmark.LabelFileError: On any mismatch.
    """
    benchmark.check_export_split(config, record, split, checksum=checksum)
    others = sorted({row.split for row in rows if row.split != split})
    if others:
        raise benchmark.LabelFileError(
            f"Some merged rows belong to the {', '.join(others)} split, not {split}; "
            "nothing was exported."
        )
    if human is not None and human.get("split") != split:
        raise benchmark.LabelFileError(
            f"The human label file is for the {human.get('split')} split, not {split}; "
            "nothing was exported."
        )


def main(argv: list[str] | None = None, reader=None) -> int:
    """Exports the labels, manifest and frames.

    Args:
        argv: Arguments; the process's own when omitted.
        reader: Frame reader for `write_frames` (tests).

    Returns:
        The exit status: 0 on success, 2 on a problem the user can fix.
    """
    args = build_parser().parse_args(argv)
    configure_logging()
    if (args.exclusions is None) != (args.context_margin_seconds is None):
        print(
            "error: --exclusions and --context-margin-seconds go together; give both or neither.",
            file=sys.stderr,
        )
        return 2
    try:
        record = load_pending(args.pending)
        tracking = record.tracking or {}
        video_info = tracking.get("video") or {}
        video = args.video or Path(video_info.get("path", ""))
        bench = (
            benchmark.BenchmarkConfig(labels_dir=args.labels_dir)
            if args.labels_dir is not None
            else benchmark.BenchmarkConfig()
        )
        # The guard runs before any row or image exists: a match recorded
        # as test is refused for train/val whatever the label source.
        checksum, hashed = video_checksum(video_info, video)
        recorded = benchmark.check_export_split(bench, record, args.split, checksum=checksum)
        excluded = exclusions.load(args.exclusions) if args.exclusions is not None else None
        clips = dataset.clips_from_record(record)
        if args.confirmed_only:
            clips = [clip for clip in clips if clip.confirmed]
        run = tracking.get("run") or {}
        folder = args.work_folder or Path(run.get("work_folder", ""))
        ball = load_ball_track(folder)
        rows = dataset.pseudo_labels(
            ball, clips, min_confidence=args.min_confidence, split=args.split
        )
        if args.corrections is not None:
            rows = dataset.apply_corrections(rows, dataset.read_labels(args.corrections))
        human = None
        if args.human_labels is not None:
            human = benchmark.load_labels(args.human_labels)
            rows = dataset.apply_corrections(
                rows, benchmark.ball_training_rows(human, record, split=args.split)
            )
        exclusion_note = None
        if excluded is not None:
            rows, dropped = exclusions.apply(
                rows,
                excluded,
                video_sha256=checksum,
                margin_seconds=args.context_margin_seconds,
            )
            exclusion_note = exclusions.summary(excluded, args.context_margin_seconds, dropped)
        check_final_rows(bench, record, rows, args.split, checksum=checksum, human=human)
        # Recorded only now, with nothing yet written: a match first
        # exported for train stays train, so it can never later become a
        # "test" match a model was already trained on.
        benchmark.assign_split(bench, record, args.split, checksum=checksum)
        written = write_frames(video, rows, args.out_dir, args.frames, reader)
    except (ValueError, OSError, KeyError, video_stage.VideoError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    dataset.write_labels(args.out_dir / "labels.csv", rows)
    if human is not None and args.tracknet_csv:
        (args.out_dir / "human_tracknet.csv").write_text(
            benchmark.tracknet_csv(human), encoding="utf-8"
        )
    data = dataset.manifest(
        rows,
        video={
            "name": video_info.get("name"),
            "sha256": checksum,
            "width": video_info.get("width"),
            "height": video_info.get("height"),
        },
        detector=(tracking.get("models") or {}).get("ball", "unknown"),
        split=args.split,
        min_confidence=args.min_confidence,
        calibration=tracking.get("calibration"),
        created=dates.today().isoformat(),
    )
    data["split_manifest"] = {
        "path": str(benchmark.manifest_path(bench)),
        "was_recorded": recorded is not None,
        "checksum_from": "hashed the video" if hashed else "staged record",
    }
    if exclusion_note is not None:
        data["exclusions"] = exclusion_note
    dataset.write_manifest(args.out_dir / "manifest.json", data)
    if recorded is None:
        print(
            f"This match was not in the split manifest; it is now recorded as {args.split} "
            f"({benchmark.manifest_path(bench)}) and stays there."
        )
    if exclusion_note is not None:
        print(
            f"{exclusion_note['rows_dropped']} row(s) dropped inside "
            f"{len(exclusion_note['spans'])} excluded stretch(es) "
            f"+/- {exclusion_note['context_margin_seconds']} s."
        )
    print(
        f"{data['frames']} frame label(s) in {data['clips']} clip(s): {data['by_source']}; "
        f"{written} image(s) written to {args.out_dir}."
    )
    print(
        "Tracker labels are pseudo-labels from the detector being replaced: check a sample "
        "and mark checked rows label_source=human before training on them."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
