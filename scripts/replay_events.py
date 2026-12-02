"""CLI: re-run ball linking and event detection on tracked chunks, without the video.

Usage:
    python scripts/replay_events.py <work folder> [--chunk N] [--reread-audio VIDEO]
    python scripts/replay_events.py <work folder> --timing

The work folder is the tracking run's checkpoint folder (by default
`<pending_dir>/tracking_work/<video>_<checksum>_<start>-<end>`; the staged
match names it in `tracking.run.work_folder`). Each chunk tracked with
candidate sidecars on (the default) has `chunk_NNNN_candidates.npz` there.

For each chunk (or the one asked for) the saved ball candidates are linked
and the event rules run again with the code's CURRENT settings, and the
hits, bounces and nets are compared with what the chunk's checkpoint holds:
counts, how many are identical, and the times of any that changed or were
found by only one side. With settings unchanged every chunk comes out
"identical"; edit `tracking/config.py` (BallConfig, EventConfig) or the
linker/event code and run this to see what the change does in seconds,
not a night of tracking. Nothing is written: the checkpoints and the staged
match are untouched (re-track or re-stage to adopt a change).

The audio onsets are the ones cached at tracking time. If the audio
settings (EventConfig.audio_min_strength / audio_separation_seconds) have
changed, pass --reread-audio VIDEO to read them again from the recording
with the current settings (needs ffmpeg).

--timing prints the run's timing summary (timing_summary.json) and each
chunk's per-stage figures instead.

Exit status: 0 when every chunk replayed is identical, 1 when any differs,
2 on a problem (missing or mismatched sidecar, no such folder).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from logging_config import configure_logging  # noqa: E402
from tracking import events as events_stage  # noqa: E402
from tracking import replay  # noqa: E402
from tracking import timing as timing_stage  # noqa: E402
from tracking.config import TrackerConfig  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Builds the argument parser.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        description="Re-run ball linking and event detection on a tracking run's chunks."
    )
    parser.add_argument("work_dir", type=Path, help="The tracking run's checkpoint folder.")
    parser.add_argument("--chunk", type=int, default=None, help="Only this chunk (0-based).")
    parser.add_argument(
        "--reread-audio",
        type=Path,
        default=None,
        metavar="VIDEO",
        help="Read the audio onsets again from this recording with the current settings.",
    )
    parser.add_argument(
        "--timing", action="store_true", help="Print the run's timing records and exit."
    )
    return parser


def timing_lines(work_dir: Path) -> list[str]:
    """Printable lines for a run's timing files.

    Args:
        work_dir: The work folder.

    Returns:
        The summary line, then one line per chunk with each stage's wall
        seconds.
    """
    paths = sorted(work_dir.glob("chunk_*_timing.json"))
    records = timing_stage.read_records(paths)
    lines = [timing_stage.summary_line(timing_stage.summarize(records))]
    for record in records:
        stages = ", ".join(
            f"{name} {spent['wall']:.1f}" for name, spent in record.get("stages", {}).items()
        )
        lines.append(
            f"  chunk {record['chunk']}: {record['total']['wall']:.1f}s wall, "
            f"{record['frames_decoded']} frames; {stages}"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    """Replays the chunks and prints the comparison.

    Args:
        argv: Arguments; the process's own when omitted.

    Returns:
        0 when every chunk is identical, 1 when any differs, 2 on a problem.
    """
    args = build_parser().parse_args(argv)
    configure_logging()
    work_dir = args.work_dir
    if not work_dir.is_dir():
        print(f"error: no such folder: {work_dir}", file=sys.stderr)
        return 2
    if args.timing:
        for line in timing_lines(work_dir):
            print(line)
        return 0
    indexes = [args.chunk] if args.chunk is not None else replay.sidecar_indexes(work_dir)
    if not indexes:
        print(
            f"error: no candidate sidecars (chunk_NNNN_candidates.npz) in {work_dir}; "
            "track with them on (the default) first.",
            file=sys.stderr,
        )
        return 2
    config = TrackerConfig()
    differs = False
    totals = {"hits": [0, 0], "bounces": [0, 0], "nets": [0, 0]}
    for index in indexes:
        try:
            audio: object = "cached"
            if args.reread_audio is not None:
                meta = replay.load_sidecar(replay.candidates_path(work_dir, index)).meta
                window = meta["window"]
                audio = events_stage.read_audio_onsets(
                    args.reread_audio, window["read_start"], window["read_end"], config.events
                )
            result = replay.replay_chunk(work_dir, index, config, audio=audio)
        except replay.SidecarError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        comparisons = replay.compare(result)
        for line in replay.describe(result, comparisons):
            print(line)
        for item in comparisons:
            totals[item.kind][0] += item.checkpoint
            totals[item.kind][1] += item.replay
            differs = differs or not item.identical
    summary = ", ".join(f"{kind} {old} -> {new}" for kind, (old, new) in totals.items())
    verdict = "some chunks differ" if differs else "every chunk identical"
    print(f"Replayed {len(indexes)} chunk(s): {summary} (checkpoint -> replay); {verdict}.")
    print(json.dumps({"chunks": indexes, "totals": totals, "identical": not differs}))
    return 1 if differs else 0


if __name__ == "__main__":
    sys.exit(main())
