"""CLI: record a recording's benchmark split by its SHA-256, before it is tracked.

Usage:
    python scripts/register_split.py <video> --split train|val|test --name <label> \\
        [--labels-dir DIR] [--dry-run]

Hashes the video with the tracker's own `tracking.video.file_checksum` (the
same SHA-256 the tracker stores as `tracking["video"]["checksum"]`, read
in chunks so a multi-gigabyte file is streamed, never loaded) and records
it in the benchmark split manifest (`splits.json` in the labels folder,
`%LOCALAPPDATA%\\rally-ai\\benchmark` by default). `benchmark.assign_split`
and the training exporter then find the match in that split once it is
tracked, whatever its staged file is called.

An entry is never changed: registering the same recording again in the
same split does nothing; in another split it is refused (exit 2).
`--dry-run` prints the checksum and the entry it would write, and writes
nothing. Exit status: 0 recorded (or already there), 2 a problem to fix.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from tracking import benchmark  # noqa: E402
from tracking import video as video_stage  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """The command line.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path, help="the recording")
    parser.add_argument("--split", choices=benchmark.SPLITS, required=True)
    parser.add_argument("--name", required=True, help="a label for the match, e.g. 2026-12-02")
    parser.add_argument(
        "--labels-dir", type=Path, help="the benchmark folder holding splits.json"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the checksum and entry, write nothing"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Hashes the recording and records its split.

    Args:
        argv: Arguments; the process's own when omitted.

    Returns:
        The exit status: 0 on success, 2 on a problem the user can fix.
    """
    args = build_parser().parse_args(argv)
    config = (
        benchmark.BenchmarkConfig(labels_dir=args.labels_dir)
        if args.labels_dir is not None
        else benchmark.BenchmarkConfig()
    )
    try:
        print(f"Hashing {args.video} ...", flush=True)
        checksum = video_stage.file_checksum(args.video)
        entry, written = benchmark.register_video(
            config,
            checksum,
            args.split,
            args.name,
            video_name=args.video.name,
            dry_run=args.dry_run,
        )
    except (ValueError, OSError, video_stage.VideoError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    where = benchmark.manifest_path(config)
    print(f"sha256: {checksum}")
    print(json.dumps({checksum: entry}, indent=2))
    if args.dry_run:
        print(f"Dry run: nothing written. Would record it in {where}.")
    elif written:
        print(f"Recorded as {entry['split']} in {where}.")
    else:
        print(f"Already recorded as {entry['split']} in {where}; nothing changed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
