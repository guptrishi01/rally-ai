"""CLI: SwingVision .xlsx (or multiple, for an interrupted recording) ->
staged pending-review JSON.

Usage:
    python scripts/import_match.py first-half.xlsx --date 2026-08-18 \\
        --opponent "Real Opponent" --result W [--suggest]

    python scripts/import_match.py first-half.xlsx second-half.xlsx \\
        --date 2026-08-18 --opponent "Real Opponent" --result W \\
        --first-server 1:opponent --first-server 2:me \\
        --tracked-identity "Tamsin Vale"

Only stages the match for review (ingest) - finalize() into SQL is a
separate, deliberate step (not run here), same two-stage design the
pipeline itself enforces. A single xlsx_path routes through
pipeline.ingest(); two or more route through pipeline.ingest_multi_part(),
which merges them into one continuous reconstruction for a match whose
recording was cut and resumed as separate files. --suggest additionally
runs Claude-assisted review suggestions on the staged points; it spends
real API money, so it's opt-in via this flag rather than always running.

Exit status: 0 when the match is staged; 2 when an export does not exist or
cannot be read, the score cannot be read, the parts of a multi-part match
do not belong together (e.g. different tracked players), or staging would
overwrite a reviewed or already-loaded match - each reported as one plain
sentence, never a traceback.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from logging_config import configure_logging  # noqa: E402
from scripts.client import get_anthropic_client  # noqa: E402
from swingvision_import.parse import UnreadableExportError  # noqa: E402
from swingvision_import.pipeline import SwingVisionImportPipeline  # noqa: E402
from swingvision_import.records import parse_footage_rally_count  # noqa: E402
from swingvision_import.review import (  # noqa: E402
    ReviewInProgressError,
    load_pending,
    unresolved_flags,
)
from tracking.rules import parse_score  # noqa: E402

#: Exit status for input the import cannot use (a bad file, score or re-stage).
EXIT_INPUT_ERROR = 2


def _parse_first_server(values: list[str] | None) -> dict[int, str] | None:
    """Parses repeated --first-server SET:WHO args into a set_number -> who map.

    Args:
        values: Raw "SET:WHO" strings from argparse, e.g. ["1:opponent", "2:me"].

    Returns:
        The parsed map, or None if no --first-server args were given.

    Raises:
        SystemExit: Via argparse.ArgumentTypeError-style failure if a value
            isn't in "SET:WHO" form.
    """
    if not values:
        return None
    result: dict[int, str] = {}
    for value in values:
        set_number_str, _, who = value.partition(":")
        if not who or not set_number_str.isdigit():
            raise argparse.ArgumentTypeError(
                f"--first-server value must be SET:WHO (e.g. 1:opponent), got {value!r}"
            )
        result[int(set_number_str)] = who
    return result


def _rally_count(value: str) -> int:
    """argparse type for --footage-rally-count.

    Args:
        value: The raw argument.

    Returns:
        The count as a positive int.

    Raises:
        argparse.ArgumentTypeError: If it is not a whole number of at least 1.
    """
    try:
        count = parse_footage_rally_count(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if count is None:
        raise argparse.ArgumentTypeError("The rally count must be a whole number of at least 1.")
    return count


def _missing_file_problem(paths: list[Path]) -> str | None:
    """Checks that every export named on the command line is a file.

    A typo in a file name is the likeliest mistake here, and without this
    check the spreadsheet library's own error surfaces as a traceback.

    Args:
        paths: The export paths as given.

    Returns:
        A plain sentence naming the first path that is not an existing
        file, or None when all of them are.
    """
    for path in paths:
        if not path.is_file():
            return f"{path}: no such file - check the name and folder."
    return None


def _score_problem(score: str | None) -> str | None:
    """Checks --score before any file is read.

    Args:
        score: The raw --score value, or None.

    Returns:
        A plain sentence saying what is wrong, or None when the score is
        absent or readable.
    """
    try:
        parse_score(score)
    except ValueError as exc:
        return f"Final score: {exc}"
    return None


def main(argv: list[str] | None = None) -> int:
    """Parses CLI args, runs ingest (and optionally suggest), and reports flags.

    Args:
        argv: Arguments without the program name; None reads sys.argv.

    Returns:
        The exit status: 0 when staged, EXIT_INPUT_ERROR when the export,
        the score or the re-stage was refused (one sentence on stderr).
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "xlsx_paths",
        type=Path,
        nargs="+",
        help="One export, or multiple (in play order) for a match split across files.",
    )
    parser.add_argument("--date", required=True, help="ISO-format match date.")
    parser.add_argument("--opponent", required=True)
    parser.add_argument("--result", required=True, choices=["W", "L"])
    parser.add_argument(
        "--first-server",
        action="append",
        metavar="SET:WHO",
        help='Ground truth for a set\'s first server, e.g. "1:opponent" or "2:me". '
        "Repeatable, one per set.",
    )
    parser.add_argument(
        "--tracked-identity",
        help="Your name as tracked by SwingVision, cross-checked against the Settings sheet.",
    )
    parser.add_argument(
        "--player-appearance",
        help='What you were wearing, e.g. "grey shirt, black shorts" - how a footage '
        "check tells you apart from your opponent.",
    )
    parser.add_argument(
        "--footage-rally-count",
        type=_rally_count,
        metavar="N",
        help="Total rallies in the match, from the footage (SwingVision's "
        '"all rallies" export states it). Sets the ceiling a footage check can reach.',
    )
    parser.add_argument(
        "--score",
        metavar="SCORE",
        help='The final score, your games first, e.g. "7-6(2), 6-2". The "Games & sets" '
        "review step checks the games against it (ahead of the export's Sets sheet).",
    )
    parser.add_argument(
        "--suggest",
        action="store_true",
        help="Also run Claude-assisted review suggestions (spends real API money).",
    )
    args = parser.parse_args(argv)

    problem = _missing_file_problem(args.xlsx_paths) or _score_problem(args.score)
    if problem is not None:
        print(problem, file=sys.stderr)
        return EXIT_INPUT_ERROR

    configure_logging()

    pipeline = SwingVisionImportPipeline()
    ingest_kwargs = {
        "date": args.date,
        "opponent": args.opponent,
        "result": args.result,
        "first_server_by_set": _parse_first_server(args.first_server),
        "tracked_identity": args.tracked_identity,
        "final_score": args.score,
    }
    for name in ("player_appearance", "footage_rally_count"):
        if getattr(args, name) is not None:
            ingest_kwargs[name] = getattr(args, name)
    try:
        if len(args.xlsx_paths) == 1:
            json_path = pipeline.ingest(args.xlsx_paths[0], **ingest_kwargs)
        else:
            try:
                json_path = pipeline.ingest_multi_part(args.xlsx_paths, **ingest_kwargs)
            except (UnreadableExportError, ReviewInProgressError):
                raise
            except ValueError as exc:
                # ingest_multi_part's own refusals: the parts disagree on the
                # tracked player's host name, one has a Pro Points sheet, or
                # one has no Settings sheet. Each is about the files given.
                print(f"These files can't be staged as one match: {exc}", file=sys.stderr)
                return EXIT_INPUT_ERROR
    except (UnreadableExportError, ReviewInProgressError) as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_INPUT_ERROR
    print(f"Staged: {json_path}")

    if args.suggest:
        client = get_anthropic_client()
        pipeline.suggest(client, json_path)
        print("Suggestions added.")

    record = load_pending(json_path)
    flags = unresolved_flags(record)
    print(f"{len(flags)} point(s) still need review before this match can be finalized.")
    for note in record.import_notes:
        print(f"NOTE: {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
