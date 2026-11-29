"""CLI: export one match as versioned JSON and CSV (schema rally-ai/raw-export).

Usage:
    # A staged match (tracked from video, or imported):
    python scripts/export_match.py --pending path/to/2026-08-21_Opponent.json --out OUT_DIR

    # A finalized match from the app's database, joined to its staged JSON:
    python scripts/export_match.py --match-id 3 --out OUT_DIR

Writes <stem>.export.json, a <stem>.export_csv/ folder (shots, points, games,
sets, events + metadata.json) and the same as <stem>.export_csv.zip. Reads
only; nothing in the database or the staged JSON changes. Choose an output
folder outside the repository - this is personal match data.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from logging_config import configure_logging  # noqa: E402
from outputs import raw_export  # noqa: E402
from outputs.schema_check import validate  # noqa: E402
from swingvision_import.config import ImportConfig  # noqa: E402
from swingvision_import.db import get_connection  # noqa: E402
from swingvision_import.pipeline import SwingVisionImportPipeline  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Parses arguments, builds the export, validates it and writes it.

    Args:
        argv: Arguments (sys.argv when None).

    Returns:
        0 on success, 1 when the export does not validate against its schema.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pending", type=Path, help="A staged match's pending JSON.")
    source.add_argument("--match-id", type=int, help="A finalized match's id.")
    parser.add_argument("--out", type=Path, required=True, help="Output folder.")
    parser.add_argument(
        "--no-checkpoints",
        action="store_true",
        help="Do not read the tracker's work folder for bounce and net times.",
    )
    args = parser.parse_args(argv)
    configure_logging()
    config = ImportConfig()
    pipeline = SwingVisionImportPipeline(config)
    use = not args.no_checkpoints
    if args.pending is not None:
        document = raw_export.export_staged(args.pending, pipeline, use_checkpoints=use)
        stem = args.pending.stem
    else:
        connection = get_connection(config.db_path, config.schema_path)
        try:
            document = raw_export.export_finalized(
                connection, args.match_id, config.pending_dir, pipeline, use_checkpoints=use
            )
        finally:
            connection.close()
        stem = f"match_{args.match_id}"
    problems = validate(document, raw_export.load_schema())
    paths = raw_export.write_export(document, args.out, stem)
    counts = ", ".join(f"{len(document[t])} {t}" for t in raw_export.TABLES)
    print(f"Schema {document['schema']} {document['schema_version']}: {counts}")
    print("Review status: " + ", ".join(f"{k} {v}" for k, v in document["review_summary"].items()))
    for note in document["notes"]:
        print(f"note: {note}")
    for kind, path in paths.items():
        print(f"{kind}: {path}")
    if problems:
        print(f"SCHEMA PROBLEMS ({len(problems)}):")
        for problem in problems[:20]:
            print(f"  {problem}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
