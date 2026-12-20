"""Orchestrates the SwingVision import flow: ingest, optional AI-assisted
review suggestions, then finalize.

ingest() never touches SQL — it only stages a reviewable JSON file, routing
through either the direct Points-sheet parse (transform.py, when a Pro
export has real Points rows) or the Shots-based reconstruction fallback
(reconstruct.py, confirmed the actual path for two real non-Pro exports).
suggest() is a separate, explicit, opt-in step — it spends real API money,
so it never runs automatically inside ingest(). finalize() is the only path
into the database, and delegates the review-flag gate to
load.finalize_and_load; suggestions never bypass that gate.
"""

from __future__ import annotations

import logging
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

from ai.client import AnthropicClientLike

from . import (
    corrections,
    db,
    footage,
    games_review,
    load,
    quality_check,
    reconstruct,
    review,
    review_assist,
    review_resolve,
    sources,
)
from .config import ImportConfig
from .parse import SwingVisionParser
from .raw import RawSetRow, RawSettings, RawShotRow
from .records import MatchRecord
from .review_assist import SuggestionConfig
from .review_resolve import ResolutionConfig
from .transform import transform

logger = logging.getLogger(__name__)


def _parse_final_score(final_score: str | None) -> tuple:
    """The uploader's final score as `rules.EnteredSet`s; () when none was given.

    Args:
        final_score: E.g. "7-6(2), 6-2", host's (your) games first.

    Returns:
        One entered set per set.

    Raises:
        ValueError: If it cannot be read.
    """
    if not final_score or not final_score.strip():
        return ()
    # Imported here: the tracker package is needed only when a score is given.
    from tracking.rules import parse_score

    try:
        return parse_score(final_score)
    except ValueError as exc:
        raise ValueError(f"Final score: {exc}") from exc


def _empty_numbers_note(reconstruction: reconstruct.ReconstructionResult) -> str:
    """The import note for point numbers with no shots: a count and what
    the sheet shows around them, never a guessed cause.

    Args:
        reconstruction: A Shots reconstruction with at least one empty
            point number.

    Returns:
        One note.
    """
    empty = reconstruction.skipped_points
    context = reconstruction.empty_number_context
    parts = []
    labels = (
        (
            "fault_then_second_serve",
            "sat between a fault and its second serve and were folded across (see below)",
        ),
        (
            "between_alternating_serves",
            "sit between two serves by the same server from alternating sides - the "
            "pattern of two consecutive points, so the serving order shows no point "
            "missing there",
        ),
        (
            "before_server_change",
            "come just before a change of server, where the serving order cannot show "
            "whether a point is missing",
        ),
        ("undetermined", "cannot be placed from the sheet"),
    )
    for key, text in labels:
        numbers = context.get(key, [])
        if numbers:
            parts.append(f"{len(numbers)} {text}")
    shown = "; ".join(parts)
    return (
        f"{len(empty)} of the export's point numbers have no shots, so no point was built "
        f"from them. The cause is not recorded: such a number may be a point the "
        f"recording lost or a number SwingVision skipped. Of the {len(empty)}: {shown}. "
        f"Numbers: {empty}"
    )


class SwingVisionImportPipeline:
    """Orchestrates the SwingVision import flow.

    ingest() never touches SQL — it only stages a reviewable JSON file.
    finalize() is the only path into the database, and delegates the
    review-flag gate to load.finalize_and_load.
    """

    def __init__(self, config: ImportConfig | None = None) -> None:
        """Initializes the pipeline.

        Args:
            config: Sheet/column aliases and file paths to use. Defaults to
                ImportConfig() if not given.
        """
        self.config = config or ImportConfig()
        self._parser = SwingVisionParser(self.config)

    def ingest(
        self,
        xlsx_path: Path,
        *,
        date: str,
        opponent: str,
        result: str,
        first_server_by_set: dict[int, str] | None = None,
        tracked_identity: str | None = None,
        replace_reviewed: bool = False,
        final_score: str | None = None,
        **match_overrides: object,
    ) -> Path:
        """Parses a SwingVision export and stages it for review.

        Args:
            xlsx_path: Path to the SwingVision .xlsx export.
            date: ISO-format date of the match.
            opponent: Opponent's name.
            result: Match result, "W" or "L".
            first_server_by_set: Optional set_number -> "me"/"opponent"
                ground truth (from the intake UI) cross-checked against the
                reconstructed serve order; see quality_check.check_serve_order.
            tracked_identity: Optional self-reported name of "who I am in
                this recording", cross-checked against the Settings sheet's
                host name; see quality_check.check_tracked_identity.
            replace_reviewed: Overwrite the staged file even when it
                carries review decisions (never when it is already loaded).
            final_score: The match's final score as the uploader wrote it
                ("7-6(2), 6-2", host's (your) games first; `rules.parse_score`),
                or None. For a Shots reconstruction it is the score the
                "Games & sets" review step checks the games against,
                ahead of the Sets sheet.
            **match_overrides: Additional MatchRecord fields (e.g.
                energy_rating, pros, cons, location).

        Returns:
            Path to the staged pending-review JSON file.

        Raises:
            ValueError: If the Points sheet is empty (no Pro rollup) and
                there's also no Settings sheet to identify the tracked
                player for Shots-based reconstruction, or final_score
                cannot be read.
            review.ReviewInProgressError: If staging would overwrite a
                reviewed or already-loaded match (see guard_overwrite).
        """
        entered = _parse_final_score(final_score)
        raw = self._parser.parse(xlsx_path)

        reconstruction = None
        if raw.points:
            record = transform(
                raw,
                date=date,
                opponent=opponent,
                result=result,
                config=self.config,
                source_file=str(xlsx_path),
                **match_overrides,
            )
        else:
            if raw.settings is None:
                raise ValueError(
                    f"{xlsx_path}: Points sheet is empty (no Pro rollup) and no "
                    "Settings sheet was found to identify the tracked player for "
                    "Shots-based reconstruction."
                )
            logger.info(
                "Points sheet is empty for %s — reconstructing from Shots instead "
                "(SwingVision's point rollup needs Pro; shot tracking doesn't).",
                xlsx_path,
            )
            # reconstruct_all logs its own skipped/excluded warnings; no need
            # to re-log here.
            # Game boundaries from changes of server, seen rather than
            # replayed from guessed winners (2026-11-27 owner decision).
            reconstruction = reconstruct.reconstruct_all(
                raw.shots, raw.settings.host_name, boundaries="serve"
            )
            shots_by_point = reconstruct.group_shots_by_point(raw.shots)
            shot_pattern_summary = reconstruct.build_shot_pattern_summary(
                reconstruction.points, shots_by_point
            )
            record = MatchRecord(
                date=date,
                opponent=opponent,
                result=result,
                source_file=str(xlsx_path),
                sets=reconstruction.sets,
                source_shot_count=reconstruction.shot_rows,
                shot_pattern_summary=shot_pattern_summary,
                games_review=games_review.new_block(
                    games_review.build_target(
                        [(row.games_won, row.games_lost) for row in raw.sets], entered
                    )
                ),
                **match_overrides,
            )
            # Sets cut at the score's game counts, so the staged numbering
            # is what the "Games & sets" step shows.
            games_review.rebuild(record)

        record.import_notes = self._build_import_notes(
            record, raw.sets, raw.settings, reconstruction, first_server_by_set, tracked_identity
        )

        self.guard_overwrite(record, replace_reviewed)
        json_path = review.save_pending(record, self.config.pending_dir)
        flags = review.unresolved_flags(record)
        logger.info(
            "Staged %s vs %s at %s (%d point(s) need review)",
            date, opponent, json_path, len(flags),
        )
        return json_path

    def ingest_multi_part(
        self,
        xlsx_paths: list[Path],
        *,
        date: str,
        opponent: str,
        result: str,
        first_server_by_set: dict[int, str] | None = None,
        tracked_identity: str | None = None,
        replace_reviewed: bool = False,
        final_score: str | None = None,
        **match_overrides: object,
    ) -> Path:
        """Merges multiple exports of one interrupted match and stages it.

        For a match whose recording was cut and resumed as separate
        SwingVision files (each with its own restarting Point/Set
        numbering) — reconstructing each file independently would produce
        two wrong, incomplete scores (e.g. a set that spans the file
        boundary looks like it never finished in either file). This merges
        every file's Shots rows into one continuous sequence
        (reconstruct.merge_shots) before reconstructing once, so a set
        spanning the boundary gets one correct combined score.

        Every file must be the Shots-reconstruction case (no Points-sheet
        Pro rollup) with a matching Settings sheet — a Pro export in the
        middle of an otherwise-reconstructed match isn't supported.

        Args:
            xlsx_paths: The exports, in play order (earliest first).
            date: ISO-format date of the match.
            opponent: Opponent's name.
            result: Match result, "W" or "L".
            first_server_by_set: See ingest().
            tracked_identity: See ingest().
            replace_reviewed: See ingest().
            final_score: See ingest(). The only score a merged match can
                be checked against: no single file's Sets sheet covers it.
            **match_overrides: Additional MatchRecord fields.

        Returns:
            Path to the staged pending-review JSON file.

        Raises:
            ValueError: If fewer than 2 paths are given, any file has a
                populated Points sheet (Pro rollup — use ingest() instead),
                any file is missing a Settings sheet, or the files disagree
                on the tracked player's host name.
        """
        if len(xlsx_paths) < 2:
            raise ValueError("ingest_multi_part needs at least 2 files - use ingest() for one.")
        entered = _parse_final_score(final_score)

        raw_exports = [self._parser.parse(p) for p in xlsx_paths]
        for path, raw in zip(xlsx_paths, raw_exports, strict=True):
            if raw.points:
                raise ValueError(
                    f"{path}: has a populated Points sheet (Pro rollup) - "
                    "ingest_multi_part only supports Shots-based reconstruction."
                )
            if raw.settings is None:
                raise ValueError(f"{path}: no Settings sheet to identify the tracked player.")
        host_names = {raw.settings.host_name for raw in raw_exports}
        if len(host_names) > 1:
            raise ValueError(f"Files disagree on the tracked player's host name: {host_names}")
        host_name = raw_exports[0].settings.host_name

        logger.info(
            "Merging %d files into one continuous reconstruction for %s vs %s",
            len(xlsx_paths), date, opponent,
        )
        merged_shots = reconstruct.merge_shots([raw.shots for raw in raw_exports])
        reconstruction = reconstruct.reconstruct_all(merged_shots, host_name, boundaries="serve")
        shots_by_point = reconstruct.group_shots_by_point(merged_shots)
        shot_pattern_summary = reconstruct.build_shot_pattern_summary(
            reconstruction.points, shots_by_point
        )
        record = MatchRecord(
            date=date,
            opponent=opponent,
            result=result,
            source_files=[str(p) for p in xlsx_paths],
            sets=reconstruction.sets,
            source_shot_count=reconstruction.shot_rows,
            shot_pattern_summary=shot_pattern_summary,
            games_review=games_review.new_block(games_review.build_target(None, entered)),
            **match_overrides,
        )
        games_review.rebuild(record)
        record.import_notes = self._build_import_notes(
            record,
            raw_sets=[],  # no single file's Sets-sheet summary is a valid reference here
            settings=raw_exports[0].settings,
            reconstruction=reconstruction,
            first_server_by_set=first_server_by_set,
            tracked_identity=tracked_identity,
        )
        record.import_notes.append(
            f"Merged from {len(xlsx_paths)} files: assumes no points were lost exactly "
            "at a file boundary (no shot data exists there to check)."
        )

        self.guard_overwrite(record, replace_reviewed)
        json_path = review.save_pending(record, self.config.pending_dir)
        flags = review.unresolved_flags(record)
        logger.info(
            "Staged %s vs %s at %s (%d point(s) need review)",
            date, opponent, json_path, len(flags),
        )
        return json_path

    def staged_name(self, record: MatchRecord) -> str:
        """The pending filename a record will be saved under.

        Args:
            record: The record about to be staged.

        Returns:
            Its own pending_name if it has one, else the name
            review.allocate_pending_name would give it now.
        """
        return record.pending_name or review.allocate_pending_name(
            record, self.config.pending_dir
        )

    def guard_overwrite(self, record: MatchRecord, replace_reviewed: bool) -> None:
        """Refuses to stage over a reviewed or already-loaded match.

        Re-staging the same export lands on the same file by design; that
        must not quietly reset a person's confirmations to the guesses.

        Args:
            record: The record about to be staged.
            replace_reviewed: Allow overwriting review decisions (a loaded
                match is still refused).

        Raises:
            review.ReviewInProgressError: If the target file would lose
                review decisions or is already loaded.
        """
        path = self.config.pending_dir / self.staged_name(record)
        if not path.exists():
            return
        try:
            existing = review.load_pending(path)
        except (OSError, ValueError):
            return
        lost = review.review_progress(existing)
        if lost is None:
            return
        if existing.loaded_match_id is not None or not replace_reviewed:
            raise review.ReviewInProgressError(lost)

    def _build_import_notes(
        self,
        record: MatchRecord,
        raw_sets: list[RawSetRow],
        settings: RawSettings | None,
        reconstruction: reconstruct.ReconstructionResult | None,
        first_server_by_set: dict[int, str] | None,
        tracked_identity: str | None,
    ) -> list[str]:
        """Assembles this ingest's informational data-quality notes.

        Args:
            record: The MatchRecord just built (direct-parse or reconstructed).
            raw_sets: Raw Sets-sheet rows to cross-check the reconstructed
                score against; empty for a merged multi-part match, where
                no single file's Sets summary is a valid reference.
            settings: Parsed Settings-sheet data, for the identity check.
            reconstruction: The reconstruction result, if the Shots-based
                fallback path was used; None on the direct-parse path (no
                gap/exclusion counts to report).
            first_server_by_set: See ingest().
            tracked_identity: See ingest().

        Returns:
            Every note gathered — never blocks finalize(), just surfaces
            things worth a human's attention.
        """
        notes = []
        if reconstruction is not None:
            if reconstruction.skipped_points:
                notes.append(_empty_numbers_note(reconstruction))
            if reconstruction.merged_fault_points:
                notes.append(
                    f"{len(reconstruction.merged_fault_points)} first-serve fault(s) were "
                    "folded into the second serve that followed instead of being scored as "
                    "points of their own (same server, same side, first serve not in): "
                    f"point(s) {reconstruction.merged_fault_points}"
                )
            if reconstruction.folded_across_gaps:
                notes.append(
                    f"{len(reconstruction.folded_across_gaps)} empty point number(s) "
                    f"{reconstruction.folded_across_gaps} sat between a fault and its second "
                    "serve - same server, same side, close together in time - and were taken "
                    "as numbers SwingVision skipped, not as lost points."
                )
            if reconstruction.no_rally_types:
                # Not "non-match activity": the export simply does not say
                # which shots were serves, returns or rally shots, and the
                # Stroke column is not used in its place (a guess is not
                # an import).
                notes.append(
                    f"The export's Shots sheet has {reconstruction.shot_rows} shot(s), but "
                    "none carries a shot Type (serve, return or rally shot) - no row's Type "
                    "column names one. Points are built from those types, so "
                    "no points could be reconstructed and this match cannot be loaded. "
                    "Re-export the match from SwingVision (check the Shots sheet's Type "
                    "column is filled in), or track the video with Rally AI's own tracker."
                )
            elif reconstruction.excluded_points:
                notes.append(
                    f"{len(reconstruction.excluded_points)} point(s) were excluded as "
                    f"non-match activity (e.g. a fed ball between points): "
                    f"{reconstruction.excluded_points}"
                )
        if reconstruction is None and record.tracking is None:
            # Said, not hidden: the stored False is a default, not a reading.
            notes.append(
                "SwingVision's point rollup has no net-approach column, so every point "
                "is staged as no net approach - that is unknown, not observed."
            )
        if games_review.applies(record):
            # The games-and-sets view already compares each set with the
            # score (sheet or entered) and says what to do about it.
            notes.extend(games_review.summary_notes(record))
        else:
            notes.extend(quality_check.check_score_against_sets_sheet(record.sets, raw_sets))
        notes.extend(quality_check.check_result_against_sets_sheet(record.result, raw_sets))
        notes.extend(quality_check.check_serve_order(record.sets, first_server_by_set))
        notes.extend(quality_check.check_tracked_identity(settings, tracked_identity))
        notes.extend(
            quality_check.check_footage_rally_count(record.sets, record.footage_rally_count)
        )
        return notes

    def shots_by_point(self, record: MatchRecord) -> dict[int, list[RawShotRow]] | None:
        """Re-derives point_number -> shots for a staged record.

        Re-merges multi-part files the same way ingest_multi_part() did, so
        source_point_number (assigned from the merged sequence at ingest
        time) still resolves correctly.

        Args:
            record: The staged match record.

        Returns:
            The lookup, or None if the record has no source file(s) at all
            to re-parse (distinct from a source that parses to zero shots).
        """
        raw_exports = sources.parse_sources(record, self._parser)
        if not raw_exports:
            return None
        shots = (
            reconstruct.merge_shots([raw.shots for raw in raw_exports])
            if len(raw_exports) > 1
            else raw_exports[0].shots
        )
        return reconstruct.group_shots_by_point(shots)

    def archive_sources(self, json_path: Path) -> Path | None:
        """Packs a staged match's exports into one zip and re-points at it.

        Called after staging succeeds, by callers that own the export files
        outright - the web app, whose uploads are already its own copies in
        data/uploads/. **Not** called by ingest() itself, because the CLI
        path is handed the user's own file and must never delete it.

        A SwingVision .xlsx is an OOXML zip whose parts are stored with
        little compression, so deflating it measures at roughly 40% saved -
        worth doing. Footage is deliberately *not* included: H.264/H.265 is
        already entropy-coded (measured at -0.0%, i.e. very slightly
        larger), and zipping it would also break Film Review, which streams
        the file straight from disk through a <video> tag.

        Idempotent: a record already pointing at an archive is returned
        unchanged rather than double-packed.

        Args:
            json_path: Path to the pending JSON written by ingest().

        Returns:
            The archive's path, or None if the record had no source files
            on disk to pack (already archived, or a record with none), or
            was staged by the independent tracker from a video.
        """
        # Under the file's lock: the record is loaded, changed and saved
        # whole, which must not interleave with another writer.
        with review.pending_lock(json_path):
            return self._archive_sources(json_path)

    def _archive_sources(self, json_path: Path) -> Path | None:
        """archive_sources' body, run with the file's lock held.

        Args:
            json_path: Path to the pending JSON written by ingest().

        Returns:
            See archive_sources.
        """
        record = review.load_pending(json_path)
        if record.source_archive:
            return Path(record.source_archive)
        if record.tracking is not None:
            # A tracker-staged match's source is the recording itself:
            # never zip it, never delete it.
            return None

        sources = [Path(p) for p in (record.source_files or [])]
        if not sources and record.source_file:
            sources = [Path(record.source_file)]
        sources = [p for p in sources if p.exists()]
        if not sources:
            return None

        archive_path = sources[0].with_name(f"{json_path.stem}_exports.zip")
        with zipfile.ZipFile(
            archive_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9
        ) as archive:
            for source in sources:
                archive.write(source, arcname=source.name)

        # Only unlink once the archive is closed and every member is in it,
        # so a failure part-way through leaves the originals untouched.
        for source in sources:
            source.unlink()

        record.source_archive = str(archive_path)
        record.source_files = [source.name for source in sources]
        record.source_file = None
        self._save_at(record, json_path)
        logger.info(
            "Archived %d export(s) into %s", len(sources), archive_path.name
        )
        return archive_path

    def suggest(
        self,
        client: AnthropicClientLike,
        json_path: Path,
        *,
        suggestion_config: SuggestionConfig | None = None,
    ) -> MatchRecord:
        """Generates Claude-assisted suggestions for a staged match's flagged points.

        Opt-in and separate from ingest()/finalize() on purpose — this
        spends real API money, so it never runs automatically. Only
        applies to points that came from Shots-based reconstruction
        (source_point_number is not None); a direct Points-sheet parse has
        no raw shot sequence to re-fetch and reason over. Never clears
        needs_review — the user still confirms every point by hand.

        Args:
            client: An anthropic.Anthropic-shaped client (injected so
                tests never hit the real API or spend real money).
            json_path: Path to a pending JSON file previously written by
                ingest().
            suggestion_config: Model/token settings. Defaults
                to SuggestionConfig() if not given.

        Returns:
            The record with ai_suggested_point_end_type/
            ai_suggestion_reasoning filled in where a suggestion succeeded.
            Also re-saved to the same pending JSON path so the suggestions
            persist across the actual manual review.

        Raises:
            ValueError: If the staged record has neither source_file nor
                source_files to re-parse.
            review.ReviewClosedError: If the match is already loaded;
                raised before any call is made.
        """
        record = review.load_pending(json_path)
        review.ensure_open(record)
        shots_by_point = self.shots_by_point(record)
        if shots_by_point is None:
            raise ValueError(f"{json_path}: record has no source_file(s) to re-parse.")

        suggestion_config = suggestion_config or SuggestionConfig()

        # Only points still awaiting a human decision are worth asking
        # about: one the reviewer has already confirmed is settled, and a
        # suggestion attached to it is noise the next re-run pays for.
        # A point marked as not played is left out of the match: no call.
        set_aside = games_review.not_played_points(record)
        targets = [
            (set_record, point)
            for set_record in record.sets
            for point in set_record.points
            if point.source_point_number is not None
            and point.needs_review
            and point.source_point_number not in set_aside
        ]

        # Every call is independent and stateless - one point's own shot
        # sequence in, one classification out - so this is the same
        # sanctioned ThreadPoolExecutor case as ai/generate.py's three
        # specialists, just wider. Concurrency changes only how long the
        # batch takes: results are attached through an explicit
        # future -> point map, never by completion order, and a point that
        # fails still fails alone.
        suggested_count = 0
        updates: dict[tuple[int, int, int], Callable] = {}
        workers = max(1, min(self.config.suggestion_workers, len(targets) or 1))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    review_assist.suggest_point_resolution,
                    client,
                    suggestion_config,
                    point,
                    shots_by_point.get(point.source_point_number, []),
                    record.reviewer_note,
                ): (set_record, point)
                for set_record, point in targets
            }
            for future in as_completed(futures):
                set_record, point = futures[future]
                try:
                    suggestion = future.result()
                except review_assist.SuggestionError:
                    logger.exception(
                        "Suggestion failed for set %d game %d point %d",
                        set_record.set_number,
                        point.game_number,
                        point.point_number,
                    )
                    continue
                updates[review.point_key(set_record.set_number, point)] = (
                    lambda p, s=suggestion: self._apply_suggestion(p, s)
                )
                suggested_count += 1

        # Written onto the file as it is now, not over it: the reviewer may
        # have confirmed points while the calls were running.
        record = self._merge_points(json_path, updates)
        logger.info("Generated %d suggestion(s) for %s", suggested_count, json_path)
        return record

    @staticmethod
    def _apply_suggestion(point, suggestion) -> None:
        """Attaches one Claude suggestion to a point, leaving its flag alone.

        Args:
            point: The flagged point.
            suggestion: review_assist's suggestion for it.
        """
        point.ai_suggested_point_end_type = suggestion.point_end_type
        point.ai_suggestion_reasoning = suggestion.reasoning

    def verify_footage(
        self,
        client,
        json_path: Path,
        videos: list[Path],
        *,
        footage_config: footage.FootageConfig | None = None,
        progress: Callable[[footage.FootageRunSummary], None] | None = None,
        frame_source: Callable[[Path, footage.PointWindow], list[footage.Frame]] | None = None,
        clock_offset: Callable[[Path, list[float]], footage.ClockOffset | None] | None = None,
    ) -> footage.FootageRunSummary:
        """Checks flagged points against the footage, auto-confirming agreement.

        The second independent source the review gate never had:
        reconstruct.py guesses an outcome from shot geometry, and this looks
        at the video and judges the same point *without being told that
        guess*. A point clears only when both say the same thing and the
        footage verdict is high-confidence - one source is never enough,
        the same rule that stops suggest() resolving anything. Disagreements
        and anything unclear stay flagged, with the verdict attached so the
        human review is better informed rather than skipped.

        Spends real API money (one vision call per flagged point), so it is
        opt-in and separate from ingest(), exactly like suggest().

        Args:
            client: An anthropic.Anthropic-shaped client, injected so tests
                never hit the real API. Needs `beta.messages.create`.
            json_path: A pending JSON file written by ingest().
            videos: One video per part, in part order. A single-part match
                takes a one-element list.
            footage_config: Model, frame and concurrency settings.
            progress: Called with a running summary as points complete, so
                a UI can poll one.
            frame_source: Override for frame extraction, so tests can drive
                the whole flow without a video file.
            clock_offset: Override for measuring how far each recording's
                clock runs behind the sheet's (footage.measure_clock_offset
                by default). Not measured at all when `frame_source` is
                given and this is not, since there is then no real video.

        Returns:
            What the run did, including real token usage and cost.

        Raises:
            ValueError: If the record has no source file(s) to re-parse.
            footage.FootageAlignmentError: If the videos cannot contain the
                times the export recorded - the condensed-export case.
            review.ReviewClosedError: If the match is already loaded;
                raised before any call is made.
        """
        config = footage_config or footage.FootageConfig()
        record = review.load_pending(json_path)
        review.ensure_open(record)
        shots_by_point = self.shots_by_point(record)
        if shots_by_point is None:
            raise ValueError(f"{json_path}: record has no source file(s) to re-parse.")

        host_name = self._host_name(record)
        windows: dict[int, footage.PointWindow] = {}
        for source_point, shots in shots_by_point.items():
            window = footage.plan_point(shots, host_name)
            if window is not None:
                windows[source_point] = window

        # Refuse footage that cannot contain these timestamps before
        # spending anything: frames from the wrong rally would still produce
        # a confident-sounding verdict, which is worse than no check at all.
        latest_by_part: dict[int, float] = {}
        for window in windows.values():
            latest_by_part[window.part] = max(
                latest_by_part.get(window.part, 0.0), window.last_shot
            )
        exe = footage.ffmpeg_exe()
        durations = [footage.probe_duration(video, exe) for video in videos]
        # In full-match mode the guard refuses anything too short; in
        # condensed-rallies mode the whole point is that the video IS too
        # short, and the retrieval path handles the mismatch honestly, so
        # the guard is deliberately skipped. The caller opts in explicitly
        # via FootageConfig.source - there is no auto-detection.
        if config.source != "condensed_rallies":
            footage.check_alignment(latest_by_part, durations)

        # The sheet's clock and the recording's are not guaranteed to share
        # a zero. Measured on a real match the video ran 1.99s behind, so
        # the frames "after the last shot" stopped before the rally did and
        # every verdict came back inconclusive. Ball strikes are audible,
        # which makes the offset measurable for free before anything is
        # spent. Full-length footage only: the rallies-only export has no
        # single offset to find.
        offset_notes: list[str] = []
        measure = clock_offset
        if measure is None and frame_source is None:
            measure = lambda video, times: footage.measure_clock_offset(video, times, exe)  # noqa: E731
        if measure is not None and config.source != "condensed_rallies":
            for part, video in enumerate(videos):
                times = [
                    shot.video_time
                    for shots in shots_by_point.values()
                    for shot in shots
                    if shot.source_part == part and shot.video_time is not None
                ]
                found = measure(video, times)
                if found is None or not found.trusted:
                    offset_notes.append(
                        f"{video.name}: could not confirm from the audio that the "
                        "footage and the sheet share a clock, so the sheet's times "
                        "were used as they are."
                    )
                    continue
                if abs(found.seconds) < 0.25:
                    continue
                for source_point, window in windows.items():
                    if window.part == part:
                        windows[source_point] = footage.shift_window(window, found.seconds)
                logger.info(
                    "%s runs %+.2fs from the sheet's clock (strength %.1f); frames shifted",
                    video.name,
                    found.seconds,
                    found.strength,
                )

        targets = [
            (set_record, point)
            for set_record in record.sets
            for point in set_record.points
            if point.needs_review
            and point.source_point_number not in games_review.not_played_points(record)
            and point.source_point_number in windows
            and footage.awaits_check(point.footage_check, config.source)
        ]

        # The denominator every coverage figure is a fraction of. Counted
        # off the record once, not off the targets list, because "played"
        # is independent of which points are still eligible for a check
        # (confirmed points still count toward what the user played).
        points_played = sum(
            1
            for set_record in record.sets
            for point in set_record.points
            if point.source_point_number is not None
        )
        summary = footage.FootageRunSummary(
            points_played=points_played,
            footage_rally_count=record.footage_rally_count,
        )
        summary.notes.extend(offset_notes)
        if not targets:
            return summary

        switch = footage.FallbackSwitch(config.use_fallbacks)
        extract = frame_source or (
            lambda video, window: footage.frames_for_point(video, window, config, exe)
        )

        host_name = self._host_name(record)
        condensed = config.source == "condensed_rallies"

        def check_full(
            point,
        ) -> tuple[footage.FootageVerdict, footage.FootageVerdict | None]:
            """Reads the point, and reads it again where that could settle it.

            The second reading gets the stills without the ball-path image,
            so the two are judged from different evidence. It is only
            taken when there is a ball-path image to leave out and
            footage.wants_second_reading says it could change the result.
            """
            window = windows[point.source_point_number]
            frames = extract(videos[window.part], window)

            def read(these) -> footage.FootageVerdict:
                return footage.judge_point(
                    client,
                    config,
                    window,
                    these,
                    record.reviewer_note,
                    switch,
                    player_appearance=record.player_appearance,
                )

            first = read(frames)
            stills = [frame for frame in frames if frame.caption is None]
            if (
                not config.corroborate
                or len(stills) == len(frames)
                or not footage.wants_second_reading(
                    first, point, window, config.corroboration_confidence
                )
            ):
                return first, None
            return first, read(stills)

        def check_condensed(
            point,
        ) -> tuple[footage.LocationVerdict | None, footage.FootageVerdict | None]:
            """Locate first, then judge only when the rally was found.

            Returns (location_verdict, judge_verdict). Either can be None:
            - location only, judge=None: rally not present in this footage.
              Caller marks not_in_footage and moves on.
            - location + judge: normal auto-confirm / disagree path.
            """
            window = windows[point.source_point_number]
            # Every target has a window, and every window was planned from
            # this point's own shots, so both lookups below always find it.
            point_shots = shots_by_point[point.source_point_number]
            center = footage.predict_condensed_center(
                shots_by_point,
                point.source_point_number,
                durations[window.part],
                config.retrieval_min_duration_padding,
            )
            half = config.retrieval_window
            window_start = max(0.0, center - half)
            window_end = min(durations[window.part], center + half)
            window_seconds = window_end - window_start
            if window_seconds <= 0:
                return None, None

            retrieval_frame_bytes = footage.extract_frames(
                videos[window.part],
                window_start,
                window_seconds,
                config.retrieval_frames,
                config.frame_width,
                exe,
            )
            step = window_seconds / max(1, config.retrieval_frames)
            retrieval_frames = [
                footage.Frame("search", i * step, jpeg)
                for i, jpeg in enumerate(retrieval_frame_bytes)
            ]
            fingerprints = footage.fingerprint_point(point_shots, host_name)
            location = footage.locate_point_in_condensed(
                client, config, fingerprints, retrieval_frames, window_seconds, switch
            )
            if not location.found or location.confidence == "low":
                return location, None

            # Shift the judge window to the located rally end. The sheet
            # tells us the rally's own duration; we re-aim the judge call at
            # window_start + offset + (rally_duration - end_window_before).
            rally_duration = window.last_shot - window.first_shot
            rally_start_in_file = window_start + location.offset_s
            rally_end_in_file = rally_start_in_file + rally_duration
            located_window = footage.PointWindow(
                part=window.part,
                first_shot=rally_start_in_file,
                prev_shot=(
                    rally_end_in_file - (window.last_shot - window.prev_shot)
                    if window.prev_shot is not None
                    else None
                ),
                last_shot=rally_end_in_file,
                tracked_serving=window.tracked_serving,
                tracked_side=window.tracked_side,
                shot_count=window.shot_count,
            )
            frames = extract(videos[window.part], located_window)
            judge = footage.judge_point(
                client,
                config,
                located_window,
                frames,
                record.reviewer_note,
                switch,
                player_appearance=record.player_appearance,
            )
            return location, judge

        # One vision call per point in full mode; up to two per point in
        # condensed mode (one retrieval + one judge if the rally was found).
        # Each point is independent and stateless - the same sanctioned
        # ThreadPoolExecutor case as suggest() and ai/generate.py. Verdicts
        # attach through an explicit future -> point map, never completion
        # order, and results are tallied here on the main thread rather
        # than in the workers.
        # Results waiting to be written: point key -> how to record them on
        # a fresh copy of that point. Never applied to `record` itself,
        # which was loaded before the run and goes stale the moment the
        # reviewer confirms anything meanwhile (see _merge_points).
        pending: dict[tuple[int, int, int], Callable] = {}
        workers = max(1, min(config.workers, len(targets)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            if condensed:
                futures = {
                    executor.submit(check_condensed, point): (set_record, point)
                    for set_record, point in targets
                }
            else:
                futures = {
                    executor.submit(check_full, point): (set_record, point)
                    for set_record, point in targets
                }
            for done, future in enumerate(as_completed(futures), start=1):
                set_record, point = futures[future]
                try:
                    result = future.result()
                except footage.FootageError:
                    logger.exception(
                        "Footage check failed for set %d game %d point %d",
                        set_record.set_number,
                        point.game_number,
                        point.point_number,
                    )
                    summary.failed += 1
                else:
                    window = windows[point.source_point_number]
                    if condensed:
                        location, verdict = result
                        if location is not None:
                            summary.input_tokens += location.input_tokens
                            summary.output_tokens += location.output_tokens
                        if verdict is None:
                            # Retrieval missed (or came back low-confidence).
                            # Honest reporting: the point stays flagged, with
                            # "not in this footage" as the attached context.
                            reason = (
                                location.reasoning
                                if location is not None
                                else "no shot sequence to search by"
                            )
                            pending[review.point_key(set_record.set_number, point)] = (
                                lambda p, why=reason: self._apply_not_in_footage(
                                    p,
                                    "rally not found in the condensed export's window - "
                                    + why,
                                )
                            )
                            summary.not_in_footage += 1
                            summary.usd = footage.actual_cost(
                                summary.input_tokens,
                                summary.output_tokens,
                                config.model,
                            )
                            if done % 10 == 0:
                                self._merge_points(json_path, pending)
                            if progress is not None:
                                progress(summary)
                            continue
                        second = None
                    else:
                        verdict, second = result
                    if second is None:
                        outcome = footage.compare(verdict, point, window)
                    else:
                        outcome = footage.corroborate(
                            verdict, second, point, window, config.corroboration_confidence
                        )
                        summary.second_readings += 1
                        summary.input_tokens += second.input_tokens
                        summary.output_tokens += second.output_tokens
                        if outcome == "agrees":
                            summary.corroborated += 1
                    pending[review.point_key(set_record.set_number, point)] = (
                        lambda p, v=verdict, o=outcome, s=second: self._apply_verdict(p, v, o, s)
                    )
                    summary.checked += 1
                    summary.input_tokens += verdict.input_tokens
                    summary.output_tokens += verdict.output_tokens
                    expected = "tracked" if window.tracked_serving else "opponent"
                    if verdict.server_seen not in (expected, "unclear"):
                        summary.server_mismatches += 1
                    if outcome == "agrees":
                        summary.agreed += 1
                    elif outcome == "disagrees":
                        summary.disagreed += 1
                    else:
                        summary.inconclusive += 1
                    summary.usd = footage.actual_cost(
                        summary.input_tokens, summary.output_tokens, config.model
                    )
                # Save as we go: a run costs real money, and losing it to a
                # crash at point 170 of 180 would mean paying for it twice.
                if done % 10 == 0:
                    self._merge_points(json_path, pending)
                if progress is not None:
                    progress(summary)

        # Proportional, with a floor: 3 of 180 is noise, but 2 of 2 is the
        # whole run and worth saying out loud.
        if summary.server_mismatches >= 2 and (
            summary.server_mismatches > summary.checked // 10
        ):
            summary.notes.append(
                f"{summary.server_mismatches} of {summary.checked} checked points showed a "
                "different server than the export recorded - this footage may not line up "
                "with this export. Treat the results with suspicion."
            )
        self._merge_points(json_path, pending)
        logger.info(
            "Footage check on %s: %d/%d points played; %d agreed, %d disagreed, "
            "%d inconclusive, %d not in footage, %d failed ($%.2f)",
            json_path.name,
            summary.checked,
            summary.points_played,
            summary.agreed,
            summary.disagreed,
            summary.inconclusive,
            summary.not_in_footage,
            summary.failed,
            summary.usd,
        )
        return summary

    def _merge_points(
        self,
        json_path: Path,
        updates: dict[tuple[int, int, int], Callable],
    ) -> MatchRecord:
        """Writes a background run's per-point results onto the file as it is now.

        A footage check or a suggestion run loads the record once and works
        for minutes; meanwhile the reviewer keeps confirming points. Saving
        the run's own stale copy would put the sheet's guess back over a
        person's answer. Instead, under the file's lock, the record is
        loaded fresh and only the run's own points are touched - and never
        one that has been settled since: a human confirmation, or any flag
        already cleared, always wins.

        Args:
            json_path: The pending JSON file.
            updates: Point key (review.point_key) -> a function that records
                the run's result on that point. Emptied once written.

        Returns:
            The fresh record as saved.

        Raises:
            review.ReviewClosedError: If the match was loaded meanwhile;
                nothing is written.
        """
        with review.pending_lock(json_path):
            fresh = review.load_pending(json_path)
            review.ensure_open(fresh)
            for set_record in fresh.sets:
                for point in set_record.points:
                    apply = updates.get(review.point_key(set_record.set_number, point))
                    if apply is None:
                        continue
                    settled = point.confirmed_by == "human" or (
                        not point.needs_review and point.point_won is not None
                    )
                    if not settled:
                        apply(point)
            self._save_at(fresh, json_path)
        updates.clear()
        return fresh

    @staticmethod
    def _save_at(record: MatchRecord, json_path: Path) -> Path:
        """Saves a record back to exactly the file it was loaded from.

        Args:
            record: The record to save.
            json_path: The file it came from - the one its lock guards.

        Returns:
            The path written.
        """
        record.pending_name = json_path.name
        return review.save_pending(record, json_path.parent)

    @staticmethod
    def _apply_verdict(
        point,
        verdict: footage.FootageVerdict,
        outcome: str,
        second: footage.FootageVerdict | None = None,
    ) -> None:
        """Records a footage verdict, clearing the flag only on agreement.

        Args:
            point: The point that was checked.
            verdict: What the footage said (the first reading).
            outcome: compare()'s answer, or corroborate()'s when there
                were two readings.
            second: The second, stills-only reading, if one was taken. It
                is recorded in full so a reviewer can see what each
                reading said, not just that they were weighed.
        """
        point.footage_check = {
            "verdict": outcome,
            "point_end_type": verdict.point_end_type,
            # None for "unclear": a reading that did not see the winner is
            # never stored as a loss.
            "point_won": footage.reading_won(verdict),
            "winner": verdict.winner,
            "confidence": verdict.confidence,
            "reasoning": verdict.reasoning,
            "at_net": verdict.tracked_at_net,
            "server_seen": verdict.server_seen,
        }
        if second is not None:
            # A second reading is only taken when the first saw a ball-path
            # image to leave out (see check_full), so the evidence each
            # used is known exactly and shown to the reviewer.
            point.footage_check["evidence"] = "stills_and_ball_path"
            point.footage_check["second_reading"] = {
                "point_end_type": second.point_end_type,
                "point_won": footage.reading_won(second),
                "winner": second.winner,
                "confidence": second.confidence,
                "reasoning": second.reasoning,
                "evidence": "stills",
            }
        if outcome == "agrees":
            # Nothing is overwritten: the footage agreed with what is
            # already recorded, so only the flag clears.
            point.needs_review = False
            point.confirmed_by = "footage"

    @staticmethod
    def _apply_not_in_footage(point, reason: str) -> None:
        """Marks a point as structurally absent from the condensed footage.

        The condensed rallies-only export does not contain every point - no
        ace, double fault, service winner or return error is a rally, so no
        amount of retrieval can find them. Rather than fabricate an answer
        by judging a nearby rally, the point stays flagged for the human
        and the reason is attached as context.

        Args:
            point: The flagged point.
            reason: Short message shown to the reviewer.
        """
        point.footage_check = {
            "verdict": footage.NOT_IN_FOOTAGE,
            "point_end_type": "unclear",
            # The footage said nothing about this point: no winner from it.
            "point_won": None,
            "winner": "unclear",
            "confidence": "high",
            "reasoning": reason,
            "at_net": "unclear",
            "server_seen": "unclear",
        }

    def _host_name(self, record: MatchRecord) -> str:
        """The tracked player's name as it appears on this match's shots.

        Args:
            record: The staged match record.

        Returns:
            The Settings sheet's host name, or "" if it cannot be read.
        """
        raw_exports = sources.parse_sources(record, self._parser)
        if not raw_exports or raw_exports[0].settings is None:
            return ""
        return raw_exports[0].settings.host_name

    def resolve(
        self,
        client: AnthropicClientLike,
        json_path: Path,
        *,
        resolution_config: ResolutionConfig | None = None,
    ) -> MatchRecord:
        """Parses every flagged point's human review_answer into resolved_* fields.

        Opt-in and separate from ingest()/suggest()/finalize() — spends
        real API money, so it never runs automatically. Run this after
        hand-editing review_answer onto the points you've actually
        reviewed (any point, not just reconstructed ones — a direct-parse
        point can carry a review_answer too, just without raw shot context
        to enrich it). Never clears needs_review or touches the real
        point_end_type/point_won/net_approach fields — apply_resolutions()
        is the only thing that does that, as one more explicit human
        checkpoint.

        Args:
            client: An anthropic.Anthropic-shaped client (injected so
                tests never hit the real API or spend real money).
            json_path: Path to a pending JSON file previously written by
                ingest().
            resolution_config: Model/token settings. Defaults to
                ResolutionConfig() if not given.

        Returns:
            The record with resolved_point_end_type/resolved_point_won/
            resolved_net_approach/resolution_reasoning filled in for every
            point that had a review_answer and parsed successfully. Also
            re-saved to the same pending JSON path.

        Raises:
            review.ReviewClosedError: If the match is already loaded;
                raised before any call is made.
        """
        record = review.load_pending(json_path)
        review.ensure_open(record)
        shots_by_point = self.shots_by_point(record) or {}
        resolution_config = resolution_config or ResolutionConfig()

        resolved: dict[tuple[int, int, int], review_resolve.PointResolution | None] = {}
        for set_record in record.sets:
            for point in set_record.points:
                if not point.review_answer:
                    continue
                shot_context = (
                    shots_by_point.get(point.source_point_number, [])
                    if point.source_point_number is not None
                    else []
                )
                try:
                    resolution = review_resolve.resolve_point_answer(
                        client, resolution_config, point, shot_context
                    )
                except review_resolve.ResolutionError:
                    logger.exception(
                        "Failed to parse review_answer for set %d game %d point %d",
                        set_record.set_number,
                        point.game_number,
                        point.point_number,
                    )
                    # The answer this parse was for has been edited or could
                    # not be read: an older parse must not be applied in its
                    # place, so it is cleared.
                    resolved[review.point_key(set_record.set_number, point)] = None
                    continue
                resolved[review.point_key(set_record.set_number, point)] = resolution

        # Written onto the file as it is now (the calls above take a while),
        # touching only the resolved_* fields of the points just parsed.
        with review.pending_lock(json_path):
            record = review.load_pending(json_path)
            review.ensure_open(record)
            for set_record in record.sets:
                for point in set_record.points:
                    key = review.point_key(set_record.set_number, point)
                    if key not in resolved:
                        continue
                    resolution = resolved[key]
                    if resolution is None:
                        point.resolved_point_end_type = None
                        point.resolved_point_won = None
                        point.resolved_net_approach = None
                        point.resolution_reasoning = None
                        continue
                    point.resolved_point_end_type = resolution.point_end_type
                    point.resolved_point_won = resolution.point_won
                    point.resolved_net_approach = resolution.net_approach
                    point.resolution_reasoning = resolution.reasoning
            self._save_at(record, json_path)
        logger.info(
            "Parsed %d review answer(s) for %s",
            sum(r is not None for r in resolved.values()),
            json_path,
        )
        return record

    def apply_resolutions(self, json_path: Path) -> MatchRecord:
        """Applies every point's parsed resolution and clears needs_review for it.

        The explicit human checkpoint resolve() defers to: only points
        still flagged, not confirmed by anyone since, with a
        resolved_point_end_type (resolve() successfully parsed their
        review_answer) are touched; each is validated like a direct
        confirmation (review.apply_outcome) and marked confirmed_by
        "human". A point whose review_answer
        failed to parse, or was never written, is untouched and stays
        needs_review=True — finalize() will keep refusing the match until
        it's addressed some other way (a corrected review_answer + another
        resolve() pass, or a direct hand-edit).

        Args:
            json_path: Path to a pending JSON file, after resolve() has run.

        Returns:
            The record with resolved fields applied and needs_review
            cleared for every point that had one. Also re-saved to the
            same pending JSON path.

        Raises:
            review.ReviewClosedError: If the match is already loaded.
        """
        with review.pending_lock(json_path):
            record = review.load_pending(json_path)
            review.ensure_open(record)
            applied_count = 0
            for set_record in record.sets:
                for point in set_record.points:
                    if point.resolved_point_end_type is None:
                        continue
                    # Only a point still waiting on a decision: one confirmed
                    # since (in the browser, or by the footage) keeps that
                    # later decision, and the stale parse is dropped.
                    if not point.needs_review or point.confirmed_by is not None:
                        logger.info(
                            "Skipped a stale resolution for set %d game %d point %d: "
                            "the point was settled after it was parsed",
                            set_record.set_number,
                            point.game_number,
                            point.point_number,
                        )
                        continue
                    won = point.resolved_point_won
                    try:
                        if not isinstance(won, bool):
                            raise review.ConfirmationError("the parsed winner is missing")
                        review.apply_outcome(
                            point,
                            point.resolved_point_end_type,
                            won,
                            point.resolved_net_approach
                            if point.resolved_net_approach is not None
                            else point.net_approach,
                        )
                    except review.ConfirmationError:
                        logger.exception(
                            "Resolution for set %d game %d point %d is inconsistent; "
                            "the point stays flagged",
                            set_record.set_number,
                            point.game_number,
                            point.point_number,
                        )
                        continue
                    # The person's own answer, parsed: a human decision.
                    point.confirmed_by = "human"
                    applied_count += 1
            self._save_at(record, json_path)
        logger.info("Applied %d resolution(s) for %s", applied_count, json_path)
        return record

    def confirm_point(
        self,
        json_path: Path,
        *,
        set_number: int,
        game_number: int,
        point_number: int,
        point_end_type: str,
        point_won: bool,
        net_approach: bool,
    ) -> MatchRecord:
        """Directly applies a human's manual confirmation for one flagged point.

        The browser review UI's fast path onto review.confirm_point() - the
        human picks the point's real classification straight from controls
        in the UI rather than writing a review_answer for Claude to parse.
        Loads the pending record, delegates the actual field update and
        consistency check to review.confirm_point(), then re-saves.

        Args:
            json_path: Path to a pending JSON file previously written by
                ingest().
            set_number: The point's set number.
            game_number: The point's game number within that set.
            point_number: The point's number within that game.
            point_end_type: The confirmed outcome.
            point_won: Whether the tracked player won the point.
            net_approach: Whether the tracked player approached the net.

        Returns:
            The record with the matching point's fields updated and
            needs_review cleared. Also re-saved to the same pending JSON
            path.

        Raises:
            review.ConfirmationError: See review.confirm_point.
            review.ReviewClosedError: If the match is already loaded.
        """
        with review.pending_lock(json_path):
            record = review.load_pending(json_path)
            review.ensure_open(record)
            review.confirm_point(
                record,
                set_number=set_number,
                game_number=game_number,
                point_number=point_number,
                point_end_type=point_end_type,
                point_won=point_won,
                net_approach=net_approach,
            )
            self._save_at(record, json_path)
        return record

    def decide_games(self, json_path: Path, action: dict) -> MatchRecord:
        """Records one "Games & sets" decision on a staged match and saves it.

        Args:
            json_path: Path to the pending JSON file.
            action: See games_review.apply_action.

        Returns:
            The updated record, re-saved to the same file.

        Raises:
            games_review.GamesReviewError: If the decision is invalid.
            review.ReviewClosedError: If the match is already loaded.
        """
        with review.pending_lock(json_path):
            record = review.load_pending(json_path)
            review.ensure_open(record)
            games_review.apply_action(record, action)
            self._save_at(record, json_path)
        return record

    def correct_shots(
        self,
        json_path: Path,
        source_point_number: int,
        operations: list[dict],
        *,
        by: str,
        reason: str | None = None,
    ) -> corrections.CorrectionResult:
        """Applies event corrections to one tracked point and re-saves.

        A thin wrapper over corrections.correct_shots(): the tracker's own
        rows are kept, every change is audited, the point's derived fields
        are regenerated, and needs_review is never cleared.

        Args:
            json_path: Path to a pending JSON file staged by the tracker.
            source_point_number: The point's tracker attempt number.
            operations: The corrections (see corrections.correct_shots).
            by: Who made them.
            reason: Why, optionally.

        Returns:
            What the corrections did. The record is re-saved only when
            every correction applied.

        Raises:
            corrections.CorrectionError: See corrections.correct_shots.
            review.ReviewClosedError: If the match is already loaded.
        """
        # Same per-file lock and atomic save as every other read-modify-write
        # of a pending file, so a correction cannot race a confirmation or a
        # footage verdict and silently undo it (or be undone by it).
        with review.pending_lock(json_path):
            record = review.load_pending(json_path)
            review.ensure_open(record)
            result = corrections.correct_shots(
                record, source_point_number, operations, by=by, reason=reason
            )
            self._save_at(record, json_path)
        return result

    def finalize(self, json_path: Path) -> int:
        """Loads a staged match and writes it to SQL if fully reviewed.

        Args:
            json_path: Path to a pending JSON file previously written by
                ingest() (and possibly hand-edited, or annotated by
                suggest(), to resolve review flags).

        Returns:
            The newly inserted match's match_id.

        Raises:
            load.EmptyReconstructionError: If an export with shots
                reconstructed into no points (nothing to load).
            UnresolvedReviewError: If any point still needs review.
            ValueError: If this match is already loaded.
        """
        with review.pending_lock(json_path):
            record = review.load_pending(json_path)
            claimed = review.claimed_match_ids(json_path.parent, excluding=json_path.name)
            connection = db.get_connection(self.config.db_path, self.config.schema_path)
            try:
                match_id = load.finalize_and_load(
                    connection, record, claimed_elsewhere=frozenset(claimed)
                )
            finally:
                connection.close()
            # Remembered on the staged file itself: it is what says this
            # file is loaded (not its date and opponent, which another
            # match can share) and where its footage lives.
            record = review.load_pending(json_path)
            record.loaded_match_id = match_id
            self._save_at(record, json_path)
        logger.info("Loaded match_id=%d (%s vs %s)", match_id, record.date, record.opponent)
        return match_id
