"""Orchestrates the AI coach: context -> generate (concurrent) -> save.

Incremental state tracking (per CLAUDE.md's code conventions) happens via
the filesystem: a match_id with an existing report file is skipped unless
force=True, the same pattern swingvision_import uses for its pending JSON.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import logging
import sqlite3
from pathlib import Path

from stats.models import MatchStats
from stats.queries import match_stats
from swingvision_import.games_review import not_played_points
from swingvision_import.review import load_pending, pending_path_for_match

from .client import AnthropicClientLike
from .config import AICoachConfig
from .context import build_context
from .generate import generate_all
from .records import CoachingReport

logger = logging.getLogger(__name__)


def _lookup_shot_pattern_summary(
    stats: MatchStats, pending_dir: Path
) -> dict[str, float] | None:
    """Best-effort lookup of a match's shot-pattern summary from its
    original staged JSON, by the date/opponent already on the match row.

    This is additive-only: a missing pending file (deleted after finalize,
    or never existed for a direct-parse match with no reconstruction) or
    any read/parse problem just means no enrichment - never fails coaching
    generation over an optional context field.

    Args:
        stats: The match's derived-stats bundle (has date/opponent).
        pending_dir: Directory pending JSON files are staged into.

    Returns:
        The summary dict, or None if unavailable for any reason.
    """
    path = pending_path_for_match(stats.match_id, stats.date, stats.opponent, pending_dir)
    if path is None:
        return None
    try:
        record = load_pending(path)
    except (OSError, ValueError, TypeError) as exc:
        logger.info("Couldn't load shot_pattern_summary from %s: %s", path, exc)
        return None
    if not_played_points(record):
        # Computed at staging over every point; the review has since marked
        # some as not played, so the figure no longer describes the match.
        logger.info("shot_pattern_summary for %s left out: points were set aside", path)
        return None
    return record.shot_pattern_summary


def stats_fingerprint(stats: MatchStats) -> str:
    """A hash of the figures a coaching report is made from.

    The journal (self-assessment) is left out, so editing it keeps the
    cached report as before; the match's date, opponent, result and every
    derived figure are in, so another match that later gets the same id
    (a fresh database restarts them) never matches.

    Args:
        stats: The match's derived-stats bundle.

    Returns:
        A hex SHA-256 digest.
    """
    figures = dataclasses.asdict(stats)
    figures.pop("self_assessment", None)
    figures.pop("match_id", None)
    text = json.dumps(figures, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cached_report(reports_dir: Path, stats: MatchStats) -> CoachingReport | None:
    """The cached coaching report for a match, only if it was made from these stats.

    Never calls the API. A missing or unreadable file, or one made from
    other stats (another match that had the same id, or figures changed by
    review since), is None. A report cached before fingerprints existed is
    returned as it is; its `made_from_earlier_stats` says so, and callers
    show it marked rather than regenerate it unasked.

    Args:
        reports_dir: Where reports are cached (`AICoachConfig.reports_dir`).
        stats: The match's current derived stats.

    Returns:
        The report, or None.
    """
    path = reports_dir / f"{stats.match_id}.json"
    if not path.exists():
        return None
    try:
        report = CoachingReport.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError, KeyError):
        return None
    if report.stats_fingerprint is not None and report.stats_fingerprint != stats_fingerprint(
        stats
    ):
        logger.info("Cached coaching report %s is not for this match's stats; ignored", path)
        return None
    return report


class AICoachPipeline:
    """Generates and persists a match's AI coaching report.

    Attributes:
        config: Model/token/item-count/output-path settings.
    """

    def __init__(self, config: AICoachConfig | None = None) -> None:
        """Initializes the pipeline.

        Args:
            config: Settings to use. Defaults to AICoachConfig() if not
                given.
        """
        self.config = config or AICoachConfig()

    def _report_path(self, match_id: int) -> Path:
        return self.config.reports_dir / f"{match_id}.json"

    def generate(
        self,
        connection: sqlite3.Connection,
        client: AnthropicClientLike,
        match_id: int,
        *,
        force: bool = False,
    ) -> CoachingReport:
        """Generates (or loads a cached) coaching report for one match.

        Args:
            connection: An open SQLite connection with the match already
                loaded (via swingvision_import.load.finalize_and_load).
            client: An anthropic.Anthropic-shaped client.
            match_id: The match to generate a report for.
            force: If True, regenerates even if a report already exists,
                overwriting it. Otherwise an existing report is loaded from
                disk and returned without calling the API again.

        Returns:
            The match's CoachingReport, newly generated or loaded from disk.
        """
        report_path = self._report_path(match_id)
        stats = match_stats(connection, match_id)
        if not force:
            cached = cached_report(self.config.reports_dir, stats)
            if cached is not None:
                logger.info("Coaching report for match_id=%d already exists; skipping", match_id)
                return cached
        shot_pattern_summary = _lookup_shot_pattern_summary(stats, self.config.pending_dir)
        context = build_context(stats, shot_pattern_summary)
        strategy, practice_ideas, fitness = generate_all(client, self.config, context)

        report = CoachingReport(
            match_id=match_id,
            generated_at=dt.datetime.now(dt.timezone.utc).isoformat(),
            model=self.config.model,
            strategy=strategy,
            practice_ideas=practice_ideas,
            fitness=fitness,
            stats_fingerprint=stats_fingerprint(stats),
        )

        self.config.reports_dir.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        logger.info("Generated and saved coaching report for match_id=%d", match_id)
        return report
