"""The JSON-serializable staging schema for a single match.

A MatchRecord is the artifact that gets hand-reviewed before anything reaches
SQL: transform.py builds one from a SwingVision export, review.py saves/loads
it as JSON, and load.py refuses to write it to the database until every
PointRecord.needs_review flag is cleared.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

# The point table's full CHECK-constraint vocabulary for point_end_type,
# shared by every module that validates or prompts around it
# (review_assist.py, review_resolve.py, review.py's confirm_point) so
# there's exactly one source of truth instead of parallel copies.
VALID_END_TYPES: frozenset[str] = frozenset(
    {
        "winner",
        "unforced_error",
        "forced_error",
        "ace",
        "double_fault",
        "return_winner",
        "return_error",
    }
)

# Mirrors data/schema.sql's point CHECK constraint: point_end_type
# functionally determines point_won, and the two must never disagree.
WINNING_END_TYPES: frozenset[str] = frozenset({"ace", "winner", "return_winner"})
LOSING_END_TYPES: frozenset[str] = frozenset(
    {"double_fault", "unforced_error", "forced_error", "return_error"}
)


@dataclass
class PointRecord:
    """A single point within the staged, JSON-serializable match schema.

    Attributes:
        game_number: 1-based game number within the set.
        point_number: 1-based point number within the game.
        is_serving: Whether the tracked player was serving this point.
        point_won: Whether the tracked player won this point. None only
            for a point staged by the independent tracker whose winner
            it could not call: an explicit unknown for the reviewer to
            fill in, never a guess. A SwingVision import always has a
            value. A point with None here can never be finalized
            (`review.unresolved_flags` lists it whatever needs_review
            says).
        point_end_type: Canonical point-outcome type (e.g. "ace",
            "unforced_error") — one of the values allowed by the point
            table's CHECK constraint. None together with point_won, on
            the same terms.
        first_serve_in: Whether the first serve landed in, if known.
        second_serve_in: Whether the second serve landed in, if known.
        net_approach: Whether the tracked player approached the net this
            point. SwingVision reports nothing for this; it stays False
            until filled in by hand during review. A net approach's own
            success is always just point_won restricted to net_approach
            points — there's no separate net_point_won column; it was pure
            redundant storage (always exactly point_won when net_approach
            was true) and was dropped as a 3NF cleanup.
        is_tiebreak_game: Whether this point was played in a tiebreak game.
        needs_review: True when point_end_type came from one of
            SwingVision's less reliable AI-guessed categories (see
            config.NEEDS_REVIEW_END_TYPES) or from reconstruct.py's
            Shots-based heuristic (which flags every point it produces,
            not just the ambiguous ones), and hasn't been confirmed by
            hand yet. finalize_and_load refuses to write a match while this
            is True on any of its points.
        notes: Free-text notes for this point.
        ai_suggested_point_end_type: A Claude-suggested refinement of
            point_end_type, from review_assist.py — set only when the user
            has explicitly run that (opt-in, costs an API call) step.
            Never clears needs_review by itself: per the user's explicit
            rule, a Claude suggestion is one more thing to confirm, not a
            second silent auto-tagger.
        ai_suggestion_reasoning: The reasoning Claude gave for that
            suggestion, shown alongside it during review.
        confirmed_by: How needs_review was cleared - "human" when a person
            confirmed it in the review UI or the CLI, "footage" when the
            footage check and the reconstruction independently agreed (see
            footage.py). None while the point is still flagged. Staged-JSON
            only, never a database column: it describes this import's
            review, not the finished match.
        footage_check: What the footage check concluded for this point, or
            None if it hasn't been checked. A plain dict so it survives
            to_dict/from_dict untouched, with keys: verdict ("agrees",
            "disagrees", "inconclusive"), point_end_type, point_won,
            confidence, reasoning, at_net, server_seen, and - when the
            first reading was not confident enough to stand alone -
            second_reading (the stills-only reading's point_end_type,
            point_won, confidence, reasoning). A "disagrees"
            verdict never overwrites anything - it is context for the human,
            exactly like ai_suggested_point_end_type.
        source_point_number: The original SwingVision match-wide "Point"
            number this was reconstructed from (see reconstruct.py), or
            None for a point that came from a direct Points-sheet parse.
            Lets pipeline.suggest() re-fetch this point's raw shots from
            the source export without re-deriving the mapping.
        review_answer: The human reviewer's own free-text explanation of
            what actually happened at this point (e.g. "she was way out of
            position, that was a clean winner down the line"), written
            during manual review instead of hand-editing point_end_type/
            point_won directly. Distinct from ai_suggested_point_end_type:
            that's Claude's independent guess from shot data alone, before
            any human input; this is the human's own stated conclusion,
            which pipeline.resolve() (review_resolve.py) parses into the
            resolved_* fields below.
        resolved_point_end_type: Claude's parse of review_answer into the
            point table's canonical point_end_type vocabulary — a
            translation of what the human already said, not an independent
            judgment call. Set only after pipeline.resolve() runs.
        resolved_point_won: Same, parsed for point_won.
        resolved_net_approach: Same, parsed for net_approach.
        resolution_reasoning: Claude's explanation of how it parsed
            review_answer into the resolved_* fields, for the human to
            sanity-check before applying.
        tracking: For a point staged by the independent tracker, its
            serve attempt's `tracking` block (confidence, reasons, a
            provenance trace per shot, and the first-serve fault folded
            into it, if any) - context for the reviewer, exactly like
            footage_check, never a resolution. None for a SwingVision
            import. Staged JSON only, never a database column.
        needs_review still isn't cleared by any of the above — a separate,
        explicit pipeline.apply_resolutions() call is what copies
        resolved_* onto the real fields and clears needs_review, so a
        parsing mistake here still gets one more human checkpoint before
        it reaches finalize().
    """

    game_number: int
    point_number: int
    is_serving: bool
    point_won: bool | None
    point_end_type: str | None
    first_serve_in: bool | None = None
    second_serve_in: bool | None = None
    net_approach: bool = False
    is_tiebreak_game: bool = False
    needs_review: bool = False
    notes: str | None = None
    ai_suggested_point_end_type: str | None = None
    ai_suggestion_reasoning: str | None = None
    confirmed_by: str | None = None
    footage_check: dict | None = None
    source_point_number: int | None = None
    review_answer: str | None = None
    resolved_point_end_type: str | None = None
    resolved_point_won: bool | None = None
    resolved_net_approach: bool | None = None
    resolution_reasoning: str | None = None
    tracking: dict | None = None


@dataclass
class SetRecord:
    """A single set within the staged, JSON-serializable match schema.

    Attributes:
        set_number: 1-based set number within the match.
        games_won: Games won by the tracked player in this set.
        games_lost: Games lost by the tracked player in this set.
        is_tiebreak_set: Whether this set was decided by a tiebreak.
        points: All points played in this set, in play order.
    """

    set_number: int
    games_won: int
    games_lost: int
    is_tiebreak_set: bool = False
    points: list[PointRecord] = field(default_factory=list)


def parse_footage_rally_count(value: object) -> int | None:
    """Validates an uploader-supplied rally count from any front door.

    One rule for the browser form (a string), the phone companion (a JSON
    number or string) and the CLI, so the three cannot drift apart on what
    counts as a usable answer.

    Args:
        value: The raw answer. None and blank strings mean "not supplied".

    Returns:
        The count as a positive int, or None if nothing was supplied.

    Raises:
        ValueError: If the value is not a whole number of at least 1.
    """
    message = "The rally count must be a whole number of at least 1."
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(message)
    try:
        count = int(value)
    except ValueError as exc:
        raise ValueError(message) from exc
    if count < 1:
        raise ValueError(message)
    return count


@dataclass
class MatchRecord:
    """The staged, JSON-serializable representation of one full match.

    This is the artifact that gets hand-reviewed before anything reaches
    SQL: transform.py builds one from a SwingVision export, review.py
    saves/loads it as JSON, and load.py refuses to write it to the database
    until every PointRecord.needs_review flag is cleared.

    Attributes:
        date: ISO-format date of the match.
        opponent: Opponent's name.
        result: Match result, "W" or "L".
        match_type: "competitive" or "practice".
        location: Where the match was played, if known.
        energy_rating: Self-reported energy rating (1-5), if provided.
        mental_rating: Self-reported mental rating (1-5), if provided.
        pros: Self-reported "what went well" notes.
        cons: Self-reported "what needs work" notes.
        notes: Free-text notes for the match.
        player_appearance: How the tracked player looked on the day, in the
            uploader's own words, e.g. "grey shirt, black shorts". Court ends
            swap at changeovers, so "near"/"far" is not a stable way to point
            a footage check at the right person; what they were wearing is.
            Staged JSON only, never a database column.
        footage_rally_count: How many rallies the footage itself contains,
            counted by the uploader (SwingVision's "all rallies" export
            states it). It is the ceiling on what a footage check can ever
            reach: a rallies-only export leaves out every point decided on
            the serve or return, so this is normally smaller than the
            number of points played. Shown beside every "of N points
            played" figure and cross-checked against the reconstruction's
            own point count by quality_check.check_footage_rally_count.
            None when the uploader did not say. Staged JSON only, never a
            database column.
        reviewer_note: The reviewer's own account, written at upload time,
            of anything the reconstruction can't see for itself - most
            often why there is more than one export ("part 2 restarts
            mid-game", "I switched ends between files", "the second file
            double-counts the first game"). Staged-JSON only, never a
            database column: it's context for the review of *this* import,
            not a property of the finished match (that's `notes`). Fed to
            review_assist.py's per-point prompt so Claude judges each
            flagged point knowing what the human already knows.
        source_file: Path to the SwingVision export this record was built
            from, for traceability during review. None for a match merged
            from multiple exports — see source_files instead.
        pending_name: Filename this record is staged under, e.g.
            "2026-11-14_Alex_2.json". Set the first time it is saved and
            never recomputed, which is what lets two different matches
            against the same opponent on the same day coexist: the name is
            allocated once, on collision, and every later save follows it
            rather than deriving a name that would clobber the other
            match. Staged-JSON only, never a database column.
        loaded_match_id: The `match` row this staged record became, once
            finalize() has written it; None while it is still under review.
            It is how "already loaded" is decided per staged file rather
            than per date and opponent (two matches can share both), and
            how a finalized match finds its own footage folder. Staged-JSON
            only, never a database column.
        ad_scoring: The match's game format: True for advantage scoring,
            False for no-ad (the 3-3 point decides). Stored on the match
            row, because break points and finished games depend on it. A
            tracked match's own stated format (tracking["scoring"]) is
            used when it says no-ad.
        games_review: The "Games & sets" review step of a SwingVision
            Shots reconstruction (`games_review.py`): the score its games
            must add up to (`target`: the Sets sheet or a score the
            uploader entered), the reviewer's decisions on games and sets
            (a game won by a player, a point not played, games merged or
            split, a set accepted), and an audit entry for each (who,
            when, what). finalize() refuses while a discrepancy is open.
            None for a direct parse, a tracked match, or a record staged
            before it existed. Staged-JSON only, never a database column.
        source_archive: Path to the zip the exports were packed into once
            staging succeeded, if pipeline.archive_sources() has run. When
            set, source_file/source_files hold member *names* inside that
            archive rather than paths on disk, and shots_by_point() reads
            them straight out of it - nothing re-extracts to a temp file.
            None while the exports are still loose on disk (the CLI's
            default, since those are the user's own files).
        source_files: Paths to the SwingVision exports this record was
            merged from (in play order), for a match whose recording was
            interrupted and split into multiple files — see
            pipeline.ingest_multi_part and reconstruct.merge_shots. None
            for a single-file match (the common case), which uses
            source_file instead. suggest() checks this first before
            falling back to source_file.
        sets: All sets played in this match, in play order.
        import_notes: Informational data-quality notes from quality_check.py
            (e.g. a reconstructed set score that doesn't match the Sets
            sheet's own summary, a serve-order mismatch against user-
            supplied ground truth, gap/exclusion counts). Unlike
            needs_review, these never block finalize() — they're for the
            reviewer's awareness, not a per-point confirmation gate.
        shot_pattern_summary: Aggregate shot-sequence stats (e.g. average
            rally length) computed once at ingest time from the raw Shots
            data, for the AI coach to optionally cite. None for a
            direct-parse match (no raw shots involved) or when there was
            nothing to summarize.
        tracking: For a match staged by the independent tracker
            (`tracking.pipeline`) instead of from a SwingVision export: the
            match-level `tracking` block - the video, the run, model
            versions, coverage and quality, every serve attempt's trace,
            and the emitted shot rows themselves (`"shots"`), which stand
            in for the export when a later step re-reads the shots
            (`sources.parse_sources`). Read it back with
            `tracking.assemble.TrackingBlock.from_dict`. None for a
            SwingVision import. Staged JSON only, never a database column.
        source_shot_count: For a SwingVision Shots reconstruction, how
            many Shots rows the export(s) held. finalize() uses it to
            refuse a reconstruction that came out with no points from an
            export that does have shots (load.EmptyReconstructionError)
            instead of loading an empty match. None for a direct parse, a
            tracked match, or a record staged before it existed. Staged
            JSON only, never a database column.
    """

    date: str
    opponent: str
    result: str
    match_type: str = "competitive"
    location: str | None = None
    energy_rating: int | None = None
    mental_rating: int | None = None
    pros: str | None = None
    cons: str | None = None
    notes: str | None = None
    player_appearance: str | None = None
    footage_rally_count: int | None = None
    reviewer_note: str | None = None
    source_file: str | None = None
    source_files: list[str] | None = None
    source_archive: str | None = None
    pending_name: str | None = None
    loaded_match_id: int | None = None
    ad_scoring: bool = True
    sets: list[SetRecord] = field(default_factory=list)
    import_notes: list[str] = field(default_factory=list)
    shot_pattern_summary: dict[str, float] | None = None
    tracking: dict | None = None
    games_review: dict | None = None
    source_shot_count: int | None = None

    def to_dict(self) -> dict:
        """Converts this record to a plain, JSON-serializable dict.

        Returns:
            A nested dict representation suitable for json.dumps.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "MatchRecord":
        """Rebuilds a MatchRecord from a dict produced by to_dict.

        Tolerates a dict missing optional keys (e.g. a user hand-trimmed
        the pending JSON while resolving a review flag) by falling back to
        each dataclass field's default.

        Args:
            data: A dict shaped like the output of to_dict, with a "sets"
                key containing a list of set dicts, each with a "points"
                key containing a list of point dicts.

        Returns:
            The reconstructed MatchRecord.
        """
        sets = []
        for raw_set in data.get("sets", []):
            points = [PointRecord(**p) for p in raw_set.get("points", [])]
            set_kwargs = {k: v for k, v in raw_set.items() if k != "points"}
            sets.append(SetRecord(points=points, **set_kwargs))
        match_kwargs = {k: v for k, v in data.items() if k != "sets"}
        return cls(sets=sets, **match_kwargs)
