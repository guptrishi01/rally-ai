"""Maps raw SwingVision rows onto Rally AI's MatchRecord staging schema."""

from __future__ import annotations

from .config import ImportConfig
from .raw import RawMatchExport
from .records import (
    LOSING_END_TYPES,
    WINNING_END_TYPES,
    MatchRecord,
    PointRecord,
    SetRecord,
)

_END_TYPE_ALIASES: dict[str, str] = {
    "winner": "winner",
    "unforced error": "unforced_error",
    "unforced_error": "unforced_error",
    "forced error": "forced_error",
    "forced_error": "forced_error",
    "ace": "ace",
    "double fault": "double_fault",
    "double_fault": "double_fault",
    "return winner": "return_winner",
    "return_winner": "return_winner",
    "return error": "return_error",
    "return_error": "return_error",
}


def _canonical_end_type(raw_end_type: str) -> str:
    """Maps a raw SwingVision point-outcome label onto Rally AI's canonical set.

    Args:
        raw_end_type: The raw label from the export (e.g. "Unforced Error").

    Returns:
        The canonical point_end_type value (e.g. "unforced_error").

    Raises:
        ValueError: If the label doesn't match any known alias, so an
            unrecognized SwingVision export doesn't get silently miscoded.
    """
    try:
        return _END_TYPE_ALIASES[raw_end_type.strip().lower()]
    except KeyError:
        raise ValueError(f"Unrecognized SwingVision point end type: {raw_end_type!r}") from None


_SIDES = {"host": True, "guest": False}


def _side(token: str, what: str) -> bool:
    """Reads a server/winner token: True for the host (the tracked player).

    Args:
        token: The raw cell ("host" or "guest" in every export seen).
        what: Which column, for the error message.

    Returns:
        True for host, False for guest.

    Raises:
        ValueError: On anything else - a player's name, a blank - which used
            to be read silently as "the opponent".
    """
    try:
        return _SIDES[token.strip().lower()]
    except (KeyError, AttributeError):
        raise ValueError(
            f"Unrecognized SwingVision {what}: {token!r} (expected host/guest)"
        ) from None


def _from_tracked_side(end_type: str, serving: bool, won: bool) -> tuple[str, bool]:
    """Re-reads a SwingVision outcome label from the tracked player's side.

    SwingVision labels the point; the point table records it from the
    tracked player's side. An opponent's ace is our return_error and their
    double fault our return_winner. Any other label that contradicts the
    winner (a "winner" on a point the host lost) is the other player's, and
    has no exact name on our side - it is kept as the nearest type and
    flagged, so a person decides.

    Args:
        end_type: The canonical label.
        serving: Whether the host served.
        won: Whether the host won.

    Returns:
        (end_type from the tracked player's side, needs_review forced).
    """
    if end_type in ("ace", "double_fault") and not serving:
        end_type = "return_error" if end_type == "ace" else "return_winner"
    if end_type in WINNING_END_TYPES and not won:
        return "forced_error", True
    if end_type in LOSING_END_TYPES and won:
        return "winner", True
    return end_type, False


def transform(
    raw: RawMatchExport,
    *,
    date: str,
    opponent: str,
    result: str,
    config: ImportConfig,
    source_file: str | None = None,
    **match_overrides: object,
) -> MatchRecord:
    """Builds a staged MatchRecord from a raw SwingVision export.

    Args:
        raw: The parsed sets, games, and points from SwingVisionParser.parse.
        date: ISO-format date of the match.
        opponent: Opponent's name.
        result: Match result, "W" or "L".
        config: Determines which point_end_type values require manual
            review before the resulting record can be finalized into SQL.
        source_file: Path to the original SwingVision export, stored on the
            record for traceability during review.
        **match_overrides: Additional MatchRecord fields to set directly
            (e.g. energy_rating, pros, cons, location).

    Returns:
        A MatchRecord with its points grouped into sets and ordered by
        (game_number, point_number), with needs_review flagged per
        config.needs_review_end_types.

    Raises:
        ValueError: If any point's end_type doesn't match a known
            SwingVision label, or a server/winner cell is not host/guest.
    """
    points_by_set: dict[int, list[PointRecord]] = {}
    for raw_point in raw.points:
        serving = _side(raw_point.server, "server")
        won = _side(raw_point.winner, "point winner")
        end_type, contradicted = _from_tracked_side(
            _canonical_end_type(raw_point.end_type), serving, won
        )
        point = PointRecord(
            game_number=raw_point.game_number,
            point_number=raw_point.point_number,
            is_serving=serving,
            point_won=won,
            point_end_type=end_type,
            first_serve_in=raw_point.first_serve_in,
            second_serve_in=raw_point.second_serve_in,
            needs_review=contradicted or end_type in config.needs_review_end_types,
        )
        points_by_set.setdefault(raw_point.set_number, []).append(point)

    sets = [
        SetRecord(
            set_number=raw_set.set_number,
            games_won=raw_set.games_won,
            games_lost=raw_set.games_lost,
            points=sorted(
                points_by_set.get(raw_set.set_number, []),
                key=lambda p: (p.game_number, p.point_number),
            ),
        )
        for raw_set in sorted(raw.sets, key=lambda s: s.set_number)
    ]

    return MatchRecord(
        date=date,
        opponent=opponent,
        result=result,
        source_file=source_file,
        sets=sets,
        **match_overrides,
    )
