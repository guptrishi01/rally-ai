"""The point landscape: every point embedded in 2D, with height = how often
points like it were won.

This is the Statistics tab's "what tends to go with winning and losing"
view. One row per *point* (not per shot, unlike `shot_map.embeddings`'s
Shot Map), described by interpretable features - serve or return, serve
number, rally length, the tracked player's stroke mix, where their balls
landed and how fast, score pressure, net approach, and who hit the last
ball. Those are standardised and projected to two axes with the package's
one PCA (`embeddings.pca_project`).

**Why PCA and not UMAP or an autoencoder.** A player's history is a few
hundred points, of which far fewer have a confirmed winner. A learned
non-linear embedding at that size mostly memorises noise, is not
reproducible run to run without care, and its axes mean nothing. PCA is
deterministic, needs no training or extra dependency, and every axis can
be read back as a mix of named features (`Axis`). The method scales: the
same features and smoothing work at thousands of points, and a learned
projection can replace `pca_project` later without touching the rest.

**Height is a smoothed, shrunk win rate.** For every spot on the map,
nearby points (Gaussian kernel, Scott's-rule bandwidth) give an effective
count and an effective number won; a Beta-style prior of
`prior_strength` pseudo-points at the overall win rate pulls thin areas
back to the average. So a spot with little data is flat, not a peak or a
valley. Every spot also carries a Wilson interval and its effective
count, and is marked uncertain below `min_effective_points`.

**Who counts as a winner.** Only points whose winner a person confirmed
feed the win rate (`confirmed`). A staged reconstruction's or tracker's
own call is `unconfirmed` and is used only when the caller asks for the
provisional view, labelled as such. A point with `point_won=None` (the
tracker could not call it, or only suggested a winner) is `unknown`: it
is drawn on the map, never given a winner.

**No causal claims.** Everything here is association within one player's
own points: a region "tends to go with" winning, it does not cause it. The
wording is tips and pointers, never coaching, and never a stand-in for a
real coach.
"""

from __future__ import annotations

import logging
import math
import sqlite3
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from swingvision_import import games_review, reconstruct, sources
from swingvision_import.parse import SwingVisionParser
from swingvision_import.raw import RawShotRow
from swingvision_import.records import MatchRecord, PointRecord
from swingvision_import.review import load_pending

from .embeddings import pca_project
from .placement import COURT_LENGTH, NET_Y, _hit_from_far

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "Tips and pointers drawn from your own points, not coaching. These are patterns that "
    "tend to go with winning or losing points, not causes - and a real coach watching you "
    "play sees far more than this."
)

_SERVE_TYPES = ("first_serve", "second_serve")
_VOLLEYS = ("Forehand Volley", "Backhand Volley", "Volley", "Overhead")
SIDES = ("all", "serve", "return")
_PAIRED = {"forehand_share": "backhand_share", "backhand_share": "forehand_share"}
# Who hit the last ball is almost the outcome itself (a winner or an error),
# so these are shown for reference but never ranked as strong or weak.
_UNRANKED = frozenset({"you_last", "opp_last"})
_UNRANKED_REASON = (
    "Shown for reference, not ranked: who hit the last ball is nearly the outcome itself."
)


@dataclass(frozen=True)
class LandscapeConfig:
    """Settings for the point landscape.

    Attributes:
        grid_size: Cells per side of the height grid.
        bandwidth_scale: Multiplies Scott's-rule kernel bandwidth; above 1
            smooths more.
        prior_strength: Pseudo-points at the overall win rate added to
            every spot - how strongly thin areas are pulled to the average.
        min_effective_points: A spot with fewer effective nearby points
            than this is marked uncertain.
        min_pattern_points: A pattern or region needs at least this many
            points with a winner before it is ranked at all.
        z: Normal quantile for Wilson intervals (1.96 = 95%).
        n_regions: Fixed number of regions; None picks one from the
            number of points (about one per 35, between 2 and 6).
        max_rally_length: Rally lengths above this are capped before
            standardising, so one marathon point cannot stretch an axis.
        clip_z: Standardised values are clipped to +/- this. A rare yes/no
            feature (a net approach in 8% of points) otherwise scores ~3.3
            and takes a whole axis to push a handful of points to one edge,
            squeezing everything else into a thin band.
        trusted_confirmations: `PointRecord.confirmed_by` values whose
            winners count as confirmed. Default: people only, not the
            footage check.
        max_listed: How many strongest and weakest patterns to list.
        seed: Seeds region initialisation, so the map is the same each run.
    """

    grid_size: int = 41
    bandwidth_scale: float = 1.0
    prior_strength: float = 6.0
    min_effective_points: float = 8.0
    min_pattern_points: int = 10
    z: float = 1.96
    n_regions: int | None = None
    max_rally_length: int = 12
    clip_z: float = 2.5
    trusted_confirmations: tuple[str, ...] = ("human",)
    max_listed: int = 3
    seed: int = 0


@dataclass(frozen=True)
class FeatureSpec:
    """One per-point feature: how to read it, name it and describe it.

    Attributes:
        name: Machine name, also the key in `PointSample.features`.
        label: Plain-language label for the axis legend.
        high: Short tennis tag when a region sits high on this feature.
        low: Short tennis tag when a region sits low on it.
        describe: Formats (region mean, overall mean) as a phrase with
            numbers.
    """

    name: str
    label: str
    high: str
    low: str
    describe: Callable[[float, float], str]


def _pct(m: float, o: float, what: str) -> str:
    return f"{what} {m:.0%} (overall {o:.0%})"


FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        "serving",
        "serving",
        "serve points",
        "return points",
        lambda m, o: _pct(m, o, "on serve in"),
    ),
    FeatureSpec(
        "second_serve",
        "second serve in play",
        "second-serve points",
        "first serves in",
        lambda m, o: _pct(m, o, "second serve in play in"),
    ),
    FeatureSpec(
        "rally_length",
        "rally length",
        "long rallies",
        "short points",
        lambda m, o: f"rallies of {m:.1f} shots on average (overall {o:.1f})",
    ),
    FeatureSpec(
        "forehand_share",
        "forehand share",
        "forehand-led",
        "fewer forehands",
        lambda m, o: _pct(m, o, "forehands"),
    ),
    FeatureSpec(
        "backhand_share",
        "backhand share",
        "backhand-led",
        "fewer backhands",
        lambda m, o: _pct(m, o, "backhands"),
    ),
    FeatureSpec(
        "net_share",
        "shots at the net",
        "volleys and overheads",
        "from the back",
        lambda m, o: _pct(m, o, "volleys/overheads"),
    ),
    FeatureSpec(
        "depth",
        "depth past the net",
        "deep balls",
        "short balls",
        lambda m, o: f"your balls landing {m:.1f} m past the net (overall {o:.1f} m)",
    ),
    FeatureSpec(
        "width",
        "width from centre",
        "wide balls",
        "through the middle",
        lambda m, o: f"your balls {m:.1f} m from the centre line (overall {o:.1f} m)",
    ),
    FeatureSpec(
        "speed",
        "your shot speed",
        "faster hitting",
        "slower hitting",
        lambda m, o: f"{m:.0f} mph average shot speed (overall {o:.0f})",
    ),
    FeatureSpec(
        "pressure",
        "score pressure",
        "pressure points",
        "routine points",
        lambda m, o: _pct(m, o, "game, break or deuce points"),
    ),
    FeatureSpec(
        "net_approach",
        "net approach",
        "net approaches",
        "no approach",
        lambda m, o: _pct(m, o, "net approach in"),
    ),
    FeatureSpec(
        "hit_last",
        "you hit the last ball",
        "you hit the last ball",
        "opponent hit the last ball",
        lambda m, o: _pct(m, o, "you hit the last ball in"),
    ),
)
FEATURE_NAMES = tuple(spec.name for spec in FEATURES)


@dataclass
class PointSample:
    """One point, ready to embed.

    Attributes:
        match_key: The staged file's stem, identifying the match.
        set_number: Set within the match.
        game_number: Game within the set.
        point_number: Point within the game.
        serving: Whether the tracked player served.
        point_won: The staged winner, or None when unknown.
        status: "confirmed", "unconfirmed" or "unknown" - see module doc.
        end_type: The staged `point_end_type`, or None.
        features: Feature name -> value, None when not measured.
        shots: Readable shot sequence for the hover readout.
    """

    match_key: str
    set_number: int
    game_number: int
    point_number: int
    serving: bool
    point_won: bool | None
    status: str
    end_type: str | None
    features: dict[str, float | None]
    shots: list[str]


@dataclass(frozen=True)
class MatchInfo:
    """A match the landscape read.

    Attributes:
        key: Staged file stem.
        label: "date · opponent".
        source: "export" or "tracker".
        finalized: Whether the match is in the database.
        points: Points from it with shot data.
        confirmed: Of those, points with a confirmed winner.
    """

    key: str
    label: str
    source: str
    finalized: bool
    points: int
    confirmed: int


@dataclass
class Collection:
    """Everything read from disk, before any maths.

    Attributes:
        samples: One per point with shot data.
        matches: One per match read.
        notes: Plain sentences about what was skipped and why.
    """

    samples: list[PointSample] = field(default_factory=list)
    matches: list[MatchInfo] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Rate:
    """A win rate with its honest uncertainty.

    Attributes:
        wins: Points won (may be fractional when kernel-weighted).
        n: Points with a winner (likewise).
        rate: wins / n, or None when n is 0.
        low: Wilson lower bound.
        high: Wilson upper bound.
    """

    wins: float
    n: float
    rate: float | None
    low: float
    high: float


@dataclass(frozen=True)
class Axis:
    """What one embedding axis runs along.

    Attributes:
        explained: Share of the feature variance it carries.
        positive: Feature labels with the largest positive loadings.
        negative: Feature labels with the largest negative loadings.
    """

    explained: float
    positive: list[str]
    negative: list[str]


@dataclass(frozen=True)
class Pattern:
    """A named group of points and how often they were won.

    Attributes:
        key: Stable id.
        kind: "pattern" (a fixed tennis definition) or "region" (an area
            of the map).
        name: Tennis-terms name.
        description: Phrases with numbers saying what sets it apart.
        points: Points in the group (any winner status).
        rate: Win rate over its points with a winner in the basis.
        verdict: "stronger", "weaker", "unclear" or "too_few".
        tip: One sentence in tips-not-coaching wording.
    """

    key: str
    kind: str
    name: str
    description: list[str]
    points: int
    rate: Rate
    verdict: str
    tip: str


@dataclass(frozen=True)
class Landscape:
    """The full landscape payload for the API.

    Attributes:
        basis: "confirmed" (people confirmed the winners) or "provisional"
            (staged, unconfirmed winners included).
        disclaimer: Tips-not-coaching statement.
        side: The side filter applied.
        match: The match filter applied, or None.
        counts: Point and match counts behind everything shown.
        overall: Win rate across the basis points, None when there are none.
        axes: What the two map axes run along.
        features: Per feature: label and how many points measured it.
        grid: xs, ys and per-cell rate/low/high/n_eff/certain arrays.
        points: Per point: coordinates, labels, local estimate.
        regions: Areas of the map.
        patterns: Fixed tennis patterns.
        strongest: Up to `max_listed` items that tend to go with winning.
        weakest: Up to `max_listed` items that tend to go with losing.
        matches: Matches read.
        notes: What was skipped or assumed.
    """

    basis: str
    disclaimer: str
    side: str
    match: str | None
    counts: dict[str, int]
    overall: Rate | None
    axes: list[Axis]
    features: list[dict]
    grid: dict
    points: list[dict]
    regions: list[Pattern]
    patterns: list[Pattern]
    strongest: list[Pattern]
    weakest: list[Pattern]
    matches: list[MatchInfo]
    notes: list[str]

    def to_dict(self) -> dict:
        """Serialises for the JSON API.

        Returns:
            Every field as plain JSON types.
        """
        return asdict(self)


# --- statistics ----------------------------------------------------------


def wilson(wins: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion.

    Args:
        wins: Successes (may be fractional for weighted counts).
        n: Trials.
        z: Normal quantile.

    Returns:
        (low, high); (0, 1) when n is 0 - knowing nothing.
    """
    if n <= 0:
        return 0.0, 1.0
    p = min(max(wins / n, 0.0), 1.0)
    z2 = z * z
    denom = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def make_rate(wins: float, n: float, z: float) -> Rate:
    """Builds a Rate with its Wilson interval.

    Args:
        wins: Points won.
        n: Points with a winner.
        z: Normal quantile.

    Returns:
        The rate; `rate` None when n is 0.
    """
    low, high = wilson(wins, n, z)
    return Rate(
        wins=round(float(wins), 3),
        n=round(float(n), 3),
        rate=round(float(wins / n), 4) if n > 0 else None,
        low=round(low, 4),
        high=round(high, 4),
    )


def verdict(rate: Rate, overall: float | None, min_points: int) -> str:
    """Says whether a group stands out from the player's average.

    "stronger"/"weaker" only when the whole Wilson interval sits on one
    side of the overall rate; otherwise "unclear". Too few points with a
    winner is "too_few", never a verdict. The overall rate includes the
    group itself, so this is a screening rule, not a significance test.

    Args:
        rate: The group's rate.
        overall: The overall win rate, or None.
        min_points: Minimum points with a winner to judge at all.

    Returns:
        One of "stronger", "weaker", "unclear", "too_few".
    """
    if overall is None or rate.n < min_points:
        return "too_few"
    if rate.low > overall:
        return "stronger"
    if rate.high < overall:
        return "weaker"
    return "unclear"


def standardise(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Imputes missing values with the column mean, then z-scores.

    Args:
        raw: (n, d) with NaN for unmeasured values.

    Returns:
        (standardised matrix, measured count per column). A column with no
        measurements or no variance becomes all zeros, so it adds nothing.
    """
    n, d = raw.shape
    out = np.zeros((n, d))
    measured = np.sum(~np.isnan(raw), axis=0) if n else np.zeros(d, dtype=int)
    for j in range(d):
        column = raw[:, j]
        present = column[~np.isnan(column)]
        if present.size == 0:
            continue
        filled = np.where(np.isnan(column), present.mean(), column)
        sd = filled.std()
        if sd > 1e-12:
            out[:, j] = (filled - filled.mean()) / sd
    return out, measured


def bandwidth(coords: np.ndarray, n_basis: int, scale: float) -> np.ndarray:
    """Scott's-rule Gaussian bandwidth per axis for a 2D smoother.

    Uses the spread of all points (the map's geometry) and the number of
    points with a winner (the estimator's sample size): fewer winners,
    wider kernel, flatter surface.

    Args:
        coords: (n, 2) embedding coordinates.
        n_basis: Points with a winner.
        scale: Multiplier.

    Returns:
        (2,) bandwidths, never zero.
    """
    spread = coords.std(axis=0) if len(coords) else np.ones(2)
    spread = np.where(spread > 1e-9, spread, 1.0)
    return scale * spread * max(n_basis, 1) ** (-1 / 6)


def smooth(
    at: np.ndarray, coords: np.ndarray, won: np.ndarray, h: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Kernel-weighted counts at query locations.

    Args:
        at: (m, 2) query locations.
        coords: (n, 2) locations of points with a winner.
        won: (n,) 1.0 won, 0.0 lost.
        h: (2,) bandwidths.

    Returns:
        (effective points, effective wins), each (m,). The kernel is 1 at
        distance 0, so "effective points" reads as "points nearby".
    """
    if len(coords) == 0:
        return np.zeros(len(at)), np.zeros(len(at))
    diff = (at[:, None, :] - coords[None, :, :]) / h
    weights = np.exp(-0.5 * np.sum(diff * diff, axis=2))
    return weights.sum(axis=1), weights @ won


def shrink(n_eff: np.ndarray, w_eff: np.ndarray, prior: float, strength: float) -> np.ndarray:
    """Pulls kernel win rates toward the overall rate.

    Args:
        n_eff: Effective points.
        w_eff: Effective wins.
        prior: The overall win rate.
        strength: Pseudo-points at that rate.

    Returns:
        (w + strength * prior) / (n + strength).
    """
    return (w_eff + strength * prior) / (n_eff + strength)


def kmeans(coords: np.ndarray, k: int, seed: int, iterations: int = 60) -> np.ndarray:
    """Deterministic k-means (k-means++ start) on the 2D map.

    Args:
        coords: (n, 2).
        k: Regions wanted (clipped to n).
        seed: RNG seed.
        iterations: Lloyd iterations.

    Returns:
        (n,) region index per point, regions numbered by x of their centre
        so the numbering is stable.
    """
    n = len(coords)
    if n == 0:
        return np.zeros(0, dtype=int)
    k = max(1, min(k, n))
    rng = np.random.default_rng(seed)
    centres = [coords[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(((coords[:, None, :] - np.array(centres)[None]) ** 2).sum(axis=2), axis=1)
        if d2.sum() <= 0:
            centres.append(coords[rng.integers(n)])
        else:
            centres.append(coords[rng.choice(n, p=d2 / d2.sum())])
    centres_arr = np.array(centres, dtype=float)
    labels = np.zeros(n, dtype=int)
    for step in range(iterations):
        d2 = ((coords[:, None, :] - centres_arr[None]) ** 2).sum(axis=2)
        new = np.argmin(d2, axis=1)
        for j in range(k):
            members = coords[new == j]
            if len(members):
                centres_arr[j] = members.mean(axis=0)
        if np.array_equal(new, labels) and step > 0:
            break
        labels = new
    order = np.argsort(centres_arr[:, 0], kind="stable")
    rank = np.empty(k, dtype=int)
    rank[order] = np.arange(k)
    return rank[labels]


# --- reading points ------------------------------------------------------


def winner_status(point: PointRecord, trusted: Sequence[str]) -> str:
    """Classifies how far a point's winner can be trusted.

    A cleared flag with no `confirmed_by` on a reconstructed point counts
    as a person's confirmation when "human" is trusted: reconstruction
    flags every point it makes, and the only way such a flag was cleared
    before `confirmed_by` existed was by hand.

    Args:
        point: The staged point.
        trusted: `confirmed_by` values that count.

    Returns:
        "unknown" when there is no winner, "confirmed" when trusted,
        else "unconfirmed".
    """
    if point.point_won is None:
        return "unknown"
    if point.confirmed_by is not None:
        return "confirmed" if point.confirmed_by in trusted else "unconfirmed"
    legacy_clear = not point.needs_review and point.source_point_number is not None
    return "confirmed" if legacy_clear and "human" in trusted else "unconfirmed"


def _pressure_flags(points: list[PointRecord]) -> list[float | None]:
    """Game point, break point or deuce for either side, per point.

    Replays each game's earlier points (staged winners, confirmed or not -
    this is a feature, not an outcome). Pressure means someone can win the
    game on this point: the leader has at least 3 points (6 in a
    tiebreak). Once an earlier point in the game has no winner, the rest
    of that game is unknown.

    Args:
        points: One set's points in play order.

    Returns:
        1.0, 0.0 or None per point.
    """
    out: list[float | None] = []
    key = None
    mine = theirs = 0
    known = True
    for point in points:
        if point.game_number != key:
            key, mine, theirs, known = point.game_number, 0, 0, True
        target = 7 if point.is_tiebreak_game else 4
        out.append((1.0 if max(mine, theirs) >= target - 1 else 0.0) if known else None)
        if point.point_won is None:
            known = False
        elif point.point_won:
            mine += 1
        else:
            theirs += 1
    return out


def _mean(values: list[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def point_features(
    point: PointRecord, shots: list[RawShotRow], host: str, pressure: float | None, cap: int
) -> tuple[dict[str, float | None], list[str]]:
    """Builds one point's features and readable shot sequence.

    Args:
        point: The staged point.
        shots: Its shots, in order (feeds already removed).
        host: The tracked player's name in the shot rows.
        pressure: From `_pressure_flags`.
        cap: Rally-length cap.

    Returns:
        (features, shot sequence strings).
    """
    mine = [s for s in shots if s.player == host]
    rally = [s for s in mine if s.stroke != "Serve" and s.shot_type not in _SERVE_TYPES]
    named = [s for s in rally if s.stroke != "Unclear"]
    forehand = sum(1 for s in named if s.stroke == "Forehand")
    backhand = sum(1 for s in named if s.stroke == "Backhand")
    net = sum(1 for s in named if s.stroke in _VOLLEYS)
    depths: list[float] = []
    widths: list[float] = []
    for shot in rally:
        if shot.result != "In" or shot.bounce_x is None or shot.bounce_y is None:
            continue
        x, y = float(shot.bounce_x), float(shot.bounce_y)
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        if _hit_from_far(shot):
            y = COURT_LENGTH - y
        if y > NET_Y:
            depths.append(y - NET_Y)
            widths.append(abs(x))
    speeds = [float(s.speed_mph) for s in rally if s.speed_mph]
    second = None if point.first_serve_in is None else (0.0 if point.first_serve_in else 1.0)
    features: dict[str, float | None] = {
        "serving": 1.0 if point.is_serving else 0.0,
        "second_serve": second,
        "rally_length": float(min(len(shots), cap)),
        "forehand_share": forehand / len(named) if named else None,
        "backhand_share": backhand / len(named) if named else None,
        "net_share": net / len(named) if named else None,
        "depth": _mean(depths),
        "width": _mean(widths),
        "speed": _mean(speeds),
        "pressure": pressure,
        "net_approach": 1.0 if point.net_approach else 0.0,
        "hit_last": (1.0 if shots[-1].player == host else 0.0) if shots else None,
    }
    sequence = []
    for shot in shots[:14]:
        who = "You" if shot.player == host else "Opp"
        speed = f" {shot.speed_mph:.0f}mph" if shot.speed_mph else ""
        sequence.append(f"{who} · {shot.stroke}{speed} · {shot.result}")
    if len(shots) > 14:
        sequence.append(f"... {len(shots) - 14} more")
    return features, sequence


def samples_from_record(
    key: str, record: MatchRecord, parser: SwingVisionParser, config: LandscapeConfig
) -> tuple[list[PointSample], str | None]:
    """Turns one staged record into point samples.

    Args:
        key: The staged file's stem.
        record: The staged record.
        parser: Re-reads its export(s).
        config: Landscape settings.

    Returns:
        (samples, note) - note is a sentence when the match contributed
        nothing or lost points, else None.
    """
    try:
        exports = sources.parse_sources(record, parser)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        logger.warning("Could not re-read shots for %s: %s", key, exc)
        return [], f"{key}: its shot data could not be re-read, so it is left out."
    if not exports:
        return [], f"{key}: no per-shot data was kept, so it is left out."
    host = next((e.settings.host_name for e in exports if e.settings), "")
    if not host:
        return [], f"{key}: the export names no players, so your shots cannot be told apart."
    shots = (
        reconstruct.merge_shots([e.shots for e in exports])
        if len(exports) > 1
        else exports[0].shots
    )
    by_point = reconstruct.group_shots_by_point([s for s in shots if s.stroke != "Feed"])
    samples: list[PointSample] = []
    missing = 0
    # Marked not played in Games & sets: not part of the match (nor of SQL),
    # so neither drawn nor counted in the score replay.
    set_aside = games_review.not_played_points(record)
    for set_record in record.sets:
        played = [p for p in set_record.points if p.source_point_number not in set_aside]
        pressures = _pressure_flags(played)
        for point, pressure in zip(played, pressures):
            point_shots = by_point.get(point.source_point_number or -1)
            if not point_shots:
                missing += 1
                continue
            point_shots = sorted(point_shots, key=lambda s: s.shot_number)
            features, sequence = point_features(
                point, point_shots, host, pressure, config.max_rally_length
            )
            samples.append(
                PointSample(
                    match_key=key,
                    set_number=set_record.set_number,
                    game_number=point.game_number,
                    point_number=point.point_number,
                    serving=bool(point.is_serving),
                    point_won=point.point_won,
                    status=winner_status(point, config.trusted_confirmations),
                    end_type=point.point_end_type,
                    features=features,
                    shots=sequence,
                )
            )
    note = f"{key}: {missing} point(s) had no shot data and are left out." if missing else None
    return samples, note


def _finalized_keys(db_path: Path) -> dict[tuple[str, str], set[int]]:
    """Finalized match ids by (date, opponent); empty with no database."""
    if not db_path.exists():
        return {}
    connection = sqlite3.connect(db_path)
    try:
        keys: dict[tuple[str, str], set[int]] = {}
        for match_id, d, o in connection.execute("SELECT match_id, date, opponent FROM match"):
            keys.setdefault((str(d), str(o)), set()).add(int(match_id))
        return keys
    except sqlite3.Error:
        return {}
    finally:
        connection.close()


def _is_finalized(
    record: MatchRecord, finalized: dict[tuple[str, str], set[int]], claimed: set[int]
) -> bool:
    """Whether this staged file is loaded: its own loaded_match_id says so.

    A record staged before loaded_match_id existed falls back to a match
    row with its date and opponent that no other staged file has claimed
    (two matches can share a day and an opponent).
    """
    if record.loaded_match_id is not None:
        return True
    rows = finalized.get((str(record.date), str(record.opponent)), set())
    return bool(rows - claimed)


def collect(
    pending_dir: Path, db_path: Path, parser: SwingVisionParser, config: LandscapeConfig
) -> Collection:
    """Reads every staged match (finalized or still in review) into samples.

    Staged files, not the database, are the source because shots live only
    there; whether a match is finalized is looked up for display.

    Args:
        pending_dir: Where staged JSON files live.
        db_path: The SQLite database.
        parser: Re-reads exports.
        config: Landscape settings.

    Returns:
        The collection; unreadable files become notes, never errors.
    """
    found = Collection()
    if not pending_dir.is_dir():
        return found
    finalized = _finalized_keys(db_path)
    records: list[tuple[Path, MatchRecord]] = []
    for path in sorted(pending_dir.glob("*.json")):
        try:
            records.append((path, load_pending(path)))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Skipping unreadable staged file %s: %s", path.name, exc)
            found.notes.append(f"{path.stem}: the staged file could not be read.")
    claimed = {r.loaded_match_id for _, r in records if r.loaded_match_id is not None}
    for path, record in records:
        samples, note = samples_from_record(path.stem, record, parser, config)
        if note:
            found.notes.append(note)
        if not samples:
            continue
        found.samples.extend(samples)
        found.matches.append(
            MatchInfo(
                key=path.stem,
                label=f"{record.date} · {record.opponent}",
                source="tracker" if record.tracking else "export",
                finalized=_is_finalized(record, finalized, claimed),
                points=len(samples),
                confirmed=sum(1 for s in samples if s.status == "confirmed"),
            )
        )
    return found


# --- the landscape -------------------------------------------------------


def _axes(components: np.ndarray, explained: np.ndarray) -> list[Axis]:
    labels = [spec.label for spec in FEATURES]
    axes = []
    for row, share in zip(components, explained):
        order = np.argsort(row)
        positive = [labels[i] for i in order[::-1][:3] if row[i] > 0.2]
        negative = [labels[i] for i in order[:3] if row[i] < -0.2]
        axes.append(Axis(round(float(share), 4), positive, negative))
    return axes


def _group_rate(mask: np.ndarray, basis: np.ndarray, won: np.ndarray, z: float) -> Rate:
    chosen = mask & basis
    return make_rate(float(won[chosen].sum()), float(chosen.sum()), z)


def _tip(name: str, rate: Rate, overall: float | None, call: str) -> str:
    if rate.rate is None or overall is None:
        return f"{name}: no points with a winner here yet, so nothing to read from it."
    numbers = (
        f"won {rate.wins:.0f} of {rate.n:.0f} ({rate.rate:.0%}, likely "
        f"{rate.low:.0%}-{rate.high:.0%}) against {overall:.0%} overall"
    )
    if call == "stronger":
        return f"{name}: {numbers} - this tends to go with winning points."
    if call == "weaker":
        return f"{name}: {numbers} - this tends to go with losing points; possibly worth a look."
    if call == "too_few":
        return f"{name}: {numbers}, but on too few points to read anything into yet."
    return f"{name}: {numbers} - not clearly different from your average yet."


def _describe_group(mask: np.ndarray, z_matrix: np.ndarray) -> list[int]:
    """Feature indices that most set a group apart, strongest first."""
    if not mask.any():
        return []
    shift = z_matrix[mask].mean(axis=0)
    order = np.argsort(-np.abs(shift))
    return [int(j) for j in order[:3] if abs(shift[j]) >= 0.35]


def _feature_phrase(j: int, mask: np.ndarray, raw: np.ndarray) -> str | None:
    column = raw[:, j]
    inside = column[mask & ~np.isnan(column)]
    every = column[~np.isnan(column)]
    if inside.size == 0 or every.size == 0:
        return None
    return FEATURES[j].describe(float(inside.mean()), float(every.mean()))


def _patterns(
    samples: list[PointSample],
    raw: np.ndarray,
    basis: np.ndarray,
    won: np.ndarray,
    overall: float | None,
    config: LandscapeConfig,
) -> list[Pattern]:
    col = {name: raw[:, i] for i, name in enumerate(FEATURE_NAMES)}
    serving = col["serving"] == 1
    definitions = [
        ("serve", "Serve points", serving),
        ("return", "Return points", ~serving),
        ("first_serve_in", "On serve, first serve in", serving & (col["second_serve"] == 0)),
        ("second_serve", "On serve, second serve", serving & (col["second_serve"] == 1)),
        ("return_second", "Returning a second serve", ~serving & (col["second_serve"] == 1)),
        ("short", "Short points (3 shots or fewer)", col["rally_length"] <= 3),
        ("long", "Long rallies (7 shots or more)", col["rally_length"] >= 7),
        ("net", "Points where you came to the net", col["net_approach"] == 1),
        ("pressure", "Pressure points (game, break or deuce)", col["pressure"] == 1),
        ("you_last", "Points ended by your shot (winner or error)", col["hit_last"] == 1),
        ("opp_last", "Points ended by your opponent's shot", col["hit_last"] == 0),
        (
            "backhand_led",
            "Rallies where most of your shots were backhands",
            col["backhand_share"] > 0.5,
        ),
        (
            "forehand_led",
            "Rallies where most of your shots were forehands",
            col["forehand_share"] > 0.5,
        ),
    ]
    out = []
    for key, name, mask in definitions:
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            continue
        rate = _group_rate(mask, basis, won, config.z)
        call = verdict(rate, overall, config.min_pattern_points)
        out.append(
            Pattern(
                key,
                "pattern",
                name,
                [f"{int(mask.sum())} of {len(samples)} points"]
                + ([_UNRANKED_REASON] if key in _UNRANKED else []),
                int(mask.sum()),
                rate,
                call,
                _tip(name, rate, overall, call),
            )
        )
    return out


def _rank(
    items: list[Pattern], overall: float | None, config: LandscapeConfig
) -> tuple[list[Pattern], list[Pattern]]:
    """Picks the strongest and weakest patterns and regions.

    Only groups with enough points are ranked, and the patterns that are
    nearly the outcome itself (`_UNRANKED`) never are. Groups that clear
    the Wilson bar come first; when none do, the leaders on each side of
    the average are still listed, each keeping its "unclear" verdict.

    Args:
        items: Patterns and regions.
        overall: The overall win rate.
        config: Settings.

    Returns:
        (strongest, weakest), each at most `max_listed` long.
    """
    if overall is None:
        return [], []
    judged = [
        p
        for p in items
        if p.verdict != "too_few" and p.rate.rate is not None and p.key not in _UNRANKED
    ]
    above = sorted(
        (p for p in judged if p.rate.rate > overall),
        key=lambda p: (p.verdict != "stronger", -p.rate.low, -p.rate.n),
    )
    below = sorted(
        (p for p in judged if p.rate.rate < overall),
        key=lambda p: (p.verdict != "weaker", p.rate.high, -p.rate.n),
    )
    return above[: config.max_listed], below[: config.max_listed]


def _region_name(shift: np.ndarray) -> str:
    """Up to two tennis tags for what most sets a region apart.

    Forehand and backhand share are two sides of one coin, so once one is
    used the other is skipped rather than saying the same thing twice.

    Args:
        shift: The region's mean standardised value per feature.

    Returns:
        A short name, "Typical points" when nothing stands out.
    """
    tags: list[str] = []
    used: set[str] = set()
    for j in np.argsort(-np.abs(shift)):
        if abs(shift[j]) < 0.35 or len(tags) == 2:
            break
        name = FEATURE_NAMES[j]
        if name in used:
            continue
        used.update({name, _PAIRED.get(name, name)})
        tags.append(FEATURES[j].high if shift[j] > 0 else FEATURES[j].low)
    return " · ".join(tags).capitalize() if tags else "Typical points"


def build_landscape(
    collection: Collection,
    config: LandscapeConfig | None = None,
    *,
    side: str = "all",
    match: str | None = None,
    include_unconfirmed: bool = False,
) -> Landscape:
    """Embeds the points and computes the height surface and patterns.

    Args:
        collection: Points read by `collect` (or built by a test).
        config: Settings; LandscapeConfig() when omitted.
        side: "all", "serve" or "return".
        match: Restrict to one match key, or None for all.
        include_unconfirmed: Also feed staged, unconfirmed winners into the
            win rate (the provisional view). Unknown winners never count.

    Returns:
        The landscape.

    Raises:
        ValueError: For an unknown side.
    """
    config = config or LandscapeConfig()
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, not {side!r}")
    samples = [
        s
        for s in collection.samples
        if (match is None or s.match_key == match)
        and (side == "all" or s.serving == (side == "serve"))
    ]
    accepted = ("confirmed", "unconfirmed") if include_unconfirmed else ("confirmed",)
    n = len(samples)
    raw = np.array(
        [
            [np.nan if s.features.get(f) is None else float(s.features[f]) for f in FEATURE_NAMES]
            for s in samples
        ],
        dtype=float,
    ).reshape(n, len(FEATURE_NAMES))
    z_matrix, measured = standardise(raw)
    z_matrix = np.clip(z_matrix, -config.clip_z, config.clip_z)
    projection = pca_project(z_matrix, 2)
    coords = projection.coords

    basis = np.array([s.status in accepted for s in samples], dtype=bool)
    won = np.array([1.0 if s.point_won else 0.0 for s in samples])
    n_basis = int(basis.sum())
    overall = make_rate(float(won[basis].sum()), float(n_basis), config.z) if n_basis else None
    p0 = overall.rate if overall else None

    h = bandwidth(coords, n_basis, config.bandwidth_scale)
    if n:
        lo_xy, hi_xy = coords.min(axis=0), coords.max(axis=0)
    else:
        lo_xy, hi_xy = np.array([-1.0, -1.0]), np.array([1.0, 1.0])
    pad = np.maximum((hi_xy - lo_xy) * 0.08, 0.5)
    xs = np.linspace(lo_xy[0] - pad[0], hi_xy[0] + pad[0], config.grid_size)
    ys = np.linspace(lo_xy[1] - pad[1], hi_xy[1] + pad[1], config.grid_size)
    gx, gy = np.meshgrid(xs, ys)
    cells = np.column_stack([gx.ravel(), gy.ravel()])

    def estimate(at: np.ndarray) -> dict[str, np.ndarray]:
        n_eff, w_eff = smooth(at, coords[basis], won[basis], h)
        prior = p0 if p0 is not None else 0.5
        rate = shrink(n_eff, w_eff, prior, config.prior_strength)
        bounds = np.array([wilson(w, m, config.z) for w, m in zip(w_eff, n_eff)]).reshape(-1, 2)
        return {
            "rate": rate,
            "n_eff": n_eff,
            "low": bounds[:, 0],
            "high": bounds[:, 1],
            "certain": (n_eff >= config.min_effective_points) & (p0 is not None),
        }

    grid_est = estimate(cells)
    shape = (config.grid_size, config.grid_size)
    grid = {
        "xs": [round(float(v), 4) for v in xs],
        "ys": [round(float(v), 4) for v in ys],
        "bandwidth": [round(float(v), 4) for v in h],
        **{
            key: np.round(grid_est[key].reshape(shape), 4).tolist()
            for key in ("rate", "n_eff", "low", "high")
        },
        "certain": grid_est["certain"].reshape(shape).tolist(),
    }

    k = config.n_regions or int(min(6, max(2, round(n / 35))))
    labels = kmeans(coords, k, config.seed)
    regions: list[Pattern] = []
    for r in range(int(labels.max()) + 1 if n else 0):
        mask = labels == r
        if not mask.any():
            continue
        top = _describe_group(mask, z_matrix)
        shift = z_matrix[mask].mean(axis=0)
        name = _region_name(shift)
        phrases = [p for j in top if (p := _feature_phrase(j, mask, raw))]
        rate = _group_rate(mask, basis, won, config.z)
        call = verdict(rate, p0, config.min_pattern_points)
        regions.append(
            Pattern(
                f"region-{r}",
                "region",
                f"Region {chr(65 + r)}: {name}",
                [f"{int(mask.sum())} points"] + phrases,
                int(mask.sum()),
                rate,
                call,
                _tip(f"Region {chr(65 + r)} ({name.lower()})", rate, p0, call),
            )
        )
    patterns = _patterns(samples, raw, basis, won, p0, config) if n else []
    strongest, weakest = _rank(patterns + regions, p0, config)

    point_est = estimate(coords) if n else None
    points = []
    for i, s in enumerate(samples):
        points.append(
            {
                "match": s.match_key,
                "set": s.set_number,
                "game": s.game_number,
                "point": s.point_number,
                "x": round(float(coords[i, 0]), 4),
                "y": round(float(coords[i, 1]), 4),
                "status": s.status,
                "point_won": s.point_won,
                "in_basis": bool(basis[i]),
                "serving": s.serving,
                "end_type": s.end_type,
                "rally_length": int(raw[i, FEATURE_NAMES.index("rally_length")]),
                "region": int(labels[i]),
                "shots": s.shots,
                "local": {
                    key: round(float(point_est[key][i]), 4)
                    for key in ("rate", "n_eff", "low", "high")
                },
            }
        )

    matches_used = {s.match_key for s in samples}
    counts = {
        "points": n,
        "matches": len(matches_used),
        "basis_points": n_basis,
        "basis_matches": len({s.match_key for s, b in zip(samples, basis) if b}),
        "confirmed": sum(1 for s in samples if s.status == "confirmed"),
        "unconfirmed": sum(1 for s in samples if s.status == "unconfirmed"),
        "unknown": sum(1 for s in samples if s.status == "unknown"),
        "won": int(won[basis].sum()),
    }
    features = [
        {"name": spec.name, "label": spec.label, "measured": int(measured[j]) if n else 0}
        for j, spec in enumerate(FEATURES)
    ]
    notes = list(collection.notes)
    if n and n_basis < config.min_pattern_points:
        notes.append(
            f"Only {n_basis} point(s) here have a "
            f"{'winner' if include_unconfirmed else 'winner a person confirmed'}, too few to "
            "rank any pattern: the surface stays close to flat on purpose."
        )
    return Landscape(
        basis="provisional" if include_unconfirmed else "confirmed",
        disclaimer=DISCLAIMER,
        side=side,
        match=match,
        counts=counts,
        overall=overall,
        axes=_axes(projection.components, projection.explained),
        features=features,
        grid=grid,
        points=points,
        regions=regions,
        patterns=patterns,
        strongest=strongest,
        weakest=weakest,
        matches=list(collection.matches),
        notes=notes,
    )


def source_fingerprint(pending_dir: Path, db_path: Path) -> tuple:
    """What a cached landscape depends on: staged files and the database.

    Args:
        pending_dir: Staged JSON directory.
        db_path: The SQLite database.

    Returns:
        A hashable tuple of (name, mtime, size) entries; it changes when
        any staged file or the database changes.
    """
    entries = []
    paths = sorted(pending_dir.glob("*.json")) if pending_dir.is_dir() else []
    for path in [*paths, db_path]:
        try:
            stat = path.stat()
        except OSError:
            continue
        entries.append((path.name, stat.st_mtime_ns, stat.st_size))
    return tuple(entries)
