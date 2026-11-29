"""Configuration for practice sessions: one player hitting against a wall.

Kept apart from `tracking.config.TrackerConfig` on purpose: a wall session
shares the tracker's readers and detectors but none of its match logic,
and the match tracker's settings are being changed by other work. A
`PracticeConfig` holds the practice-only thresholds and borrows the stage
configs (`BallConfig`, `PlayerConfig`, `StrokeConfig`, `ModelConfig`,
`VideoConfig`) as nested fields with their usual defaults.

Image lengths are fractions of the processed frame (its width, or the
player's box height where they say so) and times are seconds, as in the
rest of the tracker, so the numbers do not depend on 1080p versus 4K.

**Every threshold here is a first guess.** No wall footage existed when
they were set; they were checked only against synthetic paths. The ground
truth evaluator (`tracking.practice.truth`) is how they get measured.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..config import BallConfig, ModelConfig, PlayerConfig, StrokeConfig, VideoConfig


@dataclass(frozen=True)
class PracticeConfig:
    """Settings for tracking one wall-practice session.

    Attributes:
        process_width: Frames are scaled to this width before anything
            looks at them; None keeps the recording's own size. A wall
            session is filmed close up, so the ball stays several pixels
            wide at 1280 even from a 4K recording, and every stage runs
            about (4K width / 1280)^2 times faster.
        person_stride: Run the person detector on every n-th frame;
            positions in between are interpolated (and tagged so). 12 is
            five a second at 60fps, as in the match tracker; the detector
            is the costliest stage per frame it runs on.
        reach_pad: The player's box is grown sideways by this fraction of
            its height to take in the arm and racket...
        reach_above: ...and upward by this fraction (a racket above the
            head). A ball inside the grown box is "at the player". Kept
            small upward because, from behind, the wall can appear just
            above the player's head.
        fit_seconds: Stretch of ball track fitted on each side of a frame
            when the velocity before and after it are compared.
        min_fit_points: Fewest ball positions such a fit needs.
        min_kink_speed: Smallest change of image velocity, as a fraction
            of the frame width per second, that counts as a kink.
        min_kink_ratio: The change must also be at least this fraction of
            the ball's own image speed there.
        kink_separation_seconds: Two kinks closer than this are one.
        max_junction_seconds: Longest unseen stretch between two ball
            segments across which their paths are extended to find the one
            event that joins them.
        junction_miss: How far apart, as a fraction of frame width, the
            two extended paths may pass and still count as meeting.
        min_direction_speed: Vertical image speed, as a fraction of frame
            width per second, below which the ball is not called as moving
            toward or away from the wall at all.
        bounce_sideways: Largest sideways change of image velocity, as a
            fraction of the vertical change, a ground bounce may show.
        min_exchange_seconds: Two hits with no wall rebound seen between
            them must be at least this far apart - the ball has to reach the
            wall and come back.
        min_hit_interval: Two hits closer together than this are one; the
            better supported is kept.
        max_hit_gap: Hits further apart than this are in different rallies.
        lost_seconds: A ball unseen for this long between two hits ends the
            rally even when the hits are within `max_hit_gap`.
        min_hit_speed: A hit sends the ball up the picture at least this
            fast, as a fraction of frame width per second. A ball rising
            off a ground bounce while it approaches also moves up the
            picture, but slowly; this is what tells the two apart.
        wall_margin: The wall rebound after a hit is looked for from this
            many seconds after it...
        wall_uncertainty: ...and, placed at the ball's slowest point in the
            picture, is given this time uncertainty unless a sound fixes it.
        audio_min_strength: Weakest sound onset used, in units of the
            recording's 99th-percentile onset. Lower than the match
            tracker's 1.0: at a wall nearly every sharp sound is the ball.
        audio_window_seconds: An onset this close to a hit or a wall
            rebound confirms it.
        audio_retime_seconds: Such an onset replaces a hit's time when the
            picture's own estimate is less certain than this.
        volley_flight_coverage: A hit with no ground bounce seen since the
            wall rebound is called a volley only when the ball was tracked
            for at least this share of the frames in between - otherwise
            the bounce may simply have been missed, and the stroke is left
            unknown (its side is still reported).
        min_floor_marks: Fewest floor marks a ground calibration is fitted
            from.
        max_floor_residual_m: A ground calibration whose marks reproject
            further off than this, in metres, is refused.
        handedness: The hand the player holds the racket in, "right" or
            "left". A wrong value swaps every forehand and backhand.
        output_dir: Where staged sessions go; None for the per-user folder
            outside the repository (`default_output_dir`).
        unclassified_kept: Most unclassified kinks whose reason is kept in
            the staged file; beyond it only the count grows.
        video: Decode settings.
        ball: Ball detection and linking thresholds (image space only:
            a wall session's ball leaves any court volume).
        players: Person detector and association settings.
        strokes: Pose window and stroke thresholds.
        models: Which pinned models to load and from where.
    """

    process_width: int | None = 1280
    person_stride: int = 12
    reach_pad: float = 0.6
    reach_above: float = 0.3
    fit_seconds: float = 0.12
    min_fit_points: int = 4
    min_kink_speed: float = 0.3
    min_kink_ratio: float = 0.35
    kink_separation_seconds: float = 0.1
    max_junction_seconds: float = 0.25
    junction_miss: float = 0.03
    min_direction_speed: float = 0.04
    bounce_sideways: float = 0.8
    min_exchange_seconds: float = 0.6
    min_hit_interval: float = 0.4
    max_hit_gap: float = 4.0
    lost_seconds: float = 1.5
    min_hit_speed: float = 0.35
    wall_margin: float = 0.15
    wall_uncertainty: float = 0.15
    audio_min_strength: float = 0.5
    audio_window_seconds: float = 0.08
    audio_retime_seconds: float = 0.05
    volley_flight_coverage: float = 0.8
    min_floor_marks: int = 4
    max_floor_residual_m: float = 0.15
    handedness: str = "right"
    output_dir: Path | None = None
    unclassified_kept: int = 500
    video: VideoConfig = field(default_factory=VideoConfig)
    ball: BallConfig = field(default_factory=BallConfig)
    players: PlayerConfig = field(default_factory=PlayerConfig)
    strokes: StrokeConfig = field(default_factory=StrokeConfig)
    models: ModelConfig = field(default_factory=ModelConfig)

    def __post_init__(self) -> None:
        """Rejects settings that cannot work.

        Raises:
            ValueError: If the handedness is neither "right" nor "left", or
                a count or width is below 1.
        """
        if self.handedness not in ("right", "left"):
            raise ValueError(f"handedness must be 'right' or 'left', got {self.handedness!r}.")
        if self.person_stride < 1:
            raise ValueError("person_stride must be at least 1.")
        if self.process_width is not None and self.process_width < 16:
            raise ValueError("process_width must be at least 16 pixels (or None).")
        if self.min_floor_marks < 4:
            raise ValueError("A ground calibration needs at least 4 floor marks.")
