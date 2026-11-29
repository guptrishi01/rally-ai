"""Dataclass settings for the raw export, overlays and highlight reels."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OverlayConfig:
    """How an overlay frame is drawn and how long each element stays on screen.

    Attributes:
        trail_seconds: How much of the ball's recent path is drawn.
        hit_label_seconds: How long a hitter's label stays after the hit.
        bounce_seconds: How long a bounce marker stays after the bounce.
        shot_caption_seconds: How long the current shot's caption stays
            after its hit when no later hit has replaced it.
        outcome_delay_seconds: How long after a point's last hit its
            outcome line appears - the last ball is usually still in the
            air when it is struck.
        outcome_seconds: How long the outcome line stays up.
        point_margin_seconds: How far before a point's first hit and after
            its last the point counts as "on" (its score is shown).
        mini_court_height: The mini-court's height as a fraction of the
            frame's height.
        text_scale: Base text scale at 1080 rows; scaled with frame height.
        host_rgb: The tracked player's colour.
        guest_rgb: The opponent's colour.
        ball_rgb: The ball path's colour.
        unknown_rgb: The colour of anything unknown.
        panel_alpha: Opacity of the dark panels text sits on.
    """

    trail_seconds: float = 0.6
    hit_label_seconds: float = 1.2
    bounce_seconds: float = 1.5
    shot_caption_seconds: float = 2.5
    outcome_delay_seconds: float = 1.2
    outcome_seconds: float = 3.0
    point_margin_seconds: float = 1.5
    mini_court_height: float = 0.34
    text_scale: float = 0.8
    host_rgb: tuple[int, int, int] = (255, 176, 59)
    guest_rgb: tuple[int, int, int] = (255, 95, 162)
    ball_rgb: tuple[int, int, int] = (240, 255, 120)
    unknown_rgb: tuple[int, int, int] = (170, 170, 170)
    panel_alpha: float = 0.62


@dataclass(frozen=True)
class HighlightConfig:
    """How highlight segments are cut, titled and encoded.

    Attributes:
        pre_roll_seconds: Footage kept before a point's first hit.
        post_roll_seconds: Footage kept after its last hit.
        title_seconds: Length of each title card; 0 for none.
        output_fps: Frame rate of re-encoded segments (overlays, title
            cards). Copied segments keep the source's own timing.
        x264_preset: libx264 preset for standalone H.264 output.
        x265_preset: libx265 preset when a re-encoded segment must match
            an HEVC source for stream-copy concatenation.
        crf: Constant-rate quality factor for re-encoded video.
        audio_bitrate: AAC bitrate for re-encoded audio.
        longest_count: How many points "longest rallies" picks.
        max_points: Upper bound on points in one reel.
    """

    pre_roll_seconds: float = 1.5
    post_roll_seconds: float = 2.0
    title_seconds: float = 1.6
    output_fps: float = 60.0
    x264_preset: str = "veryfast"
    x265_preset: str = "veryfast"
    crf: int = 22
    audio_bitrate: str = "128k"
    longest_count: int = 5
    max_points: int = 30
