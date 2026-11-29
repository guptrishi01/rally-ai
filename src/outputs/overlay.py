"""Drawing one overlay frame from a `timeline.FrameState`.

`compose(image, state, timeline)` returns a new RGB frame with:

* the ball's recent path - solid where measured, dashed where bridged across
  a gap - and the ball now, or "ball not tracked" when it is not;
* bounce markers and hitter labels, in the picture, coloured by hitter;
* the current shot's caption (hitter, stroke, average speed, result);
* a mini-court with the point's placements and hit positions;
* the score when the point began, with unknown points and games counted
  rather than hidden, and the point's outcome once it is over;
* a legend for the provenance styling and the frame's own PTS.

**One visual rule for provenance, everywhere:** measured is filled and
solid; interpolated is a ring and dashed, and its text is prefixed "~";
inferred is a broken ring and its text is suffixed "(inferred)"; unknown is
grey and says so with "?". The legend on every frame spells this out.

Drawing uses OpenCV only (its Hershey font is ASCII, hence "~" rather than
a typographic approximation sign). The input frame is never modified.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

import cv2
import numpy as np

from .config import OverlayConfig
from .timeline import FrameState, ShotMark, Timeline, Value

logger = logging.getLogger(__name__)

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_WHITE = (255, 255, 255)
_INK = (16, 22, 22)
_COURT_LINE = (235, 235, 235)
_COURT_FILL = (40, 70, 110)

# Court dimensions, metres (court.py's, repeated to keep drawing standalone).
_LENGTH = 23.77
_DOUBLES = 10.97
_SINGLES = 8.23
_SERVICE_FROM_NET = 6.40

# The tracker writes "Unclear" when it could not name a stroke: unknown,
# shown as "?" and never styled as if it were an inferred stroke.
UNCLEAR_STROKE = "Unclear"


def stroke_text(shot: ShotMark) -> str:
    """A shot's stroke, "stroke ?" when the tracker could not name it.

    Args:
        shot: The shot.

    Returns:
        The stroke with its provenance marked, or "stroke ?".
    """
    if not shot.stroke.known or shot.stroke.value == UNCLEAR_STROKE:
        return "stroke ?"
    return styled(shot.stroke)


def styled(value: Value, text: str | None = None, unknown: str = "?") -> str:
    """A value's text with its provenance marked.

    Args:
        value: The value.
        text: How to write it; str(value.value) when omitted.
        unknown: What to write when there is no value.

    Returns:
        "54 mph" (measured), "~54 mph" (interpolated), "54 mph (inferred)",
        or `unknown`.
    """
    if not value.known:
        return unknown
    body = text if text is not None else str(value.value)
    if value.provenance == "interpolated":
        return f"~{body}"
    if value.provenance == "inferred":
        return f"{body} (inferred)"
    return body


def _scale(image: np.ndarray, config: OverlayConfig) -> float:
    """Text scale for this frame size."""
    return config.text_scale * image.shape[0] / 1080.0


def _thickness(scale: float) -> int:
    """Stroke width that keeps text legible at a scale."""
    return max(1, round(scale * 2))


def _panel(image: np.ndarray, x0: int, y0: int, x1: int, y1: int, alpha: float) -> None:
    """Darkens a rectangle in place so text on it reads on any footage."""
    height, width = image.shape[:2]
    x0, x1 = max(0, x0), min(width, x1)
    y0, y1 = max(0, y0), min(height, y1)
    if x1 <= x0 or y1 <= y0:
        return
    region = image[y0:y1, x0:x1].astype(np.float32)
    image[y0:y1, x0:x1] = (region * (1.0 - alpha) + np.array(_INK) * alpha).astype(np.uint8)


def _text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float,
    color: tuple[int, int, int] = _WHITE,
    outline: bool = True,
) -> int:
    """Draws text with a dark drop shadow; returns its width in pixels.

    The shadow is the same text at the same thickness, offset - not a
    thicker copy: OpenCV 5 draws a thicker stroke as a bolder, wider face,
    so a thick outline smears past the end of the text.
    """
    thickness = _thickness(scale)
    if outline:
        shift = max(1, round(scale * 2))
        shadow = (origin[0] + shift, origin[1] + shift)
        cv2.putText(image, text, shadow, _FONT, scale, _INK, thickness, cv2.LINE_AA)
    cv2.putText(image, text, origin, _FONT, scale, color, thickness, cv2.LINE_AA)
    return cv2.getTextSize(text, _FONT, scale, thickness)[0][0]


def text_size(text: str, scale: float) -> tuple[int, int]:
    """A text's (width, height) at a scale."""
    (width, height), base = cv2.getTextSize(text, _FONT, scale, _thickness(scale))
    return width, height + base


def marker(
    image: np.ndarray,
    center: tuple[float, float],
    radius: int,
    color: tuple[int, int, int],
    provenance: str | None,
) -> None:
    """Draws a point marker styled by provenance.

    Args:
        image: The frame, drawn on in place.
        center: Where, pixels.
        radius: Size, pixels.
        color: Its colour.
        provenance: measured -> filled; interpolated -> ring; inferred ->
            broken ring; None/unknown -> grey ring with a "?".
    """
    point = (int(round(center[0])), int(round(center[1])))
    thick = max(2, radius // 3)
    if provenance in ("measured", "user_entered"):
        cv2.circle(image, point, radius + 2, _INK, -1, cv2.LINE_AA)
        cv2.circle(image, point, radius, color, -1, cv2.LINE_AA)
    elif provenance == "interpolated":
        cv2.circle(image, point, radius, _INK, thick + 2, cv2.LINE_AA)
        cv2.circle(image, point, radius, color, thick, cv2.LINE_AA)
    elif provenance == "inferred":
        for start in range(0, 360, 60):
            cv2.ellipse(image, point, (radius, radius), 0, start, start + 30, _INK, thick + 2)
            cv2.ellipse(image, point, (radius, radius), 0, start, start + 30, color, thick)
    else:
        grey = (170, 170, 170)
        cv2.circle(image, point, radius, grey, thick, cv2.LINE_AA)
        cv2.putText(
            image,
            "?",
            (point[0] - radius // 2, point[1] + radius // 2),
            _FONT,
            radius / 14.0,
            grey,
            max(1, thick - 1),
            cv2.LINE_AA,
        )


def _dashed(
    image: np.ndarray,
    a: tuple[float, float],
    b: tuple[float, float],
    color: tuple[int, int, int],
    thickness: int,
    dash: int = 8,
) -> None:
    """Draws a dashed line from a to b."""
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    steps = max(1, int(length // dash))
    for step in range(0, steps, 2):
        t0, t1 = step / steps, min(1.0, (step + 1) / steps)
        p0 = (int(a[0] + (b[0] - a[0]) * t0), int(a[1] + (b[1] - a[1]) * t0))
        p1 = (int(a[0] + (b[0] - a[0]) * t1), int(a[1] + (b[1] - a[1]) * t1))
        cv2.line(image, p0, p1, color, thickness, cv2.LINE_AA)


def _player_color(shot: ShotMark, config: OverlayConfig) -> tuple[int, int, int]:
    """The hitter's colour; grey when the hitter is unknown."""
    if shot.is_host is None:
        return config.unknown_rgb
    return config.host_rgb if shot.is_host else config.guest_rgb


def _first_name(name: object) -> str:
    """The first word of a display name."""
    return str(name).split()[0] if name else "?"


def draw_ball(image: np.ndarray, state: FrameState, config: OverlayConfig) -> None:
    """Draws the ball's recent path and where it is now."""
    scale = image.shape[0] / 1080.0
    width = max(2, round(3 * scale))
    trail = state.trail
    for previous, current in zip(trail, trail[1:]):
        if current.pts - previous.pts > 0.1:
            continue
        if previous.measured and current.measured:
            cv2.line(
                image,
                tuple(int(v) for v in previous.xy),
                tuple(int(v) for v in current.xy),
                config.ball_rgb,
                width,
                cv2.LINE_AA,
            )
        else:
            _dashed(image, previous.xy, current.xy, config.ball_rgb, width, dash=6)
    if state.ball is not None:
        provenance = "measured" if state.ball.measured else "interpolated"
        marker(image, state.ball.xy, max(6, round(9 * scale)), config.ball_rgb, provenance)


def draw_bounces(image: np.ndarray, state: FrameState, config: OverlayConfig) -> None:
    """Draws bounce markers in the picture while they are up."""
    scale = image.shape[0] / 1080.0
    for shot, _age in state.bounces:
        if shot.bounce_image is None:
            continue
        radius = max(6, round(11 * scale))
        provenance = shot.bounce_court.provenance
        if shot.bounce_time == "inferred" and provenance == "measured":
            provenance = "inferred"  # where is seen, but not when
        marker(image, shot.bounce_image, radius, _player_color(shot, config), provenance)
        if shot.result.known and shot.result.value in ("Out", "Net"):
            x, y = shot.bounce_image
            _text(
                image,
                styled(shot.result).upper(),
                (int(x) + radius + 4, int(y) + 6),
                0.6 * scale,
                (255, 120, 110),
            )


def draw_hitter_labels(image: np.ndarray, state: FrameState, config: OverlayConfig) -> None:
    """Draws a label at each recent hitter's feet."""
    scale = _scale(image, config) * 0.75
    for shot, _age in state.hitter_labels:
        if shot.hit_image is None:
            continue
        x, y = shot.hit_image
        height, width = image.shape[:2]
        if not (0 <= x < width and 0 <= y < height + 40):
            continue
        label = f"{_first_name(shot.player.value)} - {stroke_text(shot)}"
        text_w, text_h = text_size(label, scale)
        left = int(min(max(4, x - text_w / 2), width - text_w - 8))
        top = int(min(max(text_h + 8, y + 18 * scale + text_h), height - 6))
        color = _player_color(shot, config)
        _panel(image, left - 6, top - text_h - 4, left + text_w + 6, top + 6, config.panel_alpha)
        cv2.rectangle(image, (left - 6, top - text_h - 4), (left - 3, top + 6), color, -1)
        _text(image, label, (left, top), scale, color)
        marker(image, (x, y), max(4, round(6 * scale / 0.6)), color, shot.hit_court.provenance)


def caption_text(shot: ShotMark) -> str:
    """The current shot's caption.

    Args:
        shot: The shot.

    Returns:
        e.g. "Shot 3 | Rishi Gupta | Forehand | ~54 mph avg | In".
    """
    speed = (
        styled(shot.speed_mph, f"{float(shot.speed_mph.value):.0f} mph avg")
        if shot.speed_mph.known
        else "speed ?"
    )
    result = styled(shot.result, unknown="landing unseen")
    parts = [
        f"Shot {shot.shot_number}",
        styled(shot.player, unknown="hitter ?"),
        stroke_text(shot),
        speed,
        result,
    ]
    return "  |  ".join(parts)


def draw_caption(image: np.ndarray, state: FrameState, config: OverlayConfig) -> None:
    """Draws the current shot's caption, top centre."""
    if state.shot is None:
        return
    scale = _scale(image, config)
    text = caption_text(state.shot)
    width, height = text_size(text, scale)
    left = max(8, (image.shape[1] - width) // 2)
    top = int(24 * scale) + height
    _panel(image, left - 14, top - height - 10, left + width + 14, top + 12, config.panel_alpha)
    color = _player_color(state.shot, config)
    cv2.rectangle(image, (left - 14, top + 9), (left + width + 14, top + 12), color, -1)
    _text(image, text, (left, top), scale)


def score_lines(state: FrameState, timeline: Timeline) -> list[tuple[str, tuple[int, int, int]]]:
    """The score panel's lines and colours.

    Args:
        state: The frame's state.
        timeline: The timeline (names, colours).

    Returns:
        (text, colour) per line; empty between points.
    """
    point = state.point
    if point is None:
        return []
    config = timeline.config
    score = point.view.score
    games_h, games_g = str(score.games_host), str(score.games_guest)
    games_extra = f"  (+{score.games_unknown} game(s) unknown)" if score.games_unknown else ""
    game = score.game_score_text()
    if game is None:
        points_h = points_g = "?"
    else:
        points_h, points_g = game
    serve_h = " *" if score.host_serving else "  "
    serve_g = "  " if score.host_serving else " *"
    host = timeline.host[:18]
    guest = timeline.guest[:18]
    pad = max(len(host), len(guest))
    lines = [
        (f"{host.ljust(pad)}{serve_h}  games {games_h}   pts {points_h}", config.host_rgb),
        (f"{guest.ljust(pad)}{serve_g}  games {games_g}   pts {points_g}", config.guest_rgb),
    ]
    detail = f"Set {score.set_number}  Game {score.game_number}  Point {score.point_number}"
    if score.tiebreak:
        detail += "  (tiebreak)"
    lines.append((detail + games_extra, _WHITE))
    if game is None:
        lines.append(
            (
                f"pts ?: {score.points_unknown} earlier point(s) this game not called",
                (200, 200, 200),
            )
        )
    elif score.break_point():
        lines.append(("BREAK POINT", (255, 214, 102)))
    return lines


def draw_score(image: np.ndarray, state: FrameState, timeline: Timeline) -> None:
    """Draws the score panel, top left."""
    lines = score_lines(state, timeline)
    if not lines:
        return
    config = timeline.config
    scale = _scale(image, config) * 0.85
    line_h = text_size("Ag", scale)[1] + int(10 * scale)
    width = max(text_size(text, scale)[0] for text, _ in lines)
    x, y = int(20 * scale), int(20 * scale)
    _panel(image, x - 10, y - 6, x + width + 14, y + line_h * len(lines) + 8, config.panel_alpha)
    for index, (text, color) in enumerate(lines):
        _text(image, text, (x, y + line_h * (index + 1) - int(6 * scale)), scale, color)
    if state.outcome:
        status = state.point.view.status if state.point else ""
        known = state.point is not None and state.point.view.winner is not None
        color = (150, 230, 190) if known and status.startswith("confirmed") else _WHITE
        if not known:
            color = (200, 200, 200)
        out_scale = scale * 1.05
        out_w, out_h = text_size(state.outcome, out_scale)
        top = y + line_h * len(lines) + 20 + out_h
        _panel(image, x - 10, top - out_h - 6, x + out_w + 14, top + 10, config.panel_alpha)
        _text(image, state.outcome, (x, top), out_scale, color)


def _court_to_mini(xy: tuple[float, float], box: tuple[int, int, int, int]) -> tuple[int, int]:
    """Maps court metres into the mini-court box (near baseline at the bottom)."""
    x0, y0, x1, y1 = box
    span_x = _DOUBLES + 4.0
    span_y = _LENGTH + 6.0
    px = x0 + (xy[0] + span_x / 2) / span_x * (x1 - x0)
    py = y1 - (xy[1] + 3.0) / span_y * (y1 - y0)
    return int(round(px)), int(round(py))


def draw_mini_court(image: np.ndarray, state: FrameState, timeline: Timeline) -> None:
    """Draws the mini-court with the point's placements, top right."""
    config = timeline.config
    height, width = image.shape[:2]
    box_h = int(height * config.mini_court_height)
    box_w = int(box_h * (_DOUBLES + 4.0) / (_LENGTH + 6.0))
    margin = int(20 * height / 1080)
    x1, y0 = width - margin, margin
    x0, y1 = x1 - box_w, y0 + box_h
    title_scale = _scale(image, config) * 0.6
    title_h = text_size("Ag", title_scale)[1]
    _panel(image, x0 - 8, y0 - 6, x1 + 8, y1 + title_h + 16, config.panel_alpha)
    box = (x0, y0, x1, y1)
    corners = [
        (-_DOUBLES / 2, 0),
        (_DOUBLES / 2, 0),
        (_DOUBLES / 2, _LENGTH),
        (-_DOUBLES / 2, _LENGTH),
    ]
    pts = np.array([_court_to_mini(c, box) for c in corners], dtype=np.int32)
    cv2.fillPoly(image, [pts], _COURT_FILL)
    lines = [
        ((-_DOUBLES / 2, 0), (_DOUBLES / 2, 0)),
        ((-_DOUBLES / 2, _LENGTH), (_DOUBLES / 2, _LENGTH)),
        ((-_DOUBLES / 2, 0), (-_DOUBLES / 2, _LENGTH)),
        ((_DOUBLES / 2, 0), (_DOUBLES / 2, _LENGTH)),
        ((-_SINGLES / 2, 0), (-_SINGLES / 2, _LENGTH)),
        ((_SINGLES / 2, 0), (_SINGLES / 2, _LENGTH)),
        (
            (-_SINGLES / 2, _LENGTH / 2 - _SERVICE_FROM_NET),
            (_SINGLES / 2, _LENGTH / 2 - _SERVICE_FROM_NET),
        ),
        (
            (-_SINGLES / 2, _LENGTH / 2 + _SERVICE_FROM_NET),
            (_SINGLES / 2, _LENGTH / 2 + _SERVICE_FROM_NET),
        ),
        ((0, _LENGTH / 2 - _SERVICE_FROM_NET), (0, _LENGTH / 2 + _SERVICE_FROM_NET)),
    ]
    for a, b in lines:
        cv2.line(image, _court_to_mini(a, box), _court_to_mini(b, box), _COURT_LINE, 1, cv2.LINE_AA)
    net_a, net_b = (
        _court_to_mini((-_DOUBLES / 2 - 0.9, _LENGTH / 2), box),
        _court_to_mini((_DOUBLES / 2 + 0.9, _LENGTH / 2), box),
    )
    cv2.line(image, net_a, net_b, _WHITE, 2, cv2.LINE_AA)
    radius = max(4, box_w // 28)
    for shot in state.placements:
        if not shot.bounce_court.known:
            continue
        provenance = shot.bounce_court.provenance
        if shot.bounce_time == "inferred" and provenance == "measured":
            provenance = "inferred"
        latest = state.placements[-1] is shot
        center = _court_to_mini(tuple(shot.bounce_court.value), box)
        marker(
            image, center, radius + (2 if latest else 0), _player_color(shot, config), provenance
        )
    if state.shot is not None and state.shot.hit_court.known:
        center = _court_to_mini(tuple(state.shot.hit_court.value), box)
        color = _player_color(state.shot, config)
        side = radius
        cv2.rectangle(
            image,
            (center[0] - side, center[1] - side),
            (center[0] + side, center[1] + side),
            color,
            2,
        )
    label = "placements this point"
    _text(image, label, (x0, y1 + title_h + 8), title_scale, (220, 220, 220))


def legend_lines(state: FrameState) -> list[str]:
    """The legend's lines, the ball's status and the clock.

    Args:
        state: The frame's state.

    Returns:
        Lines, top to bottom.
    """
    if not state.ball_data:
        ball = "ball path: not available (no tracker checkpoints)"
    elif state.ball is None:
        ball = "ball: not tracked at this frame"
    else:
        ball = "ball: measured" if state.ball.measured else "ball: bridged (interpolated)"
    return [
        "solid = measured   ring / ~ = interpolated   broken ring = inferred   ? = unknown",
        ball,
        f"PTS {state.pts:9.3f} s  |  Rally AI tracker data, not SwingVision",
    ]


def draw_legend(image: np.ndarray, state: FrameState, config: OverlayConfig) -> None:
    """Draws the legend and clock, bottom left."""
    scale = _scale(image, config) * 0.55
    lines = legend_lines(state)
    line_h = text_size("Ag", scale)[1] + int(6 * scale / 0.55)
    width = max(text_size(text, scale)[0] for text in lines)
    x = int(16 * image.shape[0] / 1080)
    bottom = image.shape[0] - int(14 * image.shape[0] / 1080)
    top = bottom - line_h * len(lines)
    _panel(image, x - 8, top - 6, x + width + 10, bottom + 6, config.panel_alpha)
    for index, text in enumerate(lines):
        _text(image, text, (x, top + line_h * (index + 1) - 4), scale, (225, 225, 225))


def compose(image: np.ndarray, state: FrameState, timeline: Timeline) -> np.ndarray:
    """Draws every overlay element for one frame.

    Args:
        image: (H, W, 3) uint8 RGB frame; not modified.
        state: What to draw (`timeline.state(frame.pts)`).
        timeline: Names, colours and settings.

    Returns:
        A new frame with the overlay drawn.
    """
    out = np.array(image, dtype=np.uint8, copy=True)
    config = timeline.config
    draw_bounces(out, state, config)
    draw_ball(out, state, config)
    draw_hitter_labels(out, state, config)
    draw_caption(out, state, config)
    draw_score(out, state, timeline)
    draw_mini_court(out, state, timeline)
    draw_legend(out, state, config)
    return out


def title_card(
    size: tuple[int, int],
    lines: Sequence[str],
    accent: tuple[int, int, int] = (29, 102, 191),
) -> np.ndarray:
    """A plain title card frame for a highlight reel.

    Args:
        size: (width, height).
        lines: Title first, then smaller lines.
        accent: The rule's colour (the dashboard's action accent,
            --color-accent).

    Returns:
        (H, W, 3) uint8 RGB image on a warm paper ground.
    """
    width, height = size
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = (244, 241, 234)
    scale = height / 1080.0
    y = int(height * 0.42)
    for index, line in enumerate(lines):
        line_scale = (1.9 if index == 0 else 1.0) * scale
        text_w, text_h = text_size(line, line_scale)
        x = max(10, (width - text_w) // 2)
        _text(image, line, (x, y), line_scale, (11, 21, 21), outline=False)
        if index == 0:
            cv2.rectangle(
                image,
                (x, y + int(18 * scale)),
                (x + min(text_w, int(160 * scale)), y + int(24 * scale)),
                accent,
                -1,
            )
            y += int(80 * scale)
        else:
            y += text_h + int(22 * scale)
    return image
