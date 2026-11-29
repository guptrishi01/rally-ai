"""Synthetic wall-practice sessions for the practice tests: physics, not footage.

A ball is flown in 3D - gravity, a wall that returns it, a floor it
bounces on - and projected through a pinhole camera standing behind the
player, the way the practice protocol films. The result is the image-space
`BallTrack`, the player's `PlayerTrack` and the true event times, so a test
can compare what `practice.events` reads with what really happened.

Frame: X metres to the camera's right, Y metres forward from the camera,
Z metres up. The camera is at (0, 0, `CAMERA_HEIGHT`) looking toward the
wall at Y = `WALL_Y`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tracking.ball import BallObservation, BallTrack, Visibility
from tracking.events import AudioOnsets
from tracking.players import PersonDetection
from tracking.practice.player import PlayerFollower, PlayerTrack
from tracking.provenance import Provenance

SIZE = (1280, 720)
FPS = 60.0
CAMERA_HEIGHT = 1.9
WALL_Y = 10.0
PLAYER_Y = 4.0
PLAYER_X = 0.3
GRAVITY = 9.81


def project(points: np.ndarray) -> np.ndarray:
    """Projects (N, 3) world points to (N, 2) pixels through the scene camera."""
    points = np.atleast_2d(points)
    pitch = np.radians(8.0)
    forward = np.array([0.0, np.cos(pitch), -np.sin(pitch)])
    right = np.array([1.0, 0.0, 0.0])
    down = np.cross(forward, right)
    relative = points - np.array([0.0, 0.0, CAMERA_HEIGHT])
    depth = relative @ forward
    focal = 0.75 * SIZE[0]
    x = SIZE[0] / 2 + focal * (relative @ right) / depth
    y = SIZE[1] / 2 + focal * (relative @ down) / depth
    return np.stack([x, y], axis=1)


def depth_of(points: np.ndarray) -> np.ndarray:
    """Distance along the camera's axis of (N, 3) world points, metres."""
    pitch = np.radians(8.0)
    forward = np.array([0.0, np.cos(pitch), -np.sin(pitch)])
    return (np.atleast_2d(points) - np.array([0.0, 0.0, CAMERA_HEIGHT])) @ forward


def player_box(x: float = PLAYER_X) -> tuple[float, float, float, float]:
    """The player's box in pixels: 1.8m tall, 0.6m wide, standing at `PLAYER_Y`."""
    corners = project(
        np.array([[x - 0.3, PLAYER_Y, 0.0], [x + 0.3, PLAYER_Y, 0.0], [x, PLAYER_Y, 1.8]])
    )
    return (
        float(corners[0, 0]),
        float(corners[2, 1]),
        float(corners[1, 0]),
        float(corners[0, 1]),
    )


@dataclass
class Scene:
    """A simulated session: what happened and what the tracker would see.

    Attributes:
        times: Every frame's timestamp.
        positions: (N, 3) ball position per frame, NaN when out of play.
        hits: True hit times.
        walls: True wall rebound times.
        bounces: True floor bounce times.
        sides: Per hit, "forehand" or "backhand" (right-handed player).
        contacts: Per hit, the 3D contact point.
    """

    times: np.ndarray
    positions: np.ndarray
    hits: list[float] = field(default_factory=list)
    walls: list[float] = field(default_factory=list)
    bounces: list[float] = field(default_factory=list)
    sides: list[str] = field(default_factory=list)
    contacts: list[np.ndarray] = field(default_factory=list)


def _fly(start: np.ndarray, velocity: np.ndarray, seconds: float, step: float):
    """Positions of a ball in free flight, sampled every `step` seconds."""
    t = np.arange(0.0, seconds, step)
    return start + np.outer(t, velocity) + np.outer(0.5 * t**2, [0.0, 0.0, -GRAVITY])


def _aim(start: np.ndarray, target: np.ndarray, seconds: float) -> np.ndarray:
    """The launch velocity that carries a ball from `start` to `target` in `seconds`."""
    return (target - start - 0.5 * seconds**2 * np.array([0.0, 0.0, -GRAVITY])) / seconds


def _contact(letter: str) -> np.ndarray:
    """Where a forehand ("F") or backhand ("B") is struck: beside the body, waist high."""
    return np.array([PLAYER_X + (0.6 if letter == "F" else -0.6), PLAYER_Y + 0.3, 0.9])


def simulate(
    pattern: str = "FFFF",
    start: float = 1.0,
    hit_flight: float = 0.55,
    volley: bool = False,
    pause: float = 0.0,
) -> Scene:
    """Flies rallies: hit, wall, (bounce), hit, ... and the last ball dies.

    Args:
        pattern: One letter per hit, "F" forehand or "B" backhand; a space
            ends the rally there and starts another after `pause` seconds.
        start: Time of the first hit.
        hit_flight: Seconds from the racket to the wall.
        volley: True to take each ball before it bounces.
        pause: Seconds between rallies.

    Returns:
        The scene, sampled at `FPS`, from 0.5s before the first hit to 1s
        after the last ball dies.
    """
    step = 1.0 / FPS
    track: list[tuple[float, np.ndarray]] = []
    scene = Scene(np.zeros(0), np.zeros((0, 3)))

    def fly(origin: np.ndarray, velocity: np.ndarray, seconds: float, at: float) -> float:
        """Adds a free flight to the track; returns when it ends."""
        path = _fly(origin, velocity, seconds, step)
        track.extend((at + k * step, p) for k, p in enumerate(path))
        return at + seconds

    t = start
    rallies = pattern.split(" ")
    for number, rally in enumerate(rallies):
        for index, letter in enumerate(rally):
            contact = _contact(letter)
            scene.hits.append(t)
            scene.sides.append("forehand" if letter == "F" else "backhand")
            scene.contacts.append(contact)
            wall = np.array([PLAYER_X + 0.2, WALL_Y, 1.3])
            t = fly(contact, _aim(contact, wall, hit_flight), hit_flight, t)
            scene.walls.append(t)
            last = index == len(rally) - 1
            following = None if last else _contact(rally[index + 1])
            if volley and not last:
                t = fly(wall, _aim(wall, following, 0.75), 0.75, t)
                continue
            landing = np.array([PLAYER_X + 0.3, PLAYER_Y + 2.2, 0.0])
            t = fly(wall, _aim(wall, landing, 0.5), 0.5, t)
            scene.bounces.append(t)
            if last:
                t = fly(landing, np.array([0.0, -6.0, 2.5]), 0.8, t)
                break
            t = fly(landing, _aim(landing, following, 0.35), 0.35, t)
        if number + 1 < len(rallies):
            t += pause
    times = np.arange(start - 0.5, t + 1.0, step)
    positions = np.full((len(times), 3), np.nan)
    stamps = np.array([s for s, _ in track])
    points = np.array([p for _, p in track])
    for row, moment in enumerate(times):
        nearest = int(np.argmin(np.abs(stamps - moment)))
        if abs(stamps[nearest] - moment) <= step / 2:
            positions[row] = points[nearest]
    scene.times, scene.positions = times, positions
    return scene


def ball_track(
    scene: Scene,
    hidden: list[tuple[float, float]] | None = None,
    jitter: float = 0.0,
    seed: int = 0,
) -> BallTrack:
    """What a good ball tracker would report for a scene.

    Args:
        scene: The scene.
        hidden: (start, end) stretches where the ball is not seen (behind
            the player, say); each one starts a new segment.
        jitter: Pixel noise added to each position.
        seed: Noise seed.

    Returns:
        The image-space track.
    """
    hidden = hidden or []
    rng = np.random.default_rng(seed)
    observations = []
    segment = -1
    previous_seen = False
    image = project(np.nan_to_num(scene.positions, nan=1.0))
    for row, (moment, spot) in enumerate(zip(scene.times, scene.positions)):
        unseen = np.isnan(spot).any() or any(low <= moment <= high for low, high in hidden)
        if not unseen:
            x, y = image[row]
            unseen = not (0 <= x < SIZE[0] and 0 <= y < SIZE[1]) or spot[1] < 1.0
        if unseen:
            previous_seen = False
            continue
        if not previous_seen:
            segment += 1
        previous_seen = True
        xy = image[row] + rng.normal(0.0, jitter, 2) if jitter else image[row]
        observations.append(
            BallObservation(
                frame=row,
                pts=float(moment),
                image_xy=(float(xy[0]), float(xy[1])),
                ground_ray_xy=None,
                velocity=(0.0, 0.0),
                confidence=0.6,
                visibility=Visibility.VISIBLE,
                provenance=Provenance.MEASURED,
                segment=segment,
                extent=6.0,
            )
        )
    return BallTrack(
        observations=tuple(observations),
        segments=(),
        gaps=(),
        frame_numbers=np.arange(len(scene.times)),
        frame_pts=np.asarray(scene.times, dtype=float),
        image_size=SIZE,
        source="synthetic",
    )


def player_track(scene: Scene, stride: int = 6) -> PlayerTrack:
    """The player seen every `stride` frames, standing still."""
    follower = PlayerFollower("fake-person")
    box = player_box()
    for moment in scene.times[::stride]:
        follower.update(float(moment), [PersonDetection(box, 0.9)])
    return follower.finish()


def audio_for(scene: Scene, walls: bool = True, extra: tuple[float, ...] = ()) -> AudioOnsets:
    """Onsets at every hit (strong), every rebound (weaker) and any extras."""
    times = list(scene.hits) + (list(scene.walls) if walls else []) + list(extra)
    strengths = [2.5] * len(scene.hits) + ([1.2] * len(scene.walls) if walls else [])
    strengths += [0.8] * len(extra)
    order = np.argsort(times)
    return AudioOnsets(np.asarray(times)[order], np.asarray(strengths)[order])


def render_frames(scene: Scene, width: int = 640, hidden: tuple = ()):
    """Draws the scene as frames: a yellow ball over a grey court and a dark player.

    Args:
        scene: The scene.
        width: Frame width; the height keeps `SIZE`'s aspect.
        hidden: (start, end) stretches where the ball is not drawn.

    Yields:
        `VideoFrame`s at the scene's timestamps.
    """
    import cv2

    from tracking.video import VideoFrame

    scale = width / SIZE[0]
    height = round(SIZE[1] * scale)
    base = np.full((height, width, 3), 110, dtype=np.uint8)
    box = np.array(player_box()) * scale
    cv2.rectangle(base, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (40, 40, 60), -1)
    image = project(np.nan_to_num(scene.positions, nan=1.0)) * scale
    depth = depth_of(np.nan_to_num(scene.positions, nan=1.0))
    focal = 0.75 * width
    for row, moment in enumerate(scene.times):
        frame = base.copy()
        spot = scene.positions[row]
        if not np.isnan(spot).any() and not any(lo <= moment <= hi for lo, hi in hidden):
            radius = max(1.5, 0.5 * focal * 0.067 / max(depth[row], 0.5))
            centre = (int(round(image[row][0])), int(round(image[row][1])))
            cv2.circle(frame, centre, int(round(radius)), (225, 230, 60), -1)
        frame.setflags(write=False)
        yield VideoFrame(float(moment), frame, row)
