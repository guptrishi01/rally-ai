"""CLI: check the physics landing estimate on bounces the tracker saw, hidden from the fit.

The landing estimate (`tracking.landing`) is used where a bounce was *not*
seen, so it cannot be checked there. This harness takes shots whose bounce
the tracker **did** see, hides the end of the ball's flight from the fit and
compares the estimate with the seen bounce - the tracker's own measurement,
with its own error, never ground truth.

Which shots: hit from the near end, with a measured bounce past the net (the
far half), paired with the first checkpoint bounce after the hit and before
the next hit, and at most `LandingConfig.max_flight_seconds` after the hit
(a rally's last shot is otherwise paired with a bounce seconds later, in the
next rally - the pairing bug of the first, out-of-repo version).

Three hiding modes, every tracked position from this long before the seen
bounce on is left out of the fit:

* `cut05` - 0.05 s (only the descent's last frames hidden);
* `cut30` - 0.30 s;
* `cut60` - 0.60 s (a long extrapolation, like a far ball lost early).

For each fit it records the estimate, both covariances (the one calls are
judged on - the refits' spread plus `landing.REGION_FLOOR_M` - and the
refits' spread alone), the shipped in/out call (`call_landing`, against the
box the shot was aimed at) judged on each covariance, and the seen bounce
with the tracker's stated uncertainty. `summarise` turns rows from one or
more recordings into the figures quoted in CLAUDE.md's landing paragraph:

* coverage - how often the seen bounce falls inside the 95% region (with
  the floor; the refits' spread alone; the refits' spread plus the seen
  bounce's stated uncertainty);
* call agreement - calls whose side (in/out) matches the side of the line
  the seen bounce lies on, all calls and wide (>= `wide_margin_m`) calls,
  with the floor and without.

Usage:
    # 1. Fit one recording's hidden bounces (CPU only; ~5-30 min a match):
    python scripts/validate_landing.py run <run work folder> <staged.json> rows.json \\
        [--modes cut05,cut30,cut60] [--limit N]

    # 2. Summarise one or more recordings (NAME=rows.json, pooled at the end):
    python scripts/validate_landing.py summarise 2026-08-21=a.json 2026-12-01=b.json \\
        [--json summary.json]

Reproduces (2026-12-10, 6.7.0 hybrid checkpoints of 2026-08-21, 2026-08-18
parts 1 and 2 and 2026-12-01; `rally-ai-agent-reports/overnight-2026-12-10/
landing.md`): calls 77/79 and wide 48/48 judged on the refits' spread alone,
70/71 and 38/38 with the floor; coverage with the floor 303/343.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from logging_config import configure_logging  # noqa: E402
from tracking.config import LandingConfig  # noqa: E402
from tracking.events import judge_bounce, target_region  # noqa: E402
from tracking.landing import Camera, LandingEstimate, call_landing, estimate_landing  # noqa: E402

#: Hiding modes: name -> seconds before the seen bounce from which positions are hidden.
MODES = {"cut05": 0.05, "cut30": 0.30, "cut60": 0.60}
#: The net's distance from the near baseline, metres (court frame).
NET_Y = 11.885
#: Chi-squared, 2 degrees of freedom, 95%: the 95% region's boundary.
CHI2_95 = 5.991
_SERVES = ("first_serve", "second_serve", "serve")
_MEASURED, _INTERPOLATED, _INFERRED = "measured", "interpolated", "inferred"


@dataclass(frozen=True)
class Track:
    """What the harness needs from a run's checkpoints, on the video's own clock.

    Attributes:
        ball_pts: (N,) times of measured ball positions (bridged left out).
        ball_xy: (N, 2) those positions in the image.
        hits: Every hit as {"pts", "provenance", "image_xy"}, by time.
        bounces: Every bounce as {"pts", "court_xy", "uncertainty_m"}, by time.
    """

    ball_pts: np.ndarray
    ball_xy: np.ndarray
    hits: list[dict]
    bounces: list[dict]

    @property
    def hit_pts(self) -> np.ndarray:
        """The hits' times."""
        return np.array([h["pts"] for h in self.hits], dtype=float)

    @property
    def bounce_pts(self) -> np.ndarray:
        """The bounces' times."""
        return np.array([b["pts"] for b in self.bounces], dtype=float)


def load_track(work: Path) -> Track:
    """Reads a run's chunk checkpoints into a `Track` (each event from the chunk owning it).

    Args:
        work: The run's work folder (`chunk_*.pkl`), or a folder whose only
            subfolder holds them.

    Returns:
        The track.

    Raises:
        ValueError: If no chunk checkpoint could be read.
    """
    from tracking.pipeline import CheckpointStore

    work = Path(work)
    if work.is_dir() and not list(work.glob("chunk_*.pkl")):
        inner = [p for p in work.iterdir() if p.is_dir() and list(p.glob("chunk_*.pkl"))]
        if len(inner) == 1:
            work = inner[0]
    store = CheckpointStore(work)
    hits, bounces, times, states, pixels = [], [], [], [], []
    index = 0
    while (chunk := store.load_chunk(index)) is not None:
        window = chunk.window
        for h in chunk.hits:
            if window.owns(h.pts):
                image_xy = None if h.image_xy is None else [float(v) for v in h.image_xy]
                hits.append(
                    {"pts": float(h.pts), "provenance": h.provenance.value, "image_xy": image_xy}
                )
        for b in chunk.bounces:
            if window.owns(b.pts):
                bounces.append(
                    {
                        "pts": float(b.pts),
                        "court_xy": [float(v) for v in b.court_xy],
                        "uncertainty_m": [float(v) for v in b.uncertainty_m],
                    }
                )
        times.append(np.asarray(chunk.ball.frame_pts, dtype=float))
        states.append(np.asarray(chunk.ball.state))
        pixels.append(np.asarray(chunk.ball.image_xy, dtype=float).reshape(-1, 2))
        index += 1
    if not index:
        raise ValueError(f"No readable chunk checkpoints in {work}.")
    pts = np.concatenate(times)
    order = np.argsort(pts, kind="stable")
    seen = np.concatenate(states)[order] == 1
    return Track(
        pts[order][seen],
        np.concatenate(pixels)[order][seen],
        sorted(hits, key=lambda h: h["pts"]),
        sorted(bounces, key=lambda b: b["pts"]),
    )


def camera_of(staged: Mapping) -> Camera:
    """The camera recovered from a staged match's calibration.

    Args:
        staged: The staged match (JSON).

    Returns:
        The camera.

    Raises:
        ValueError: If the staged match has no usable calibration.
    """
    calibration = (staged.get("tracking") or {}).get("calibration") or {}
    if "homography" not in calibration:
        raise ValueError("The staged match carries no court calibration.")

    class _Calibration:
        homography = np.array(calibration["homography"], dtype=float)
        image_size = tuple(calibration["image_size"])

    camera = Camera.from_calibration(_Calibration)
    if camera is None:
        raise ValueError("No camera could be recovered from the staged calibration.")
    return camera


def is_serve(shot: Mapping) -> bool:
    """Whether a staged trace shot is a serve."""
    return (shot["fields"].get("shot_type", {}).get("value") or "") in _SERVES


def select_shots(
    staged: Mapping, track: Track, max_flight: float
) -> tuple[list[tuple[dict, dict, dict, float]], int]:
    """The shots to check: near hitter, measured bounce past the net, paired in time.

    Args:
        staged: The staged match.
        track: The run's track.
        max_flight: Longest hit-to-bounce time a pairing may have, seconds.

    Returns:
        ([(trace shot, its attempt, its shot row, seen bounce time)], how
        many otherwise-eligible shots were dropped because their first
        bounce came later than `max_flight`).
    """
    tracking = staged["tracking"]
    rows = {(r["point_number"], r["shot_number"]): r for r in tracking["shots"]}
    hit_pts, bounce_pts = track.hit_pts, track.bounce_pts
    chosen, mispaired = [], 0
    for attempt in tracking["attempts"]:
        for shot in attempt["shots"]:
            fields = shot["fields"]
            if fields.get("bounce_xy", {}).get("provenance") != _MEASURED:
                continue
            if fields["hit_side"]["value"] != "near":
                continue
            row = rows.get((shot["point_number"], shot["shot_number"]))
            if row is None or row.get("bounce_y") is None or row["bounce_y"] <= NET_Y:
                continue
            start = float(shot["pts"])
            after = hit_pts[hit_pts > start + 0.05]
            end = after[0] if len(after) else start + 2.0
            candidates = bounce_pts[(bounce_pts > start + 0.1) & (bounce_pts < end)]
            if not len(candidates):
                continue
            if candidates[0] - start > max_flight:
                mispaired += 1
                continue
            chosen.append((shot, attempt, row, float(candidates[0])))
    return chosen, mispaired


def fit_inputs(shot: Mapping, track: Track, config: LandingConfig, cut_at: float) -> dict:
    """`estimate_landing`'s inputs for one shot, built as `landing.estimate_shots` builds them.

    Args:
        shot: The staged trace shot.
        track: The run's track.
        config: Landing settings.
        cut_at: Positions from this time on are hidden from the fit.

    Returns:
        Keyword arguments for `estimate_landing` (with `times`/`pixels`).
    """
    start = float(shot["pts"])
    hit_pts = track.hit_pts
    after = hit_pts[hit_pts > start + 0.05]
    end = min(start + config.max_flight_seconds, after[0] - 0.03 if len(after) else np.inf, cut_at)
    inside = (track.ball_pts > start + 0.01) & (track.ball_pts < end)
    hit = None
    if len(hit_pts):
        nearest = int(np.argmin(np.abs(hit_pts - start)))
        if abs(hit_pts[nearest] - start) < 0.002:
            hit = track.hits[nearest]
    provenance = hit["provenance"] if hit else _INFERRED
    spread = float(shot["time_uncertainty"])
    return {
        "times": track.ball_pts[inside],
        "pixels": track.ball_xy[inside],
        "hit_pts": start,
        "hitter_side": shot["fields"]["hit_side"]["value"],
        "feet": shot["fields"].get("hit_xy", {}).get("value"),
        "contact_pixel": hit["image_xy"]
        if hit and provenance in (_MEASURED, _INTERPOLATED)
        else None,
        "serve": is_serve(shot),
        "time_sd": max(spread, 0.3) if provenance == _INFERRED else spread,
        "seed": config.seed + int(round(start * 1000)) % 100_000,
    }


def _call(estimate: LandingEstimate, zone, config: LandingConfig) -> dict | None:
    """The shipped call on one estimate, or None when the fit abstained."""
    if not estimate.ok:
        return None
    return call_landing(estimate, "near", "singles", zone, config).to_dict()


def check_shot(
    camera: Camera,
    shot: Mapping,
    attempt: Mapping,
    row: Mapping,
    bounce_t: float,
    track: Track,
    config: LandingConfig,
    modes: Sequence[str],
    fit: Callable[..., LandingEstimate] = estimate_landing,
) -> list[dict]:
    """Fits one shot under each hiding mode and records everything the summary needs.

    Args:
        camera: The run's camera.
        shot: The staged trace shot.
        attempt: Its serve attempt (for a serve's zone).
        row: Its staged shot row (the seen bounce in court metres).
        bounce_t: The seen bounce's time.
        track: The run's track.
        config: Landing settings.
        modes: Hiding modes (`MODES` keys).
        fit: The estimator; tests inject one.

    Returns:
        One JSON-ready row per mode.
    """
    serve = is_serve(shot)
    zone = attempt.get("serve_zone") if serve else None
    seen = [float(row["bounce_x"]), float(row["bounce_y"])]
    nearest = int(np.argmin(np.abs(track.bounce_pts - bounce_t)))
    seen_unc = list(track.bounces[nearest]["uncertainty_m"])
    box = None if (serve and zone is None) else list(target_region("near", "singles", zone))
    seen_in = seen_call = None
    if box is not None:
        low, high, front, back = box
        seen_in = bool(low <= seen[0] <= high and front <= seen[1] <= back)
        judged = judge_bounce(seen, seen_unc, "near", "singles", zone)
        seen_call = {"value": judged.value, "margin_m": judged.margin_m, "line": judged.line}
    out = []
    for mode in modes:
        kwargs = fit_inputs(shot, track, config, bounce_t - MODES[mode])
        times, pixels, seed = kwargs.pop("times"), kwargs.pop("pixels"), kwargs.pop("seed")
        estimate = fit(camera, times, pixels, config=config, seed=seed, **kwargs)
        ok = bool(estimate.ok and estimate.court_xy is not None)
        refit_only = None
        if ok and estimate.refit_covariance is not None:
            refit_only = replace(estimate, covariance=estimate.refit_covariance)
        out.append(
            {
                "pts": float(shot["pts"]),
                "mode": mode,
                "bounce_t": bounce_t,
                "serve": serve,
                "zone": zone,
                "seen": seen,
                "seen_unc": seen_unc,
                "seen_in": seen_in,
                "seen_call": seen_call,
                "box": box,
                "ok": ok,
                "reason": estimate.reason,
                "est": list(estimate.court_xy) if ok else None,
                "cov": [list(r) for r in estimate.covariance] if ok else None,
                "refit_cov": [list(r) for r in estimate.refit_covariance]
                if refit_only is not None
                else None,
                "call": _call(estimate, zone, config) if box is not None else None,
                "call_refit_only": _call(refit_only, zone, config)
                if box is not None and refit_only is not None
                else None,
            }
        )
    return out


def covered(row: Mapping, cov) -> bool:
    """Whether the seen bounce lies inside the estimate's 95% region under `cov`."""
    d = np.subtract(row["seen"], row["est"])
    return float(d @ np.linalg.solve(np.asarray(cov, dtype=float), d)) <= CHI2_95


def _agreement(rows: Sequence[Mapping], key: str) -> dict:
    """Calls (and wide calls) whose side matches the seen bounce's, from `row[key]`."""
    calls = [r for r in rows if r.get(key) and r[key]["value"] in ("In", "Out")]
    calls = [r for r in calls if r["seen_in"] is not None]
    wide = [r for r in calls if r[key]["wide"]]

    def agree(group):
        return sum((r[key]["value"] == "In") == r["seen_in"] for r in group)

    return {
        "calls": len(calls),
        "agree": agree(calls),
        "wide": len(wide),
        "wide_agree": agree(wide),
    }


def summarise_rows(rows: Sequence[Mapping]) -> dict:
    """Coverage and call agreement over one group of rows.

    Args:
        rows: Rows from `check_shot`.

    Returns:
        {"tried", "ok", "coverage": {"with_floor", "refit_only",
        "refit_plus_seen_uncertainty"}, "with_floor": agreement,
        "refit_only": agreement}; agreement = {"calls", "agree", "wide",
        "wide_agree"}.
    """
    ok = [r for r in rows if r["ok"]]
    with_refit = [r for r in ok if r.get("refit_cov") is not None]
    return {
        "tried": len(rows),
        "ok": len(ok),
        "coverage": {
            "with_floor": sum(covered(r, r["cov"]) for r in ok),
            "refit_only": sum(covered(r, r["refit_cov"]) for r in with_refit),
            "refit_plus_seen_uncertainty": sum(
                covered(r, np.asarray(r["refit_cov"]) + np.diag(np.square(r["seen_unc"])))
                for r in with_refit
            ),
        },
        "with_floor": _agreement(ok, "call"),
        "refit_only": _agreement(ok, "call_refit_only"),
    }


def summarise(recordings: Mapping[str, Sequence[Mapping]]) -> dict:
    """Per recording and mode, per recording, and pooled over everything.

    Args:
        recordings: name -> its rows.

    Returns:
        {"<name>/<mode>": summary, "<name>": summary, "all": summary}.
    """
    out, everything = {}, []
    for name, rows in recordings.items():
        for mode in MODES:
            chosen = [r for r in rows if r["mode"] == mode]
            if chosen:
                out[f"{name}/{mode}"] = summarise_rows(chosen)
        out[name] = summarise_rows(rows)
        everything.extend(rows)
    out["all"] = summarise_rows(everything)
    return out


def _ratio(a: int, b: int) -> str:
    """`a/b`."""
    return f"{a}/{b}"


def report_lines(summary: Mapping) -> list[str]:
    """The summary as plain lines, every figure with its denominator.

    Args:
        summary: From `summarise`.

    Returns:
        One line per group.
    """
    lines = [
        "Seen bounces hidden from the fit; agreement is with the tracker's own seen bounce, "
        "a measurement, not truth.",
        "group | fits/tried | inside 95%: floor / refits only / refits + seen unc | "
        "calls agree (floor) | wide agree (floor) | calls agree (refits only) | wide (refits only)",
    ]
    for name, s in summary.items():
        ok, c, f, r = s["ok"], s["coverage"], s["with_floor"], s["refit_only"]
        lines.append(
            f"{name} | {_ratio(ok, s['tried'])} | {_ratio(c['with_floor'], ok)} / "
            f"{_ratio(c['refit_only'], ok)} / {_ratio(c['refit_plus_seen_uncertainty'], ok)} | "
            f"{_ratio(f['agree'], f['calls'])} | {_ratio(f['wide_agree'], f['wide'])} | "
            f"{_ratio(r['agree'], r['calls'])} | {_ratio(r['wide_agree'], r['wide'])}"
        )
    return lines


def run(args: argparse.Namespace, loader: Callable[[Path], Track] = load_track) -> int:
    """The `run` command: fits one recording's hidden bounces and writes the rows.

    Args:
        args: Parsed arguments.
        loader: Work folder -> `Track`; tests inject one.

    Returns:
        The exit status.
    """
    staged = json.loads(Path(args.staged).read_text(encoding="utf-8"))
    camera = camera_of(staged)
    track = loader(Path(args.work))
    config = LandingConfig()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        raise ValueError(f"Unknown mode(s) {unknown}; choose from {sorted(MODES)}.")
    shots, mispaired = select_shots(staged, track, config.max_flight_seconds)
    if args.limit is not None:
        shots = shots[: args.limit]
    began, rows = time.time(), []
    for shot, attempt, row, bounce_t in shots:
        rows.extend(
            check_shot(camera, shot, attempt, row, bounce_t, track, config, modes, estimate_landing)
        )
    Path(args.out).write_text(
        json.dumps(
            {
                "format": 1,
                "shots": len(shots),
                "mispaired": mispaired,
                "modes": modes,
                "rows": rows,
            },
            indent=0,
        ),
        encoding="utf-8",
    )
    print(
        f"{len(shots)} shot(s) x {len(modes)} mode(s) fitted in {time.time() - began:.0f}s "
        f"({mispaired} left out: first bounce more than {config.max_flight_seconds:g}s after "
        f"the hit); rows written to {args.out}"
    )
    print("\n".join(report_lines(summarise({Path(args.out).stem: rows}))))
    return 0


def summarise_command(args: argparse.Namespace) -> int:
    """The `summarise` command.

    Args:
        args: Parsed arguments.

    Returns:
        The exit status.
    """
    recordings = {}
    for value in args.rows:
        name, sep, path = value.partition("=")
        if not sep:
            name, path = Path(value).stem, value
        recordings[name] = json.loads(Path(path).read_text(encoding="utf-8"))["rows"]
    summary = summarise(recordings)
    print("\n".join(report_lines(summary)))
    if args.json is not None:
        Path(args.json).write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(f"Summary written to {args.json}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The command line.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run", help="fit one recording's hidden seen bounces")
    one.add_argument("work", type=Path, help="the run's work folder (chunk checkpoints)")
    one.add_argument("staged", type=Path, help="the staged match made from that run")
    one.add_argument("out", type=Path, help="rows JSON to write (outside the repo)")
    one.add_argument("--modes", default=",".join(MODES), help="comma-separated hiding modes")
    one.add_argument("--limit", type=int, help="fit only the first N shots")
    one.set_defaults(handler=run)
    two = commands.add_parser("summarise", help="coverage and call agreement from rows files")
    two.add_argument("rows", nargs="+", help="NAME=rows.json (or rows.json, named by its stem)")
    two.add_argument("--json", type=Path, help="also write the summary here")
    two.set_defaults(handler=summarise_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Runs the chosen command.

    Args:
        argv: Arguments; the process's own when omitted.

    Returns:
        The exit status: 0 on success, 2 on a problem the user can fix.
    """
    args = build_parser().parse_args(argv)
    configure_logging()
    try:
        return args.handler(args)
    except (ValueError, OSError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
