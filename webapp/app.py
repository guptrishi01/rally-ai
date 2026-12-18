"""Flask entry point: the Rally AI dashboard (frontend/) + standalone reports.

Two responsibilities, kept deliberately separate:

- The built React SPA (frontend/dist/, see api.py's JSON routes under
  /api) is the interactive Overview/Journal/Statistics/Film Review
  dashboard - it's served as static files from "/".
- /report/<match_id> is unchanged from before the SPA existed: a
  self-contained, standalone HTML report (reports.render.render_match_report),
  reused as-is rather than folded into the SPA, since it's meant to be
  viewable on its own (downloaded, opened without a server running).
  Viewing it never spends API money - it only reads whatever AI coaching
  report is already cached on disk, never constructs a client.

Binds 127.0.0.1 unless `--lan` is passed, which is the phone companion's
one opt-in loosening of that stance (see webapp/pairing.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from flask import Flask, jsonify, request, send_from_directory  # noqa: E402
from werkzeug.exceptions import ClientDisconnected, RequestEntityTooLarge  # noqa: E402

from ai.config import AICoachConfig  # noqa: E402
from ai.records import CoachingReport  # noqa: E402
from logging_config import configure_logging  # noqa: E402
from reports.render import render_match_report  # noqa: E402
from stats.queries import match_stats  # noqa: E402
from swingvision_import.config import ImportConfig  # noqa: E402
from swingvision_import.db import get_connection  # noqa: E402
from swingvision_import.pipeline import SwingVisionImportPipeline  # noqa: E402
from webapp import companion  # noqa: E402
from webapp.api import create_api_blueprint, register_media_route  # noqa: E402
from webapp.benchmark_api import create_benchmark_blueprint  # noqa: E402
from webapp.config import WebAppConfig  # noqa: E402
from webapp.pairing import PairingStore  # noqa: E402
from webapp.setup_check import create_setup_check_blueprint  # noqa: E402
from webapp.tracking_jobs import Launcher  # noqa: E402

_FRONTEND_DIST = _REPO_ROOT / "frontend" / "dist"
_LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost", None})


def _load_cached_coaching_report(match_id: int) -> CoachingReport | None:
    """Best-effort loads a match's AI coaching report from disk, if cached.

    Never constructs a client or calls the API - viewing a report must
    never spend real money. Degrades to None on a missing or unreadable
    file, same as every other optional-enrichment lookup in this codebase.

    Args:
        match_id: The match to look up a cached report for.

    Returns:
        The cached CoachingReport, or None if there isn't one.
    """
    report_path = AICoachConfig().reports_dir / f"{match_id}.json"
    if not report_path.exists():
        return None
    try:
        return CoachingReport.from_dict(json.loads(report_path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return None


def create_app(
    import_config: ImportConfig | None = None,
    webapp_config: WebAppConfig | None = None,
    tracking_launcher: Launcher | None = None,
    benchmark_config=None,
    frame_reader=None,
    view_builder=None,
    practice_launcher=None,
) -> Flask:
    """Builds the Flask app.

    Args:
        import_config: SwingVision import pipeline settings. Defaults to
            ImportConfig() if not given.
        webapp_config: Upload/media directory settings. Defaults to
            WebAppConfig() if not given.
        tracking_launcher: Starts video-tracking processes; the real
            subprocess launcher when omitted. Tests inject a fake.
        benchmark_config: `tracking.benchmark.BenchmarkConfig` for the
            labelling tool; label files go outside the repo by default.
        frame_reader: Decodes video frames for the labelling tool and the
            correction UI; tests inject one so no video is read.
        view_builder: record -> `tracking.benchmark.TrackerView`; tests
            inject one so no checkpoints are read.
        practice_launcher: Starts wall-practice tracking and rendering
            processes; the real detached launcher when omitted. Tests
            inject a fake.

    Returns:
        A configured, ready-to-run Flask app.
    """
    configure_logging()
    app = Flask(__name__, static_folder=str(_FRONTEND_DIST), static_url_path="")

    import_config = import_config or ImportConfig()
    webapp_config = webapp_config or WebAppConfig()
    app.config["MAX_CONTENT_LENGTH"] = webapp_config.max_content_length
    pipeline = SwingVisionImportPipeline(import_config)

    @app.errorhandler(RequestEntityTooLarge)
    def upload_too_large(_error):
        """Answers an over-cap upload in JSON, like every other /api error.

        Flask's default 413 is an HTML page, which the frontend's fetch
        wrapper can't read an error message out of - the user just saw the
        raw status line ("REQUEST ENTITY TOO LARGE") with no clue which
        file was the problem or what to do about it.
        """
        limit_gb = webapp_config.max_content_length / (1024**3)
        return (
            jsonify(
                {
                    "error": (
                        f"That upload is over the {limit_gb:.0f} GB limit for a single "
                        "request. Match footage is almost always what pushes it over - "
                        "try one match at a time, or set RALLYAI_MAX_UPLOAD_MB and "
                        "restart the server."
                    )
                }
            ),
            413,
        )

    pairings = PairingStore(
        webapp_config.pairing_path, code_ttl_seconds=webapp_config.pairing_code_ttl_seconds
    )

    @app.after_request
    def read_a_phone_chunk_before_answering(response):
        """Reads the rest of a phone's chunk before any answer goes back.

        A chunk refused before its body was read (unpaired, over the cap,
        not enough disk, a staged submission) used to be answered with the
        body still arriving; the server then closed the connection with it
        unread, and over Wi-Fi the phone got "connection aborted" instead of
        the answer (measured on a real socket with the body a second behind
        the headers). The phone reads that as the network dropping and
        waits for ever, so the person never saw why. Only a body within the
        chunk cap is read; anything larger is not a phone's chunk and the
        connection is simply closed.
        """
        if request.method == "PUT" and request.path.startswith("/api/submissions/"):
            length = request.content_length or 0
            if 0 < length <= webapp_config.max_chunk_bytes:
                try:
                    while request.stream.read(1024 * 1024):
                        pass
                except (OSError, ClientDisconnected):
                    # The phone went away mid-body: nothing left to read, and
                    # nobody to answer.
                    pass
        return response

    @app.before_request
    def only_the_laptop_or_a_paired_device():
        """Refuses any request from another machine without a paired token.

        Bound to loopback (the default) nothing else can reach the server.
        With --lan the whole home network can, and every route here - the
        staged matches, the footage, the review - is personal: a request
        not from this machine needs a paired device's token, on every
        route, not only /api/submissions. Pairing itself is the exception,
        since it is how a device gets a token.
        """
        if request.remote_addr in _LOOPBACK or companion.is_public_path(request.path):
            return None
        header = request.headers.get("Authorization", "")
        scheme, _, token = header.partition(" ")
        if scheme.lower() == "bearer" and pairings.is_paired(token.strip()):
            return None
        return jsonify({"error": "This device isn't paired. Pair it with a code first."}), 401

    app.register_blueprint(
        create_api_blueprint(
            pipeline, import_config, webapp_config, tracking_launcher, practice_launcher
        ),
        url_prefix="/api",
    )
    from tracking.benchmark import BenchmarkConfig

    def resolve_pending(json_filename: str) -> Path | None:
        """A pending file name inside the pending folder, or None (no traversal)."""
        pending_dir = import_config.pending_dir.resolve()
        json_path = (pending_dir / json_filename).resolve()
        if pending_dir not in json_path.parents or not json_path.exists():
            return None
        return json_path

    app.register_blueprint(
        create_benchmark_blueprint(
            pipeline,
            resolve_pending,
            benchmark_config or BenchmarkConfig(),
            frame_reader=frame_reader,
            view_builder=view_builder,
        ),
        url_prefix="/api",
    )
    app.register_blueprint(create_setup_check_blueprint(), url_prefix="/api")
    register_media_route(app, webapp_config.media_dir)
    companion.register_mobile_route(app, _FRONTEND_DIST)

    @app.get("/report/<int:match_id>")
    def view_report(match_id: int):
        connection = get_connection(import_config.db_path, import_config.schema_path)
        try:
            try:
                stats = match_stats(connection, match_id)
            except ValueError:
                return "Match not found.", 404
        finally:
            connection.close()
        coaching_report = _load_cached_coaching_report(match_id)
        return render_match_report(stats, coaching_report)

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    return app


def build_arg_parser() -> argparse.ArgumentParser:
    """The dashboard's command line.

    Returns:
        The parser: `--lan`; `--data-dir` for keeping the database,
        staged matches, uploads, footage, phone submissions and pairing
        in one folder (the AI coach's cached reports and journal replies
        still go to `ai/reports/` and `ai/journal_feedback/` in the
        repository, and label files move only with `--labels-dir`); and
        `--pending-dir` / `--labels-dir` for pointing staged matches and
        the labelling tool's label files somewhere else on their own.
    """
    parser = argparse.ArgumentParser(description="Run the Rally AI dashboard.")
    parser.add_argument(
        "--lan",
        action="store_true",
        help=(
            "Bind every interface so a phone on the same Wi-Fi can reach it. "
            "Off by default; /api/submissions always requires a paired token."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help=(
            "Keep the database, staged matches, uploads, footage, phone submissions "
            "and pairing state together in this folder instead of the repo's data "
            "folders. --pending-dir, if also given, still decides where staged "
            "matches go."
        ),
    )
    parser.add_argument(
        "--pending-dir",
        type=Path,
        help="Read and write staged matches here instead of the repo's pending folder.",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        help="Keep the labelling tool's label files here (default: %%LOCALAPPDATA%%).",
    )
    return parser


def resolve_host(argv: list[str] | None = None) -> str:
    """Decides which interface to bind, from the command line.

    The default is unchanged and deliberately unchanged: 127.0.0.1, a
    local single-user tool. `--lan` is the one opt-in that exposes it to
    the home network, which the phone companion needs - and which is why
    every /api/submissions route requires a paired device token.

    Args:
        argv: Arguments to parse; defaults to the real command line.

    Returns:
        The host to bind, "127.0.0.1" or "0.0.0.0".
    """
    return "0.0.0.0" if build_arg_parser().parse_args(argv).lan else "127.0.0.1"  # noqa: S104


def configs_from_args(argv: list[str] | None = None) -> dict:
    """The `create_app` settings the command line asks for.

    The web app's own settings (`WebAppConfig`) come from
    `webapp_config_from_args`, since they also carry `--lan`.

    Args:
        argv: Arguments to parse; defaults to the real command line.

    Returns:
        `{"import_config": ..., "benchmark_config": ...}`, each None when
        its folder was not given (so `create_app` uses its default). With
        `--data-dir`, the import config keeps its database and staged
        matches in that folder (`--pending-dir` still wins for the latter).
    """
    from tracking.benchmark import BenchmarkConfig

    args = build_arg_parser().parse_args(argv)
    import_fields: dict[str, Path] = {}
    if args.data_dir:
        import_fields["db_path"] = args.data_dir / "rallyai.db"
        import_fields["pending_dir"] = args.data_dir / "pending"
    if args.pending_dir:
        import_fields["pending_dir"] = args.pending_dir
    return {
        "import_config": ImportConfig(**import_fields) if import_fields else None,
        "benchmark_config": (
            BenchmarkConfig(labels_dir=args.labels_dir) if args.labels_dir else None
        ),
    }


def webapp_config_from_args(argv: list[str] | None = None) -> WebAppConfig:
    """The web app's settings the command line asks for.

    Args:
        argv: Arguments to parse; defaults to the real command line.

    Returns:
        A `WebAppConfig` whose `lan` says whether `--lan` was given. With
        `--data-dir`, uploads, footage and phone submissions (and so the
        pairing file, which lives with the submissions) are kept in that
        folder; without it the repo's default folders are used, as before.
    """
    args = build_arg_parser().parse_args(argv)
    if not args.data_dir:
        return WebAppConfig(lan=args.lan)
    return WebAppConfig(
        uploads_dir=args.data_dir / "uploads",
        media_dir=args.data_dir / "media",
        submissions_dir=args.data_dir / "submissions",
        lan=args.lan,
    )


DEFAULT_PORT = 5000
"""The port the dashboard binds (Flask's own default, stated so the
address printed at start-up is the one actually served)."""


def lan_banner(code: str, ttl_seconds: int, addresses: list[str], port: int) -> list[str]:
    """The lines `--lan` prints at start-up: the pairing code and where to use it.

    Werkzeug's own banner lists every address the server answers on, and on
    this laptop it named a VPN's 10.x address while the phone could only
    reach the Wi-Fi's 192.168.x one - so a person going by the terminal
    would type an address the phone cannot reach, with a code that expires
    in minutes. These lines name the addresses in the same order the
    Overview panel does (`companion.lan_addresses`, Wi-Fi first), each with
    the code already in its link.

    Args:
        code: The one-time pairing code.
        ttl_seconds: How long the code stays valid.
        addresses: This computer's LAN addresses, best guess first.
        port: The port the server is bound to.

    Returns:
        The lines to print, in order.
    """
    lines = [f"Pairing code (valid {ttl_seconds}s): {code}"]
    if not addresses:
        lines.append(
            "No network address was found for the phone to use. Check the laptop is "
            "on Wi-Fi, then use Pair a phone on the Overview tab."
        )
        return lines
    lines.append(
        "On the phone, open this address (it carries the code). Use it rather than "
        "any address in the server banner below, which may name a VPN the phone "
        "cannot reach:"
    )
    lines.append(f"  {companion.pairing_url(addresses[0], port, code)}")
    if len(addresses) > 1:
        lines.append("If the phone can't connect, try the next one:")
        lines.extend(f"  {companion.pairing_url(a, port, code)}" for a in addresses[1:])
    return lines


if __name__ == "__main__":
    host = resolve_host()
    webapp_config = webapp_config_from_args()
    if host != "127.0.0.1":
        # Printed, not logged: it is a one-time secret for the person
        # sitting at the laptop, and it belongs on their screen rather
        # than in a log file that outlives it. Same pairing file as the
        # app below, so a code minted here is one the app will accept.
        store = PairingStore(
            webapp_config.pairing_path,
            code_ttl_seconds=webapp_config.pairing_code_ttl_seconds,
        )
        for line in lan_banner(
            store.new_code(), store.code_ttl_seconds, companion.lan_addresses(), DEFAULT_PORT
        ):
            print(line)
    # The interactive debugger runs code for whoever triggers it: never on
    # an interface other machines can reach.
    create_app(webapp_config=webapp_config, **configs_from_args()).run(
        debug=host == "127.0.0.1", host=host, port=DEFAULT_PORT
    )
