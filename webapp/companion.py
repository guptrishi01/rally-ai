"""The laptop's half of the phone companion, and the page the phone opens.

Phase 1 (webapp/pairing.py, webapp/submissions.py, the /api/pair and
/api/submissions routes) gave a phone a way to hand a match over HTTP once
it held a device token. Nothing put a token in a phone's hands, and
nothing on the laptop showed what had arrived. This module is that front
half:

- **/api/companion/...** - laptop-only routes behind the Overview panel:
  mint a pairing code and the QR code that carries it, list paired devices
  and incoming submissions, stage a submission whose files are complete,
  and revoke a device or drop a submission.
- **/mobile** - the phone's page (built from frontend/mobile/ into
  frontend/dist/mobile/), which a scanned QR code opens.

**Two different trust rules, on purpose.** /api/submissions* is for the
phone, so it takes a device token. /api/companion/* is for the person at
the laptop, so it answers only requests from the laptop itself (loopback):
a paired phone holds a token, but must not be able to mint more codes,
list or revoke other devices, or stage on the laptop's behalf. Loopback is
the right test because the laptop's own browser always reaches the server
on 127.0.0.1, while with `--lan` everything else arrives from a LAN
address.

**What must stay reachable before pairing** is exactly is_public_path():
the pairing exchange itself and the phone page with its own assets. The
page holds no personal data - everything it shows comes from token-gated
API calls - so serving it to an unpaired device costs nothing, while
refusing it would make pairing impossible. An app-wide "LAN requests need
a token" gate should exempt precisely these paths and nothing more.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import socket
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

from flask import Blueprint, Flask, jsonify, request, send_from_directory

from .config import WebAppConfig
from .pairing import PairingStore
from .qr import encode, svg_path
from .submissions import STATE_STAGED, Submission, SubmissionStore

logger = logging.getLogger(__name__)

# The laptop itself. "::ffff:127.0.0.1" is IPv4 loopback seen through a
# dual-stack socket. A missing address is deliberately *not* trusted here.
_LOOPBACK = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})
MOBILE_PREFIX = "/mobile"
PAIR_PATH = "/api/pair"


def is_public_path(path: str) -> bool:
    """Whether a request path must be reachable by a phone not yet paired.

    Args:
        path: The request's path (request.path).

    Returns:
        True for the pairing exchange and the phone page with its assets;
        False for everything else, which stays behind a token or loopback.
    """
    if ".." in path:
        return False
    if path == PAIR_PATH:
        return True
    return path == MOBILE_PREFIX or path.startswith(f"{MOBILE_PREFIX}/")


def is_loopback(remote_addr: str | None) -> bool:
    """Whether a request came from the laptop running the server.

    Args:
        remote_addr: request.remote_addr.

    Returns:
        True only for a loopback address.
    """
    return remote_addr in _LOOPBACK


_HOME_WIFI_PREFIX = "192.168."


def rank_addresses(addresses: list[str]) -> list[str]:
    """Puts a home Wi-Fi (192.168.x.x) address first, when there is one.

    The default route is usually the Wi-Fi, but not always: on this
    laptop a VPN's 10.x address took the default route, ahead of the real
    Wi-Fi 192.168.x address and a WSL/Hyper-V virtual adapter's 172.16-31
    address, so the QR code pointed the phone somewhere it could not
    reach. Home routers almost always hand out 192.168.x addresses, so
    those move to the front, keeping their own order; the rest follow in
    the order given. With no 192.168.x address the order is unchanged -
    a network that uses 10.x or 172.x for its Wi-Fi is left to the
    default route, which is then the better guess.

    Args:
        addresses: Candidate addresses, best guess first.

    Returns:
        The same addresses, 192.168.x.x ones first, otherwise in order.
    """
    home = [address for address in addresses if address.startswith(_HOME_WIFI_PREFIX)]
    rest = [address for address in addresses if not address.startswith(_HOME_WIFI_PREFIX)]
    return home + rest


def lan_addresses() -> list[str]:
    """This computer's IPv4 addresses that a phone on the same Wi-Fi could use.

    The interface carrying the default route is the first guess - found by
    "connecting" a UDP socket, which sends nothing. Windows also lists
    virtual adapters (WSL, Hyper-V, VPNs), so the rest follow as
    alternatives rather than being dropped, and a home Wi-Fi (192.168.x.x)
    address is then moved to the front (`rank_addresses`), since a VPN can
    hold the default route instead of the Wi-Fi.

    Returns:
        Unique addresses, best guess first; loopback and link-local ones
        (which no phone can reach) are left out. Empty if none is found.
    """
    found: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))
            found.append(probe.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.append(str(info[4][0]))
    except OSError:
        pass
    usable = []
    for address in found:
        if address.startswith(("127.", "169.254.", "0.")) or address in usable:
            continue
        usable.append(address)
    return rank_addresses(usable)


def pairing_url(address: str, port: int | None, code: str) -> str:
    """The URL a pairing QR code holds.

    The code rides in the fragment (after "#"), which a browser never
    sends to any server: it stays out of request logs and Referer headers,
    and the phone page reads it locally before trading it for a token.

    Args:
        address: The laptop's LAN address.
        port: The server's port; omitted from the URL when it is 80.
        code: The one-time pairing code.

    Returns:
        e.g. "http://192.168.1.23:5000/mobile#code=48210937".
    """
    host = address if port in (None, 80) else f"{address}:{port}"
    return f"http://{host}{MOBILE_PREFIX}#code={code}"


def device_id(token: str) -> str:
    """A stable, non-secret handle for a paired device.

    The laptop page lists devices and revokes them by this, so a device
    token - the long-lived secret - never has to be sent to a browser.

    Args:
        token: The device's token.

    Returns:
        The first 16 hex characters of the token's SHA-256.
    """
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]


def submission_view(submission: Submission) -> dict[str, object]:
    """A submission as the laptop's inbox shows it.

    Args:
        submission: The stored submission.

    Returns:
        Its API view, plus the totals the progress bar needs, how many
        files are verified (byte-identical to the phone's, by SHA-256),
        and whether it is ready to stage: every file complete with its
        SHA-256 declared, at least one export - or, with no export, exactly
        one video and the tracker's answers, which "staging" registers for
        tracking on the laptop (`track_video` says which) - and not yet
        staged.
        Staging itself verifies any declared file not yet checked. Also
        ``upload_notes``: the notes staging wrote about the upload (for
        example that the export is byte for byte one already staged),
        lifted out of ``staged_summary`` so the laptop, where the match is
        finalized, shows them and not only the phone. Empty until staged.
    """
    view = submission.to_dict()
    total = sum(slot.total_bytes for slot in submission.slots.values())
    received = sum(slot.received_bytes for slot in submission.slots.values())
    view["bytes_total"] = total
    view["bytes_received"] = received
    view["files_verified"] = sum(1 for slot in submission.slots.values() if slot.verified)
    notes = (submission.staged_summary or {}).get("upload_notes")
    view["upload_notes"] = [str(note) for note in notes] if isinstance(notes, list) else []
    # No export: one video with the tracker's answers (the player's name and
    # starting end) is registered for tracking on the laptop instead.
    trackable = (
        not submission.export_slots
        and len(submission.video_slots) == 1
        and bool(submission.metadata.get("host_name"))
        and bool(submission.metadata.get("host_starts"))
    )
    # A wall-practice video (kind "practice"): kept as a practice session on
    # the laptop, never staged as a match (webapp/practice_api.py).
    practice = submission.metadata.get("kind") == "practice"
    if practice:
        trackable = not submission.export_slots and len(submission.video_slots) == 1
    view["ready"] = (
        submission.state != STATE_STAGED
        and bool(submission.slots)
        and not submission.incomplete_slots
        and not submission.undeclared_slots
        and (bool(submission.export_slots) or trackable)
    )
    # A practice video is kept, not sent to tracking as a match.
    view["track_video"] = (
        not practice and not submission.export_slots and bool(submission.video_slots)
    )
    view["practice"] = practice
    view["practice_session"] = (submission.staged_summary or {}).get("practice_session")
    return view


def laptop_only(view: Callable) -> Callable:
    """Restricts a route to requests from the laptop itself.

    Args:
        view: The route function.

    Returns:
        The wrapped route, answering 403 to any non-loopback request.
    """

    @functools.wraps(view)
    def wrapper(*args, **kwargs):
        if not is_loopback(request.remote_addr):
            return (
                jsonify({"error": "Only the computer running Rally AI can do this."}),
                403,
            )
        return view(*args, **kwargs)

    return wrapper


def register_companion_routes(
    api: Blueprint,
    *,
    pairings: PairingStore,
    submissions: SubmissionStore,
    complete: Callable[[str], object],
    webapp_config: WebAppConfig,
    is_staging: Callable[[str], bool] = lambda submission_id: False,
    refuse_while_staging: Callable[[], object] | None = None,
) -> None:
    """Adds the laptop-side companion routes to the /api blueprint.

    Args:
        api: The /api blueprint.
        pairings: The same pairing store /api/pair redeems against.
        submissions: The same submission store /api/submissions writes.
        complete: Stages one submission - the very function behind
            POST /api/submissions/<id>/complete, so the laptop's "Stage"
            button and the phone's own completion are one code path.
        webapp_config: For whether `--lan` is on.
        is_staging: Whether /complete is staging a submission right now;
            *Drop* refuses one that is (its files are being read).
        refuse_while_staging: The answer *Drop* gives then - the same one
            the phone's own routes give.
    """

    @api.post("/companion/pairing")
    @laptop_only
    def companion_pairing():
        """Mints a pairing code and the QR code(s) that carry it."""
        code = pairings.new_code()
        expires_at = datetime.now(timezone.utc) + timedelta(seconds=pairings.code_ttl_seconds)
        port = urlsplit(request.host_url).port
        links = []
        for address in lan_addresses():
            url = pairing_url(address, port, code)
            links.append({"address": address, "url": url, "qr": svg_path(encode(url))})
        return jsonify(
            {
                "code": code,
                "expires_at": expires_at.isoformat(),
                "ttl_seconds": pairings.code_ttl_seconds,
                "lan_enabled": webapp_config.lan,
                "links": links,
            }
        )

    @api.get("/companion")
    @laptop_only
    def companion_inbox():
        """Paired devices and incoming submissions, newest submission first."""
        return jsonify(
            {
                "lan_enabled": webapp_config.lan,
                "devices": [
                    {"id": device_id(d.token), "name": d.name, "paired_at": d.paired_at}
                    for d in pairings.devices()
                ],
                "submissions": [
                    submission_view(s) for s in reversed(submissions.list())
                ],
            }
        )

    @api.delete("/companion/devices/<handle>")
    @laptop_only
    def companion_revoke(handle: str):
        """Unpairs one device, by the handle the inbox listed."""
        for device in pairings.devices():
            if device_id(device.token) == handle and pairings.revoke(device.token):
                return jsonify({"revoked": handle})
        return jsonify({"error": "No paired device has that id."}), 404

    @api.post("/companion/submissions/<submission_id>/stage")
    @laptop_only
    def companion_stage(submission_id: str):
        """Stages a submission whose files have all arrived."""
        return complete(submission_id)

    @api.delete("/companion/submissions/<submission_id>")
    @laptop_only
    def companion_drop(submission_id: str):
        """Abandons a submission, chunks and all (a staged match is kept)."""
        if is_staging(submission_id) and refuse_while_staging is not None:
            return refuse_while_staging()
        if not submissions.delete(submission_id):
            return jsonify({"error": "Unknown submission."}), 404
        pairings.forget_submission(submission_id)
        return jsonify({"deleted": submission_id})


def register_mobile_route(app: Flask, dist_dir: Path) -> None:
    """Serves the phone page at /mobile.

    Its hashed assets under /mobile/assets/ are already served by the
    app's static folder (frontend/dist/); only the page itself needs a
    route, because "/mobile" is a directory, not a file.

    Args:
        app: The Flask app.
        dist_dir: The built frontend (frontend/dist/).
    """
    mobile_dir = dist_dir / "mobile"

    @app.get(MOBILE_PREFIX)
    @app.get(f"{MOBILE_PREFIX}/")
    def mobile_page():
        if not (mobile_dir / "index.html").is_file():
            return (
                "The phone page hasn't been built. On the laptop: cd frontend && npm run build",
                404,
            )
        response = send_from_directory(mobile_dir, "index.html")
        # Never cached: a phone holding last week's page against this
        # week's API is a confusing failure, and the page is tiny.
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response
