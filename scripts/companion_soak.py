"""Soak test for the phone companion's verified upload path.

Drives the REAL submissions API - the Flask app built by create_app(), its
routes, SubmissionStore and the files it writes to disk - with a synthetic
"recording" of configurable size, the way a phone on flaky Wi-Fi would:
chunks out of order, chunks sent twice, uploads abandoned part-way and
resumed from the server's own missing-range list, a request cut off mid
body, a server restart in the middle, and one chunk deliberately damaged
in transit. It then asserts that:

- the damaged chunk was refused (422), not recorded, and resent;
- the assembled file on the laptop hashes to the source's SHA-256;
- the whole-file declaration verifies, /complete stages, and the staged
  copy (data/media/...) is byte-identical to the source, as recorded in
  the upload manifest.

**How it runs:** in-process, through Flask's test client - every request
goes through the real WSGI app, request parsing, auth gate and routes; only
the socket is skipped. That keeps it deterministic and free of port and
firewall issues, while still exercising every byte path on disk. A real
phone over real Wi-Fi is a separate, manual check (docs/phone-companion.md).

Usage (from the repo root):

    python scripts/companion_soak.py                 # 256 MB, a few minutes
    python scripts/companion_soak.py --size-gb 9     # the real-match size
    python scripts/companion_soak.py --size-mb 64 --seed 7 --keep

Disk: the source, the submission's copy and the staged copy exist at once,
so allow about 3x the size free in --workdir (default: a new folder in the
system temp directory, never inside the repo; deleted afterwards unless
--keep). Exit status 0 = every check passed, 1 = a check failed.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from swingvision_import.config import ImportConfig  # noqa: E402
from webapp.app import create_app  # noqa: E402
from webapp.config import WebAppConfig  # noqa: E402

_MB = 1024 * 1024
_METADATA = {"date": "2026-12-01", "opponent": "Soak", "result": "W", "recording_consent": True}


class SoakFailure(AssertionError):
    """A check the soak exists to make did not hold."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SoakFailure(message)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while piece := handle.read(8 * _MB):
            digest.update(piece)
    return digest.hexdigest()


def write_source(path: Path, size: int, seed: int) -> str:
    """Writes a deterministic pseudo-random file and returns its SHA-256.

    Random content, not zeros: a run of identical bytes would hide an
    offset bug (a chunk written one block too early looks the same).
    """
    rng = random.Random(seed)
    digest = hashlib.sha256()
    remaining = size
    with open(path, "wb") as handle:
        while remaining > 0:
            block = rng.randbytes(min(4 * _MB, remaining))
            handle.write(block)
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def build_export() -> bytes:
    """A small, valid SwingVision export so /complete can really stage."""
    from tests.webapp.conftest import _build_non_pro_workbook

    buffer = io.BytesIO()
    _build_non_pro_workbook().save(buffer)
    return buffer.getvalue()


class Phone:
    """The phone's side of the protocol, with a Flask test client as its network."""

    def __init__(self, app, token: str | None = None) -> None:
        self.client = app.test_client()
        self.token = token

    def auth(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"}

    def put(self, sid, slot, data, start, total, sha=None, *, declared_length=None):
        length = declared_length if declared_length is not None else len(data)
        headers = {**self.auth(), "Content-Range": f"bytes {start}-{start + length - 1}/{total}"}
        headers["X-Chunk-SHA256"] = sha if sha is not None else _sha(data)
        return self.client.put(f"/api/submissions/{sid}/files/{slot}", data=data, headers=headers)

    def missing(self, sid, slot) -> list[tuple[int, int]]:
        listed = self.client.get("/api/submissions", headers=self.auth()).get_json()
        [submission] = [s for s in listed if s["submission_id"] == sid]
        for entry in submission["files"]:
            if entry["slot"] == slot:
                return [tuple(span) for span in entry["missing_ranges"]]
        return []

    def declare(self, sid, slot, digest):
        return self.client.post(
            f"/api/submissions/{sid}/files/{slot}/sha256",
            json={"sha256": digest},
            headers=self.auth(),
        )


def soak(size: int, chunk: int, seed: int, workdir: Path, stage: bool) -> dict:
    """Runs the soak; returns its counters. Raises SoakFailure on a failed check."""
    rng = random.Random(seed)
    stats = {
        "size_bytes": size,
        "chunk_bytes": chunk,
        "chunks": 0,
        "sent": 0,
        "duplicates": 0,
        "out_of_order_windows": 0,
        "abandoned_and_resumed": 0,
        "cut_off_requests": 0,
        "server_restarts": 0,
        "corrupted_rejected": 0,
    }
    source = workdir / "source.mp4"
    started = time.perf_counter()
    source_sha = write_source(source, size, seed)
    stats["source_sha256"] = source_sha
    stats["write_source_s"] = round(time.perf_counter() - started, 1)

    import_config = ImportConfig(pending_dir=workdir / "pending", db_path=workdir / "rallyai.db")
    webapp_config = WebAppConfig(
        uploads_dir=workdir / "uploads",
        media_dir=workdir / "media",
        submissions_dir=workdir / "submissions",
    )
    app = create_app(import_config, webapp_config)
    laptop = app.test_client()
    code = laptop.post("/api/companion/pairing").get_json()["code"]
    phone = Phone(app)
    phone.token = phone.client.post("/api/pair", json={"code": code}).get_json()["token"]
    created = phone.client.post(
        "/api/submissions",
        json={"idempotency_key": f"soak-{seed}", "metadata": _METADATA},
        headers=phone.auth(),
    )
    sid = created.get_json()["submission_id"]

    # The export: small, sent plainly - the soak is about the recording.
    export = build_export()
    _check(phone.put(sid, "match.xlsx", export, 0, len(export)).status_code == 200, "export put")
    _check(phone.declare(sid, "match.xlsx", _sha(export)).status_code == 200, "export verify")

    slot = "match.mp4"
    windows = [(start, min(size, start + chunk) - 1) for start in range(0, size, chunk)]
    stats["chunks"] = len(windows)
    corrupt_at = rng.randrange(len(windows))
    restart_at = len(windows) // 2
    # At least one of each, whatever the dice say.
    duplicate_at = len(windows) // 4
    # Drawn from its own generator, so the rest of the run's dice are unmoved.
    cut_off_at = random.Random(seed ^ 0x5EED).randrange(len(windows))
    abandon_at = len(windows) // 3
    sent: set[int] = set()

    def read(start: int, end: int) -> bytes:
        with open(source, "rb") as handle:
            handle.seek(start)
            return handle.read(end - start + 1)

    # Shuffle within groups of 8: out of order, but still a stream.
    order: list[int] = []
    for group in range(0, len(windows), 8):
        block = list(range(group, min(group + 8, len(windows))))
        if len(block) > 1 and rng.random() < 0.5:
            rng.shuffle(block)
            stats["out_of_order_windows"] += 1
        order.extend(block)

    upload_started = time.perf_counter()
    position = 0
    while position < len(order):
        index = order[position]
        start, end = windows[index]
        data = read(start, end)

        if index == corrupt_at and stats["corrupted_rejected"] == 0:
            damaged = bytearray(data)
            damaged[rng.randrange(len(damaged))] ^= 0x5A
            response = phone.put(sid, slot, bytes(damaged), start, size, sha=_sha(data))
            _check(response.status_code == 422, f"damaged chunk answered {response.status_code}")
            _check(
                any(a <= start and end <= b for a, b in phone.missing(sid, slot)),
                "a refused chunk was recorded as received",
            )
            stats["corrupted_rejected"] += 1
            # Fall through: the phone resends the same bytes, intact.

        if rng.random() < 0.02 or index == cut_off_at:
            # The connection drops mid-body: fewer bytes than declared.
            cut = data[: max(1, len(data) // 3)]
            response = phone.put(sid, slot, cut, start, size, declared_length=len(data))
            _check(response.status_code == 400, f"cut-off chunk answered {response.status_code}")
            stats["cut_off_requests"] += 1

        response = phone.put(sid, slot, data, start, size)
        _check(response.status_code == 200, f"chunk {index} answered {response.status_code}")
        sent.add(index)
        stats["sent"] += 1

        if sent and (rng.random() < 0.03 or position == duplicate_at):
            again = rng.choice(sorted(sent))
            a, b = windows[again]
            response = phone.put(sid, slot, read(a, b), a, size)
            _check(response.get_json().get("duplicate") is True, "a resent chunk was rewritten")
            stats["duplicates"] += 1

        if position == restart_at:
            # The laptop restarts: a fresh app over the same folders.
            app = create_app(import_config, webapp_config)
            phone = Phone(app, phone.token)
            stats["server_restarts"] += 1

        position += 1
        if position < len(order) and (rng.random() < 0.01 or position == abandon_at):
            # The page is discarded: forget the plan, ask the server what is
            # missing, and carry on with exactly that - like the phone does.
            missing = phone.missing(sid, slot)
            done = {
                i
                for i, (a, b) in enumerate(windows)
                if not any(x <= b and a <= y for x, y in missing)
            }
            order = order[:position] + [i for i in order[position:] if i not in done]
            stats["abandoned_and_resumed"] += 1

    _check(phone.missing(sid, slot) == [], f"bytes still missing: {phone.missing(sid, slot)}")
    # A run that never tried an interruption has not shown it is survived.
    for counter in ("cut_off_requests", "corrupted_rejected", "duplicates"):
        _check(stats[counter] >= 1, f"the run never exercised {counter}")
    stats["upload_s"] = round(time.perf_counter() - upload_started, 1)

    assembled = webapp_config.submissions_dir / sid / slot
    _check(_file_sha(assembled) == source_sha, "assembled file differs from the source")

    verify_started = time.perf_counter()
    wrong = phone.declare(sid, slot, "0" * 64)
    _check(wrong.status_code == 422, "a wrong whole-file hash was accepted")
    declared = phone.declare(sid, slot, source_sha)
    _check(declared.status_code == 200 and declared.get_json()["verified"], "whole file verify")
    _check(declared.get_json()["chunks_rejected"] >= 1, "the damaged chunk was not counted")
    stats["verify_s"] = round(time.perf_counter() - verify_started, 1)

    if stage:
        stage_started = time.perf_counter()
        completed = phone.client.post(f"/api/submissions/{sid}/complete", headers=phone.auth())
        _check(completed.status_code == 200, f"/complete answered {completed.get_json()}")
        # The phone's answer carries no laptop paths (Submission.phone_view);
        # the laptop's inbox has the full manifest.
        inbox = phone.client.get("/api/companion").get_json()["submissions"]
        manifest = next(x for x in inbox if x["submission_id"] == sid)["manifest"]
        video = next(f for f in manifest["files"] if f["slot"] == slot)
        _check(
            video["phone_sha256"] == video["server_sha256"] == video["staged_sha256"] == source_sha,
            "manifest hashes disagree",
        )
        staged = Path(video["staged_as"])
        _check(_file_sha(staged) == source_sha, "staged copy differs from the source")
        on_disk = json.loads(Path(manifest["path"]).read_text(encoding="utf-8"))
        _check(on_disk["files"] == manifest["files"], "manifest file differs from the record")
        stats["stage_s"] = round(time.perf_counter() - stage_started, 1)
        stats["manifest"] = manifest["path"]
        stats["chunks_hashed"] = video["chunks_hashed"]
        stats["chunks_rejected"] = video["chunks_rejected"]
    return stats


class _Server:
    """The real web app behind a real HTTP socket on 127.0.0.1, in a thread.

    The same app `python webapp/app.py` runs (create_app), served by
    werkzeug's threaded server as `app.run` does - so chunks cross a real
    TCP connection, Content-Length and all.
    """

    def __init__(self, app, port: int = 0) -> None:
        import threading

        from werkzeug.serving import make_server

        self.server = make_server("127.0.0.1", port, app, threaded=True)
        self.port = self.server.server_port
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=10)


class _HttpPhone:
    """The phone's side of the protocol over real HTTP (http.client)."""

    def __init__(self, port: int, token: str | None = None) -> None:
        self.port = port
        self.token = token

    def call(self, method: str, path: str, body: bytes | None = None,
             headers: dict | None = None, json_body=None) -> tuple[int, object]:
        import http.client

        headers = dict(headers or {})
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if json_body is not None:
            body = json.dumps(json_body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300)
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            raw = response.read()
        finally:
            connection.close()
        try:
            return response.status, json.loads(raw or b"null")
        except ValueError:
            return response.status, raw.decode("utf-8", "replace")

    def slot(self, sid: str, slot: str) -> dict:
        status, listed = self.call("GET", "/api/submissions")
        _check(status == 200, f"listing answered {status}")
        [submission] = [s for s in listed if s["submission_id"] == sid]
        return next((f for f in submission["files"] if f["slot"] == slot), {})

    def put(self, sid: str, slot: str, data: bytes, start: int, total: int) -> tuple[int, object]:
        return self.call(
            "PUT",
            f"/api/submissions/{sid}/files/{slot}",
            body=data,
            headers={
                "Content-Range": f"bytes {start}-{start + len(data) - 1}/{total}",
                "X-Chunk-SHA256": _sha(data),
            },
        )

    def cut_off(self, sid: str, slot: str, data: bytes, start: int, total: int) -> None:
        """Sends a chunk's headers and a third of its body, then drops the line."""
        import socket

        head = (
            f"PUT /api/submissions/{sid}/files/{slot} HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Authorization: Bearer {self.token}\r\n"
            f"Content-Range: bytes {start}-{start + len(data) - 1}/{total}\r\n"
            f"X-Chunk-SHA256: {_sha(data)}\r\n"
            f"Content-Length: {len(data)}\r\n\r\n"
        ).encode("ascii")
        with socket.create_connection(("127.0.0.1", self.port), timeout=30) as sock:
            sock.sendall(head + data[: len(data) // 3])


def soak_practice_http(size: int, chunk: int, seed: int, workdir: Path) -> dict:
    """A wall-practice video sent as the phone sends it, over real HTTP.

    Pairs, creates a practice submission (kind "practice"), sends the
    file in order in `chunk`-byte pieces with per-chunk SHA-256, and part
    way through: one request whose connection drops mid-body, then the
    laptop's server stopped and started again (a new app over the same
    folders, a new port - as if the Wi-Fi dropped and the laptop
    restarted). The phone then asks the server where to carry on and
    finishes, declares the whole-file SHA-256, and calls /complete. Checks
    that the practice session's video on the laptop hashes to the source,
    that the manifest's phone and laptop digests agree, and that no match
    was staged.

    Returns:
        Counters and timings, including MB/s for the upload.

    Raises:
        SoakFailure: When a check fails.
    """
    import logging

    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    stats: dict[str, object] = {"size_bytes": size, "chunk_bytes": chunk}
    source = workdir / "practice-source.mov"
    started = time.perf_counter()
    source_sha = write_source(source, size, seed)
    stats["source_sha256"] = source_sha
    stats["write_source_s"] = round(time.perf_counter() - started, 1)

    import_config = ImportConfig(pending_dir=workdir / "pending", db_path=workdir / "rallyai.db")
    webapp_config = WebAppConfig(
        uploads_dir=workdir / "uploads",
        media_dir=workdir / "media",
        submissions_dir=workdir / "submissions",
    )
    server = _Server(create_app(import_config, webapp_config))
    try:
        laptop = _HttpPhone(server.port)
        status, minted = laptop.call("POST", "/api/companion/pairing")
        _check(status == 200, f"pairing code answered {status}")
        status, paired = _HttpPhone(server.port).call(
            "POST", "/api/pair", json_body={"code": minted["code"], "device_name": "soak"}
        )
        _check(status == 200, f"pair answered {status}")
        phone = _HttpPhone(server.port, paired["token"])
        status, created = phone.call(
            "POST",
            "/api/submissions",
            json_body={
                "idempotency_key": f"practice-soak-{seed}",
                "metadata": {
                    "kind": "practice", "date": "2026-12-18", "note": "soak",
                    "recording_consent": True,
                },
            },
        )
        _check(status == 201, f"create answered {status}: {created}")
        sid = created["submission_id"]
        slot = "wall-practice.mov"
        whole = hashlib.sha256()
        sent_bytes = 0
        interrupt_at = (size // chunk) * 2 // 5 * chunk  # about 40% in

        upload_started = time.perf_counter()
        offset = 0
        interrupted = False
        with open(source, "rb") as handle:
            while offset < size:
                handle.seek(offset)
                data = handle.read(min(chunk, size - offset))
                if not interrupted and offset >= interrupt_at:
                    interrupted = True
                    phone.cut_off(sid, slot, data, offset, size)
                    time.sleep(1.0)  # let the server notice the dropped line
                    held = phone.slot(sid, slot)
                    _check(held["next_offset"] == offset,
                           f"a cut-off chunk moved next_offset to {held['next_offset']}")
                    stats["cut_off_requests"] = 1
                    pause_started = time.perf_counter()
                    server.stop()
                    server = _Server(create_app(import_config, webapp_config))
                    phone = _HttpPhone(server.port, phone.token)
                    stats["server_restarts"] = 1
                    stats["restart_pause_s"] = round(time.perf_counter() - pause_started, 1)
                    # Resume from what the server says it holds, as the phone does.
                    resume_from = phone.slot(sid, slot)["next_offset"]
                    _check(resume_from == offset, f"resume offset {resume_from} != {offset}")
                    stats["resumed_at_byte"] = resume_from
                status, body = phone.put(sid, slot, data, offset, size)
                _check(status == 200, f"chunk at {offset} answered {status}: {body}")
                whole.update(data)
                sent_bytes += len(data)
                offset += len(data)
        upload_s = time.perf_counter() - upload_started
        stats["upload_s"] = round(upload_s, 1)
        stats["upload_mb_per_s"] = round(sent_bytes / _MB / upload_s, 1)
        stats["bytes_sent"] = sent_bytes
        _check(whole.hexdigest() == source_sha, "the phone's running hash differs from the source")

        verify_started = time.perf_counter()
        status, declared = phone.call(
            "POST", f"/api/submissions/{sid}/files/{slot}/sha256",
            json_body={"sha256": source_sha},
        )
        _check(status == 200 and declared["verified"], f"whole-file verify: {status} {declared}")
        stats["laptop_sha256"] = declared["server_sha256"]
        stats["verify_s"] = round(time.perf_counter() - verify_started, 1)

        complete_started = time.perf_counter()
        status, completed = phone.call("POST", f"/api/submissions/{sid}/complete")
        _check(status == 200, f"/complete answered {status}: {completed}")
        session_id = completed["practice"]["session_id"]
        stats["complete_s"] = round(time.perf_counter() - complete_started, 1)
        kept = webapp_config.media_dir / "practice" / session_id / slot
        rehash_started = time.perf_counter()
        kept_sha = _file_sha(kept)
        stats["kept_rehash_s"] = round(time.perf_counter() - rehash_started, 1)
        _check(kept_sha == source_sha, "the kept practice video differs from the source")
        stats["kept_sha256"] = kept_sha
        manifest = completed["manifest"]["files"][0]
        _check(
            manifest["phone_sha256"] == manifest["server_sha256"] == source_sha,
            "manifest digests disagree",
        )
        # The laptop's own browser, on the restarted server's port.
        status, listed = _HttpPhone(server.port).call("GET", "/api/practice")
        _check(status == 200 and listed["sessions"][0]["track"]["state"] == "ready",
               "the session is not waiting to be tracked")
        _check(not list((workdir / "pending").glob("*.json")), "a match was staged")
        stats["practice_session"] = session_id
        stats["received_how"] = listed["sessions"][0]["received_how"]
    finally:
        server.stop()
    return stats


_HTTP_KINDS = ("practice", "match-video", "match-export")


MIN_HTTP_CHUNKS = 7
"""The fewest chunks that give every --http interruption a chunk of its own."""

_INTERRUPTION_SHARES = (
    ("cut_off", 0.20), ("restart", 0.40), ("duplicate", 0.55),
    ("out_of_order", 0.65), ("quiet", 0.75),
)  # fmt: skip
_INTERRUPTION_MARKS = frozenset(
    {"cut_off_at_byte", "restart_at_byte", "duplicate_at_byte", "out_of_order_at_byte", "quiet_s"}
)


def interruption_plan(chunks: int) -> dict[str, int]:
    """Which chunk each --http interruption happens at, none sharing a chunk.

    Out of order sends the following chunk first, so it takes two; the quiet
    spell moves one later when it would land on the second of them.

    Args:
        chunks: How many chunks the recording is sent in.

    Returns:
        Interruption name to chunk index, each from 1 to chunks - 1.

    Raises:
        SoakFailure: When there are too few chunks for every interruption to
            have its own (the run would pass without exercising them).
    """
    at = {name: int(chunks * share) for name, share in _INTERRUPTION_SHARES}
    if at["quiet"] == at["out_of_order"] + 1:
        at["quiet"] += 1
    used = [*at.values(), at["out_of_order"] + 1]
    apart = len(set(used)) == len(used) and min(used) >= 1 and max(used) <= chunks - 1
    _check(
        apart,
        f"{chunks} chunk(s) cannot give each interruption its own chunk: send at least "
        f"{MIN_HTTP_CHUNKS} (a larger file or a smaller --chunk-mb).",
    )
    return at


def _http_metadata(kind: str, seed: int) -> dict:
    """The metadata a phone sends for each kind of HTTP soak."""
    if kind == "practice":
        return {
            "kind": "practice", "date": "2026-12-18", "note": f"soak {seed}",
            "recording_consent": True,
        }
    metadata = {
        "date": "2026-12-18", "opponent": f"Soak{seed}", "result": "W", "recording_consent": True
    }
    if kind == "match-video":
        # No export: the laptop registers the video for tracking (never started).
        metadata.update({"host_name": "Me", "host_starts": "near"})
    return metadata


def soak_http(kind: str, size: int, chunk: int, seed: int, workdir: Path, port: int = 0) -> dict:
    """A long recording sent as the phone sends it, over real HTTP, with
    several interruptions, then completed through the normal path.

    The phone's side follows frontend/src/mobile/uploader.ts: chunks in
    order with X-Chunk-SHA256, the server's own missing ranges as the
    record of what arrived. Interruptions, each at a fixed share of the
    file: a request cut off mid-body (20%), the laptop's server stopped and
    started again on the same port (40%), a chunk resent that already
    arrived (55%), two chunks sent out of order (65%), and the phone going
    quiet for a while (75%, as a locked phone does). Then the whole-file
    SHA-256 is declared and /complete is asked three times - twice at once
    (a phone that timed out and retried, and the laptop's Stage now) and
    once after. Checks: the laptop's digest, the kept or staged copy and
    the manifest all equal the source's SHA-256; a practice video stages
    no match; a match is staged (export) or registered for tracking
    (video only), never started.

    Args:
        kind: "practice", "match-video" or "match-export".
        size: The recording's size in bytes.
        chunk: Bytes per chunk (the phone's 8 MB).
        seed: For the generated bytes.
        workdir: Where the source and the laptop's folders go.
        port: The port to serve on (0: any free one).

    Returns:
        Counters and timings.

    Raises:
        SoakFailure: When a check fails.
    """
    import logging
    import threading

    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    stats: dict[str, object] = {"kind": kind, "size_bytes": size, "chunk_bytes": chunk}
    source = workdir / f"IMG_{seed:04d}.MOV"
    started = time.perf_counter()
    source_sha = write_source(source, size, seed)
    stats["source_sha256"] = source_sha
    stats["write_source_s"] = round(time.perf_counter() - started, 1)

    import_config = ImportConfig(pending_dir=workdir / "pending", db_path=workdir / "rallyai.db")
    webapp_config = WebAppConfig(
        uploads_dir=workdir / "uploads",
        media_dir=workdir / "media",
        submissions_dir=workdir / "submissions",
        lan=True,
    )

    class _NoLaunch:
        """Tracking must never start from a phone upload: fail loudly if it does."""

        def launch(self, *args, **kwargs):
            raise SoakFailure("a phone upload started a tracking run")

        def is_alive(self, pid):
            return False

    def serve():
        return _Server(
            create_app(
                import_config, webapp_config,
                tracking_launcher=_NoLaunch(), practice_launcher=_NoLaunch(),
            ),
            port,
        )

    server = serve()
    try:
        laptop = _HttpPhone(server.port)
        status, minted = laptop.call("POST", "/api/companion/pairing")
        _check(status == 200, f"pairing code answered {status}")
        status, paired = _HttpPhone(server.port).call(
            "POST", "/api/pair", json_body={"code": minted["code"], "device_name": "soak"}
        )
        _check(status == 200, f"pair answered {status}")
        phone = _HttpPhone(server.port, paired["token"])
        status, created = phone.call(
            "POST", "/api/submissions",
            json_body={
                "idempotency_key": f"{kind}-soak-{seed}",
                "metadata": _http_metadata(kind, seed),
            },
        )
        _check(status == 201, f"create answered {status}: {created}")
        sid = created["submission_id"]
        if kind == "match-export":
            export = build_export()
            status, body = phone.put(sid, "match.xlsx", export, 0, len(export))
            _check(status == 200, f"export chunk answered {status}: {body}")
            status, body = phone.call(
                "POST", f"/api/submissions/{sid}/files/match.xlsx/sha256",
                json_body={"sha256": _sha(export)},
            )
            _check(status == 200, f"export verify answered {status}: {body}")
        slot = source.name
        windows = [(a, min(size, a + chunk) - 1) for a in range(0, size, chunk)]
        n = len(windows)
        at = interruption_plan(n)
        stats["chunks"] = n
        stats["interruptions"] = {}

        def read(index: int) -> bytes:
            a, b = windows[index]
            with open(source, "rb") as handle:
                handle.seek(a)
                return handle.read(b - a + 1)

        def put(index: int, data: bytes | None = None) -> dict:
            data = read(index) if data is None else data
            status, body = phone.put(sid, slot, data, windows[index][0], size)
            _check(status == 200, f"chunk {index} answered {status}: {body}")
            return body

        upload_started = time.perf_counter()
        index = 0
        while index < n:
            if index == at["cut_off"]:
                phone.cut_off(sid, slot, read(index), windows[index][0], size)
                time.sleep(1.0)
                held = phone.slot(sid, slot)["next_offset"]
                _check(held == windows[index][0], f"a cut-off chunk moved next_offset to {held}")
                stats["interruptions"]["cut_off_at_byte"] = held
            if index == at["restart"]:
                paused = time.perf_counter()
                server.stop()
                server = serve()
                phone = _HttpPhone(server.port, phone.token)
                resume = phone.slot(sid, slot)["next_offset"]
                _check(resume == windows[index][0], f"resume offset {resume} after the restart")
                stats["interruptions"]["restart_at_byte"] = resume
                stats["interruptions"]["restart_s"] = round(time.perf_counter() - paused, 1)
            if index == at["out_of_order"]:
                later = put(index + 1)
                _check(later["next_offset"] == windows[index][0], "a gap was not kept as a gap")
                put(index)
                stats["interruptions"]["out_of_order_at_byte"] = windows[index][0]
                index += 2
                continue
            if index == at["quiet"]:
                time.sleep(5.0)  # a locked phone; nothing is sent
                stats["interruptions"]["quiet_s"] = 5.0
            put(index)
            if index == at["duplicate"]:
                again = put(index)
                _check(again.get("duplicate") is True, "a resent chunk was written again")
                stats["interruptions"]["duplicate_at_byte"] = windows[index][0]
            index += 1
        upload_s = time.perf_counter() - upload_started
        stats["upload_s"] = round(upload_s, 1)
        stats["upload_mb_per_s"] = round(size / _MB / upload_s, 1)
        _check(phone.slot(sid, slot)["missing_ranges"] == [], "bytes still missing")
        skipped = sorted(_INTERRUPTION_MARKS - set(stats["interruptions"]))
        _check(not skipped, f"interruptions planned but never exercised: {skipped}")

        verify_started = time.perf_counter()
        status, declared = phone.call(
            "POST", f"/api/submissions/{sid}/files/{slot}/sha256", json_body={"sha256": source_sha}
        )
        _check(status == 200 and declared["verified"], f"whole-file verify: {status} {declared}")
        stats["laptop_sha256"] = declared["server_sha256"]
        stats["verify_s"] = round(time.perf_counter() - verify_started, 1)

        answers: list = []

        def complete(caller: _HttpPhone, path: str) -> None:
            answers.append(caller.call("POST", path))

        complete_started = time.perf_counter()
        together = [
            threading.Thread(target=complete, args=(phone, f"/api/submissions/{sid}/complete")),
            threading.Thread(
                target=complete,
                args=(_HttpPhone(server.port), f"/api/companion/submissions/{sid}/stage"),
            ),
        ]
        for thread in together:
            thread.start()
        for thread in together:
            thread.join()
        stats["concurrent_complete_statuses"] = sorted(a[0] for a in answers)
        _check(all(a[0] in (200, 409) for a in answers), f"concurrent /complete: {answers}")
        status, completed = phone.call("POST", f"/api/submissions/{sid}/complete")
        _check(status == 200, f"retried /complete answered {status}: {completed}")
        stats["complete_s"] = round(time.perf_counter() - complete_started, 1)
        left = [
            f.name for f in (webapp_config.submissions_dir / sid).iterdir()
            if f.name != "submission.json"
        ]
        _check(not left, f"the submission still holds files after staging: {left}")

        manifest = next(f for f in completed["manifest"]["files"] if f["slot"] == slot)
        _check(
            manifest["phone_sha256"] == manifest["server_sha256"] == source_sha,
            "manifest digests disagree",
        )
        if kind == "practice":
            session_id = completed["practice"]["session_id"]
            kept = webapp_config.media_dir / "practice" / session_id / slot
            staged = list((workdir / "pending").glob("*.json"))
            _check(not staged, "a practice video staged a match")
            status, listed = _HttpPhone(server.port).call("GET", "/api/practice")
            _check(status == 200 and len(listed["sessions"]) == 1, "not one practice session")
            _check(listed["sessions"][0]["track"]["state"] == "ready", "not waiting for Start")
        else:
            kept = webapp_config.media_dir / Path(completed["json_filename"]).stem / slot
            if kind == "match-video":
                _check(completed["tracking"]["state"] == "ready", "not waiting for Start")
            else:
                _check((workdir / "pending" / completed["json_filename"]).exists(), "not staged")
        rehash_started = time.perf_counter()
        kept_sha = _file_sha(kept)
        stats["kept_rehash_s"] = round(time.perf_counter() - rehash_started, 1)
        _check(kept_sha == source_sha, f"the kept video {kept} differs from the source")
        stats["kept_sha256"] = kept_sha
        stats["kept_as"] = str(kept.relative_to(workdir))
    finally:
        server.stop()
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--size-mb", type=float, default=256.0, help="file size in MB (256)")
    size.add_argument("--size-gb", type=float, help="file size in GB, e.g. 9")
    parser.add_argument("--chunk-mb", type=float, default=8.0, help="chunk size (8, the phone's)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workdir", type=Path, help="where to put the files (temp by default)")
    parser.add_argument("--keep", action="store_true", help="keep the workdir afterwards")
    parser.add_argument("--no-stage", action="store_true", help="stop after verification")
    parser.add_argument(
        "--practice-http",
        action="store_true",
        help="send a wall-practice video over a real HTTP socket, interrupted and resumed",
    )
    parser.add_argument(
        "--http",
        choices=_HTTP_KINDS,
        help="send a recording over real HTTP with five interruptions, as a practice video, "
        "a match video with no export, or a match with an export; then /complete",
    )
    parser.add_argument("--port", type=int, default=0, help="port for --http (default: any)")
    args = parser.parse_args(argv)

    size_bytes = int((args.size_gb * 1024 if args.size_gb else args.size_mb) * _MB)
    chunk_bytes = int(args.chunk_mb * _MB)
    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="rally-soak-"))
    workdir.mkdir(parents=True, exist_ok=True)
    if workdir.resolve().is_relative_to(_REPO_ROOT):
        print("--workdir must be outside the repo (footage never goes in it).", file=sys.stderr)
        return 2
    print(f"Soak: {size_bytes:,} bytes in {chunk_bytes:,}-byte chunks, seed {args.seed}")
    print(f"Working in {workdir}")
    free = shutil.disk_usage(workdir).free
    if free < 3 * size_bytes:
        print(f"Not enough disk: {free:,} bytes free, need 3x the size.", file=sys.stderr)
        return 2
    try:
        if args.http:
            stats = soak_http(args.http, size_bytes, chunk_bytes, args.seed, workdir, args.port)
        elif args.practice_http:
            stats = soak_practice_http(size_bytes, chunk_bytes, args.seed, workdir)
        else:
            stats = soak(size_bytes, chunk_bytes, args.seed, workdir, stage=not args.no_stage)
    except SoakFailure as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    finally:
        if not args.keep:
            shutil.rmtree(workdir, ignore_errors=True)
    for key, value in stats.items():
        print(f"  {key}: {value}")
    print("PASSED: stored and staged bytes are identical to the source (SHA-256).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
