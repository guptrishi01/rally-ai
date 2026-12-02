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
_METADATA = {"date": "2026-12-01", "opponent": "Soak", "result": "W"}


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

        if rng.random() < 0.02:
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
        manifest = completed.get_json()["manifest"]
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
    try:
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
