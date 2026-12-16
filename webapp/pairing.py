"""Pairing codes and device tokens for the phone companion.

The phone has to reach the laptop over the LAN, which is a real loosening
of this app's "localhost only" stance (see webapp/app.py's --lan flag), so
every /api/submissions* call carries a token and nothing mints one without
a code typed or scanned off the laptop first.

Two kinds of secret, with deliberately different lifetimes:

- a **pairing code**, short-lived and single-use, shown on the laptop;
- a **device token**, long-lived, held by one phone, revocable by deleting
  it on the laptop.

State lives in one JSON file on disk, not in memory. A token the user
paired last week has to keep working after a restart - unlike
webapp/jobs.py, whose in-memory state describes a run that a restart
genuinely ends.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import math
import secrets
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Callable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

# 8 digits, not 6: the code is normally scanned out of a QR rather than
# typed, so length costs almost nothing, while on a shared Wi-Fi the only
# thing standing between an attacker and a device token is guessing a live
# code inside its lifetime. Each guess hits with probability
# (live codes) / 10^8. Measured on 2026-12-09 (threaded dev server, loopback,
# load from a separate process): about 50 wrong guesses a second from one
# connection at a time and 110-130 a second with 8-32 in parallel - about
# 36,000 guesses in a 300 s code's life, a 1-in-2,800 chance per live code
# with no limit. PairingLimits below caps that at 20 guesses per minted
# code: about 1 in 5,000,000 (docs/phone-companion.md, "Guessing a
# pairing code").
_CODE_DIGITS = 8
_TOKEN_BYTES = 32

# Windows refuses to replace or open a file another handle is replacing or
# reading (PermissionError, WinError 5/32). Reads and writes in this process
# already take the store's lock; these retries cover another process (or an
# antivirus scanner) holding the file for a moment.
_BUSY_ATTEMPTS = 20
_BUSY_WAIT_SECONDS = 0.01

# How many revoked devices' owner ids are remembered, newest kept, so a
# phone unpaired on the laptop mid-upload can pair again and carry on with
# its own uploads (redeem's `replaces`). Each entry is a token digest and an
# owner id; a handful covers every realistic use.
_REVOKED_KEPT = 50

# One lock per state file, shared by every store over it: the app-wide gate
# (webapp/app.py) and the API blueprint (webapp/api.py) each build their own
# PairingStore over the same pairing.json, and a lock per instance would let
# the gate read while the API replaces the file.
_FILE_LOCKS: dict[str, Lock] = {}
_FILE_LOCKS_GUARD = Lock()


def _lock_for(path: Path) -> Lock:
    """Returns the lock every store over this file shares.

    Args:
        path: The state file.

    Returns:
        The same Lock for every spelling of the same file.
    """
    key = str(path.resolve()).lower()
    with _FILE_LOCKS_GUARD:
        return _FILE_LOCKS.setdefault(key, Lock())


def _same_token(given: object, stored: str) -> bool:
    """Compares a token a request sent with a stored one, in constant time.

    secrets.compare_digest refuses a str holding non-ASCII characters (it
    raises TypeError), and a request can send anything, so both sides are
    compared as UTF-8 bytes; a value that is not a string never matches.

    Args:
        given: The value the request sent (header or body field).
        stored: A paired device's token.

    Returns:
        True only if given is a string equal to stored.
    """
    if not isinstance(given, str) or not given:
        return False
    return secrets.compare_digest(
        given.encode("utf-8", "surrogatepass"), stored.encode("utf-8", "surrogatepass")
    )


def _retry_busy(action: Callable[[], T]) -> T:
    """Runs a file action, retrying briefly while Windows reports it busy.

    Args:
        action: The read or replace to attempt.

    Returns:
        Whatever action returns.

    Raises:
        PermissionError: If the file is still busy after every attempt.
    """
    for _ in range(_BUSY_ATTEMPTS - 1):
        try:
            return action()
        except PermissionError:
            time.sleep(_BUSY_WAIT_SECONDS)
    return action()


def _now() -> datetime:
    """Returns the current UTC time.

    Returns:
        An aware datetime, so stored expiry timestamps round-trip through
        ISO text without losing their offset.
    """
    return datetime.now(timezone.utc)


# The limiter's clock: monotonic, so a change to the laptop's wall clock
# can neither lift a lockout early nor stretch one. Tests replace it.
_monotonic = time.monotonic


@dataclass(frozen=True)
class PairingLimits:
    """How many wrong pairing codes POST /api/pair answers before refusing.

    Counted over a rolling window, never shorter than a code's lifetime, so
    one live code can be guessed at most global_failures times however long
    it lives. Requests from the laptop itself are never counted or limited.

    Attributes:
        per_address_failures: Wrong codes one address (an IPv6 /64 counts
            as one address) may send in the window before it is refused.
            Far more than a person mistyping needs; far fewer than the
            global budget, so one device can never lock everyone out.
        global_failures: Wrong codes from all addresses together in the
            window before every address is refused. Bounds a device that
            changes its address. Minting a new code on the laptop lifts
            this lockout (but not an address's own), so it can never keep
            the owner from pairing.
        window_seconds: The rolling window, in seconds; the store uses the
            longer of this and its code lifetime.
    """

    per_address_failures: int = 5
    global_failures: int = 20
    window_seconds: int = 300


class PairingLocked(Exception):
    """POST /api/pair is refusing guesses from this address for now.

    Attributes:
        retry_after_seconds: Whole seconds until a guess is answered again
            (at least 1).
        everyone: True when the network-wide budget is spent (minting a new
            code on the laptop lifts it), False when only this address is.
    """

    def __init__(self, retry_after_seconds: int, everyone: bool) -> None:
        super().__init__(f"pairing locked for {retry_after_seconds}s")
        self.retry_after_seconds = retry_after_seconds
        self.everyone = everyone


def _address_key(address: str) -> str:
    """The key failures are counted under for one remote address.

    A phone can hold many IPv6 addresses in its network's /64 (privacy
    addresses rotate), so all of them count as one. IPv4 (and an IPv4 seen
    through a dual-stack socket) counts as itself.

    Args:
        address: request.remote_addr.

    Returns:
        The address, or its /64 network for IPv6.
    """
    try:
        parsed = ipaddress.ip_address(address)
    except ValueError:
        return address
    if isinstance(parsed, ipaddress.IPv6Address):
        if parsed.ipv4_mapped is not None:
            return str(parsed.ipv4_mapped)
        return str(ipaddress.IPv6Network(f"{parsed}/64", strict=False))
    return str(parsed)


class _GuessLimiter:
    """Wrong-code counts per address and in total, over a rolling window.

    In memory on purpose: a restart is the owner's own act, and writing the
    state file on every wrong guess would hand a guesser a disk-write loop.
    Memory stays bounded: once the global budget is spent nothing more is
    recorded, so at most global_failures timestamps are held at once.
    """

    def __init__(self, limits: PairingLimits, window_seconds: float) -> None:
        self.limits = limits
        self.window = window_seconds
        self._lock = Lock()
        self._by_address: dict[str, deque[float]] = {}
        self._everyone: deque[float] = deque()

    def _prune(self, now: float) -> None:
        horizon = now - self.window
        while self._everyone and self._everyone[0] <= horizon:
            self._everyone.popleft()
        for key in list(self._by_address):
            times = self._by_address[key]
            while times and times[0] <= horizon:
                times.popleft()
            if not times:
                del self._by_address[key]

    def _wait(self, oldest: float, now: float) -> int:
        return max(1, math.ceil(oldest + self.window - now))

    def admit(self, address: str) -> None:
        """Counts one guess from an address, refusing it if over budget.

        The guess is counted as wrong before the code is checked, under one
        lock, so concurrent guesses cannot all slip past the check; a right
        code is then forgiven (forgive). A refused guess is not counted.

        Args:
            address: request.remote_addr (not loopback).

        Raises:
            PairingLocked: If this address or everyone is out of guesses.
        """
        key = _address_key(address)
        now = _monotonic()
        with self._lock:
            self._prune(now)
            mine = self._by_address.get(key, deque())
            if len(mine) >= self.limits.per_address_failures:
                raise PairingLocked(self._wait(mine[0], now), everyone=False)
            if len(self._everyone) >= self.limits.global_failures:
                raise PairingLocked(self._wait(self._everyone[0], now), everyone=True)
            mine.append(now)
            self._by_address[key] = mine
            self._everyone.append(now)

    def forgive(self, address: str) -> None:
        """Clears an address that just paired: its guesses were the owner's.

        Args:
            address: request.remote_addr.
        """
        key = _address_key(address)
        with self._lock:
            mine = self._by_address.pop(key, deque())
            for stamp in mine:
                try:
                    self._everyone.remove(stamp)
                except ValueError:
                    pass

    def new_code_minted(self) -> None:
        """Lifts the network-wide lockout: the laptop's owner is pairing.

        Each address keeps its own count, so a guessing device gains
        nothing from a new code.
        """
        with self._lock:
            self._everyone.clear()


# One limiter per state file, like the lock: the code a guess is checked
# against lives in that file, whichever store over it answers.
_LIMITERS: dict[str, _GuessLimiter] = {}


def _limiter_for(path: Path, limits: PairingLimits, window_seconds: float) -> _GuessLimiter:
    """Returns the limiter every store over this file shares.

    Args:
        path: The state file.
        limits: Used only when this file has no limiter yet.
        window_seconds: Likewise.

    Returns:
        The same limiter for every spelling of the same file.
    """
    key = str(path.resolve()).lower()
    with _FILE_LOCKS_GUARD:
        limiter = _LIMITERS.get(key)
        if limiter is None or limiter.limits != limits or limiter.window != window_seconds:
            limiter = _LIMITERS[key] = _GuessLimiter(limits, window_seconds)
        return limiter


def _token_digest(token: str) -> str:
    """A revoked token's key in the state file: its SHA-256, never the token.

    Args:
        token: A device token.

    Returns:
        The hex SHA-256 of the token's UTF-8 bytes.
    """
    return hashlib.sha256(token.encode("utf-8", "surrogatepass")).hexdigest()


def _new_owner_id() -> str:
    """A fresh, non-secret id for a phone's submissions to be owned by."""
    return secrets.token_hex(8)


def _owner_of_record(record: dict) -> str:
    """The owner id of a stored device record.

    A device paired before owner ids existed has none stored; its id is
    then derived from its token, which is stable for as long as that token
    is.

    Args:
        record: One entry of the state file's "devices".

    Returns:
        The device's owner id.
    """
    owner = record.get("owner")
    if isinstance(owner, str) and owner:
        return owner
    return "t-" + hashlib.sha256(str(record.get("token", "")).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Device:
    """One paired phone.

    Attributes:
        token: The long-lived bearer token this device sends.
        name: What the device called itself when it paired, for display.
        paired_at: ISO-8601 UTC timestamp of when it paired, to the second.
    """

    token: str
    name: str
    paired_at: str


class PairingStore:
    """Disk-backed store of outstanding pairing codes and paired devices.

    Every method re-reads the file rather than caching: the state is tiny
    (a handful of records), and a stale cache would be the difference
    between a revoked token still working and not.

    Reads take the same lock as writes. On Windows a file cannot be
    replaced while another thread has it open, so an unlocked read used to
    make a pair or revoke fail with PermissionError, and the read itself
    could fail and be taken as "no devices" - a false 401 that unpairs a
    phone mid-upload.

    Attributes:
        path: The JSON file this store reads and writes.
        code_ttl_seconds: How long a freshly minted pairing code stays
            redeemable. A negative value makes every code already expired,
            which is only useful in tests.
        limits: The wrong-code limits redeem applies when given an address.
    """

    def __init__(
        self,
        path: Path,
        code_ttl_seconds: int = 300,
        limits: PairingLimits | None = None,
    ) -> None:
        """Builds a store over a state file, which need not exist yet.

        Args:
            path: Where to keep the JSON state.
            code_ttl_seconds: Lifetime of a new pairing code, in seconds.
            limits: Wrong-code limits; PairingLimits() when omitted.
        """
        self.path = path
        self.code_ttl_seconds = code_ttl_seconds
        self.limits = limits or PairingLimits()
        self._lock = _lock_for(path)
        self._limiter = _limiter_for(
            path, self.limits, max(self.limits.window_seconds, code_ttl_seconds)
        )

    def _read(self) -> dict:
        """Loads the state file. Callers hold self._lock.

        A file that is briefly busy (PermissionError) is retried rather
        than taken as empty, since an empty state would unpair every phone
        for that one request.

        Returns:
            The parsed state, or an empty one if the file is missing or
            unreadable - a corrupt file costs the pairings, not the app.

        Raises:
            PermissionError: If the file stayed busy through every retry.
                Never taken as empty: every write re-reads first, so an
                empty read would be written back over every pairing and
                every submission's owner, and a request's 401 makes the
                phone throw its token away.
        """
        empty = {"codes": {}, "devices": [], "submission_owners": {}, "revoked_owners": {}}
        try:
            text = _retry_busy(lambda: self.path.read_text(encoding="utf-8"))
        except PermissionError:
            logger.error("The pairing file %s stayed busy; refusing to read it as empty", self.path)
            raise
        except OSError:
            return empty
        try:
            data = json.loads(text)
        except ValueError:
            return empty
        if not isinstance(data, dict):
            return empty
        data.setdefault("codes", {})
        data.setdefault("devices", [])
        for key in ("submission_owners", "revoked_owners"):
            if not isinstance(data.get(key), dict):
                data[key] = {}
        return data

    def _write(self, data: dict) -> None:
        """Writes the state file atomically. Callers hold self._lock.

        Args:
            data: The state to persist.

        Raises:
            PermissionError: If the file stayed busy through every retry.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(f"{self.path.suffix}.tmp")
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        _retry_busy(lambda: temporary.replace(self.path))

    def new_code(self) -> str:
        """Mints a single-use pairing code for the laptop to display.

        Returns:
            A numeric code, redeemable once within code_ttl_seconds.
        """
        code = f"{secrets.randbelow(10**_CODE_DIGITS):0{_CODE_DIGITS}d}"
        expires_at = (_now() + timedelta(seconds=self.code_ttl_seconds)).isoformat()
        with self._lock:
            data = self._read()
            data["codes"] = {
                existing: value
                for existing, value in data["codes"].items()
                if value.get("expires_at", "") > _now().isoformat()
            }
            data["codes"][code] = {"expires_at": expires_at}
            self._write(data)
        # The person at the laptop is pairing: a network-wide lockout must
        # never keep them from it.
        self._limiter.new_code_minted()
        logger.info("Minted a pairing code valid for %ss", self.code_ttl_seconds)
        return code

    def redeem(
        self,
        code: str,
        device_name: str = "phone",
        replaces: tuple[str, ...] = (),
        address: str | None = None,
    ) -> Device | None:
        """Exchanges a pairing code for a long-lived device token.

        A phone that pairs again sends the token it already holds, and that
        token is revoked in the same write that adds the new one, so the
        laptop lists one entry per phone rather than one per pairing and a
        superseded token stops opening anything. Only a valid code can
        revoke, and only a token that is actually paired is removed: an
        unknown, empty, non-ASCII or non-string value in replaces is
        ignored and pairing goes on. The new device keeps the owner id of
        the first token it replaces, so its submissions stay its own - also
        when that token was revoked on the laptop since (a phone unpaired
        mid-upload, told to pair again and carry on): a revoked token's
        owner id is remembered (`revoke`) and handed on once, to the first
        pairing that names it. The revoked token itself never opens
        anything again.

        With an address, the guess counts against PairingLimits (checked
        before the code is looked at, so a refused guess spends nothing,
        not even a right code). The laptop's own requests pass None.

        Args:
            code: The code shown on the laptop.
            device_name: What to call this device on the laptop.
            replaces: Tokens this device held before, to revoke on success.
            address: The remote address to limit wrong guesses by, or None
                for no limit.

        Returns:
            The paired Device, or None if the code is unknown, already
            used, or expired - the three are deliberately indistinguishable
            to the caller, so a wrong guess learns nothing (and revokes
            nothing).

        Raises:
            PairingLocked: If address is out of guesses for now.
        """
        if address is not None:
            self._limiter.admit(address)
        device = self._redeem(code, device_name, replaces)
        if device is not None and address is not None:
            self._limiter.forgive(address)
        return device

    def _redeem(self, code: str, device_name: str, replaces: tuple[str, ...]) -> Device | None:
        """redeem's body, with no limit applied."""
        with self._lock:
            data = self._read()
            entry = data["codes"].pop(code, None) if code else None
            if entry is None or entry.get("expires_at", "") <= _now().isoformat():
                if entry is not None:
                    self._write(data)  # drop the expired code either way
                return None
            kept, superseded = [], []
            for d in data["devices"]:
                if any(_same_token(token, d["token"]) for token in replaces):
                    superseded.append(d)
                else:
                    kept.append(d)
            replaced = len(superseded)
            if superseded:
                owner = _owner_of_record(superseded[0])
            else:
                owner = self._take_revoked_owner(data, replaces) or _new_owner_id()
            device = Device(
                token=secrets.token_urlsafe(_TOKEN_BYTES),
                name=device_name or "phone",
                paired_at=_now().isoformat(timespec="seconds"),
            )
            kept.append(
                {
                    "token": device.token,
                    "name": device.name,
                    "paired_at": device.paired_at,
                    "owner": owner,
                }
            )
            data["devices"] = kept
            self._write(data)
        if replaced:
            logger.info("Re-paired a device (%d old token revoked): %s", replaced, device.name)
        else:
            logger.info("Paired a new device: %s", device.name)
        return device

    @staticmethod
    def _take_revoked_owner(data: dict, replaces: tuple[str, ...]) -> str | None:
        """Hands on a revoked device's owner id to the phone that held its token.

        Callers hold self._lock and write `data` afterwards.

        Args:
            data: The state, as read.
            replaces: The tokens the pairing phone says it held.

        Returns:
            The owner id of the first revoked token named, removed from the
            state so it is handed on once; None if none is named.
        """
        revoked = data["revoked_owners"]
        for token in replaces:
            if not isinstance(token, str) or not token:
                continue
            owner = revoked.pop(_token_digest(token), None)
            if isinstance(owner, str) and owner:
                return owner
        return None

    def is_paired(self, token: str) -> bool:
        """Whether a bearer token belongs to a paired device.

        Args:
            token: The token from the request's Authorization header.

        Returns:
            True if it matches a paired device. Compared with
            compare_digest so a near-miss token can't be found by timing.
        """
        if not token:
            return False
        with self._lock:
            devices = self._read()["devices"]
        return any(_same_token(token, device["token"]) for device in devices)

    def devices(self) -> list[Device]:
        """Lists every paired device.

        Returns:
            One Device per pairing, oldest first.
        """
        with self._lock:
            devices = self._read()["devices"]
        return [
            Device(token=d["token"], name=d.get("name", "phone"), paired_at=d.get("paired_at", ""))
            for d in devices
        ]

    def revoke(self, token: str, remember_owner: bool = True) -> bool:
        """Unpairs one device.

        Unpaired on the laptop, its owner id is remembered against a digest
        of the token (newest _REVOKED_KEPT kept), so the same phone pairing
        again with `replaces` still owns its uploads. A phone that unpairs
        itself asked for a fresh start and throws its token away, so
        nothing is remembered for it (`remember_owner=False`): a copy of
        that token can never be used to claim its uploads later.

        Args:
            token: The token to remove.
            remember_owner: Keep the owner id for a later `replaces`.

        Returns:
            True if a device was removed, False if nothing matched.
        """
        with self._lock:
            data = self._read()
            removed = [d for d in data["devices"] if d["token"] == token]
            if not removed:
                return False
            data["devices"] = [d for d in data["devices"] if d["token"] != token]
            revoked = data["revoked_owners"]
            revoked.pop(_token_digest(token), None)
            if remember_owner:
                revoked[_token_digest(token)] = _owner_of_record(removed[0])
            for stale in list(revoked)[: max(0, len(revoked) - _REVOKED_KEPT)]:
                del revoked[stale]
            self._write(data)
        logger.info("Revoked a device token")
        return True

    # --- which phone owns which submission ------------------------------

    def owner_of(self, token: str) -> str | None:
        """The owner id of the paired device holding a token.

        Args:
            token: A bearer token.

        Returns:
            The device's owner id (it survives pairing again with
            replaces), or None if the token is not paired.
        """
        if not token:
            return None
        with self._lock:
            devices = self._read()["devices"]
        for record in devices:
            if _same_token(token, record["token"]):
                return _owner_of_record(record)
        return None

    def submission_owner(self, submission_id: str) -> str | None:
        """Which device owns a submission.

        Args:
            submission_id: The submission's id.

        Returns:
            The owner id, or None if none is recorded (a submission made
            before ownership was kept, or one that was deleted).
        """
        with self._lock:
            owner = self._read()["submission_owners"].get(submission_id)
        return owner if isinstance(owner, str) else None

    def claim_submission(self, submission_id: str, owner: str) -> str:
        """Records a device as a submission's owner, unless one already is.

        Args:
            submission_id: The submission's id.
            owner: The claiming device's owner id.

        Returns:
            The submission's owner after the call: owner if it was free,
            otherwise whoever already held it (never overwritten).
        """
        with self._lock:
            data = self._read()
            current = data["submission_owners"].get(submission_id)
            if isinstance(current, str) and current:
                return current
            data["submission_owners"][submission_id] = owner
            self._write(data)
        return owner

    def forget_submission(self, submission_id: str) -> None:
        """Drops a submission's owner, once the submission itself is gone.

        Args:
            submission_id: The submission's id.
        """
        with self._lock:
            data = self._read()
            if data["submission_owners"].pop(submission_id, None) is not None:
                self._write(data)
