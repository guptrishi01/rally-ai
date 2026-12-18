"""Keeps the laptop from idle-sleeping while a tracking job runs.

A match is tracked overnight by a detached process nobody touches, and
Windows puts an untouched laptop to sleep after its idle timeout; the job
then stops until someone wakes the machine. `keep_awake()` is entered by
the job's own process (scripts/track_match.py, track_practice.py,
render_practice.py) for as long as it works: SetThreadExecutionState with
ES_CONTINUOUS | ES_SYSTEM_REQUIRED, which Windows documents as keeping the
system out of idle sleep until the same thread clears it, or until the
thread ends - so a job that is killed releases it too, and a web server
that exits does not take it away. It never asks for the display
(ES_DISPLAY_REQUIRED), does not stop sleep from closing the lid or from the
power button, and does nothing elsewhere than Windows.

The same Windows call, once and without ES_CONTINUOUS, is what the phone
upload path uses (webapp/awake.py on the phone branch) to reset the idle
timer per chunk received.
"""

from __future__ import annotations

import functools
import logging
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import ParamSpec, TypeVar

logger = logging.getLogger(__name__)

ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002
ES_CONTINUOUS = 0x80000000

P = ParamSpec("P")
R = TypeVar("R")


def _set_execution_state(flags: int) -> int:  # pragma: no cover - replaced in tests
    """Calls SetThreadExecutionState; returns the previous state, 0 if refused."""
    import ctypes

    return ctypes.windll.kernel32.SetThreadExecutionState(flags)


def _call(flags: int) -> bool:
    """Makes the call, never raising: staying awake is a courtesy, not a reason to fail."""
    try:
        return _set_execution_state(flags) != 0
    except (AttributeError, OSError):
        logger.debug("SetThreadExecutionState is unavailable", exc_info=True)
        return False


@contextmanager
def keep_awake() -> Iterator[bool]:
    """Holds the laptop out of idle sleep while the block runs.

    Yields:
        True if the operating system accepted the request, False where it
        is not Windows or the call was refused (the job runs either way).
    """
    if sys.platform != "win32":
        yield False
        return
    held = _call(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    if held:
        logger.info("Keeping the laptop out of idle sleep while this job runs.")
    try:
        yield held
    finally:
        if held:
            _call(ES_CONTINUOUS)


def awake_while(job: Callable[P, R]) -> Callable[P, R]:
    """Wraps a job's entry point so all of it runs inside `keep_awake()`.

    Args:
        job: The script's `main`.

    Returns:
        The same function, holding the laptop awake while it runs (marked
        `__wrapped_awake__` so a test can see every job script uses it).
    """

    @functools.wraps(job)
    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        with keep_awake():
            return job(*args, **kwargs)

    run.__wrapped_awake__ = True  # type: ignore[attr-defined]
    return run
