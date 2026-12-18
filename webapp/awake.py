"""Keeps the laptop from idle-sleeping while a phone is sending to it.

Windows puts an untouched laptop to sleep after its idle timeout (minutes,
on battery as little as a few), and network traffic does not count as
use. A phone sending an hour-long recording to a laptop nobody is
touching would find the laptop asleep part-way through: the phone waits
and carries on when it wakes, but nothing wakes it.

`stay_awake()` resets the idle timer once - SetThreadExecutionState with
ES_SYSTEM_REQUIRED and without ES_CONTINUOUS, which Windows documents as
resetting the system idle timer and holding nothing afterwards. Called on
every chunk received (and around long verification and staging), the
laptop stays up exactly while bytes keep arriving, and may sleep again
normally once they stop. It does not stop sleep from closing the lid or
from the power button, and it does not keep the screen on. Elsewhere than
Windows it does nothing.
"""

from __future__ import annotations

import logging
import sys

logger = logging.getLogger(__name__)

ES_SYSTEM_REQUIRED = 0x00000001


def stay_awake() -> bool:
    """Resets the laptop's idle-sleep timer once.

    Returns:
        True if the operating system accepted it, False where it is not
        Windows or the call failed (never raises: keeping awake is a
        courtesy, never a reason to refuse an upload).
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        previous = ctypes.windll.kernel32.SetThreadExecutionState(ES_SYSTEM_REQUIRED)
    except (AttributeError, OSError):  # pragma: no cover - not reachable on Windows
        logger.debug("SetThreadExecutionState is unavailable", exc_info=True)
        return False
    return previous != 0
