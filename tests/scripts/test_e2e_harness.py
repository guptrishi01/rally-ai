"""The behaviour harness's own bookkeeping (e2e/harness.py), without a browser.

Two things a WebKit run showed (2026-12-18, rehearsal base): a request the
offline action broke was counted as the app's failure because WebKit
reported it just after the network came back - the allowance was by timing
("is the network off right now?"), not by which request it was; and the
run's step count changed between two runs of one build, because the
"network" row was added only when a request had failed.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "e2e" / "harness.py"
_spec = importlib.util.spec_from_file_location("e2e_harness", _PATH)
harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(harness)

WEBKIT = harness._INDUCED["webkit"]
LOST = "WebKit encountered an internal error"


class _Request:
    def __init__(self, url):
        self.url = url


def test_a_request_broken_offline_is_excused_when_reported_after_the_network_returns():
    state = harness.InducedFailures(WEBKIT)
    in_flight = _Request("http://127.0.0.1:5000/api/submissions")
    state.request_started(in_flight)
    state["offline"] = True
    started_offline = _Request("http://127.0.0.1:5000/api/submissions?again")
    state.request_started(started_offline)
    state["offline"] = False

    # Reported late, after the network is back: still the offline action's doing.
    assert state.request_excused(in_flight, LOST)
    assert state.request_excused(started_offline, LOST)
    assert state.console_excused(f"Failed to load resource: {LOST}", in_flight.url)


def test_a_request_that_fails_online_is_never_excused():
    state = harness.InducedFailures(WEBKIT)
    state["offline"] = True
    state["offline"] = False
    later = _Request("http://127.0.0.1:5000/api/submissions")
    state.request_started(later)
    assert not state.request_excused(later, LOST)
    assert not state.console_excused(f"Failed to load resource: {LOST}", later.url)


def test_one_broken_request_excuses_one_console_line_for_its_url():
    state = harness.InducedFailures(WEBKIT)
    state["offline"] = True
    broken = _Request("http://127.0.0.1:5000/api/submissions")
    state.request_started(broken)
    state["offline"] = False
    line = f"Failed to load resource: {LOST}"
    assert state.console_excused(line, broken.url)
    assert not state.console_excused(line, broken.url)


def test_a_finished_request_is_not_marked_when_the_network_drops():
    state = harness.InducedFailures(WEBKIT)
    done = _Request("http://127.0.0.1:5000/api/companion")
    state.request_started(done)
    state.request_ended(done)
    state["offline"] = True
    state["offline"] = False
    assert not state.request_excused(done, LOST)


def test_while_offline_anything_matching_the_wording_is_excused_as_before():
    state = harness.InducedFailures(WEBKIT)
    state["offline"] = True
    assert state.console_excused(f"Failed to load resource: {LOST}", None)
    assert not state.console_excused("TypeError: x is undefined", None)


def test_the_network_row_is_always_reported_so_the_step_count_is_stable():
    clean = harness.network_result("phone", [])
    broken = harness.network_result("phone", ["GET /api/x (boom)"])
    assert clean["step"] == broken["step"] == "network"
    assert clean["ok"] is True and clean["problems"] == []
    assert broken["ok"] is False
