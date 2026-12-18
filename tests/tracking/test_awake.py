"""The tracking job keeps the laptop awake from inside its own process."""

from __future__ import annotations

import pytest

from tracking import awake


@pytest.fixture
def calls(monkeypatch) -> list[int]:
    seen: list[int] = []

    def fake(flags: int) -> int:
        seen.append(flags)
        return 0x80000000

    monkeypatch.setattr(awake.sys, "platform", "win32")
    monkeypatch.setattr(awake, "_set_execution_state", fake)
    return seen


def test_held_for_the_whole_job_and_released_after(calls):
    with awake.keep_awake() as held:
        assert held is True
        assert calls == [awake.ES_CONTINUOUS | awake.ES_SYSTEM_REQUIRED]
    assert calls[-1] == awake.ES_CONTINUOUS
    # Never the display: a job overnight must not keep the screen lit.
    assert not any(flag & awake.ES_DISPLAY_REQUIRED for flag in calls)


def test_released_when_the_job_fails(calls):
    with pytest.raises(RuntimeError):
        with awake.keep_awake():
            raise RuntimeError("weights missing")
    assert calls == [awake.ES_CONTINUOUS | awake.ES_SYSTEM_REQUIRED, awake.ES_CONTINUOUS]


def test_a_refused_request_is_not_released_and_the_job_runs_anyway(monkeypatch):
    seen: list[int] = []
    monkeypatch.setattr(awake.sys, "platform", "win32")
    monkeypatch.setattr(awake, "_set_execution_state", lambda flags: seen.append(flags) or 0)
    with awake.keep_awake() as held:
        assert held is False
    assert seen == [awake.ES_CONTINUOUS | awake.ES_SYSTEM_REQUIRED]


def test_a_missing_call_never_stops_the_job(monkeypatch):
    def missing(flags: int) -> int:
        raise OSError("no kernel32")

    monkeypatch.setattr(awake.sys, "platform", "win32")
    monkeypatch.setattr(awake, "_set_execution_state", missing)
    with awake.keep_awake() as held:
        assert held is False


def test_nothing_happens_elsewhere_than_windows(monkeypatch):
    def boom(flags: int) -> int:
        raise AssertionError("must not be called")

    monkeypatch.setattr(awake.sys, "platform", "linux")
    monkeypatch.setattr(awake, "_set_execution_state", boom)
    with awake.keep_awake() as held:
        assert held is False


@pytest.mark.skipif(awake.sys.platform != "win32", reason="Windows only")
def test_the_real_call_is_accepted_on_windows():
    with awake.keep_awake() as held:
        assert held is True


def test_a_job_entry_point_runs_wholly_inside_the_hold(calls):
    seen_inside: list[list[int]] = []

    @awake.awake_while
    def main(argv=None):
        """The job."""
        seen_inside.append(list(calls))
        return 7

    assert main(["x"]) == 7
    assert seen_inside == [[awake.ES_CONTINUOUS | awake.ES_SYSTEM_REQUIRED]]
    assert calls[-1] == awake.ES_CONTINUOUS
    assert main.__doc__ == "The job."


@pytest.mark.parametrize(
    "script", ["scripts.track_match", "scripts.track_practice", "scripts.render_practice"]
)
def test_every_tracking_and_render_job_keeps_the_laptop_awake(script):
    import importlib

    module = importlib.import_module(script)
    assert getattr(module.main, "__wrapped_awake__", False) is True
