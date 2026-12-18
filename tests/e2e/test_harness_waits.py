"""The behaviour harness waits for network-dependent state instead of guessing a delay.

`landscape-flat-provisional` asserted the "updating" indicator was gone after a
fixed 6 s pause and failed on a loaded machine. These tests pin the harness's
"wait until absent" action and that the dashboard config uses it wherever a
step asserts a transient indicator is gone.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("e2e_harness", _ROOT / "e2e" / "harness.py")
harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(harness)

# Indicators that show only while a request is in flight.
TRANSIENT = ("updating", "loading", "busy", "spinner")


class FakePage:
    """Records the Playwright calls `_apply_actions` makes."""

    def __init__(self, fail_waits: bool = False):
        self.calls: list[tuple] = []
        self.fail_waits = fail_waits

    def wait_for_selector(self, selector, **kwargs):
        self.calls.append(("wait_for_selector", selector, kwargs))
        if self.fail_waits:
            raise TimeoutError(f"Timeout waiting for {selector}")

    def wait_for_timeout(self, ms):
        self.calls.append(("wait_for_timeout", ms))


def test_wait_gone_waits_until_the_selector_is_detached():
    page = FakePage()
    problems = harness._apply_actions(page, [{"wait_gone": "#busy", "timeout": 12000}])
    assert problems == []
    assert page.calls == [
        ("wait_for_selector", "#busy", {"state": "detached", "timeout": 12000})
    ]


def test_wait_gone_defaults_to_thirty_seconds():
    page = FakePage()
    harness._apply_actions(page, [{"wait_gone": "#busy"}])
    assert page.calls[0][2] == {"state": "detached", "timeout": 30000}


def test_wait_gone_that_never_clears_is_reported_not_swallowed():
    page = FakePage(fail_waits=True)
    problems = harness._apply_actions(page, [{"wait_gone": "#busy", "timeout": 10}])
    assert len(problems) == 1
    assert "wait_gone" in problems[0] and "Timeout" in problems[0]


def _steps():
    config = json.loads((_ROOT / "e2e" / "dashboard.json").read_text(encoding="utf-8"))
    return config["steps"]


def test_every_transient_indicator_asserted_absent_is_waited_out():
    unwaited = []
    for step in _steps():
        gone = {a["wait_gone"] for a in step.get("actions", []) if "wait_gone" in a}
        for selector in step.get("assert", {}).get("selector_absent", []):
            if any(word in selector for word in TRANSIENT) and selector not in gone:
                unwaited.append((step["name"], selector))
    assert unwaited == []


def test_the_landscape_steps_wait_for_their_data_not_a_fixed_delay():
    """Every landscape step waits on a selector or text it then asserts."""
    for step in _steps():
        if not step["name"].startswith("landscape"):
            continue
        actions = step["actions"]
        assert any("wait_for" in a or "expect_text" in a for a in actions), step["name"]
        assert not any(a.get("wait", 0) > 2500 for a in actions), step["name"]


class _Box:
    def bounding_box(self):
        return {"x": 100.0, "y": 50.0, "width": 200.0, "height": 40.0}

    def scroll_into_view_if_needed(self, **kwargs):
        pass


class _Mouse:
    def __init__(self, calls):
        self.calls = calls

    def move(self, x, y):
        self.calls.append(("move", x, y))


class HoverPage(FakePage):
    def __init__(self):
        super().__init__()
        self.mouse = _Mouse(self.calls)

    def wait_for_selector(self, selector, **kwargs):
        self.calls.append(("wait_for_selector", selector, kwargs))
        return _Box()


def test_hover_moves_the_real_mouse_to_a_point_inside_the_element():
    """Charts react to the pointer, not to a synthetic DOM event."""
    page = HoverPage()

    problems = harness._apply_actions(page, [{"hover": ".chart", "at": [0.25, 0.5]}])

    assert problems == []
    assert ("move", 150.0, 70.0) in page.calls


def _step(name: str) -> dict:
    return next(step for step in _steps() if step["name"] == name)


def test_review_corrections_waits_for_each_answer_it_then_relies_on():
    """`review-corrections` failed once on a busy machine (2026-12-18).

    It clicked "frame" and asserted the preview 1.5 s later; the first frame
    of a freshly started server takes ~0.4 s on an idle machine and longer
    than the pause on a loaded one. Every request the step starts - the
    shots, the save, the frame - is now waited for by what it puts on (or
    takes off) the page, and no fixed pause stands in for one.
    """
    actions = _step("review-corrections")["actions"]
    waited = {a["wait_for"] for a in actions if "wait_for" in a}
    gone = {a["wait_gone"] for a in actions if "wait_gone" in a}

    # The staged list and the match's points are requests too; a click alone
    # gives each 5 s, which a loaded machine overran.
    assert "[data-testid='resume-2026-09-02_Sam.json']" in waited
    assert "[data-testid='toggle-shot-corrections']" in waited
    assert "[data-testid='shot-corrections']" in waited  # the shots loaded
    # The save answered: the add-shot row is taken down only on success.
    # (The history is no signal - at phone width it is there from desktop.)
    assert "[data-testid='add-shot']" in waited
    assert "[data-testid='add-shot']" in gone
    assert "[data-testid='frame-preview'] img" in waited  # the frame arrived
    assert [a for a in actions if "wait" in a] == []

    def position(key: str, selector: str) -> int:
        return next(i for i, a in enumerate(actions) if a.get(key) == selector)

    save = next(i for i, a in enumerate(actions) if "has-text('correction')" in a.get("click", ""))
    frame = next(i for i, a in enumerate(actions) if "has-text('frame')" in a.get("click", ""))
    assert save < position("wait_gone", "[data-testid='add-shot']") < frame
    assert frame < position("wait_for", "[data-testid='frame-preview'] img")
