"""Python dependencies are pinned exactly (docs/engineering-rubric.md 6.8, S18).

Reads the three files as text only: no network, no installed-package lookups, so it
says the same thing on any machine.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENT_FILES = ("requirements.txt", "requirements-dev.txt")
LOCK = "requirements.lock"

# The rubric's own review check (6.8), as a Python regex: a line that is not a comment or
# an option must contain "==", and no such line may carry a range operator.
_UNPINNED = re.compile(r"^(?![#-])(?!.*==)\S")
_RANGE = re.compile(r"^(?![#-]).*(>=|<=|~=|!=)")


def _lines(name: str) -> list[tuple[int, str]]:
    """Returns (line number, line) for every line of a file under the repo root."""
    text = (ROOT / name).read_text(encoding="utf-8")
    return list(enumerate(text.splitlines(), start=1))


def _requirements(name: str) -> dict[str, Requirement]:
    """Parses the requirement lines of one file, keyed by canonical name.

    Args:
        name: A file under the repo root.

    Returns:
        Each requirement line (comments, blanks and `-r`/`--` options left out).

    Raises:
        AssertionError: On an unparsable or duplicated requirement.
    """
    found: dict[str, Requirement] = {}
    for number, raw in _lines(name):
        line = raw.split(" #", 1)[0].strip()
        if not line or line.startswith(("#", "-")):
            continue
        try:
            requirement = Requirement(line)
        except InvalidRequirement as error:
            raise AssertionError(f"{name}:{number}: {raw!r} is not a requirement") from error
        key = canonicalize_name(requirement.name)
        assert key not in found, f"{name}:{number}: {requirement.name} is listed twice"
        found[key] = requirement
    return found


def _exact_version(requirement: Requirement) -> str | None:
    """The version of a requirement that is exactly one `==` pin, else None."""
    specs = list(requirement.specifier)
    if len(specs) == 1 and specs[0].operator == "==" and "*" not in specs[0].version:
        return specs[0].version
    return None


@pytest.mark.parametrize("name", (*REQUIREMENT_FILES, LOCK))
def test_the_rubrics_pin_check_prints_nothing(name):
    offending = [
        f"{name}:{number}: {line}"
        for number, line in _lines(name)
        if _UNPINNED.search(line) or _RANGE.search(line)
    ]
    assert offending == []


@pytest.mark.parametrize("name", (*REQUIREMENT_FILES, LOCK))
def test_every_requirement_is_one_exact_pin(name):
    loose = [str(r) for r in _requirements(name).values() if _exact_version(r) is None]
    assert loose == []


def test_the_dev_file_pulls_in_the_runtime_file():
    assert any(line.strip() == "-r requirements.txt" for _, line in _lines(REQUIREMENT_FILES[1]))


def test_the_lock_states_where_it_was_resolved():
    header = "\n".join(line for _, line in _lines(LOCK) if line.startswith("#"))
    assert re.search(r"Python \d+\.\d+\.\d+", header)
    assert re.search(r"(?i)platform", header)


@pytest.mark.parametrize("name", REQUIREMENT_FILES)
def test_every_top_level_requirement_is_in_the_lock_at_the_same_version(name):
    lock = _requirements(LOCK)
    missing, disagreeing = [], []
    for key, requirement in _requirements(name).items():
        if key not in lock:
            missing.append(requirement.name)
            continue
        locked = _exact_version(lock[key])
        # PEP 440: "==2.15.0" is met by a local build "2.15.0+cpu", and by nothing else.
        if locked is None or not requirement.specifier.contains(locked, prereleases=True):
            disagreeing.append(f"{requirement} vs lock {lock[key]}")
    assert missing == []
    assert disagreeing == []


def test_the_files_do_not_disagree_with_each_other():
    runtime, dev = (_requirements(name) for name in REQUIREMENT_FILES)
    clashes = [
        f"{runtime[key]} vs {dev[key]}"
        for key in runtime.keys() & dev.keys()
        if str(runtime[key].specifier) != str(dev[key].specifier)
    ]
    assert clashes == []
