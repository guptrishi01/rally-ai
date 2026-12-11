"""Tests for the pairing lines `webapp/app.py --lan` prints at start-up.

Werkzeug's own banner can name a VPN address the phone cannot reach, so
the start-up lines name the phone's address themselves, Wi-Fi first.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import flask
import pytest

import webapp.app as app_module
from webapp import companion


def _run_main(monkeypatch, argv: list[str], addresses: list[str]) -> dict:
    """Runs app.py as `__main__` with Flask.run stubbed; returns run's kwargs."""
    ran: dict = {}

    def fake_run(self, **kwargs):
        ran.update(kwargs)

    monkeypatch.setattr(flask.Flask, "run", fake_run)
    monkeypatch.setattr(companion, "lan_addresses", lambda: list(addresses))
    monkeypatch.setattr(sys, "argv", ["app.py", *argv])
    runpy.run_path(str(Path(app_module.__file__)), run_name="__main__")
    return ran


def test_lan_prints_the_wifi_address_first_with_the_code_in_its_link(tmp_path, monkeypatch, capsys):
    ran = _run_main(
        monkeypatch, ["--lan", "--data-dir", str(tmp_path)], ["192.168.1.23", "10.8.0.6"]
    )
    out = capsys.readouterr().out

    lines = out.splitlines()
    wifi = next(i for i, line in enumerate(lines) if "http://192.168.1.23:5000/mobile" in line)
    vpn = next(i for i, line in enumerate(lines) if "http://10.8.0.6:5000/mobile" in line)
    assert wifi < vpn
    code = next(line for line in lines if line.startswith("Pairing code")).rsplit(" ", 1)[1]
    assert f"http://192.168.1.23:5000/mobile#code={code}" in lines[wifi]
    assert "rather than any address in the server banner" in out
    # The address printed is the port actually bound.
    assert ran["port"] == 5000 and ran["host"] == "0.0.0.0"


def test_without_lan_nothing_about_pairing_is_printed(tmp_path, monkeypatch, capsys):
    ran = _run_main(monkeypatch, ["--data-dir", str(tmp_path)], ["192.168.1.23"])
    out = capsys.readouterr().out

    assert "Pairing" not in out and "/mobile" not in out and "#code=" not in out
    assert ran["host"] == "127.0.0.1"


@pytest.mark.parametrize("addresses", [[], ["192.168.1.23"]])
def test_banner_lines_for_no_or_one_address(addresses):
    lines = app_module.lan_banner("12345678", 300, addresses, 5000)

    assert lines[0] == "Pairing code (valid 300s): 12345678"
    if not addresses:
        assert "#code=" not in "\n".join(lines)
        assert "No network address was found" in lines[1]
    else:
        assert lines[-1] == "  http://192.168.1.23:5000/mobile#code=12345678"
        assert not any("try the next one" in line for line in lines)
