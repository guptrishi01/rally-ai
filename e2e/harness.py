#!/usr/bin/env python3
"""Drives the running dashboard with Playwright and reports what it saw.

The behaviour half of the test suite. `pytest` covers the pipelines and the
API, but nothing in Python can tell you the page throws on load, a tab
renders blank, or the layout scrolls sideways on a phone - only opening it
can. This opens it, in every viewport, and reports console errors, uncaught
exceptions, failed requests and assertion results as JSON.

Not run by `pytest`: it needs a built frontend and a live server, so it is
its own step. `scripts/e2e_check.py` is the entry point that rebuilds,
restarts and runs it; this module is just the driver.

Deliberately framework-agnostic - it takes a URL and a config, not a build
system - so the harness survives whatever the frontend becomes.

Config shape: see e2e/dashboard.json and _check_assertions below. Two
options exist for running a page the way a real phone sees it:
"browser_args" (top level) is passed to Chromium, e.g.
"--host-resolver-rules=MAP rally-phone.test 127.0.0.1", and a step's own
"base_url" then loads the app under that name. A mapped name is not
loopback to the browser, so the page is not a secure context - as on a
phone reaching the laptop at http://192.168.x.x - while the server still
sees the request come from 127.0.0.1.

Engines: Chromium is the default and runs the config as written. A
config may add an "engines" block naming overrides for another Playwright
engine, chosen with --engine (e.g. "webkit", the nearest thing to iPhone
Safari on a Windows laptop):

    "engines": {"webkit": {
        "only": "^(phone-|companion-)",          # step names to run (regex)
        "viewports": [{"name": "iphone-13", "role": "phone",
                       "device": "iPhone 13", "width": 390, "height": 844}],
        "host_map": {"rally-phone.test": "127.0.0.1"},
        "induced_failures": {"offline": ["..."], "reload": ["..."]}}}

A viewport's "device" is a Playwright device profile (user agent, touch,
pixel ratio, is_mobile), with "width"/"height" overriding its viewport. Its
"role" is the viewport name steps filter on, so several phone sizes all
run the steps written for "phone"; its own "only" (a regex) narrows the
steps run at that viewport. "host_map" does in any engine what
browser_args does in Chromium: requests to a mapped name are answered by
the mapped address through a local proxy (_MappingProxy; the page still
sees the name, so it is not a secure context). "induced_failures" holds
the engine's wording for the request failures that offline/reload actions
cause on purpose.

Usage:
    python e2e/harness.py run --config e2e/dashboard.json --out e2e/output
    python e2e/harness.py run --config e2e/dashboard.json --engine webkit
        --base-url http://127.0.0.1:5066 --seed-dir e2e/output/seed-webkit
        (one command; scripts/e2e_check.py --engine webkit does all of this)
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
import select
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

try:
    from playwright.sync_api import sync_playwright
except ImportError:  # pragma: no cover - environment-dependent
    sync_playwright = None

# Noise that is not the app's fault and would otherwise fail every run.
IGNORED_CONSOLE = (
    "favicon.ico",
    "Download the React DevTools",
    "[vite] connected",
)


def _ignorable(text: str) -> bool:
    """Whether a console message is known noise rather than a real error.

    Args:
        text: The console message.

    Returns:
        True if it should not count against the run.
    """
    return any(pattern in text for pattern in IGNORED_CONSOLE)


_REPO_ROOT = Path(__file__).resolve().parents[1]
# Where e2e/seeded_server.py writes its dataset by default; step file paths
# under it are moved to --seed-dir when a second server uses another one.
_DEFAULT_SEED = "e2e/output/seed/"

# Each engine's wording for the request failures the offline and reload
# actions cause on purpose (config "induced_failures" may add to these).
_INDUCED = {
    "chromium": {"offline": ["ERR_INTERNET_DISCONNECTED"], "reload": ["ERR_ABORTED"]},
    "webkit": {
        # WebKit reports a request refused by context.set_offline() as
        # "WebKit encountered an internal error" (fetch rejects "Load failed").
        "offline": ["ERR_INTERNET_DISCONNECTED", "offline", "Could not connect",
                    "network connection was lost", "WebKit encountered an internal error",
                    "Load failed"],
        "reload": ["ERR_ABORTED", "cancelled", "Load request cancelled"],
    },
}


class InducedFailures(dict):
    """Which request failures the offline and reload actions caused on purpose.

    Also the run's ``state`` dict ("offline", "reloading"), so the actions
    set it as before. The allowance is by request, not by timing: a request
    in flight when the network drops, or started while it is down, is the
    action's doing even when the browser reports its failure after the
    network is back (WebKit did, 2026-12-18, and the run counted it as the
    app's). Each such request also excuses one console line for its URL
    ("Failed to load resource: ..."). Anything matching the wording while
    the network is off is excused too, as before.

    Args:
        patterns: The engine's wording, {"offline": [...], "reload": [...]}.
    """

    def __init__(self, patterns: dict[str, list[str]]):
        super().__init__(offline=False, reloading=False)
        self.patterns = patterns
        self._in_flight: dict[int, object] = {}
        # Keeps each marked request alive, so its id is never reused.
        self._affected: dict[int, tuple[str, object]] = {}
        self._console_allowance: dict[tuple[str, str], int] = {}

    def __setitem__(self, key: str, value: bool) -> None:
        super().__setitem__(key, value)
        kind = {"offline": "offline", "reloading": "reload"}.get(key)
        if kind and value:
            for request in self._in_flight.values():
                self._mark(request, kind)

    def _mark(self, request, kind: str) -> None:
        if id(request) in self._affected:
            return
        self._affected[id(request)] = (kind, request)
        key = (kind, str(request.url))
        self._console_allowance[key] = self._console_allowance.get(key, 0) + 1

    def request_started(self, request) -> None:
        """Notes a request; one started while offline or reloading is marked."""
        self._in_flight[id(request)] = request
        for key, kind in (("offline", "offline"), ("reloading", "reload")):
            if self.get(key):
                self._mark(request, kind)

    def request_ended(self, request) -> None:
        """Notes a request that finished (its failure, if any, is reported apart)."""
        self._in_flight.pop(id(request), None)

    def _worded(self, kind: str, text: str) -> bool:
        return any(pattern in text for pattern in self.patterns[kind])

    def request_excused(self, request, failure: str) -> bool:
        """Whether a failed request was caused by an offline/reload action."""
        self.request_ended(request)
        kind, _ = self._affected.get(id(request), (None, None))
        if kind and self._worded(kind, failure):
            return True
        return (self.get("offline") and self._worded("offline", failure)) or bool(
            self.get("reloading") and self._worded("reload", failure)
        )

    def console_excused(self, text: str, url: str | None) -> bool:
        """Whether a console error is the browser reporting such a failure."""
        if (self.get("offline") and self._worded("offline", text)) or (
            self.get("reloading") and self._worded("reload", text)
        ):
            return True
        for kind in ("offline", "reload"):
            key = (kind, str(url))
            if url and self._console_allowance.get(key, 0) > 0 and self._worded(kind, text):
                self._console_allowance[key] -= 1
                return True
        return False


def network_result(viewport: str, failed_requests: list[str]) -> dict:
    """The run's "network" row for one viewport, reported every time.

    Added only when something had failed, it made a run's step count differ
    between two runs of one build (33 against 32) - which reads like a
    skipped step. Always present, it is ok when nothing failed.

    Args:
        viewport: The viewport's name.
        failed_requests: The unexcused failed requests, as text.

    Returns:
        The result row.
    """
    return {
        "step": "network",
        "viewport": viewport,
        "ok": not failed_requests,
        "problems": [f"request failed: {r}" for r in failed_requests],
        "console_errors": [],
        "screenshot": None,
    }


def _seed_path(path: str, seed_dir: str | None) -> str:
    """A step's file path, moved to another seed folder if one is in use.

    Args:
        path: The path as the config names it, relative to the repo.
        seed_dir: The seed folder this run's server writes to, or None.

    Returns:
        The path to pick.
    """
    if seed_dir and path.replace("\\", "/").startswith(_DEFAULT_SEED):
        return seed_dir.rstrip("/\\") + "/" + path[len(_DEFAULT_SEED):]
    return path


def _with_port(url: str, port: int | None) -> str:
    """The URL with its port replaced (a step's own origin follows --base-url's port)."""
    if port is None:
        return url
    parts = urlsplit(url)
    if parts.port is None or parts.hostname is None:
        return url
    return urlunsplit(parts._replace(netloc=f"{parts.hostname}:{port}"))


def _navigate(page, url: str, state: dict | None) -> None:
    """Loads `url`, counting requests the old page loses on the way as induced.

    Leaving a page cancels what it still had in flight (the phone page
    polls the laptop); Chromium says nothing about those, WebKit reports
    each as "Load request cancelled". Either way the harness caused them.

    Args:
        page: The page.
        url: Where to go.
        state: The listeners' shared state, or None.
    """
    if state is None:
        page.goto(url, wait_until="networkidle", timeout=30000)
        return
    state["reloading"] = True
    try:
        page.goto(url, wait_until="networkidle", timeout=30000)
    finally:
        state["reloading"] = False


def _mock_answer(spec: dict):
    """A route handler that answers with the mock's status, headers and JSON.

    (Playwright passes a two-parameter handler the request as well, so the
    spec is bound here rather than as a default argument.)

    Args:
        spec: The "mock" action's body.

    Returns:
        The handler.
    """

    def answer(route):
        route.fulfill(
            status=int(spec.get("status", 200)),
            headers=dict(spec.get("headers", {})),
            content_type="application/json",
            body=json.dumps(spec.get("json", {})),
        )

    return answer


def _apply_actions(
    page,
    actions: list[dict],
    base_url: str = "",
    state: dict | None = None,
    seed_dir: str | None = None,
) -> list[str]:
    """Performs a step's actions in order.

    Args:
        page: The Playwright page.
        actions: Action dicts - {"click": sel}, {"fill": [sel, value]},
            {"wait": ms}, {"press": [sel, key]}, {"select": [sel, value]},
            {"upload": [sel, path]} (a file input; path from the repo root),
            {"wait_for": sel} (up to 30 s, for slow server work),
            {"wait_gone": sel, "timeout": ms} to wait (30 s unless given)
            until sel is no longer in the page - for an indicator that shows
            only while a request is in flight; never assert one absent after
            a fixed "wait", which fails on a loaded machine,
            {"files": [sel, [paths relative to the repo]]} to pick files,
            {"goto_eval": js} to navigate to the path a page script returns,
            {"eval": js} to run a page script where the page is (no
            navigation, so files a page holds in memory are kept; a script
            that throws fails the action), {"fill_eval": [sel, js]} to type
            the string a page script returns (e.g. a freshly minted code),
            {"offline": bool} to drop or restore the network, {"reload": true},
            {"hover": sel, "at": [fx, fy]} to move the real mouse to a point
            inside sel (fractions of its box; the centre unless given) -
            charts answer the pointer, not a synthetic DOM event,
            {"mock": {"url": glob, "status": n, "json": body, "headers": {...},
            "times": 1}} to answer the next matching request(s) without the
            server - for replies the seeded server cannot be made to give
            (e.g. a 429 lock-out that loopback is exempt from),
            and {"expect_text": text, "timeout": ms} to wait (10s unless
            given) for text mid-step.
        base_url: The app's root, which goto_eval paths are relative to.
        state: Shared with the network listeners, so failures this step
            causes on purpose (offline, a reload mid-request) aren't
            reported as the app's.
        seed_dir: The seed folder this run's server uses, if not the default.

    Returns:
        Messages for any action that could not be performed.
    """
    state = state if state is not None else {}
    problems: list[str] = []
    for action in actions:
        try:
            if "files" in action:
                selector, paths = action["files"]
                page.set_input_files(
                    selector,
                    [str(_REPO_ROOT / _seed_path(path, seed_dir)) for path in paths],
                    # Generous: WebKit took over 5 s to take a pick on a busy laptop.
                    timeout=20000,
                )
            elif "fill_eval" in action:
                selector, script = action["fill_eval"]
                page.fill(selector, str(page.evaluate(script)), timeout=5000)
            elif "eval" in action:
                page.evaluate(action["eval"])
            elif "mock" in action:
                spec = action["mock"]
                page.route(spec["url"], _mock_answer(spec), times=int(spec.get("times", 1)))
            elif "goto_eval" in action:
                target = page.evaluate(action["goto_eval"])
                _navigate(page, base_url + target, state)
            elif "offline" in action:
                state["offline"] = bool(action["offline"])
                page.context.set_offline(state["offline"])
            elif "reload" in action:
                state["reloading"] = True
                try:
                    page.reload(wait_until="networkidle", timeout=30000)
                finally:
                    state["reloading"] = False
            elif "expect_text" in action:
                page.wait_for_function(
                    "text => document.body.innerText.includes(text)",
                    arg=action["expect_text"],
                    timeout=int(action.get("timeout", 10000)),
                )
            elif "click" in action:
                page.click(action["click"], timeout=5000)
            elif "fill" in action:
                selector, value = action["fill"]
                page.fill(selector, value, timeout=5000)
            elif "select" in action:
                selector, value = action["select"]
                page.select_option(selector, value, timeout=5000)
            elif "press" in action:
                selector, key = action["press"]
                page.press(selector, key, timeout=5000)
            elif "upload" in action:
                selector, path = action["upload"]
                page.set_input_files(selector, str(Path(path).resolve()), timeout=5000)
            elif "hover" in action:
                element = page.wait_for_selector(action["hover"], timeout=30000)
                element.scroll_into_view_if_needed(timeout=5000)
                box = element.bounding_box()
                fx, fy = action.get("at", [0.5, 0.5])
                page.mouse.move(box["x"] + box["width"] * fx, box["y"] + box["height"] * fy)
            elif "wait_gone" in action:
                page.wait_for_selector(
                    action["wait_gone"],
                    state="detached",
                    timeout=int(action.get("timeout", 30000)),
                )
            elif "wait_for" in action:
                page.wait_for_selector(action["wait_for"], timeout=30000)
            elif "wait" in action:
                page.wait_for_timeout(int(action["wait"]))
            else:
                problems.append(f"unknown action: {action!r}")
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            problems.append(f"action {action!r} failed: {type(exc).__name__}: {exc}")
    return problems


def _check_assertions(page, spec: dict) -> list[str]:
    """Evaluates a step's assertions against the live page.

    Args:
        page: The Playwright page.
        spec: The step's "assert" block.

    Returns:
        One message per failed assertion; empty if all held.
    """
    failures: list[str] = []

    for selector in spec.get("selector_present", []):
        if page.locator(selector).count() == 0:
            failures.append(f"missing selector: {selector}")

    for selector in spec.get("selector_absent", []):
        if page.locator(selector).count() > 0:
            failures.append(f"selector should not be present: {selector}")

    body = page.inner_text("body") if page.locator("body").count() else ""
    for text in spec.get("text_present", []):
        if text not in body:
            failures.append(f"missing text: {text!r}")
    for text in spec.get("text_absent", []):
        if text in body:
            failures.append(f"text should not appear: {text!r}")

    # Each expression must evaluate to exactly true, e.g.
    # "window.isSecureContext === false".
    for expression in spec.get("eval_true", []):
        value = page.evaluate(f"() => ({expression})")
        if value is not True:
            failures.append(f"expected true: {expression} (got {value!r})")

    if spec.get("no_horizontal_scroll"):
        overflow = page.evaluate(
            "() => document.documentElement.scrollWidth - document.documentElement.clientWidth"
        )
        if overflow > 1:  # 1px of rounding is not a layout bug
            failures.append(f"horizontal scroll: {overflow}px wider than the viewport")

    return failures


def _new_context(p, browser, viewport: dict):
    """A browser context for one viewport, from a device profile if it names one.

    Args:
        p: The Playwright instance (for its device profiles).
        browser: The launched browser.
        viewport: The viewport entry.

    Returns:
        The new context.
    """
    if "device" in viewport:
        options = dict(p.devices[viewport["device"]])
        options.pop("default_browser_type", None)
        if "width" in viewport and "height" in viewport:
            options["viewport"] = {"width": viewport["width"], "height": viewport["height"]}
        return browser.new_context(**options)
    return browser.new_context(
        viewport={"width": viewport["width"], "height": viewport["height"]}
    )


class _MappingProxy:
    """A local HTTP forward proxy that answers mapped names from mapped addresses.

    Why a proxy and not Playwright's request routing: in WebKit,
    `route.fetch()` drops a request body that is a Blob (the phone's upload
    chunks arrived as 0 bytes, measured 2026-12-09), and `route.continue_()`
    to another host is followed as a cross-origin redirect and refused by
    CORS. Through a proxy the browser sends every request itself, bodies and
    all, and the page keeps the mapped name in its address bar - so it is a
    non-secure origin exactly as a phone on http://192.168.x.x is. The Host
    header is passed on unchanged, as a phone's would be; the server still
    sees the request come from 127.0.0.1.

    Attributes:
        server: The proxy's server ("http://127.0.0.1:<port>"), for launch().
    """

    _HOP = {"connection", "proxy-connection", "keep-alive", "transfer-encoding",
            "te", "trailer", "upgrade", "proxy-authorization"}

    def __init__(self, host_map: dict[str, str]):
        """Starts the proxy on a free loopback port.

        Args:
            host_map: Name -> address (the port is kept); other names are
                forwarded as they are.
        """
        hop = self._HOP

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *args):  # quiet: the harness reports, not the proxy
                pass

            def _forward(self):
                parts = urlsplit(self.path)
                address = host_map.get(parts.hostname or "", parts.hostname or "")
                path = urlunsplit(("", "", parts.path or "/", parts.query, ""))
                length = int(self.headers.get("Content-Length") or 0)
                upstream = http.client.HTTPConnection(address, parts.port or 80, timeout=600)
                try:
                    upstream.putrequest(self.command, path, skip_host=True,
                                        skip_accept_encoding=True)
                    for key, value in self.headers.items():
                        if key.lower() not in hop:
                            upstream.putheader(key, value)
                    upstream.endheaders()
                    remaining = length
                    while remaining > 0:
                        block = self.rfile.read(min(remaining, 1 << 16))
                        if not block:
                            break
                        upstream.send(block)
                        remaining -= len(block)
                    response = upstream.getresponse()
                    self.send_response_only(response.status, response.reason)
                    for key, value in response.getheaders():
                        if key.lower() not in hop:
                            self.send_header(key, value)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        block = response.read(1 << 16)
                        if not block:
                            break
                        self.wfile.write(block)
                except OSError:
                    self.close_connection = True
                finally:
                    upstream.close()

            do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_OPTIONS = do_PATCH = _forward

            def do_CONNECT(self):  # an https page asset (fonts): a plain tunnel
                host, _, port = self.path.rpartition(":")
                try:
                    upstream = socket.create_connection((host, int(port or 443)), timeout=30)
                except OSError:
                    self.send_error(502)
                    return
                self.send_response_only(200, "Connection Established")
                self.end_headers()
                ends = [self.connection, upstream]
                try:
                    while True:
                        ready, _, _ = select.select(ends, [], [], 30)
                        if not ready:
                            break
                        for end in ready:
                            data = end.recv(1 << 16)
                            if not data:
                                return
                            (upstream if end is self.connection else self.connection).sendall(data)
                except OSError:
                    pass
                finally:
                    upstream.close()
                    self.close_connection = True

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self.server = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        """Stops the proxy."""
        self._httpd.shutdown()
        self._httpd.server_close()


def run(
    config: dict,
    out_dir: Path,
    headed: bool = False,
    engine: str = "chromium",
    base_url: str | None = None,
    seed_dir: str | None = None,
    only: str | None = None,
) -> dict:
    """Runs every step in every viewport and reports what happened.

    Args:
        config: The parsed config (see module docstring).
        out_dir: Where screenshots are written.
        headed: Show the browser, for watching a failure happen.
        engine: "chromium" (the default, the config as written) or another
            Playwright engine whose overrides are under config["engines"].
        base_url: Replaces the config's base_url (and the port of any
            step's own origin), for a server on another port.
        seed_dir: The seed folder that server writes to, if not the default.
        only: A regex of step names to run; overrides the engine's "only".

    Returns:
        A report dict; its "summary" is what the ledger judges.
    """
    if sync_playwright is None:
        return {
            "summary": {"ok": False, "failures": 1, "console_errors": 0, "steps": 0},
            "error": (
                "playwright is not installed "
                "(pip install playwright && playwright install chromium)"
            ),
            "results": [],
        }

    overrides = config.get("engines", {}).get(engine, {}) if engine != "chromium" else {}
    if engine != "chromium" and engine not in config.get("engines", {}):
        print(f"note: the config has no overrides for {engine}; running it as written")
    base_url = (base_url or config["base_url"]).rstrip("/")
    port = urlsplit(base_url).port if base_url else None
    viewports = overrides.get(
        "viewports",
        config.get("viewports", [{"name": "desktop", "width": 1440, "height": 900}]),
    )
    only = only or overrides.get("only")
    steps = [
        step for step in config.get("steps", [])
        if not only or re.search(only, step["name"])
    ]
    host_map = dict(config.get("host_map", {}), **overrides.get("host_map", {}))
    induced_patterns = {
        kind: _INDUCED.get(engine, _INDUCED["chromium"])[kind]
        + overrides.get("induced_failures", {}).get(kind, [])
        for kind in ("offline", "reload")
    }
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    with sync_playwright() as p:
        launcher = getattr(p, engine)
        proxy = None
        if engine == "chromium":
            browser = launcher.launch(
                headless=not headed, args=list(config.get("browser_args", []))
            )
        else:  # browser_args are Chromium flags; host_map does their job here
            proxy = _MappingProxy(host_map) if host_map else None
            browser = launcher.launch(
                headless=not headed,
                # Only the mapped names go through the proxy; the app on
                # loopback and the page's web fonts are fetched directly.
                proxy={
                    "server": proxy.server,
                    "bypass": "127.0.0.1,localhost,fonts.googleapis.com,fonts.gstatic.com",
                }
                if proxy
                else None,
            )
        for viewport in viewports:
            context = _new_context(p, browser, viewport)
            page = context.new_page()
            role = viewport.get("role", viewport["name"])

            # Set by the offline/reload actions: the failures they cause on
            # purpose are the test, not a finding.
            state = InducedFailures(induced_patterns)
            page.on("request", state.request_started)
            page.on("requestfinished", state.request_ended)

            def _location_url(message) -> str | None:
                try:
                    return (message.location or {}).get("url") or None
                except Exception:  # noqa: BLE001 - an engine without a location
                    return None

            console_errors: list[str] = []
            page.on(
                "console",
                lambda m: console_errors.append(f"console.{m.type}: {m.text}")
                if m.type == "error"
                and not _ignorable(m.text)
                and not state.console_excused(m.text, _location_url(m))
                else None,
            )
            page.on("pageerror", lambda e: console_errors.append(f"pageerror: {e}"))
            failed_requests: list[str] = []
            page.on(
                "requestfailed",
                lambda r: failed_requests.append(f"{r.method} {r.url} ({r.failure})")
                if not _ignorable(r.url) and not state.request_excused(r, str(r.failure or ""))
                else None,
            )

            for step in steps:
                # A step may name the viewports it is for: the phone page's
                # pairing and upload only mean something at phone width.
                if "viewports" in step and role not in step["viewports"]:
                    continue
                # A viewport may run only some steps (e.g. a second phone size
                # checks layout only, not every upload again).
                if "only" in viewport and not re.search(viewport["only"], step["name"]):
                    continue
                # A step may name the engines it is for (a WebKit-only check
                # leaves the Chromium suite exactly as it was).
                if "engines" in step and engine not in step["engines"]:
                    continue
                before = len(console_errors)
                name = f"{step['name']}-{viewport['name']}"
                # A step may load the app under another origin (see browser_args).
                step_url = _with_port(step.get("base_url", base_url), port).rstrip("/")
                problems: list[str] = []
                try:
                    _navigate(page, step_url + step.get("goto", "/"), state)
                    page.wait_for_timeout(step.get("settle", 400))
                    problems += _apply_actions(
                        page, step.get("actions", []), step_url, state, seed_dir
                    )
                    problems += _check_assertions(page, step.get("assert", {}))
                except Exception as exc:  # noqa: BLE001 - becomes a reported failure
                    problems.append(f"{type(exc).__name__}: {exc}")
                if state["offline"]:  # never hand the next step a dead network
                    state["offline"] = False
                    context.set_offline(False)

                shot = out_dir / f"{name}.png"
                try:
                    page.screenshot(path=str(shot), full_page=True)
                except Exception:  # noqa: BLE001 - a missing screenshot isn't the finding
                    shot = None

                # A step that provokes a refusal on purpose names the console
                # line it expects ("expected_console": [substring, ...]); only
                # those lines, and only in that step, are not counted.
                expected = step.get("expected_console", [])
                step_console = [
                    line for line in console_errors[before:]
                    if not any(pattern in line for pattern in expected)
                ]
                results.append(
                    {
                        "step": step["name"],
                        "viewport": viewport["name"],
                        "url": step_url + step.get("goto", "/"),
                        "ok": not problems and not step_console,
                        "problems": problems,
                        "console_errors": step_console,
                        "screenshot": str(shot) if shot else None,
                    }
                )

            results.append(network_result(viewport["name"], failed_requests))
            context.close()
        browser.close()
        if proxy:
            proxy.close()

    failures = sum(1 for r in results if not r["ok"])
    console_total = sum(len(r["console_errors"]) for r in results)
    return {
        "engine": engine,
        "summary": {
            "ok": failures == 0,
            "steps": len(results),
            "failures": failures,
            "console_errors": console_total,
        },
        "results": results,
    }


def cmd_run(args) -> int:
    """Runs the config and prints a human log then the JSON report."""
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    report = run(
        config,
        Path(args.out),
        headed=args.headed,
        engine=args.engine,
        base_url=args.base_url,
        seed_dir=args.seed_dir,
        only=args.only,
    )

    for result in report["results"]:
        mark = "ok  " if result["ok"] else "FAIL"
        print(f"[{mark}] {result['step']} @ {result['viewport']}")
        for problem in result["problems"]:
            print(f"        {problem}")
        for error in result["console_errors"]:
            print(f"        {error}")
    if "error" in report:
        print(report["error"])

    Path(args.out).mkdir(parents=True, exist_ok=True)
    report_path = Path(args.out) / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nreport: {report_path}")
    # Printed last so a ledger `json:` expectation can read it, and wrapped
    # so the path is the same one report.json uses - a claim written as
    # `summary.console_errors` must mean the same thing in both places, or
    # it silently fails for the wrong reason on a healthy app.
    print(json.dumps({"summary": report["summary"]}))
    return 0 if report["summary"]["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Command-line arguments.

    Returns:
        Process exit status; nonzero when the app misbehaved.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="drive the app and report")
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--out", default=".shipgate/e2e")
    p_run.add_argument("--headed", action="store_true")
    p_run.add_argument(
        "--engine",
        default="chromium",
        choices=["chromium", "webkit", "firefox"],
        help="Playwright engine (default chromium; see the config's \"engines\" block)",
    )
    p_run.add_argument("--base-url", help="the server to drive, if not the config's")
    p_run.add_argument("--seed-dir", help="that server's seed folder, if not the default")
    p_run.add_argument("--only", help="regex of step names to run")
    p_run.set_defaults(func=cmd_run)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
