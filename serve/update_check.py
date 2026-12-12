"""(Lapilli) Is a newer Lapilli published? The server asks GitHub for this project's latest release, a minute after it starts
and then once a day, and the page says so (About, and a notice that comes back only for a newer version). Nothing is downloaded
or installed: updating stays the user's own step (the release notes say how). One small request: no account, no token, a
generic client name, nothing about this machine. The page's own switch turns it off (About; kept for the next starts), and so does
--no-update-check (or "update-check": false in the config file's "server" section), which the page cannot change; offline, it says
nothing."""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.request
from pathlib import Path

RELEASES_API = "https://api.github.com/repos/chris83-dev/lapilli-v100/releases/latest"
RELEASES_PAGE = "https://github.com/chris83-dev/lapilli-v100/releases/latest"
FIRST_DELAY_S = 60
TURNED_ON_DELAY_S = 1          # the page's switch: whoever turns it on looks at the answer
INTERVAL_S = 24 * 3600
TIMEOUT_S = 10
MAX_BYTES = 256 * 1024


def version_tuple(text) -> tuple | None:
    """(0, 12, 0) from "0.12.0", "v0.12.0" or "v0.12.0-v100.1" (a release's own suffix is not compared); None otherwise."""
    m = re.match(r"^\s*v?(\d+)\.(\d+)\.(\d+)", str(text or ""))
    return tuple(int(x) for x in m.groups()) if m else None


class UpdateCheck:
    def __init__(self, allowed: bool, current: str, opener=None, clock=time.time,
                 first_delay_s: float = FIRST_DELAY_S, interval_s: float = INTERVAL_S, kept: str | Path | None = None):
        self.allowed = bool(allowed)               # False: --no-update-check, or the config file
        self.kept = Path(kept) if kept else None   # the page's switch, as left
        self.enabled = self.allowed and self._kept_on()
        self.current = current
        self.opener = opener or urllib.request.urlopen
        self.clock = clock
        self.first_delay_s = first_delay_s
        self.interval_s = interval_s
        self.lock = threading.Lock()
        self.latest = None          # {"tag", "url", "published"} of the last answer read
        self.checked = None         # when the last check ANSWERED (epoch seconds)
        self.failed = None          # when the last check failed, and why (offline, refused, unreadable)
        self.stop = threading.Event()
        self.thread = None

    def _kept_on(self) -> bool:
        try:
            return self.kept is None or json.loads(self.kept.read_text(encoding="utf-8")).get("check") is not False
        except (OSError, ValueError, AttributeError):
            return True

    def choose(self, on) -> dict:
        """The page's switch: at once, and for the next starts. ValueError says why not."""
        if not isinstance(on, bool):
            raise ValueError("on: true or false")
        if not self.allowed:
            raise ValueError("turned off on the server's command line or in its config file (--no-update-check): change it there")
        if self.kept is not None:
            self.kept.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.kept.with_name(self.kept.name + ".tmp")
            tmp.write_text(json.dumps({"check": on}) + "\n", encoding="utf-8")
            os.replace(tmp, self.kept)
        with self.lock:
            changed, self.enabled = on != self.enabled, on
        if changed and on:
            self.stop, self.thread = threading.Event(), None
            self.start(TURNED_ON_DELAY_S)
        elif changed:
            self.stop.set()
        return self.view()

    def start(self, delay_s: float | None = None) -> None:
        if not self.enabled or self.thread is not None:
            return
        self.thread = threading.Thread(target=self._run, args=(self.stop, self.first_delay_s if delay_s is None else delay_s),
                                       name="update-check", daemon=True)
        self.thread.start()

    def _run(self, stop: threading.Event, delay_s: float) -> None:
        if stop.wait(delay_s):
            return
        while True:
            self.check()
            if stop.wait(self.interval_s):
                return

    def check(self) -> None:
        """One request. A failure keeps the last answer (a release does not vanish because the network did)."""
        req = urllib.request.Request(RELEASES_API, headers={"Accept": "application/vnd.github+json",
                                                            "User-Agent": "lapilli-update-check"})
        try:
            with self.opener(req, timeout=TIMEOUT_S) as r:
                body = r.read(MAX_BYTES + 1)
            if len(body) > MAX_BYTES:
                raise ValueError("answer too long")
            d = json.loads(body.decode("utf-8"))
            tag = str(d.get("tag_name") or "")
            if version_tuple(tag) is None:
                raise ValueError(f"no version in tag {tag[:40]!r}")
            url = str(d.get("html_url") or "")
            if not url.startswith("https://github.com/chris83-dev/lapilli-v100/releases/"):
                url = RELEASES_PAGE
            latest = {"tag": tag, "url": url, "published": str(d.get("published_at") or "")[:10] or None}
            with self.lock:
                self.latest, self.checked, self.failed = latest, self.clock(), None
        except Exception as e:  # noqa: BLE001 (offline, a refusal, an unreadable answer: said, never raised)
            with self.lock:
                self.failed = {"at": self.clock(), "why": type(e).__name__}

    def view(self) -> dict:
        """What /metrics carries for the page: never "up to date" without an answer."""
        if not self.enabled:
            return {"enabled": False, "fixed": not self.allowed, "current": self.current}
        with self.lock:
            latest, checked, failed = self.latest, self.checked, self.failed
        cur, new = version_tuple(self.current), version_tuple(latest["tag"]) if latest else None
        return {"enabled": True, "current": self.current, "checked": int(checked) if checked else None,
                "latest": latest["tag"] if latest else None, "url": latest["url"] if latest else None,
                "published": latest["published"] if latest else None,
                "newer": bool(cur and new and new > cur) if latest else None,
                "failed": bool(failed and (not checked or failed["at"] > checked))}
