"""Explicit, version-bound candidate settings buttons; no automatic writes."""
import re
import secrets
import threading
import time
from urllib.error import HTTPError

from profile_client import MODES, snapshot

CALLBACK = re.compile(r"raf:profile:([0-9a-f]{24})")


class ProfileActions:
    def __init__(self, api, *, clock=time.monotonic):
        self._api = api
        self._clock = clock
        self._lock = threading.Lock()
        self._pending = {}
        self._expires = 0

    def clear(self):
        with self._lock:
            self._pending.clear()

    def open(self):
        with self._lock:
            self._pending.clear()
            try:
                current, version = snapshot(self._api.request("GET", "/profile"))
            except HTTPError as exc:
                status = exc.code
                exc.close()
                if status == 404:
                    return {"status": "profile_required"}
                raise
            choices = [("resume" if current["paused"] else "pause", "paused", not current["paused"])]
            choices.extend((mode, "mode", mode) for mode in MODES if mode != current["mode"])
            pending, buttons = {}, {}
            for action, field, value in choices:
                token = secrets.token_hex(12)
                if token in pending:
                    raise ValueError("Callback collision")
                pending[token] = (dict(current, **{field: value}), version)
                buttons[action] = "raf:profile:" + token
            self._pending = pending
            self._expires = self._clock() + 600
            return {"status": "settings", "profile": current, "buttons": buttons}

    def submit(self, data):
        match = CALLBACK.fullmatch(data) if isinstance(data, str) else None
        if not match:
            return "invalid"
        with self._lock:
            if self._clock() >= self._expires:
                self._pending.clear()
            item = self._pending.get(match[1])
            if item is None:
                return "reopen_settings"
            # Any selected change consumes the entire view, including on failure.
            self._pending.clear()
            proposed, version = item
            try:
                saved, saved_version = snapshot(self._api.request("PUT", "/profile/preferences", {
                    "profile": proposed, "expected_profile_version": version}))
                # Every button changes a field, so a confirmed save must rotate the version.
                return ("settings_saved" if saved == proposed and saved_version != version
                        else "settings_unconfirmed")
            except HTTPError as exc:
                status = exc.code
                exc.close()
                return "reopen_settings" if status in (404, 409) else "settings_unconfirmed"
            except (Exception, KeyboardInterrupt):
                return "settings_unconfirmed"
