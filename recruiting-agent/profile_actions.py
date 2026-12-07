"""Explicit, version-bound candidate settings buttons; no automatic writes."""
import re
import secrets
import threading
import time
from urllib.error import HTTPError

from profile_client import MODES, snapshot, read_terms

CALLBACK = re.compile(r"raf:profile:([0-9a-f]{24})")
TERM_FIELDS = ("roles", "skills", "locations")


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

    def preview_terms(self, field, raw):
        """Replace one list only after explicit confirmation of the entire normalized list."""
        with self._lock:
            self._pending.clear()
            try:
                if field not in TERM_FIELDS or not isinstance(raw, str) or len(raw) > 3000:
                    raise ValueError("Invalid replacement")
                raw = raw.strip()
                if raw == "-" and field != "roles":
                    values = []
                else:
                    if not raw or raw == "-" or any(not part.strip() for part in raw.split(",")):
                        raise ValueError("Explicit nonempty terms or clear required")
                    values = read_terms(raw, False)
                # No abbreviated or invisible proposed terms in a confirmation view.
                if (any(not value.isprintable() for value in values)
                        or len("\n".join(values).encode("utf-16-le")) // 2 > 3000):
                    raise ValueError("Replacement cannot be previewed in full")
            except ValueError:
                return {"status": "invalid_terms"}
            try:
                current, version = snapshot(self._api.request("GET", "/profile"))
            except HTTPError as exc:
                status = exc.code
                exc.close()
                if status == 404:
                    return {"status": "profile_required"}
                raise
            if current[field] == values:
                return {"status": "terms_unchanged"}
            token = secrets.token_hex(12)
            cancel = secrets.token_hex(12)
            if cancel == token:
                raise ValueError("Callback collision")
            self._pending = {token: (dict(current, **{field: list(values)}), version),
                             cancel: (None, version)}
            self._expires = self._clock() + 600
            return {"status": "terms_preview", "field": field, "terms": values,
                    "previous_count": len(current[field]), "callback": "raf:profile:" + token,
                    "cancel_callback": "raf:profile:" + cancel}

    def preview_recovery(self, raw):
        """Read-only full replacement preview for a damaged profile."""
        with self._lock:
            self._pending.clear()
            try:
                if (not isinstance(raw, str) or len(raw) > 3000
                        or not raw.isprintable()):
                    raise ValueError("Invalid recovery input")
                parts = [part.strip() for part in raw.split("|")]
                if len(parts) != 5 or parts[3] not in MODES or parts[4] not in ("y", "n"):
                    raise ValueError("All five fields required")
                proposed = {}
                for field, part in zip(TERM_FIELDS, parts[:3]):
                    if part == "-" and field != "roles":
                        proposed[field] = []
                    else:
                        if not part or part == "-" or any(not v.strip() for v in part.split(",")):
                            raise ValueError("Explicit terms required")
                        proposed[field] = read_terms(part, False)
                        if any(not v.isprintable() for v in proposed[field]):
                            raise ValueError("Invisible terms")
                proposed.update(mode=parts[3], paused=parts[4] == "y")
                # Reserve room for localized labels; never abbreviate a confirmation.
                if sum(len(", ".join(proposed[k]).encode("utf-16-le")) // 2
                       for k in TERM_FIELDS) > 3000:
                    raise ValueError("Preview too long")
            except ValueError:
                return {"status": "invalid_recovery"}
            try:
                state = self._api.request("GET", "/profile/recovery")
            except HTTPError as exc:
                status = exc.code
                exc.close()
                if status in (404, 409):
                    return {"status": "recovery_unavailable"}
                raise
            if (not isinstance(state, dict)
                    or set(state) != {"profile_integrity_degraded", "profile_version"}
                    or state["profile_integrity_degraded"] is not True
                    or not isinstance(state["profile_version"], str)
                    or not re.fullmatch(r"[0-9a-f]{64}", state["profile_version"])):
                return {"status": "recovery_unavailable"}
            version = state["profile_version"]
            token, cancel = secrets.token_hex(12), secrets.token_hex(12)
            if token == cancel:
                raise ValueError("Callback collision")
            self._pending = {token: (proposed, version, True), cancel: (None, version, True)}
            self._expires = self._clock() + 600
            return {"status": "recovery_preview", "profile": proposed,
                    "callback": "raf:profile:" + token,
                    "cancel_callback": "raf:profile:" + cancel}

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
            proposed, version, *recovery = item
            if proposed is None:
                return "settings_cancelled"
            route = "/profile/recovery" if recovery else "/profile/preferences"
            body = {"profile": proposed, "expected_profile_version": version}
            if recovery:
                body["confirm_recovery"] = True
            success = "recovery_saved" if recovery else "settings_saved"
            uncertain = "recovery_unconfirmed" if recovery else "settings_unconfirmed"
            try:
                saved, saved_version = snapshot(self._api.request("PUT", route, body))
                # Every confirmed save must rotate the version.
                return success if saved == proposed and saved_version != version else uncertain
            except HTTPError as exc:
                status = exc.code
                exc.close()
                if status in (404, 409):
                    return "recovery_unavailable" if recovery else "reopen_settings"
                return uncertain
            except (Exception, KeyboardInterrupt):
                return uncertain
