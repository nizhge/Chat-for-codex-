"""Opt-in Telegram shortlist feedback adapter; no Telegram runtime or user registry.

An instance belongs to exactly one authenticated private-chat candidate and
their dedicated CandidateAPI. The bot must bind that identity server-side,
authorize each callback and run synchronous I/O off its event loop.
"""
import re
import secrets
import threading
import time
from datetime import datetime, timezone
from urllib.error import HTTPError

from history_client import (STAGES, STAGES_RU, HistoryTraversal, HistoryTraversalError,
                            event_timestamp, history_identity_line, safe_text,
                            telegram_history_page)
from profile_client import snapshot
from profile_actions import ProfileActions
from progress_client import progress_lines
from shortlist_client import (display_url, freshness_label, integrity_labels, match_labels,
                              skill_detail_labels, work_labels)

# Separate namespace: never consume Resumetto's existing vf:/va: callbacks.
# New buttons express relevance only, not saving, opening contacts or applying.
ACTIONS = {
    "good": (1, None),
    "not_fit": (0, None),
    "wrong_role": (0, "wrong_role"),
    "wrong_skills": (0, "wrong_skills"),
    "location": (0, "wrong_location"),
    "other": (0, "other"),
}
RETRACT = "retract"
DISMISSED_OPEN = "raf:dismissed:open"
HISTORY_NEXT = re.compile(r"raf:history:next:[0-9a-f]{24}")
HISTORY_ACTION = re.compile(r"raf:history:(pick|stage|correct|correct_stage|confirm|cancel):[0-9a-f]{24}")
CALLBACK = re.compile(r"raf:([a-z_]+):([0-9a-f]{24})")
HEX = re.compile(r"[0-9a-f]{64}")
STATES = ("ready", "profile_required", "paused", "awaiting_refresh", "no_current_matches")


def explanation_labels(rec):
    """Expose only validated stored matching evidence, never raw profile data."""
    try:
        return {lang: match_labels(rec, lang) + skill_detail_labels(rec, lang)
                for lang in ("ru", "en")}
    except ValueError:
        # Optional evidence must not remove otherwise usable recommendations.
        # Do not show a partial or invented explanation for malformed evidence.
        return {"ru": ["Причина подбора недоступна."],
                "en": ["Match explanation unavailable."]}


def source_labels(rec):
    """Keep source metadata separate from matching and verified availability."""
    result = {}
    for lang in ("ru", "en"):
        ru = lang == "ru"
        try:
            labels = work_labels(rec["job"], lang)
        except ValueError:
            labels = ["Условия работы по источнику недоступны." if ru else
                      "Source work conditions unavailable."]
        try:
            labels.append(freshness_label(rec, lang))
        except (ValueError, OverflowError, OSError):
            labels.append("Актуальность по источнику неизвестна." if ru else
                          "Source freshness unknown.")
        result[lang] = labels
    return result


class ShortlistFeedbackSession:
    """Bounded in-memory, one-shot callbacks for the exact displayed snapshot.

    Do not persist tokens, share instances, log payloads, or automatically
    recreate a callback after an uncertain write. Restart invalidates callbacks.
    """

    def __init__(self, api, *, clock=time.monotonic):
        self._api = api
        self._clock = clock
        self._lock = threading.Lock()
        self._pending = {}
        self._expires = 0
        self._history_next = None
        self._history_actions = {}
        self._history_expires = 0
        self._history_traversal = HistoryTraversal()
        self.profile_actions = ProfileActions(api, clock=clock)

    def clear(self):
        self.profile_actions.clear()
        with self._lock:
            self._pending.clear()
            self._history_next = None
            self._history_actions.clear()
            self._history_traversal = HistoryTraversal()

    def load(self):
        """Explicitly open current agent cards; supersede the preceding view."""
        with self._lock:
            self._pending.clear()
            raw = self._api.request("GET", "/recommendations")
            items, state = raw.get("recommendations"), raw.get("matching_state")
            if (not isinstance(items, list) or len(items) > 30 or state not in STATES
                    or (state == "ready") != bool(items)):
                raise ValueError("Invalid shortlist contract")
            integrity_labels(raw, state, "en")
            seen, pending, cards = set(), {}, []
            for rec in items:
                if not isinstance(rec, dict) or not isinstance(rec.get("job"), dict):
                    raise ValueError("Invalid recommendation")
                key, version = rec.get("recommendation_id"), rec.get("rating_version")
                if (not isinstance(key, str) or not HEX.fullmatch(key) or key in seen
                        or "rating_version" not in rec or (version is not None and
                            (not isinstance(version, str) or not HEX.fullmatch(version)))):
                    raise ValueError("Invalid recommendation identity")
                seen.add(key)
                token = secrets.token_hex(12)
                if token in pending:
                    raise ValueError("Callback collision")
                pending[token] = (key, version, False)
                job = rec["job"]
                cards.append({
                    "title": safe_text(job.get("title")),
                    "company": safe_text(job.get("company")),
                    "source_url": display_url(job.get("url")),
                    "explanation": explanation_labels(rec),
                    "source_context": source_labels(rec),
                    "callbacks": {action: "raf:" + action + ":" + token for action in ACTIONS},
                })
            # Publish callbacks only after validating the complete view.
            self._pending = pending
            self._expires = self._clock() + 600
            view = {"matching_state": state, "cards": cards,
                    "matching_cycle": raw.get("matching_cycle"),
                    "automatic_matching_attempt": raw.get("automatic_matching_attempt")}
            for key in ("shortlist_invalid_records", "source_integrity_degraded", "profile_integrity_degraded"):
                if key in raw:
                    view[key] = raw[key]
            return view

    def load_progress(self):
        """One candidate-scoped read; expose only validated localized summaries."""
        raw = self._api.request("GET", "/status")
        reports = {lang: "\n".join(progress_lines(raw, lang)) for lang in ("ru", "en")}
        if any(not text or len(text.encode("utf-16-le")) // 2 > 4096
               for text in reports.values()):
            raise ValueError("Progress exceeds Telegram limit")
        return {"status": "progress", "reports": reports}

    def load_history(self, callback=None):
        """Read one live history page; one opaque continuation per candidate session."""
        with self._lock:
            cursor = None
            if callback is not None:
                pending = self._history_next
                if (pending is None or callback != pending[0]
                        or self._clock() >= pending[2]):
                    return {"status": "reopen_history"}
                cursor = pending[1]
            else:
                self._history_traversal = HistoryTraversal()
            # Starting over or consuming a valid button supersedes the old page.
            # A failed read never implicitly restarts or retries.
            self._history_next = None
            self._history_actions.clear()
            try:
                reports, next_cursor, items = telegram_history_page(self._api, cursor, include_items=True)
                self._history_traversal.accept(items)
            except HistoryTraversalError:
                self._history_traversal = HistoryTraversal()
                return {"status": "reopen_history"}
            except HTTPError as exc:
                status = exc.code
                exc.close()
                if cursor is not None and status == 404:
                    return {"status": "reopen_history"}
                return {"status": "unavailable"}
            next_button = None
            if next_cursor is not None:
                next_button = "raf:history:next:" + secrets.token_hex(12)
                if next_button == callback:
                    raise ValueError("History callback collision")
                self._history_next = (next_button, next_cursor, self._clock() + 600)
            self._history_expires = self._clock() + 600
            buttons = []
            for index, item in enumerate(items, 1):
                if any(stage not in item["reported_outcomes"] for stage in STAGES):
                    buttons.append(self._history_button("pick", item, None,
                        f"{index}. Отметить этап", f"{index}. Report stage"))
                if item.get("outcome_event_times"):
                    buttons.append(self._history_button("correct", item, None,
                        f"{index}. Исправить дату", f"{index}. Correct date"))
            return {"status": "history", "reports": reports, "next": next_button,
                    "actions": buttons}

    def _history_button(self, kind, item, stage, ru, en, *, stamp=None, correcting=False):
        """Caller holds the session lock; no recommendation ID in callback."""
        data = "raf:history:" + kind + ":" + secrets.token_hex(12)
        if data in self._history_actions:
            raise ValueError("History action collision")
        self._history_actions[data] = (kind, item, stage, stamp, correcting)
        return {"data": data, "ru": ru, "en": en}

    def preview_history_date(self, token, raw):
        """Bind an explicit event time to exactly one still-live confirmation."""
        with self._lock:
            if self._clock() >= self._history_expires:
                self._history_actions.clear()
            pending = self._history_actions.get(token)
            if pending is None or pending[0] != "confirm":
                return {"status": "reopen_history"}
            if not isinstance(raw, str) or not 1 <= len(raw) <= 32:
                return {"status": "history_invalid_date"}
            _, item, stage, proposed, correcting = pending
            # A literal unknown is an explicit correction proposal, not a blank
            # preview. Keep it distinct from None (no correction proposed).
            if correcting and raw == "unknown":
                stamp = "unknown"
            else:
                try:
                    stamp = event_timestamp(raw)
                except (ValueError, OverflowError, OSError):
                    return {"status": "history_invalid_date"}
                if stamp is None:
                    return {"status": "history_invalid_date"}
            target = None if stamp == "unknown" else stamp
            if correcting and target == item["outcome_event_times"][stage]:
                if proposed is not None:
                    # Returning to the stored date cancels the previously proposed
                    # correction. Its confirmation must not remain able to write.
                    self._history_actions.clear()
                    self._history_next = None
                    return self._history_confirmation(item, stage, correcting=True)
                return {"status": "history_date_unchanged"}
            # A valid preview supersedes the previous unknown/dated confirmation.
            # Keep the original page expiry; this is not a write.
            self._history_actions.clear()
            self._history_next = None
            return self._history_confirmation(item, stage, stamp, correcting=correcting)

    def _history_confirmation(self, item, stage, stamp=None, *, correcting=False):
        """Caller holds the lock. Render the exact candidate-reported time in UTC."""
        subject = safe_text(item.get("title")) + " / " + safe_text(item.get("company"))
        historical = item["metadata_basis"] == "recommendation_snapshot"
        if not historical:
            subject += " *"
        buttons = [self._history_button("confirm", item, stage, "Подтвердить", "Confirm", stamp=stamp,
                                         correcting=correcting),
                   self._history_button("cancel", item, stage, "Отмена", "Cancel")]
        if stamp is None or stamp == "unknown":
            ru_date, en_date = "Дата события неизвестна.", "Event date unknown."
        else:
            date = datetime.fromtimestamp(stamp, timezone.utc).isoformat()
            ru_date, en_date = "Дата события (UTC): " + date, "Event time (UTC): " + date
        command = "/agent_matches date " + buttons[0]["data"] + " YYYY-MM-DDThh:mm+03:00"
        if correcting:
            previous = item["outcome_event_times"][stage]
            prior = datetime.fromtimestamp(previous, timezone.utc).isoformat() if previous is not None else None
            ru_date = "Прежняя дата (UTC): " + (prior or "неизвестна") + "\n" + (
                "Введите новую дату." if stamp is None else ru_date)
            en_date = "Previous time (UTC): " + (prior or "unknown") + "\n" + (
                "Enter the corrected time." if stamp is None else en_date)
            # The explicit unknown proposal can be confirmed; an initial
            # correction preview cannot. The command is still bound to the token.
            ru_date += "\nЧтобы убрать ошибочную дату, укажите unknown вместо времени."
            en_date += "\nTo clear an incorrect date, use unknown instead of the timestamp."
            if stamp is None:
                buttons = buttons[1:]
        return {"status": "history_confirm", "next": None, "actions": buttons,
                "reports": {"ru": subject + ("" if historical else "\n* Метаданные не исторические.") +
                            "\n" + history_identity_line(item, "ru") +
                            "\nЭтап: " + STAGES_RU[STAGES.index(stage)] + "\n" + ru_date +
                            "\nПодтвердите запись со своих слов. Чтобы указать время, замените шаблон фактической датой, временем и UTC-смещением:\n" + command,
                            "en": subject + ("" if historical else "\n* Not historical metadata.") +
                            "\n" + history_identity_line(item, "en") +
                            "\nStage: " + stage + "\n" + en_date +
                            "\nConfirm your self-reported event. To specify a time, replace the placeholder with the actual date, time and UTC offset:\n" + command}}

    def history_action(self, callback):
        """Explicit new-stage confirmation; event time is optional."""
        with self._lock:
            if self._clock() >= self._history_expires:
                self._history_actions.clear()
            pending = self._history_actions.get(callback)
            if pending is None:
                return {"status": "reopen_history"}
            kind, item, stage, stamp, correcting = pending
            self._history_actions.clear()
            self._history_next = None
            self._history_traversal = HistoryTraversal()
            if kind == "cancel":
                return {"status": "history_cancelled"}
            # Show the full bounded metadata for review, not just the page abbreviation.
            subject = safe_text(item.get("title")) + " / " + safe_text(item.get("company"))
            if item["metadata_basis"] != "recommendation_snapshot":
                subject += " *"
            if kind == "pick":
                buttons = [self._history_button("stage", item, s, ru, s)
                           for s, ru in zip(STAGES, STAGES_RU)
                           if s not in item["reported_outcomes"]]
                buttons.append(self._history_button("cancel", item, None, "Отмена", "Cancel"))
                return {"status": "history_choice", "next": None, "actions": buttons,
                        "reports": {"ru": subject + ("\n* Метаданные не исторические." if subject.endswith(" *") else "") +
                                    "\n" + history_identity_line(item, "ru") +
                                    "\nВыберите новый этап.",
                                    "en": subject + ("\n* Not historical metadata." if subject.endswith(" *") else "") +
                                    "\n" + history_identity_line(item, "en") +
                                    "\nSelect a new stage."}}
            if kind == "correct":
                dates = item["outcome_event_times"]
                buttons = [self._history_button("correct_stage", item, s, ru, s)
                           for s, ru in zip(STAGES, STAGES_RU) if s in dates]
                buttons.append(self._history_button("cancel", item, None, "Отмена", "Cancel"))
                return {"status": "history_choice", "next": None, "actions": buttons,
                        "reports": {"ru": subject + "\n" + history_identity_line(item, "ru") +
                                    "\nВыберите этап для исправления даты.",
                                    "en": subject + "\n" + history_identity_line(item, "en") +
                                    "\nSelect a stage to correct its date."}}
            if kind == "correct_stage":
                return self._history_confirmation(item, stage, correcting=True)
            if kind == "stage":
                return self._history_confirmation(item, stage)
            if kind != "confirm":
                return {"status": "invalid"}
            target = None if stamp == "unknown" else stamp
            if correcting and (stamp is None or target == item["outcome_event_times"][stage]):
                return {"status": "history_invalid_date"}
            try:
                data = {"recommendation_id": item["recommendation_id"], "outcome": stage}
                if "history_metadata_token" in item:
                    data["expected_history_metadata"] = item["history_metadata_token"]
                if stamp is not None:
                    data["outcome_at"] = target
                route = "/feedback/new-outcome"
                if correcting:
                    data["expected_outcome_at"] = item["outcome_event_times"][stage]
                    if "outcome_date_versions" in item:
                        data["expected_outcome_version"] = item["outcome_date_versions"][stage]
                    route = "/feedback/outcome-date"
                result = self._api.request("POST", route, data)
                if result.get("accepted") is not True:
                    return {"status": "history_unconfirmed"}
                if correcting:
                    return {"status": "history_date_corrected"}
                return {"status": "history_saved" if stamp is None else "history_dated_saved"}
            except HTTPError as exc:
                status = exc.code
                exc.close()
                return {"status": "reopen_history" if status in (404, 409, 412)
                        else "history_unconfirmed"}
            except (Exception, KeyboardInterrupt):
                return {"status": "history_unconfirmed"}

    def load_profile(self):
        """Explicit read only; never expose the version or candidate credential."""
        try:
            raw = self._api.request("GET", "/profile")
        except HTTPError as exc:
            status = exc.code
            exc.close()
            if status == 404:
                return {"status": "profile_required"}
            if status == 409:
                return {"status": "profile_read_conflict"}
            raise
        current, _ = snapshot(raw)
        return {"status": "profile", "profile": current}

    def load_dismissed(self):
        """Review negative ratings, not a list of currently open vacancies."""
        with self._lock:
            self._pending.clear()
            raw = self._api.request("GET", "/feedback/dismissed")
            items = raw.get("dismissed")
            if (raw.get("kind") != "negative_ratings_not_current_vacancies"
                    or not isinstance(items, list) or len(items) > 30):
                raise ValueError("Invalid dismissed ratings")
            seen, pending, cards = set(), {}, []
            for item in items:
                if not isinstance(item, dict):
                    raise ValueError("Invalid rating")
                key, version = item.get("recommendation_id"), item.get("rating_version")
                if (not isinstance(key, str) or not HEX.fullmatch(key) or key in seen
                        or not isinstance(version, str) or not HEX.fullmatch(version)):
                    raise ValueError("Invalid rating identity")
                seen.add(key)
                token = secrets.token_hex(12)
                if token in pending:
                    raise ValueError("Callback collision")
                pending[token] = (key, version, True)
                cards.append({"title": safe_text(item.get("title")),
                              "company": safe_text(item.get("company")),
                              "callback": "raf:" + RETRACT + ":" + token})
            self._pending = pending
            self._expires = self._clock() + 600
            return cards

    def submit(self, callback):
        """One explicit rating. Result is saved, reopen, unconfirmed or invalid."""
        match = CALLBACK.fullmatch(callback) if isinstance(callback, str) and len(callback) <= 64 else None
        if not match or (match[1] not in ACTIONS and match[1] != RETRACT):
            return "invalid"
        with self._lock:
            if self._clock() >= self._expires:
                self._pending.clear()
                return "reopen"
            item = self._pending.get(match[2])
            if item is None:
                return "reopen"
            if item[2] != (match[1] == RETRACT):
                return "invalid"
            del self._pending[match[2]]
            # Consume every action for this card before attempting I/O. No retry,
            # no legacy /feedback fallback, no implicit application/outcome.
            try:
                if match[1] == RETRACT:
                    result = self._api.request("POST", "/feedback/retract-rating", {
                        "recommendation_id": item[0], "rating_version": item[1]})
                    return "retracted" if result.get("retracted") is True else "unconfirmed"
                rating, reason = ACTIONS[match[1]]
                data = {"recommendation_id": item[0], "expected_rating_version": item[1],
                        "rating": rating}
                if reason is not None:
                    data["reason"] = reason
                result = self._api.request("POST", "/feedback/current-rating", data)
                return "saved" if result.get("accepted") is True else "unconfirmed"
            except HTTPError as exc:
                status = exc.code
                exc.close()
                return "reopen" if status in (404, 409) else "unconfirmed"
            except (Exception, KeyboardInterrupt):
                return "unconfirmed"
